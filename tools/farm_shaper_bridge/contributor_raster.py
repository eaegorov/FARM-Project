"""Experimental direct contributor sums; gsplat owns projection and depth order.

This explicitly selected backend avoids allocating/autodifferentiating constant
N x channels features. It can condition each *pixel contribution* on measured
depth, which a post-hoc Gaussian bounding-box gate cannot do at mixed edges.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _extension():
    import hashlib
    import os
    import sys
    import torch
    from torch.utils.cpp_extension import load, _get_build_directory
    major, minor = torch.cuda.get_device_capability()
    source = Path(__file__).with_suffix(".cu").read_bytes()
    abi = repr((torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI,
                major, minor, sys.version_info[:2])).encode()
    name = "farm_contributor_" + hashlib.sha256(source + abi + Path(__file__).read_bytes()).hexdigest()[:16]
    directory = Path(_get_build_directory(name, verbose=False))
    cached_source = directory / "contributor.cu"
    if not cached_source.exists():
        temporary = directory / f"source.{os.getpid()}.tmp"
        temporary.write_bytes(source)
        os.replace(temporary, cached_source)
    if cached_source.read_bytes() != source:
        raise RuntimeError("immutable contributor JIT source changed")
    return load(name=name,
                sources=[str(cached_source)],
                extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"],
                verbose=False)


class PackedContributors:
    """Single-camera packed sums with an explicit inverse original-row map."""

    def __init__(self, values, ids, count):
        import torch
        self.values, self.ids = values, ids
        positions = torch.arange(len(ids), device=ids.device, dtype=torch.int32)
        self.lookup = torch.full((count,), -1, device=ids.device, dtype=torch.int32)
        self.lookup.index_copy_(0, ids, positions)
        if not torch.equal(self.lookup.index_select(0, ids), positions):
            raise RuntimeError("single projection must have unique source rows")

    def gather(self, rows):
        import torch
        if not len(self.ids):
            return self.values.new_zeros((len(rows), self.values.shape[1]))
        local = self.lookup.index_select(0, rows)
        # Rows clipped by the frustum have exactly zero contribution.
        return torch.where((local >= 0)[:, None], self.values[local], 0.)


def contributor_sums(gaussians, run, frame, pixel_weights, invariant_tolerance, *,
                     depth_policy=None, return_projection=False, packed_rows=False):
    import torch
    from gsplat import rasterization
    from tools.farm_shaper_bridge import gaussian_lift as lift

    weights = np.ascontiguousarray(pixel_weights, dtype=np.float32)
    view, intrinsic, h, w = lift.camera_tensors(run, frame)
    if (weights.ndim != 3 or weights.shape[:2] != (h, w)
            or not 1 <= weights.shape[2] <= 32):
        raise ValueError("finite nonnegative native-resolution pixel weights required")
    device_weights = torch.as_tensor(weights, device="cuda")
    if not bool((torch.isfinite(device_weights) & (device_weights >= 0)).all()):
        raise ValueError("finite nonnegative native-resolution pixel weights required")
    if depth_policy is not None and weights.shape[2] % 2 != 1:
        raise ValueError("paired positive/negative channels and final visible channel required")
    last_ids = []
    def retain_pixel_order(tensor):
        if tensor.dtype == torch.int32 and tuple(tensor.shape) == (1, h, w):
            last_ids.append(tensor.detach())
        # This path never invokes backward. Keeping a saved output such as
        # alpha here would retain its grad_fn and the entire graph in a cycle
        # on every call. Retain only the detached integer stopping indices.
        return None
    def reject_backward(_):
        raise RuntimeError('direct contributor raster is forward-only')
    # Keep the exact native forward stopping indices without running its
    # expensive geometry/opacity backward. A one-channel feature is enough.
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(retain_pixel_order, reject_backward):
        rendered, alpha, meta = rasterization(
            **lift.raster_kwargs(gaussians, run, view, intrinsic, h, w),
            colors=torch.ones((gaussians.count, 1), device="cuda", requires_grad=True).expand(-1, weights.shape[2]),
            sh_degree=None, render_mode="RGB")
    if len(last_ids) != 1:
        raise RuntimeError("gsplat saved-tensor pixel-order contract changed")
    with torch.no_grad():
        ids = meta["gaussian_ids"].long().contiguous()
        z = (meta["depths"] * run.meters_per_scene_unit).contiguous()
        tolerance = torch.zeros_like(z)
        observed = torch.zeros((h, w), device="cuda")
        if depth_policy is not None:
            if depth_policy.get("depth_gate_policy", "not_behind") != "not_behind":
                raise ValueError("per-pixel contributor policy requires not_behind semantics")
            if depth_policy.get('depth_radius_policy', 'max_axis') == 'view_covariance':
                from tools.farm_shaper_bridge.depth_evidence import view_depth_standard_deviation
                radii = view_depth_standard_deviation(gaussians.scales[ids],
                    gaussians.quats[ids], view[0, 2, :3], run.meters_per_scene_unit)
            else:
                radii = torch.as_tensor(gaussians.radius_m, device="cuda")[ids]
            tolerance = radii * depth_policy["radius_tolerance_multiplier"]
            depth = np.array(np.load(frame.depth_path, mmap_mode="r"), np.float32, copy=True)
            if depth.shape != (h, w):
                raise ValueError("observed depth and native pixel grid differ")
            observed = torch.as_tensor(depth, device="cuda")
        output_ids = torch.arange(len(ids), device=ids.device) if packed_rows else ids
        gradient, = _extension().contributor_sums(
            meta["means2d"].contiguous(), meta["conics"].contiguous(),
            meta["opacities"].contiguous(), output_ids, meta["isect_offsets"].contiguous(),
            meta["flatten_ids"].contiguous(), device_weights,
            z, tolerance.contiguous(), observed, alpha.detach().contiguous(), last_ids[0],
            len(ids) if packed_rows else gaussians.count, depth_policy is not None,
            True if depth_policy is None else depth_policy.get('gate_positive', True),
            0. if depth_policy is None else depth_policy["depth_absolute_tolerance_m"],
            0. if depth_policy is None else depth_policy["depth_relative_tolerance"])
        error = float((rendered - alpha).abs().max())
        if (error > invariant_tolerance or not bool(torch.isfinite(gradient).all())
                or bool((gradient < 0).any())):
            raise RuntimeError(f"direct contributor/gsplat alpha invariant failed: {error}")
    if packed_rows:
        gradient = PackedContributors(gradient, ids, gaussians.count)
    if return_projection:
        projection = {key: meta[key].detach() for key in ("gaussian_ids", "means2d", "radii", "depths")}
        return gradient, alpha.detach(), error, projection
    return gradient, alpha.detach(), error
