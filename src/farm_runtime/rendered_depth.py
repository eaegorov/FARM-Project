"""Depth statistics from the existing Gaussian compositing weights.

This opt-in utility preserves the complete rasterization camera. It does not
change RGBD preparation defaults or treat contributor depth as physical truth.
"""

from __future__ import annotations

import time

import numpy as np


def composited_depth_statistics(pixel_ids, depths, alphas, pixel_count):
    """Return weighted median, mean and accumulated alpha for each pixel.

    Contributors are sorted from near to far within each pixel. Their weights
    include front-to-back transmittance, rather than using opacity as a weight
    by itself. Empty pixels have zero depth and alpha. Depth units are inherited.
    """
    pixels = np.asarray(pixel_ids)
    depth = np.asarray(depths, dtype=np.float64)
    alpha = np.asarray(alphas, dtype=np.float64)
    if type(pixel_count) is not int or pixel_count < 1:
        raise ValueError("positive integer pixel count required")
    if (
        pixels.ndim != 1
        or not np.issubdtype(pixels.dtype, np.integer)
        or depth.shape != pixels.shape
        or alpha.shape != pixels.shape
        or np.any(pixels < 0)
        or np.any(pixels >= pixel_count)
        or not np.isfinite(depth).all()
        or not np.isfinite(alpha).all()
        or np.any(depth <= 0)
        or np.any(alpha < 0)
        or np.any(alpha >= 1)
    ):
        raise ValueError("aligned finite positive depths and alpha in [0, 1) required")
    valid = alpha > 0
    pixels, depth, alpha = pixels[valid], depth[valid], alpha[valid]
    if not len(pixels):
        return tuple(np.zeros(pixel_count, dtype=np.float64) for _ in range(3))
    order = np.lexsort((depth, pixels))
    pixels, depth, alpha = pixels[order], depth[order], alpha[order]
    starts = np.flatnonzero(np.r_[True, pixels[1:] != pixels[:-1]])
    counts = np.diff(np.r_[starts, len(pixels)])
    log_transmittance = np.log1p(-alpha)
    exclusive = np.r_[0.0, np.cumsum(log_transmittance)[:-1]]
    transmittance = np.exp(exclusive - np.repeat(exclusive[starts], counts))
    weights = transmittance * alpha
    total = np.bincount(pixels, weights, minlength=pixel_count)
    mean = np.bincount(pixels, weights * depth, minlength=pixel_count)
    mean /= np.maximum(total, np.finfo(np.float64).tiny)
    cumulative = np.cumsum(weights)
    before = np.r_[0.0, cumulative[:-1]]
    local_cdf = cumulative - np.repeat(before[starts], counts)
    reached = local_cdf >= 0.5 * total[pixels]
    first = np.r_[True, pixels[1:] != pixels[:-1]] | np.r_[False, ~reached[:-1]]
    median = np.zeros(pixel_count, dtype=np.float64)
    median[pixels[reached & first]] = depth[reached & first]
    return median, mean, total


def _torch_composited_depth_statistics(pixels, depths, alphas, pixel_count):
    """Device implementation; the NumPy function remains the numerical reference."""
    import torch

    if depths.dtype != torch.float32 or pixels.dtype != torch.int64:
        raise ValueError("float32 renderer depths and int64 pixel indices required")
    if not len(pixels):
        return (
            depths.new_zeros(pixel_count),
            torch.zeros(pixel_count, dtype=torch.float64, device=depths.device),
            torch.zeros(pixel_count, dtype=torch.float64, device=depths.device),
        )
    if bool(torch.any(depths <= 0)) or bool(torch.any(pixels < 0)):
        raise ValueError("positive contributor depths and nonnegative pixels required")
    # Positive float32 bit patterns sort in numeric order. Chunk pixel IDs occupy
    # the high word, avoiding a second full contributor sort on the device.
    keys = (pixels << 32) | depths.contiguous().view(torch.int32).to(torch.int64)
    order = torch.argsort(keys, stable=True)
    pixels, depths = pixels[order], depths[order]
    alpha = alphas[order].to(torch.float64)
    starts_mask = torch.cat(
        [
            torch.ones(1, dtype=torch.bool, device=pixels.device),
            pixels[1:] != pixels[:-1],
        ]
    )
    starts = torch.nonzero(starts_mask).flatten()
    ends = torch.cat([starts[1:], starts.new_tensor([len(pixels)])])
    counts = ends - starts
    log_t = torch.log1p(-alpha)
    exclusive = torch.cat([log_t.new_zeros(1), torch.cumsum(log_t, dim=0)[:-1]])
    offsets = torch.repeat_interleave(
        exclusive[starts], counts, output_size=len(pixels)
    )
    weights = torch.exp(exclusive - offsets) * alpha
    total = weights.new_zeros(pixel_count).scatter_add_(0, pixels, weights)
    mean = weights.new_zeros(pixel_count).scatter_add_(0, pixels, weights * depths)
    mean = mean / total.clamp_min(torch.finfo(torch.float64).tiny)
    cumulative = torch.cumsum(weights, dim=0)
    before = torch.cat([weights.new_zeros(1), cumulative[:-1]])
    local_cdf = cumulative - torch.repeat_interleave(
        before[starts], counts, output_size=len(pixels)
    )
    reached = local_cdf >= 0.5 * total[pixels]
    first = starts_mask | torch.cat(
        [torch.zeros(1, dtype=torch.bool, device=pixels.device), ~reached[:-1]]
    )
    chosen = reached & first & (total[pixels] > 0)
    median = depths.new_zeros(pixel_count)
    median[pixels[chosen]] = depths[chosen]
    return median, mean, total


def median_depth_from_rasterization(
    metadata,
    expected_depth,
    accumulated_alpha,
    *,
    roi=None,
    chunk_size=256,
    backend="torch",
):
    """Measure median depth using one complete packed gsplat camera projection.

    ``metadata`` must come from the same RGB+ED rasterization as the reference
    depth and alpha (single camera, packed=True). Optional ROI restricts pixel
    work after projection; changing image size or intrinsics is not equivalent.
    Pixel chunks bound temporary contributor arrays. No additional model runs.

    Returns a depth array (zero outside ROI) and measured parity/runtime data.
    The renderer mean and alpha must reproduce within float32 numeric tolerance
    on accepted pixels. Numerically unstable pixels are returned as missing depth;
    a frame fails if more than 0.1% of selected pixels cannot be reproduced.
    These checks are separate from any geometric depth gate.
    Tested against the pinned gsplat 1.5.3 backend; this remains an opt-in utility.
    """
    import torch
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range

    if backend not in {"torch", "numpy"}:
        raise ValueError("depth-statistic backend must be torch or numpy")
    expected = np.asarray(expected_depth)
    alpha = np.asarray(accumulated_alpha)
    if expected.ndim != 2 or alpha.shape != expected.shape:
        raise ValueError("aligned two-dimensional reference depth and alpha required")
    if not np.isfinite(expected).all() or not np.isfinite(alpha).all():
        raise ValueError("finite reference depth and alpha required")
    if type(chunk_size) is not int or not 16 <= chunk_size <= 1024:
        raise ValueError("integer pixel chunk size in 16..1024 required")
    selected = np.ones(expected.shape, bool) if roi is None else np.asarray(roi)
    if selected.dtype != np.bool_ or selected.shape != expected.shape:
        raise ValueError("boolean ROI aligned to the full camera required")
    if (
        metadata["means2d"].ndim != 2
        or metadata["isect_offsets"].ndim != 3
        or metadata["isect_offsets"].shape[0] != 1
    ):
        raise ValueError("one complete packed rasterization camera required")
    selected = selected & (alpha > 0)
    selected_count = int(selected.sum())
    height, width = expected.shape
    output = np.zeros(expected.shape, np.float32)
    device = metadata["means2d"].device
    transmission = torch.zeros((1, height, width), device=device)
    started = time.monotonic()
    count = maximum_records = chunks = rejected_pixels = 0
    max_depth_error = max_alpha_error = 0.0
    with torch.inference_mode():
        for y0 in range(0, height, chunk_size):
            for x0 in range(0, width, chunk_size):
                y1, x1 = min(height, y0 + chunk_size), min(width, x0 + chunk_size)
                local = selected[y0:y1, x0:x1]
                if not local.any():
                    continue
                transmission.zero_()
                transmission[0, y0:y1, x0:x1] = torch.as_tensor(local, device=device)
                ids, pixels, _ = rasterize_to_indices_in_range(
                    0,
                    max(1, len(metadata["means2d"])),
                    transmission,
                    metadata["means2d"][None],
                    metadata["conics"][None],
                    metadata["opacities"][None],
                    width,
                    height,
                    metadata["tile_size"],
                    metadata["isect_offsets"],
                    metadata["flatten_ids"],
                )
                xy = torch.stack([pixels % width + 0.5, pixels // width + 0.5], dim=-1)
                delta = xy - metadata["means2d"][ids]
                conic = metadata["conics"][ids]
                sigma = (
                    0.5
                    * (conic[:, 0] * delta[:, 0] ** 2 + conic[:, 2] * delta[:, 1] ** 2)
                    + conic[:, 1] * delta[:, 0] * delta[:, 1]
                )
                opacity = torch.clamp(
                    metadata["opacities"][ids] * torch.exp(-sigma), max=0.999
                )
                local_pixels = (pixels // width - y0) * (x1 - x0) + pixels % width - x0
                if backend == "torch":
                    tensors = _torch_composited_depth_statistics(
                        local_pixels,
                        metadata["depths"][ids],
                        opacity,
                        (y1 - y0) * (x1 - x0),
                    )
                    median, mean, mass = [t.cpu().numpy() for t in tensors]
                else:
                    median, mean, mass = composited_depth_statistics(
                        local_pixels.cpu().numpy(),
                        metadata["depths"][ids].cpu().numpy(),
                        opacity.cpu().numpy(),
                        (y1 - y0) * (x1 - x0),
                    )
                median = median.reshape(local.shape)
                mean, mass = mean.reshape(local.shape), mass.reshape(local.shape)
                reference = expected[y0:y1, x0:x1]
                reference_alpha = alpha[y0:y1, x0:x1]
                depth_error = float(np.max(np.abs(mean[local] - reference[local])))
                alpha_error = float(
                    np.max(np.abs(mass[local] - reference_alpha[local]))
                )
                # The CUDA rasterizer uses fused float32 arithmetic. A float64
                # replay with separately evaluated conics is not bitwise equal,
                # especially where several distant layers contribute. This
                # tolerance validates arithmetic only, not geometric visibility.
                numeric_valid = np.isclose(mean, reference, rtol=1e-4, atol=1e-5)
                numeric_valid &= np.isclose(mass, reference_alpha, rtol=1e-4, atol=1e-5)
                rejected_pixels += int(np.sum(local & ~numeric_valid))
                if rejected_pixels > int(selected_count * 0.001):
                    raise ValueError(
                        "too many pixels fail contributor replay: "
                        f"{rejected_pixels}/{selected_count}, "
                        f"max_depth_error={depth_error}, max_alpha_error={alpha_error}"
                    )
                # No fallback to a different physical layer. Zero denotes unknown
                # depth, as in the existing alpha/range rejection contract.
                accepted = local & numeric_valid
                output[y0:y1, x0:x1][accepted] = median[accepted]
                records = len(ids)
                count += records
                maximum_records = max(maximum_records, records)
                chunks += 1
                max_depth_error = max(max_depth_error, depth_error)
                max_alpha_error = max(max_alpha_error, alpha_error)
    return output, dict(
        backend=backend,
        seconds=time.monotonic() - started,
        selected_pixels=selected_count,
        accepted_pixels=selected_count - rejected_pixels,
        rejected_numerical_parity_pixels=rejected_pixels,
        max_rejected_numerical_fraction=0.001,
        chunks=chunks,
        contributor_records=count,
        maximum_chunk_records=maximum_records,
        mean_replay_max_absolute_error=max_depth_error,
        mean_replay_relative_tolerance=1e-4,
        mean_replay_absolute_tolerance=1e-5,
        alpha_replay_max_absolute_error=max_alpha_error,
        alpha_replay_relative_tolerance=1e-4,
        alpha_replay_absolute_tolerance=1e-5,
        complete_camera_preserved=True,
        calibrated_surface_accuracy=False,
    )
