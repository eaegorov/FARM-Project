"""Cache original Gaussian contributor identities for unchanged observation masks.

This produces per-camera evidence only. It does not determine object identity,
modify masks, change the scene geometry or assign final Gaussian ownership.
"""

from pathlib import Path
from dataclasses import replace
from collections import defaultdict
import argparse, json, time
import numpy as np
from PIL import Image
from farm_runtime.binary_morphology import binary_dilation4 as binary_dilation, binary_erosion4 as binary_erosion
from scipy.sparse import csr_matrix, save_npz
from farm_runtime.proposal_geometry import GeometryPolicy, stable_depth
from farm_runtime.quality.surface_evidence import SurfaceInputs
from farm_runtime.quality.native_observations import prepare_geometry
from farm_runtime.quality_baseline import describe_file, write_json
from tools.farm_shaper_bridge import gaussian_lift as lift
from tools.farm_shaper_bridge.common import Frame, open_graphdeco_ply


def matrix(rows, ncols):
    counts = np.asarray([len(r) for r in rows], np.int64)
    ptr = np.concatenate(([0], np.cumsum(counts)))
    indices = np.concatenate(rows).astype(np.int32)
    return csr_matrix(
        (np.ones(len(indices), np.uint8), indices, ptr), shape=(len(rows), ncols)
    )


def contributor_sets(gradient, allowed, minimum_weight, agreement, *, include_visible=True):
    """Select all observation columns together, preserving sorted source IDs.

    Transpose once for contiguous per-column predicates. One nonzero transfer
    replaces repeated strided scans/synchronizations. No GPU view survives the
    call to keep the previous full gradient alive into the next frame.
    """
    import torch
    from tools.farm_shaper_bridge.contributor_raster import PackedContributors
    if isinstance(gradient, PackedContributors):
        if minimum_weight <= 0:
            raise ValueError('packed selection requires a positive visibility threshold')
        visible, columns = contributor_sets(gradient.values, allowed[gradient.ids],
            minimum_weight, agreement, include_visible=include_visible)
        original = gradient.ids.cpu().numpy().astype(np.int32)
        return (None if visible is None else np.sort(original[visible]),
                [np.sort(original[c]) for c in columns])
    if (gradient.ndim != 2 or gradient.shape[1] % 2 != 1
            or allowed.shape != gradient.shape[:1] or allowed.dtype != torch.bool):
        raise ValueError('aligned contributor pairs, visible channel and boolean source eligibility required')
    total = gradient[:, -1].contiguous()
    observable = allowed & (total >= minimum_weight)
    visible = torch.where(observable)[0].cpu().numpy().astype(np.int32) if include_visible else None
    mass = gradient[:, :-1].T.contiguous()
    selected = (observable[None, :] & (mass >= minimum_weight)
                & (mass >= agreement * total[None, :]))
    pairs = torch.nonzero(selected).cpu().numpy()  # lexicographic: column, source row
    counts = np.bincount(pairs[:, 0], minlength=mass.shape[0])
    offsets = np.r_[0, np.cumsum(counts)]
    columns = [pairs[offsets[i]:offsets[i + 1], 1].astype(np.int32)
               for i in range(mass.shape[0])]
    return visible, columns


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "ply", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument('--exclude-capture-ids', nargs='*', default=[])
    parser.add_argument("--world-up", type=float, nargs=3, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    out = args.output
    if out.exists():
        raise ValueError("new output directory required")
    inputs = SurfaceInputs(args.geometry)
    policy = GeometryPolicy(**inputs.geometry["policy"])
    nodes = inputs.geometry["nodes"]
    config, _ = lift.load_config(args.config)
    run, _, manifest = prepare_geometry(
        args.geometry, config, out / "input", args.world_up,
        exclude_capture_ids=args.exclude_capture_ids)
    if describe_file(args.ply)["sha256"] != manifest["source_ply"]["sha256"]:
        raise ValueError("Gaussian source differs from registered preparation")
    gs = lift.load_gaussians(open_graphdeco_ply(args.ply), run.meters_per_scene_unit)
    allowed = (gs.opacity_cpu >= config["candidate"]["minimum_opacity"]) & (
        gs.radius_m <= config["candidate"]["maximum_radius_m"]
    )
    allowed_gpu = torch.as_tensor(allowed, device="cuda")
    byframe = defaultdict(list)
    for node in nodes:
        byframe[node["frame"]].append(node["id"])
    names = sorted(byframe)
    if not set(names) <= inputs.trusted:
        raise ValueError("all evidence cameras must have trusted registration")
    frames = []
    for fi, name in enumerate(names):
        r = inputs.frames[name]
        frames.append(
            Frame(
                fi,
                str(r["frame_id"]),
                int(r["timestamp_ns"]),
                r["camera"],
                "diagnostic",
                "diagnostic",
                name,
                tuple(r["depth_size"]),
                np.asarray(r["K"]),
                np.asarray(r["T_world_cam"]),
                inputs.frames_path.parent / r["rgb_path"],
                inputs.frames_path.parent / r["depth_path"],
            )
        )
    run = replace(run, frames=tuple(frames), objects=())
    alignment = lift.alignment_guard(gs, run, config)
    core = [None] * len(nodes)
    masks = [None] * len(nodes)
    vis = []
    audits = []
    for fi, (name, frame) in enumerate(zip(names, frames)):
        f = inputs.frame(name)
        H, W = frame.depth_size
        depth = np.load(frame.depth_path, allow_pickle=False)
        excluded = np.asarray(
            Image.fromarray(f["excluded"]).resize((W, H), Image.Resampling.NEAREST)
        )
        visible = (
            np.isfinite(depth)
            & (depth >= run.rgbd_config["depth_min_m"])
            & (depth <= run.rgbd_config["depth_max_m"])
            & ~excluded
        )
        stable = stable_depth(f["depth"], policy)
        normalizer = (config["render"]["evidence_reference_long_side"] / max(H, W)) ** 2
        ids = byframe[name]
        gpu_seconds = 0
        error = 0
        visible_ids = None
        for start in range(0, len(ids), 15):
            batch = ids[start : start + 15]
            weights = np.zeros((H, W, 2 * len(batch) + 1), np.float32)
            for j, i in enumerate(batch):
                raw = inputs.mask(nodes[i])
                eligible = binary_erosion(raw) & stable & ~f["excluded"]
                expanded = binary_dilation(raw, iterations=1) & ~f["excluded"]
                for col, array in [(2 * j, eligible), (2 * j + 1, expanded)]:
                    resized = np.asarray(
                        Image.fromarray(array).resize((W, H), Image.Resampling.NEAREST)
                    )
                    weights[..., col] = resized & visible
            weights[..., -1] = visible
            weights *= normalizer
            torch.cuda.synchronize()
            t = time.monotonic()
            extra = {}
            if config['render'].get('contributor_backend', 'autograd') != 'autograd':
                extra['backend'] = config['render']['contributor_backend']
            if extra.get('backend') == 'direct' and config["build"]["minimum_positive_weight"] > 0:
                extra['packed_rows'] = True
            gradient, alpha, err = lift.contributor_vjp(
                gs, run, frame, weights, config["render"]["invariant_tolerance"], **extra)
            torch.cuda.synchronize()
            gpu_seconds += time.monotonic() - t
            error = max(error, err)
            batch_visible, selected_columns = contributor_sets(gradient, allowed_gpu,
                config["build"]["minimum_positive_weight"], policy.min_mask_agreement,
                include_visible=visible_ids is None)
            if visible_ids is None:
                visible_ids = batch_visible
            for j, i in enumerate(batch):
                core[i], masks[i] = selected_columns[2 * j:2 * j + 2]
            del gradient, alpha, weights
            if not config['render'].get('retain_allocator', False):
                torch.cuda.empty_cache()
        vis.append(visible_ids)
        audits.append(
            dict(
                name=name,
                timestamp=nodes[ids[0]]["timestamp"],
                nodes=ids,
                core_gaussians=[len(core[i]) for i in ids],
                mask_gaussians=[len(masks[i]) for i in ids],
                visible_gaussians=len(visible_ids),
                render_seconds=gpu_seconds,
                invariant_error=error,
            )
        )
        print(
            "Native evidence",
            fi + 1,
            len(names),
            "seconds",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    C = matrix(core, gs.count)
    M = matrix(masks, gs.count)
    V = matrix(vis, gs.count)
    save_npz(out / "core_gaussians.npz", C)
    save_npz(out / "mask_gaussians.npz", M)
    # The per-camera visibility matrix is the largest run-local intermediate.
    # Preserve the scipy sparse NPZ schema without deflating every source ID.
    save_npz(out / "visible_gaussians.npz", V, compressed=False)
    shared = (C.astype(np.int32) @ M.astype(np.int32).T).toarray()
    observed = (C.astype(np.int32) @ V.astype(np.int32).T).toarray()
    totals = np.asarray(C.sum(axis=1)).ravel()
    np.savez_compressed(
        out / "projection_evidence.npz",
        shared=shared,
        visible_counts=observed,
        source_counts=totals,
        frame_names=np.asarray(names),
        timestamps=np.asarray([nodes[byframe[n][0]]["timestamp"] for n in names]),
    )
    write_json(
        out / "manifest.json",
        dict(
            source_geometry=describe_file(args.geometry),
            source_native=describe_file(out / "input/manifest.json"),
            source_ply=manifest["source_ply"],
            source_protocol="original_gaussian_contributors.v1",
            projection_evidence=describe_file(out / "projection_evidence.npz"),
            positive_definition="Same eroded stable-depth core pixels as geometry before uniform subsampling; original Gaussian contribution identities replace reconstructed depth points",
            target_definition="Existing one-pixel-dilated observation mask, no learned mask changes",
            gaussian_purity=policy.min_mask_agreement,
            minimum_contribution=config["build"]["minimum_positive_weight"],
            candidate_opacity_and_radius_from_native_config=True,
            gaussian_count=gs.count,
            allowed_gaussians=int(allowed.sum()),
            alignment=alignment,
            frames=audits,
            seconds=time.monotonic() - started,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            labels_or_annotations_used=False,
            catalog_or_groups_changed=False,
        ),
    )
    print("COMPLETE", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main()
