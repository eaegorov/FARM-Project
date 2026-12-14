"""Confirm whole catalog identities from registered, visible mask observations.

A common 2D mask is an indivisible witness. A forbidden larger assembly cannot
lend its overlap score to two unrelated objects inside it. No surface is grown.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file


def select_observed_families(catalog, geometry, cannot_links, witnesses, frames):
    """Compose full-mask witnesses; preserve all existing scope constraints."""
    from farm_runtime.quality.catalog_identity import select_catalog_families

    objects = {o['object_id']: o for o in catalog['objects']}

    def source_ids(ids):
        return sorted({g for i in ids for g in objects[i].get(
            'object_family', {}).get('member_ids', [objects[i]['source_group']['id']])})

    def contract(ids):
        return select_catalog_families(catalog, geometry,
            [dict(old_ids=source_ids(ids))], cannot_links)[1][0]

    by_scope = defaultdict(list)
    unique = set()
    frame_times = {f['source_name']: str(f['physical_timestamp']) for f in frames}
    if len(frame_times) != len(frames):
        raise ValueError('unique observation frames required')
    for witness in witnesses:
        ids = witness['joint_catalog_family']
        if len(ids) < 2 or ids != sorted(set(ids)) or not set(ids) <= objects.keys():
            raise ValueError('valid whole catalog family required')
        name = witness['source_name']
        if name not in frame_times or str(witness['physical_timestamp']) != frame_times[name]:
            raise ValueError('witness frame/time mismatch')
        key = name, witness['mask_sha256']
        if key in unique:
            raise ValueError('one mask must have exactly one whole-family witness')
        unique.add(key)
        by_scope[tuple(ids)].append(witness)
    contracts = {family: contract(family) for family in by_scope}
    positive, common = defaultdict(set), defaultdict(set)
    for family, views in by_scope.items():
        if not contracts[family]['accepted']:
            continue
        for pair in combinations(family, 2):
            for view in views:
                positive[pair].add(str(view['physical_timestamp']))
                common[view['source_name']].add(pair)
    negative = defaultdict(set)
    for frame in frames:
        for pair in combinations(sorted(set(frame['separate_fitting_objects'])), 2):
            if pair not in common[frame['source_name']]:
                negative[pair].add(str(frame['physical_timestamp']))
    negative = {pair: times - positive[pair] for pair, times in negative.items()}
    candidates = []
    for family, views in sorted(by_scope.items()):
        moments = sorted({str(v['physical_timestamp']) for v in views})
        reasons = []
        if not contracts[family]['accepted']:
            reasons.append(contracts[family]['reason'])
        if len(moments) < 2:
            reasons.append('insufficient_whole_family_moments')
        conflicts = [dict(catalog_ids=list(pair), moments=sorted(negative[pair]))
                     for pair in combinations(family, 2) if negative.get(pair)]
        if conflicts:
            reasons.append('separate_masks_on_other_moments')
        if not any(objects[i].get('native_independent_timestamps',
                   objects[i].get('independent_timestamps', 0)) >= 2 for i in family):
            reasons.append('no_confirmed_anchor')
        candidates.append(dict(catalog_ids=list(family), moments=moments,
            witnesses=views, contract=contracts[family], negative_conflicts=conflicts,
            eligible=not reasons, reasons=reasons))
    parent = {i: i for i in objects}
    groups = {i: {i} for i in objects}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    composition = []
    eligible = sorted((r for r in candidates if r['eligible']), key=lambda r: (
        -len(r['moments']), -max(v['joint_iou'] for v in r['witnesses']), r['catalog_ids']))
    for row in eligible:
        roots = {root(i) for i in row['catalog_ids']}
        if len(roots) == 1:
            continue
        family = sorted({i for a in roots for i in groups[a]})
        proof = contract(family)
        conflict = any(negative.get(pair) for pair in combinations(family, 2))
        accepted = proof['accepted'] and not conflict
        composition.append(dict(witness_family=row['catalog_ids'],
            composed_family=family, accepted=accepted, contract=proof, contradiction=conflict))
        if accepted:
            a = min(roots)
            for b in roots - {a}:
                parent[b] = a
                groups[a] |= groups.pop(b)
    families = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    return [dict(old_ids=source_ids(f)) for f in families], dict(
        candidates=candidates, composition=composition, proposed_families=families)


def render_memberships(gaussians, run, frame, selections):
    """Render membership alpha in the full scene, retaining actual occlusion."""
    import torch
    from gsplat import rasterization
    from tools.farm_shaper_bridge import gaussian_lift as lift

    feature = torch.zeros((gaussians.count, len(selections)), device='cuda', dtype=torch.float32)
    for column, indices in enumerate(selections):
        feature[indices, column] = 1.0
    view, intrinsics, h, w = lift.camera_tensors(run, frame)
    with torch.inference_mode():
        predicted, _, _ = rasterization(
            **lift.raster_kwargs(gaussians, run, view, intrinsics, h, w),
            colors=feature, sh_degree=None, render_mode='RGB')
    return predicted[0].cpu().numpy()


def _membership_columns(count, selections):
    """One compact column per original row; reject ambiguous ownership."""
    columns = np.full(count, -1, np.int32)
    for column, indices in enumerate(selections):
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                or np.any(indices >= count) or np.any(indices < 0)
                or np.any(indices[1:] <= indices[:-1])):
            raise ValueError('sorted unique original-row membership indices required')
        if np.any(columns[indices] >= 0):
            raise ValueError('exclusive original-row ownership required')
        columns[indices] = column
    return columns


class _MembershipRenderer:
    """Project/sort a full scene once per view, then rasterize packed features.

    Unselected rows still occlude. The 15-channel batches and gsplat pixel
    kernel are unchanged; only the dense N-by-channel allocation disappears.
    """

    def __init__(self, gaussians, run, selections):
        import torch
        self.gaussians, self.run = gaussians, run
        self.columns = torch.as_tensor(
            _membership_columns(gaussians.count, selections), device='cuda')
        self.count = len(selections)

    def render(self, frame):
        for predicted in self.render_device(frame):
            yield predicted.cpu().numpy()

    def render_device(self, frame):
        import torch
        from gsplat.cuda._wrapper import (
            fully_fused_projection, isect_tiles, isect_offset_encode,
            rasterize_to_pixels)
        from tools.farm_shaper_bridge import gaussian_lift as lift

        gs, run = self.gaussians, self.run
        view, intrinsic, h, w = lift.camera_tensors(run, frame)
        policy = lift.raster_kwargs(gs, run, view, intrinsic, h, w)
        with torch.inference_mode():
            batch, camera, ids, radii, means, depth, conics, compensation = fully_fused_projection(
                gs.means, None, gs.quats, gs.scales, view, intrinsic, w, h,
                eps2d=policy['eps2d'], packed=True,
                near_plane=policy['near_plane'], far_plane=policy['far_plane'],
                radius_clip=policy['radius_clip'], sparse_grad=False,
                calc_compensations=True, camera_model='pinhole', opacities=gs.opacities)
            opacity = gs.opacities[ids] * compensation
            tile = policy['tile_size']
            tw, th = (w + tile - 1) // tile, (h + tile - 1) // tile
            _, intersections, flat = isect_tiles(means, radii, depth, tile, tw, th,
                segmented=False, packed=True, n_images=1,
                image_ids=batch + camera, gaussian_ids=ids)
            offsets = isect_offset_encode(intersections, 1, tw, th).reshape(1, th, tw)
            columns = self.columns[ids]
            for begin in range(0, self.count, 15):
                feature = (columns[:, None] == torch.arange(
                    begin, min(begin + 15, self.count), device='cuda')).float()
                predicted, _ = rasterize_to_pixels(means, conics, feature, opacity,
                    w, h, tile, offsets, flat, backgrounds=None, packed=True, absgrad=False)
                yield predicted[0]


def intersection_counts(projected, proposals):
    """Exact binary intersections without moving all alpha maps to the CPU.

    Every FP32 partial sum of binary products is an exact integer up to 2**24.
    Split larger images before accumulating the block results as int64.
    """
    import torch

    if (projected.dtype != torch.bool or proposals.dtype != torch.bool
            or projected.ndim != 3 or proposals.ndim != 3
            or projected.shape[:2] != proposals.shape[1:]):
        raise ValueError("binary HWN memberships and MHW proposals required")
    x = projected.flatten(0, 1)
    y = proposals.flatten(1)
    counts = torch.zeros((len(y), x.shape[1]), device=x.device, dtype=torch.int64)
    with torch.autocast(x.device.type, enabled=False):
        for start in range(0, len(x), 2**20):
            block = slice(start, start + 2**20)
            counts += (y[:, block].float() @ x[block].float()).long()
    return counts


def visible_memberships(renderer, frame, exclusions, alpha, masks):
    import torch

    with torch.inference_mode():
        allowed = torch.as_tensor(~exclusions, device="cuda")
        proposals = torch.as_tensor(np.stack([v[0] for v in masks.values()]), device="cuda")
        layers, counts = [], []
        for predicted in renderer.render_device(frame):
            layer = (predicted >= alpha) & allowed[..., None]
            counts.append(intersection_counts(layer, proposals))
            layers.append(layer)
        projected = torch.cat(layers, dim=2)
        areas = projected.sum(dim=(0, 1)).cpu().numpy()
        return projected, areas, torch.cat(counts, dim=1).cpu().numpy()


def build_observation_evidence(catalog_path, catalog, geometry, bank, *, excluded_timestamps=()):
    """Build evidence only from verified masks already supplied to native lifting.

    Exclusions are optional evaluation times supplied by the caller, never
    object-ID rules or research-directory lookups. Normal runs use build times.
    """
    from farm_runtime.quality.final_geometry import resolve_catalog_file
    from farm_runtime.quality.native_observations import load_prepared
    from farm_runtime.quality.scene_roles import SURFACE_LABELS
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.common import (
        open_graphdeco_ply, load_mask_pair, resolve_mask_path, load_observation_exclusion)

    started = time.monotonic()
    descriptor = (catalog.get('confirmed_native_output') or catalog.get('native_output')
                  or catalog.get('source_native_output'))
    if not descriptor:
        raise ValueError('verified native output with rendering configuration required')
    native_path = checked_file(descriptor)
    native = json.loads(native_path.read_text())
    input_path = checked_file(native['input'])
    run, split, manifest = load_prepared(input_path)
    if manifest['source_geometry']['sha256'] != catalog['object_id_namespace']['geometry']['sha256']:
        raise ValueError('observation/catalog namespace mismatch')
    if manifest['source_ply']['sha256'] != catalog['source_ply']['sha256']:
        raise ValueError('observation/catalog Gaussian source mismatch')
    if run.meters_per_scene_unit != catalog['meters_per_scene_unit']:
        raise ValueError('observation/catalog scale mismatch')
    config_path = checked_file(native['config'])
    config, _ = lift.load_config(config_path)
    excluded = {str(t) for t in excluded_timestamps}
    allowed = set(split['build_timestamps']) - excluded
    frames = {f.image_id: f for f in run.frames if f.physical_timestamp in allowed}
    masks_by_frame = defaultdict(dict)
    exclusions = {}
    for image_id, frame in frames.items():
        mask, _ = load_observation_exclusion(run, frame)
        exclusions[image_id] = mask if mask is not None else np.zeros(frame.depth_size, bool)
    minimum_pixels = config['mask']['minimum_positive_pixels']
    for obj in run.objects:
        for observation in obj.observations:
            if observation.image_id not in frames:
                continue
            frame = frames[observation.image_id]
            path = resolve_mask_path(run, observation)
            raw = load_mask_pair(path, frame.depth_size)[0] & ~exclusions[frame.image_id]
            if int(raw.sum()) < minimum_pixels:
                continue
            signature = hashlib.sha256(raw.tobytes()).hexdigest()
            masks_by_frame[frame.image_id].setdefault(signature, (raw, describe_file(path)))
    positions = {int(oid): i for i, oid in enumerate(bank['object_ids'])}
    objects = {o['object_id']: o for o in catalog['objects']}
    ids = sorted(i for i, o in objects.items() if o['native_gaussians'] > 0
                 and (o.get('label') or '').strip().casefold() not in SURFACE_LABELS)
    selections = {i: bank['indices'][bank['indptr'][positions[i]]:bank['indptr'][positions[i]+1]] for i in ids}
    ply_path = resolve_catalog_file(catalog['source_ply'], catalog_path)
    ply = open_graphdeco_ply(ply_path)
    if ply.count != catalog['source_gaussian_count']:
        raise ValueError('Gaussian source row count mismatch')
    gaussians = lift.load_gaussians(ply, run.meters_per_scene_unit) if ids else None
    renderer = _MembershipRenderer(gaussians, run, [selections[i] for i in ids]) if ids else None
    witnesses, frame_rows = [], []
    alpha = config['heldout']['alpha_threshold']
    agreement, minimum_iou = .8, config['heldout']['minimum_median_iou']
    for image_id in sorted(masks_by_frame, key=lambda i: frames[i].source_image):
        frame = frames[image_id]
        fitting = set()
        if renderer is not None:
            masks = masks_by_frame[image_id]
            projected, areas, intersections = visible_memberships(
                renderer, frame, exclusions[image_id], alpha, masks)
            known = areas >= minimum_pixels
            for (signature, (raw, source)), inter in zip(masks.items(), intersections, strict=True):
                coverage = inter / np.maximum(areas, 1)
                iou = inter / np.maximum(areas + int(raw.sum()) - inter, 1)
                fitting.update(ids[i] for i in np.flatnonzero(known & (coverage >= agreement) & (iou >= minimum_iou)))
                contained = np.flatnonzero(known & (coverage >= agreement))
                if len(contained) < 2:
                    continue
                union = projected[..., contained.tolist()].any(dim=2).cpu().numpy()
                joint_iou = float((union & raw).sum() / max(1, (union | raw).sum()))
                if joint_iou >= minimum_iou:
                    witnesses.append(dict(source_name=frame.source_image,
                        physical_timestamp=frame.physical_timestamp, frame_id=frame.frame_id,
                        joint_catalog_family=[ids[i] for i in contained], joint_iou=joint_iou,
                        mask_sha256=signature, source=dict(kind='native_input', mask=source),
                        visible_pixels={str(ids[i]): int(areas[i]) for i in contained},
                        coverage={str(ids[i]): float(coverage[i]) for i in contained}))
        frame_rows.append(dict(source_name=frame.source_image, physical_timestamp=frame.physical_timestamp,
            frame_id=frame.frame_id, proposals=len(masks_by_frame[image_id]),
            separate_fitting_objects=sorted(fitting)))
    evidence = json.loads(checked_file(geometry['evidence_artifact']).read_text())
    merged, proof = select_observed_families(catalog, geometry, evidence['cannot_link_pairs'], witnesses, frame_rows)
    proof.update(schema='farm.visible-catalog-observations.v1', frames=frame_rows,
        source_native=describe_file(native_path), source_input=describe_file(input_path),
        source_config=describe_file(config_path), excluded_timestamps=sorted(excluded),
        policy=dict(minimum_pixels=minimum_pixels, alpha_threshold=alpha, mask_agreement=agreement,
                    minimum_joint_iou=minimum_iou, minimum_distinct_moments=2,
                    whole_family_witnesses=True, no_point_growth=True),
        seconds=time.monotonic()-started)
    return merged, proof


def main(argv=None):
    from farm_runtime.quality.catalog_identity import export
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('catalog', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--world-up', type=float, nargs=3, required=True)
    parser.add_argument('--exclude-timestamp-ns', action='append', default=[])
    args = parser.parse_args(argv)
    audit = export(args.catalog, None, args.output, args.world_up,
                   visible_observations=True, excluded_timestamps=args.exclude_timestamp_ns)
    print(json.dumps({k: audit[k] for k in ('original_records', 'final_records', 'merged_families', 'seconds')}), flush=True)
    return 0
