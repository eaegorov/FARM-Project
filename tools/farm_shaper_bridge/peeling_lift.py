"""Conservative build-only virtual peeling inside a frozen strong-core hull.

This opt-in experiment does not infer a hidden physical extent from an OBB.
Only unknown rows inside the original strong core's 3D convex hull can grow.
Flat or insufficient cores abstain, including the coplanar poster control.
Opacity changes belong to a private GPU tensor; source data is never modified.
"""

from __future__ import annotations

from dataclasses import replace
from collections import defaultdict
from itertools import combinations
import time

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from tools.farm_shaper_bridge.common import UNKNOWN_ID, project_metric


def connected_core_indices(points, radii):
    """Use one frozen component for peeling and later source corroboration."""
    if len(points) > 16:
        from farm_runtime.surface_evidence import connected_surfaces
        radius = 3 * np.median(radii)
        if radius > 0:
            _, labels = connected_surfaces(points, np.full(len(points), radius))
            return np.flatnonzero(labels == np.bincount(labels).argmax())
    return np.arange(len(points))


def frozen_hull(core):
    core = np.asarray(core, np.float64)
    if core.ndim != 2 or core.shape[1] != 3 or not np.isfinite(core).all():
        raise ValueError('finite Nx3 core required')
    if len(core) < 4:
        return None
    try:
        # Do not joggle a flat surface into an invented 3D volume.
        hull = ConvexHull(core)
    except QhullError:
        return None
    return hull.equations.copy()


def inside_hull(points, planes):
    points = np.asarray(points, np.float64)
    if planes is None:
        return np.zeros(len(points), bool)
    # Bound memory even for a detailed core with many hull facets.
    result = np.ones(len(points), bool)
    for start in range(0, len(planes), 64):
        block = planes[start:start + 64]
        result &= np.all(points @ block[:, :3].T + block[:, 3] <= 1e-8, axis=1)
    return result


def independent_support(points, positive, timestamps, centres, *, metric_scale_verified=False):
    """Two different capture identities AND parallax; virtual aliases never vote twice."""
    points, positive, centres = np.asarray(points), np.asarray(positive), np.asarray(centres)
    if (points.ndim != 2 or points.shape[1] != 3 or positive.dtype != bool
            or positive.shape != (len(timestamps), len(points))
            or centres.shape != (len(timestamps), 3)
            or not np.isfinite(points).all() or not np.isfinite(centres).all()):
        raise ValueError('aligned points, capture support and camera centres required')
    result = np.zeros(len(points), bool)
    for i, j in combinations(range(len(timestamps)), 2):
        if timestamps[i] == timestamps[j]:
            continue
        a, b = points - centres[i], points - centres[j]
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cosine = np.sum(a * b, axis=1) / np.maximum(norm, 1e-15)
        parallax = (norm > 0) & (cosine <= np.cos(np.deg2rad(6)))
        if metric_scale_verified and np.linalg.norm(centres[i] - centres[j]) >= .04:
            parallax |= norm > 0
        result |= positive[i] & positive[j] & parallax
    return result


def unknown_hull_candidates(points, owner, core, blocked_indices, *, envelope_points=None,
                            spatial_index=None, prefilter=False):
    """Unknown does not mean safe: unresolved strong conflicts stay blocked."""
    points, owner = np.asarray(points), np.asarray(owner)
    blocked = np.asarray(blocked_indices)
    if (blocked.ndim != 1 or blocked.dtype.kind not in 'iu'
            or np.any(blocked < 0) or np.any(blocked >= len(points))):
        raise ValueError('original-row blocked strong conflict indices required')
    planes = frozen_hull(core)
    if planes is None:
        return np.zeros(0, np.int64), 'no_volumetric_strong_core'
    envelope = np.asarray(core if envelope_points is None else envelope_points)
    if envelope_points is not None:
        planes = frozen_hull(envelope)
        if planes is None:
            return np.zeros(0, np.int64), 'no_volumetric_observed_envelope'
    lo, hi = envelope.min(axis=0), envelope.max(axis=0)
    if spatial_index is None:
        broad = np.flatnonzero((owner == UNKNOWN_ID)
            & np.all((points >= lo) & (points <= hi), axis=1))
    else:
        if spatial_index.source is not points:
            raise ValueError('peeling spatial index must bind the same immutable points')
        pool = spatial_index.surface_bounds(lo, hi)
        pool = pool[owner[pool] == UNKNOWN_ID]
        broad = pool[np.all((points[pool] >= lo) & (points[pool] <= hi), axis=1)]
    broad = np.setdiff1d(broad, blocked, assume_unique=False)
    if len(broad) > 65536 and prefilter:
        inside = np.concatenate([
            chunk[inside_hull(points[chunk], planes)]
            for chunk in np.array_split(broad, (len(broad) + 8191) // 8192)
        ])
        if len(inside) > 65536:
            # Prioritize the layer nearest measured evidence. Break ties by
            # original row, then restore CSR order before accumulating votes.
            from scipy.spatial import cKDTree
            distances = cKDTree(core).query(points[inside])[0]
            inside = np.sort(inside[np.lexsort((inside, distances))[:65536]])
        return inside, 'frozen_hull'
    if len(broad) > 65536:
        return np.zeros(0, np.int64), 'candidate_budget_exceeded'
    return broad[inside_hull(points[broad], planes)], 'frozen_hull'


def retain_negative_veto(previous, current):
    """Removing an occluder may reveal support, but cannot erase a prior veto."""
    previous, current = np.asarray(previous), np.asarray(current)
    if previous.dtype != bool or current.dtype != bool or previous.shape != current.shape:
        raise ValueError('aligned boolean negative-vote histories required')
    return previous | current


def coverage_captures(by_capture, run, centre, limit=4):
    """Deterministic angular coverage, using only eligible observed build poses."""
    timestamps = sorted(by_capture, key=int)
    if len(timestamps) <= limit:
        return timestamps
    cameras = np.array([np.mean([run.frame(i).T_world_cam[:3, 3]
                                 for i in sorted(set(by_capture[ts]))], axis=0)
                        for ts in timestamps])
    rays = cameras - np.asarray(centre)
    norms = np.linalg.norm(rays, axis=1)
    if np.any(norms <= 1e-12) or not np.isfinite(rays).all():
        return timestamps[:limit]
    rays /= norms[:, None]
    cosine = np.clip(rays @ rays.T, -1, 1)
    np.fill_diagonal(cosine, 2.)
    first, second = np.unravel_index(np.argmin(cosine), cosine.shape)
    chosen = [int(first), int(second)]
    while len(chosen) < limit:
        # Lowest worst-case cosine is furthest from the already selected set.
        similarity = cosine[:, chosen].max(axis=1)
        similarity[chosen] = np.inf
        chosen.append(int(np.argmin(similarity)))
    return [timestamps[i] for i in sorted(chosen)]


def peel_object(gaussians, run, split, item, owner, config, *, blocked_indices, passes=1,
                metric_scale_verified=False, envelope_policy='strong_core',
                view_policy='chronological', background_cache=None):
    """Return proposals and original-row evidence; leave owner and Gaussians intact.

    At most four build captures/eight source views and 65,536 hull candidates.
    Over-budget cases abstain rather than truncating candidate evidence.
    No pose/mask is read from heldout timestamps. Negative evidence spans all
    known background pixels, including other objects; a single strong veto wins.
    """
    import torch
    from tools.farm_shaper_bridge import gaussian_lift as lift

    if type(passes) is not int or passes not in (1, 2):
        raise ValueError('one or two peeling passes required')
    if envelope_policy not in ('strong_core', 'observed_surface'):
        raise ValueError('known frozen envelope policy required')
    if view_policy not in ('chronological', 'angular_coverage'):
        raise ValueError('known build capture selection policy required')
    owner = np.asarray(owner)
    if owner.shape != (gaussians.count,) or owner.dtype.kind not in 'iu':
        raise ValueError('one original-row owner per Gaussian required')
    allowed = set(split['build_timestamps'])
    if allowed & set(split['heldout_timestamps']):
        raise ValueError('build and heldout timestamps overlap')
    per_object = [o for o in split['objects'] if o['object_id'] == item.obj.object_id]
    if len(per_object) != 1:
        raise ValueError('one per-object build split required')
    allowed &= set(per_object[0]['build_timestamps'])
    oid = int(item.obj.object_id)
    purity = item.positive_weight / np.maximum(item.positive_weight + item.negative_weight, 1e-12)
    strong = ((owner[item.indices] == oid) & (item.positive_timestamps >= 2)
              & (item.negative_timestamps == 0) & (purity >= .85))
    core = item.indices[strong]
    report = dict(object_id=oid, core_rows=len(core), passes=[], added=0,
                  envelope=envelope_policy,
                  metric_baseline_used=metric_scale_verified, heldout_opened=False)
    if config['mask'].get('contributor_depth_policy') == 'pixel':
        report['positive_depth_policy'] = 'frozen_3d_envelope_after_virtual_removal'
    empty = dict(indices=np.zeros(0, np.int64), support=np.zeros(0, np.uint16),
                 confidence=np.zeros(0, np.float32), evidence={
                     k: np.zeros(0, np.uint16 if k.endswith('timestamps') else np.float32)
                     for k in ('positive_weight', 'negative_weight', 'visible_weight',
                               'positive_timestamps', 'negative_timestamps')})
    if envelope_policy == 'strong_core':
        core = core[connected_core_indices(gaussians.means_m[core], gaussians.radius_m[core])]
        report['connected_core_rows'] = len(core)
    core_points = gaussians.means_m[core]
    from tools.farm_shaper_bridge.core_geometry import certify_core_volume
    certificate = certify_core_volume(core_points, gaussians.radius_m[core])
    report['core_volume'] = certificate
    if not certificate['certified']:
        return empty, dict(report, reason=certificate['reason'])
    # Original contributor evidence remains binding after virtual opacity edits.
    # Unknown ownership can be caused by a strong background veto, not opacity.
    blocked = np.union1d(blocked_indices, item.indices[item.negative_timestamps > 0])
    by_capture = defaultdict(list)
    for observation in item.obj.observations:
        frame = run.frame(observation.image_id)
        if frame.physical_timestamp in allowed:
            by_capture[frame.physical_timestamp].append(frame.image_id)
    captures = (coverage_captures(by_capture, run, np.median(core_points, axis=0))
                if view_policy == 'angular_coverage' else sorted(by_capture, key=int)[:4])
    ids = sorted({i for ts in captures for i in sorted(set(by_capture[ts]))[:2]})
    report['view_policy'] = view_policy
    frames = [run.frame(i) for i in ids]
    if len({f.physical_timestamp for f in frames}) < 2:
        return empty, dict(report, reason='insufficient_build_captures')
    prepared, surface_samples, background_planes, background_counts = [], [], [], []
    background_cache = {} if background_cache is None else background_cache
    plane_guard = config.get('peeling', {}).get('background_plane_guard', False)
    uncertainty = float(3 * np.median(gaussians.radius_m[core]))
    object_build = {r['object_id']: set(r['build_timestamps']) for r in split['objects']}
    for frame in frames:
        observations = [o for o in item.obj.observations if o.image_id == frame.image_id]
        decoded, visible, _, _ = lift._load_view_masks(run, frame, {oid: observations}, config)
        raw = decoded[oid]['raw']
        depth = np.load(frame.depth_path, mmap_mode='r')
        known = lift._valid_surface(depth, run)
        excluded, _ = lift.load_observation_exclusion(run, frame)
        if excluded is not None:
            known &= ~excluded
        # Use precisely the native evidence policy, including the guard band
        # and transient exclusions. Virtual removal does not change pixel labels.
        weights = np.stack([decoded[oid]['positive_weight'], decoded[oid]['negative_weight'],
                            visible], axis=-1)
        if plane_guard:
            from tools.farm_shaper_bridge.background_planes import source_background_centres, observed_planes
            from tools.farm_shaper_bridge.common import load_mask_pair, resolve_mask_path
            if frame.image_id not in background_cache:
                all_raw = raw.copy()
                for other in run.objects:
                    if frame.physical_timestamp not in object_build.get(other.object_id, set()):
                        continue
                    for obs in other.observations:
                        if obs.image_id == frame.image_id and other.object_id != oid:
                            child, _, _ = load_mask_pair(resolve_mask_path(run, obs), frame.depth_size)
                            all_raw |= child
                background_cache[frame.image_id] = source_background_centres(
                    gaussians, run, frame, known, all_raw, config)
            centres, count = background_cache[frame.image_id]
            background_planes.append(observed_planes(centres, uncertainty, seed=int(config['seed'])))
            background_counts.append(count)
        if envelope_policy == 'observed_surface':
            from tools.farm_shaper_bridge.lift_candidates import backproject_mask_surface
            samples, _, _ = backproject_mask_surface(raw & known, depth, frame.K,
                frame.T_world_cam, stride=int(config['candidate']['surface_pixel_stride']),
                depth_min=float(run.rgbd_config['depth_min_m']),
                depth_max=float(run.rgbd_config['depth_max_m']))
            surface_samples.append(samples)
        prepared.append((frame, weights, raw, known, depth))
    # Expected depth can lie between opaque surfaces. It may add observed
    # bounds, but cannot exclude an already measured strong-core centre.
    envelope = np.concatenate([core_points, *surface_samples]) if surface_samples else None
    candidates, reason = unknown_hull_candidates(gaussians.means_m, owner, core_points,
        blocked, envelope_points=envelope, prefilter=True, spatial_index=lift.candidate_spatial_index(
            gaussians, device=config['render'].get('candidate_device', 'cpu')))
    if reason != 'frozen_hull':
        return empty, dict(report, reason=reason)
    report['hull_candidates'] = len(candidates)
    if plane_guard:
        from tools.farm_shaper_bridge.background_planes import background_plane_veto
        veto = background_plane_veto(gaussians.means_m[candidates], background_planes,
            [f.physical_timestamp for f in frames], uncertainty)
        report['background_plane_guard'] = dict(vetoed_rows=int(veto.sum()),
            sampling='original_row_priority_splitmix64', sample_budget=2048,
            observed_planes_per_view=[len(p) for p in background_planes],
            strong_background_rows_per_view=background_counts,
            uncertainty_m=uncertainty, minimum_independent_captures=2,
            source='original_contributor_centres_outside_all_build_masks', physical_background_asserted=False)
        candidates = candidates[~veto]
    if not len(candidates):
        return empty, dict(report, reason='no_unknown_rows_in_frozen_hull')
    view_data = []
    for frame, weights, raw, known, depth in prepared:
        u, v, z = project_metric(gaussians.means_m[candidates], frame.T_world_cam, frame.K)
        x, y = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        h, w = frame.depth_size
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        hull = np.zeros(len(candidates), bool)
        selected = np.flatnonzero(inside)
        hull[selected] = raw[y[selected], x[selected]] & known[y[selected], x[selected]]
        view_data.append((frame, weights, hull, depth))
    private = replace(gaussians, opacities=gaussians.opacities.clone())
    owned = np.flatnonzero(owner == oid)
    private.opacities[torch.as_tensor(owned, device='cuda')] = 0
    accepted = np.zeros(len(candidates), bool)
    negative_seen = np.zeros(len(candidates), bool)
    supports = np.zeros(len(candidates), np.uint16)
    qualities = np.zeros(len(candidates), np.float32)
    capture_ids = sorted({f.physical_timestamp for f in frames})
    # Passes and virtual cameras never become new physical timestamps. Keep
    # the maximum measured contribution within a capture, as native VJP does.
    history = np.zeros((len(capture_ids), len(candidates), 3), np.float32)
    evidence_at_acceptance = {k: np.zeros(len(candidates), np.float32)
        for k in ('positive_weight', 'negative_weight', 'visible_weight')}
    negative_support = np.zeros(len(candidates), np.uint16)
    started = time.monotonic()
    for iteration in range(passes):
        positives = []
        current = np.zeros_like(history)
        for frame, weights, hull, depth in view_data:
            use_bounds = config['mask'].get('contributor_depth_policy') == 'footprint_bounds'
            extra = dict(return_projection=True) if use_bounds else {}
            backend = config['render'].get('contributor_backend', 'autograd')
            if backend != 'autograd':
                extra['backend'] = backend
            if config['mask'].get('contributor_depth_policy') == 'pixel':
                # The original front surface is no longer an occluder. Its
                # depth cannot veto a newly exposed P contribution. The frozen
                # 3D envelope and capture/parallax checks still bound growth;
                # original per-pixel background depth continues to gate N.
                extra['depth_policy'] = dict(config['candidate'], gate_positive=False)
            if backend == 'direct':
                extra['packed_rows'] = True
            rendered = lift.contributor_vjp(private, run, frame, weights,
                float(config['render']['invariant_tolerance']), **extra)
            gradient, alpha, error = rendered[:3]
            rows = torch.as_tensor(candidates, device='cuda')
            gathered = gradient.gather(rows) if backend == 'direct' else gradient[rows]
            values = gathered.float().cpu().numpy()
            if use_bounds:
                from tools.farm_shaper_bridge.depth_evidence import footprint_depth_gates
                keep_p, keep_n = footprint_depth_gates(rendered[3], candidates,
                    gaussians.radius_m[candidates], depth, weights[..., 0], weights[..., 1],
                    config['candidate'], run.meters_per_scene_unit)
                values[~keep_p.cpu().numpy(), 0] = 0
                values[~keep_n.cpu().numpy(), 1] = 0
            ci = capture_ids.index(frame.physical_timestamp)
            np.maximum(history[ci], values, out=history[ci])
            np.maximum(current[ci], values, out=current[ci])
            positive, _ = lift.strong_timestamp_votes(values[:, 0], values[:, 1], config['build'])
            positives.append(positive & hull)
            del gradient, alpha, rendered
        capture_positive, capture_negative = lift.strong_timestamp_votes(
            current[..., 0], current[..., 1], config['build'])
        positive = np.stack(positives) & capture_positive[
            [capture_ids.index(f.physical_timestamp) for f in frames]]
        parallax = independent_support(gaussians.means_m[candidates], positive,
            [f.physical_timestamp for f in frames], np.array([f.T_world_cam[:3, 3] for f in frames]),
            metric_scale_verified=metric_scale_verified)
        negative_seen = retain_negative_veto(negative_seen, capture_negative.any(axis=0))
        selected = parallax & ~negative_seen & ~accepted
        per_capture = np.stack([positive[[i for i, f in enumerate(frames) if f.physical_timestamp == ts]].any(axis=0)
            for ts in sorted({f.physical_timestamp for f in frames})])
        supports[selected] = per_capture[:, selected].sum(axis=0)
        qualities[selected] = positive[:, selected].mean(axis=0)
        totals = history.sum(axis=0)
        for column, key in enumerate(evidence_at_acceptance):
            evidence_at_acceptance[key][selected] = totals[selected, column]
        negative_support[selected] = capture_negative[:, selected].sum(axis=0)
        accepted |= selected
        private.opacities[torch.as_tensor(candidates[selected], device='cuda')] = 0
        report['passes'].append(dict(pass_index=iteration + 1, added=int(selected.sum()),
            strong_negative_veto=int(negative_seen.sum()), vjp_calls=len(frames)))
        if not selected.any():
            break
    report.update(added=int(accepted.sum()), seconds=time.monotonic() - started,
                  build_image_ids=ids, reason='bounded_proposals_require_quality_validation')
    # A later pass may expose a veto even for an earlier proposal. Such a row
    # cannot survive merely because its opacity has already been zeroed.
    accepted &= ~negative_seen
    final_evidence = {k: v[accepted] for k, v in evidence_at_acceptance.items()}
    final_evidence.update(positive_timestamps=supports[accepted],
                          negative_timestamps=negative_support[accepted])
    original = np.searchsorted(item.indices, candidates[accepted])
    found = original < len(item.indices)
    found[found] &= item.indices[original[found]] == candidates[accepted][found]
    for key in ('negative_weight', 'negative_timestamps'):
        # Weak original N still matters for purity, even when it did not cross
        # the timestamp veto. Never erase it after removing the front layer.
        final_evidence[key][found] = np.maximum(final_evidence[key][found],
                                               getattr(item, key)[original[found]])
    report['added'] = int(accepted.sum())
    return dict(indices=candidates[accepted], support=supports[accepted],
                confidence=qualities[accepted], evidence=final_evidence), report


def _measure_missing_source(gaussians, run, split, evidence, missing, config):
    """Measure original-source votes for new domains, without changing old votes."""
    from tools.farm_shaper_bridge import gaussian_lift as lift

    measured = {}
    for oid, source in evidence.items():
        indices = missing.get(oid, np.empty(0, np.int64))
        count = len(indices)
        measured[oid] = replace(source, indices=indices,
            radius_m=gaussians.radius_m[indices],
            positive_weight=np.zeros(count, np.float32),
            negative_weight=np.zeros(count, np.float32),
            visible_weight=np.zeros(count, np.float32),
            positive_timestamps=np.zeros(count, np.uint16),
            negative_timestamps=np.zeros(count, np.uint16),
            depth_gate_rejected_views=np.zeros(count, np.uint32))
    variant = replace(run, objects=tuple(o for o in run.objects if o.object_id in missing))

    def full_source_context(_variant, frame, selected, policy):
        observations = {obj.object_id: [obs for obs in obj.observations
            if obs.image_id == frame.image_id] for obj in run.objects
            if any(obs.image_id == frame.image_id for obs in obj.observations)}
        decoded, visible, masks, depths = lift._load_view_masks(
            run, frame, observations, policy)
        return {oid: decoded[oid] for oid in selected}, visible, masks, depths

    lift.accumulate_build_evidence(gaussians, variant, split, measured, config,
        view_mask_loader=full_source_context)
    return measured


def _source_negative_guards(gaussians, run, split, evidence, proposals, config,
                            source_evidence_sink):
    """An absent source row is unknown until measured on the unmodified source."""
    locations, missing = {}, {}
    for oid, proposal in proposals:
        source = evidence[oid]
        indices = proposal['indices']
        position = np.searchsorted(source.indices, indices)
        found = position < len(source.indices)
        found[found] &= source.indices[position[found]] == indices[found]
        locations[oid] = position, found
        if np.any(~found):
            missing[oid] = indices[~found]
    measured = (_measure_missing_source(gaussians, run, split, evidence, missing, config)
                if missing else {})
    if source_evidence_sink is not None:
        source_evidence_sink.update(measured)
    guards, reports = {}, {}
    for oid, proposal in proposals:
        position, found = locations[oid]
        negative = np.zeros(len(proposal['indices']), np.uint16)
        negative[found] = evidence[oid].negative_timestamps[position[found]]
        if np.any(~found):
            extra = measured[oid]
            if not np.array_equal(extra.indices, proposal['indices'][~found]):
                raise ValueError('peeling source backfill must cover every unknown row exactly')
            if (extra.negative_timestamps.shape != extra.indices.shape
                    or extra.negative_timestamps.dtype != np.uint16):
                raise ValueError('row-aligned source negative counts required')
            negative[~found] = extra.negative_timestamps
        guards[oid] = negative == 0
        reports[oid] = dict(checked_rows=len(negative),
            existing_source_rows=int(found.sum()), backfilled_source_rows=int((~found).sum()),
            strong_negative_vetoed_rows=int(np.count_nonzero(negative)),
            source='unmodified source render; maximum within physical capture',
            unknown_source_rows_accepted=0)
    return guards, reports


def apply_peeling(gaussians, run, split, evidence, owner, confidence, support, config,
                  *, blocked_indices, evidence_sink=None, source_evidence_sink=None):
    """Merge bounded proposals simultaneously; all competing claims abstain."""
    policy = config.get('peeling', {})
    if not policy.get('enabled', False):
        return owner, confidence, support, None
    proposals, reports, background_cache = [], [], {}
    for oid in sorted(evidence):
        proposal, report = peel_object(gaussians, run, split, evidence[oid], owner, config,
            blocked_indices=blocked_indices, passes=policy['passes'],
            envelope_policy=policy['envelope_policy'],
            view_policy=policy.get('view_policy', 'chronological'),
            background_cache=background_cache)
        proposals.append((oid, proposal))
        reports.append(report)
    source_guards, source_reports = _source_negative_guards(
        gaussians, run, split, evidence, proposals, config, source_evidence_sink)
    all_ids = np.concatenate([p['indices'] for _, p in proposals]) if proposals else np.zeros(0, np.int64)
    ids, counts = np.unique(all_ids, return_counts=True)
    conflicts = ids[counts > 1]
    owner, confidence, support = owner.copy(), confidence.copy(), support.copy()
    for (oid, proposal), report in zip(proposals, reports):
        uncontested = ~np.isin(proposal['indices'], conflicts)
        valid = uncontested & source_guards[oid]
        selected = proposal['indices'][valid]
        assert np.all(owner[selected] == UNKNOWN_ID)
        owner[selected] = oid
        confidence[selected] = proposal['confidence'][valid]
        support[selected] = proposal['support'][valid]
        report['merged_rows'] = len(selected)
        report['competing_rows_abstained'] = int((~uncontested).sum())
        report['source_negative_guard'] = source_reports[oid]
        if evidence_sink is not None:
            from tools.farm_shaper_bridge.gaussian_lift import ObjectEvidence
            source = evidence[oid]
            # Keep source-render evidence untouched for incremental lift and
            # confirmation. Only uncontested, actually merged rows are saved.
            evidence_sink[oid] = ObjectEvidence(source.obj, selected,
                gaussians.radius_m[selected], source.build_timestamp_count,
                **{k: v[valid] for k, v in proposal['evidence'].items()})
    return owner, confidence, support, dict(objects=reports, conflict_rows=len(conflicts),
        source_row_order_preserved=True, source_opacity_changed=False,
        physical_extent_validated=False)
