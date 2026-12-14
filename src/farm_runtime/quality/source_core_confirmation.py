"""Conservative source-core corroboration of unknown Gaussian centres.

The original point-confirmed bank is immutable. A source footprint may only
supply missing positive corroboration; all point/source negatives remain binding.
Virtual renders only veto growth and never create source votes.
"""
from collections import defaultdict
from dataclasses import replace
import json
import numpy as np


def verify_source_reobservation(original_doc, original_manifest, extended_manifest):
    """The positive fallback requires independently acquired source images."""
    from farm_runtime.quality.mask_refinement import checked_file
    if original_manifest['frames'] == extended_manifest['frames']:
        return
    descriptor = extended_manifest.get('confirmation_validation')
    if not descriptor:
        raise ValueError('verified independent source reobservation required')
    validation = json.loads(checked_file(descriptor).read_text())
    expected_extension = extended_manifest.get('registered_extension', {}).get('sha256')
    if (validation.get('schema') != 'farm.additional-surface-confirmation-diagnostic.v1'
            or validation.get('source_input', {}).get('sha256') != original_doc['input']['sha256']
            or validation.get('registered_extension', {}).get('sha256')
            != expected_extension or not expected_extension
            or validation.get('acquisition_purpose') != 'independent_source_reobservation'
            or validation.get('negative_observations_retained') is not True
            or validation.get('minimum_source_parallax_degrees') != 6
            or validation.get('manual_control_masks_consumed') is not False
            or validation.get('original_masks_or_groups_changed') is not False
            or validation.get('labels_used_for_identity') is not False
            or validation.get('closed_test_opened') is not False):
        raise ValueError('independent source reobservation provenance changed')


def bank_rows(bank, oid):
    found = np.flatnonzero(bank['object_ids'] == oid)
    if len(found) != 1:
        raise ValueError('one original object identity required')
    j = int(found[0])
    return slice(bank['indptr'][j], bank['indptr'][j + 1])


def parallax_certificate(point, centres, old_captures, old_positive, total_positive):
    """Sufficient six-degree proof when saved votes do not identify their views."""
    fresh = {k: v for k, v in centres.items() if k not in old_captures}
    delta = int(total_positive) - int(old_positive)
    if not 1 <= delta <= len(fresh):
        return False

    def prove(groups, count):
        groups = list(groups.values())
        if count < 2 or count > len(groups):
            return False
        close = np.eye(len(groups), dtype=bool)
        for i in range(len(groups)):
            for j in range(i):
                a = np.asarray(point) - np.asarray(groups[i])
                b = np.asarray(point) - np.asarray(groups[j])
                aa, bb = a[:, None, :], b[None, :, :]
                valid = (np.linalg.norm(aa, axis=-1) > 0) & (np.linalg.norm(bb, axis=-1) > 0)
                angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(aa, bb), axis=-1),
                                             np.sum(aa * bb, axis=-1)))
                close[i, j] = close[j, i] = not valid.all() or (angles < 6.).any()
        return bool(count > close.sum(1).max(initial=0))

    possible = {k: v for k, v in centres.items() if k not in old_captures or old_positive > 0}
    return prove(possible, int(total_positive)) or (
        delta == len(fresh) and delta >= 2 and prove(fresh, delta))


def connected_growth(ply, scale, ids, confidence, prior, rotation, policy):
    from farm_runtime.native_object_geometry import fit_native_obb
    from farm_runtime.quality.surface_confirmation import connected_additions, unstable_expansion
    keep = np.asarray(prior, bool).copy()
    if keep.sum() < 8 or keep.all():
        return keep
    points = np.column_stack([ply.data[k][ids] for k in ('x', 'y', 'z')]).astype(np.float32) * scale
    radii = np.exp(np.column_stack([ply.data[k][ids] for k in ('scale_0', 'scale_1', 'scale_2')])).max(1) * scale
    radii = np.clip(radii * policy['connection_radius_multiplier'],
                   policy['minimum_connection_radius_m'], policy['maximum_connection_radius_m'])
    opacity = 1 / (1 + np.exp(-np.clip(ply.data['opacity'][ids].astype(np.float32), -30., 30.)))
    weights = opacity * confidence
    before = fit_native_obb(points[prior], weights[prior], rotation)
    keep = connected_additions(points, radii, prior, int(policy['minimum_core_neighbors']))
    proposed = fit_native_obb(points[keep], weights[keep], rotation)
    if unstable_expansion(before, proposed):
        keep = prior.copy()
    return keep


def frozen_source_models(context, item, accepted, config, ply, gs_loader, background_cache):
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.core_geometry import certify_core_volume
    from tools.farm_shaper_bridge.peeling_lift import frozen_hull, coverage_captures, connected_core_indices
    from tools.farm_shaper_bridge.lift_candidates import backproject_mask_surface
    from tools.farm_shaper_bridge.background_planes import source_background_centres, observed_planes
    _, run, manifest, _, _ = context
    oid = item.obj.object_id
    purity = item.positive_weight / np.maximum(item.positive_weight + item.negative_weight, 1e-12)
    core = item.indices[(item.positive_timestamps >= 2) & (item.negative_timestamps == 0)
                        & (purity >= .85) & np.isin(item.indices, accepted)]
    points = np.column_stack([ply.data[k][core] for k in ('x', 'y', 'z')]).astype(np.float32) * run.meters_per_scene_unit
    radii = np.clip(np.exp(np.column_stack([ply.data[k][core] for k in ('scale_0', 'scale_1', 'scale_2')])).max(1) * run.meters_per_scene_unit, 0, 10)
    policy = config['peeling']['envelope_policy']
    if policy == 'strong_core':
        keep = connected_core_indices(points, radii)
        core, points, radii = core[keep], points[keep], radii[keep]
    certificate = certify_core_volume(points, radii)
    if not certificate['certified']:
        return None, dict(core_volume=certificate, reason='uncertified_original_core')
    allowed = set(manifest['split']['build_timestamps']) & set(next(
        x['build_timestamps'] for x in manifest['split']['objects'] if x['object_id'] == oid))
    by_capture = defaultdict(list)
    for observation in item.obj.observations:
        frame = run.frame(observation.image_id)
        if frame.physical_timestamp in allowed:
            by_capture[frame.physical_timestamp].append(frame.image_id)
    captures = coverage_captures(by_capture, run, np.median(points, axis=0))
    views = sorted({i for ts in captures for i in sorted(set(by_capture[ts]))[:2]})
    if len(captures) < 2:
        return None, dict(core_volume=certificate, reason='insufficient_original_captures')
    uncertainty = float(3 * np.median(radii))
    surface, models, times = [], [], []
    object_build = {x['object_id']: set(x['build_timestamps']) for x in manifest['split']['objects']}
    for iid in views:
        frame = run.frame(iid)
        selected = {o.object_id: [v for v in o.observations if v.image_id == iid]
                    for o in run.objects if frame.physical_timestamp in object_build.get(o.object_id, set())
                    and any(v.image_id == iid for v in o.observations)}
        decoded, _, _, _ = lift._load_view_masks(run, frame, selected, config, compute_weights=False)
        raw = decoded[oid]['raw']
        depth = np.load(frame.depth_path)
        known = lift._valid_surface(depth, run)
        exclusion, _ = lift.load_observation_exclusion(run, frame)
        if exclusion is not None:
            known &= ~exclusion
        if policy == 'observed_surface':
            sample, _, _ = backproject_mask_surface(raw & known, depth, frame.K, frame.T_world_cam,
                stride=int(config['candidate']['surface_pixel_stride']),
                depth_min=float(run.rgbd_config['depth_min_m']), depth_max=float(run.rgbd_config['depth_max_m']))
            surface.append(sample)
        if iid not in background_cache:
            union = np.logical_or.reduce([x['raw'] for x in decoded.values()])
            background_cache[iid] = source_background_centres(gs_loader(), run, frame, known, union, config)
        centres, _ = background_cache[iid]
        models.append(observed_planes(centres, uncertainty, seed=int(config['seed'])))
        times.append(frame.physical_timestamp)
    envelope = frozen_hull(np.concatenate([points, *surface]))
    report = dict(core_volume=certificate, core_rows=len(core), original_view_ids=views,
                  envelope=f'frozen_original_{policy}', background_uncertainty=uncertainty,
                  planes_per_view=[len(x) for x in models], reason='original_guards_reconstructed')
    return (envelope, models, times, uncertainty), report


def source_pixel_veto(gs, run, manifest, config, oid, ids, accepted):
    """Inspect only the accepted target cut; candidates remain in the source."""
    import torch
    from gsplat import rasterization
    from farm_runtime.binary_morphology import binary_dilation4, outside_euclidean_guard
    from farm_runtime.quality.catalog_observations import _MembershipRenderer
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.common import project_metric
    private = replace(gs, opacities=gs.opacities.clone())
    private.opacities[torch.as_tensor(accepted, device='cuda', dtype=torch.long)] = 0
    renderer = _MembershipRenderer(private, run, [np.array([rid], np.int64) for rid in ids])
    item = next(o for o in run.objects if o.object_id == oid)
    allowed = set(manifest['split']['build_timestamps']) & set(next(
        x['build_timestamps'] for x in manifest['split']['objects'] if x['object_id'] == oid))
    views = sorted({v.image_id for v in item.observations if run.frame(v.image_id).physical_timestamp in allowed})
    object_build = {x['object_id']: set(x['build_timestamps']) for x in manifest['split']['objects']}
    outside, majority = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    for iid in views:
        frame = run.frame(iid)
        observations = {o.object_id: [v for v in o.observations if v.image_id == iid]
                        for o in run.objects if frame.physical_timestamp in object_build.get(o.object_id, set())
                        and any(v.image_id == iid for v in o.observations)}
        decoded, _, _, _ = lift._load_view_masks(run, frame, observations, config, compute_weights=False)
        raw = decoded[oid]['raw']
        outside_guard = outside_euclidean_guard(raw, 3)
        u, v, z = project_metric(gs.means_m[ids], frame.T_world_cam, frame.K)
        x, y = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        h, w = frame.depth_size
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        selected = np.flatnonzero(inside)
        outside[selected] |= outside_guard[y[selected], x[selected]]
        union = np.logical_or.reduce([d['raw'] for d in decoded.values()])
        background = lift._valid_surface(np.load(frame.depth_path), run)
        exclusion, _ = lift.load_observation_exclusion(run, frame)
        if exclusion is not None:
            background &= ~exclusion
        guard = int(config['mask']['negative_guard_pixels'])
        background &= ~(binary_dilation4(union, guard) if guard else union)
        view, intrinsic, h, w = lift.camera_tensors(run, frame)
        with torch.inference_mode():
            _, alpha, _ = rasterization(**lift.raster_kwargs(private, run, view, intrinsic, h, w),
                colors=torch.ones((private.count, 1), dtype=torch.float32, device='cuda'),
                sh_degree=None, render_mode='RGB')
        alpha = alpha[0, ..., 0].cpu().numpy()
        offset = 0
        for maps in renderer.render(frame):
            for j in range(maps.shape[-1]):
                majority[offset + j] |= np.any(background & (2 * maps[..., j] - alpha > config['render']['invariant_tolerance']))
            offset += maps.shape[-1]
        if offset != len(ids):
            raise ValueError('every source-core row needs complete background veto evidence')
    return outside | majority, dict(source_build_views=views, silhouette_veto=int(outside.sum()),
        background_majority_veto=int(majority.sum()), candidate_cut_used_for_selection=False)


def extend_source_cores(original, extended, actual, support, config, ply):
    """Return a new exclusive bank and decision records; preserve every actual row."""
    from farm_runtime.quality.native_observations import load_evidence
    from farm_runtime.quality.mask_refinement import checked_file
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.peeling_lift import inside_hull
    from tools.farm_shaper_bridge.background_planes import background_plane_veto
    od, old_run, om, oreport, a = original
    nd, run, manifest, nreport, b = extended
    policy = config.get('peeling', {})
    if not (policy.get('enabled') and policy.get('background_plane_guard')
            and policy.get('envelope_policy') in ('observed_surface', 'strong_core')
            and policy.get('view_policy') == 'angular_coverage'):
        raise ValueError('source-core confirmation requires the original certified peeling guards')
    # The feature cannot reinterpret arbitrary legacy evidence or relax provenance.
    old_ev, _, _ = load_evidence(oreport['evidence'], old_run, om, config, source_input=od['input'])
    ev, _, _ = load_evidence(nreport['evidence'], run, manifest, config, source_input=nd['input'])
    peel = {}
    if nreport.get('peeling_evidence'):
        with np.load(checked_file(nreport['peeling_evidence']), allow_pickle=False) as archive:
            for j, oid in enumerate(archive['object_ids']):
                peel[int(oid)] = archive['indices'][archive['indptr'][j]:archive['indptr'][j + 1]]
    objects = {o.object_id: o for o in run.objects}
    geometry = {o['object_id']: o['geometry'] for o in manifest['objects']}
    gs, background_cache = None, {}

    def get_gs():
        nonlocal gs
        if gs is None:
            gs = lift.load_gaussians(ply, run.meters_per_scene_unit)
        return gs

    additions, reports = {}, []
    for oid0 in actual['object_ids']:
        oid = int(oid0)
        prefix = str(oid) + '_'
        if prefix + 'indices' not in support:
            continue
        ids = support[prefix + 'indices']
        point = ((support[prefix + 'positive'] >= 2) & (support[prefix + 'negative'] == 0)
                 & (support[prefix + 'conflicted'] == 0) & (support[prefix + 'new_positive'] >= 1))
        candidate = (~support[prefix + 'accepted'] & ~point & (support[prefix + 'negative'] == 0)
                     & (support[prefix + 'conflicted'] == 0) & ~np.isin(ids, peel.get(oid, [])))
        if not candidate.any():
            continue
        item, old_item = ev[oid], old_ev[oid]
        ix, iy = np.searchsorted(item.indices, ids), np.searchsorted(old_item.indices, ids)
        found = (ix < len(item.indices)) & (iy < len(old_item.indices))
        safe = np.flatnonzero(found)
        found[safe] &= (item.indices[ix[safe]] == ids[safe]) & (old_item.indices[iy[safe]] == ids[safe])
        candidate &= found
        if not candidate.any():
            continue
        centres = defaultdict(list)
        allowed = set(manifest['split']['build_timestamps']) & set(next(
            x['build_timestamps'] for x in manifest['split']['objects'] if x['object_id'] == oid))
        for observation in objects[oid].observations:
            frame = run.frame(observation.image_id)
            if frame.physical_timestamp in allowed:
                centres[frame.physical_timestamp].append(frame.T_world_cam[:3, 3])
        old_allowed = set(om['split']['build_timestamps']) & set(next(
            x['build_timestamps'] for x in om['split']['objects'] if x['object_id'] == oid))
        old_captures = {old_run.frame(v.image_id).physical_timestamp for v in old_item.obj.observations
                        if old_run.frame(v.image_id).physical_timestamp in old_allowed}
        if len(set(centres) - old_captures) > 2:
            raise ValueError('at most two fresh physical captures per object required')
        points = np.column_stack([ply.data[k][ids] for k in ('x', 'y', 'z')]).astype(np.float32) * run.meters_per_scene_unit
        for j in np.flatnonzero(candidate):
            q, t = ix[j], iy[j]
            p, n = int(item.positive_timestamps[q]), int(item.negative_timestamps[q])
            if n < int(old_item.negative_timestamps[t]):
                raise ValueError('original source negative history was lost')
            purity = item.positive_weight[q] / max(item.positive_weight[q] + item.negative_weight[q], 1e-12)
            candidate[j] = (p >= config['build']['minimum_gaussian_timestamps']
                and p >= n + config['build']['minimum_timestamp_margin']
                and purity >= config['build']['minimum_global_purity']
                and parallax_certificate(points[j], centres, old_captures,
                    int(old_item.positive_timestamps[t]), p))
        if not candidate.any():
            continue
        old_slice = bank_rows(a, oid)
        model, guard_report = frozen_source_models(original, old_item, a['indices'][old_slice],
                                                   config, ply, get_gs, background_cache)
        if model is None:
            reports.append(dict(object_id=oid, added=0, guard=guard_report))
            continue
        envelope, planes, timestamps, uncertainty = model
        selected = np.flatnonzero(candidate)
        candidate[selected] &= inside_hull(points[selected], envelope) & ~background_plane_veto(
            points[selected], planes, timestamps, uncertainty)
        if not candidate.any():
            continue
        # First reproduce the original combined graph, then retain only actual
        # source-core growth. A point-positive row cannot re-enter through this path.
        b_slice = bank_rows(b, oid)
        native_ids = b['indices'][b_slice]
        pos = np.searchsorted(native_ids, ids)
        if np.any(pos >= len(native_ids)) or not np.array_equal(native_ids[pos], ids):
            raise ValueError('source-core candidates must belong to the extended native object')
        staged = np.r_[a['indices'][old_slice], ids]
        conf = np.r_[a['confidence'][old_slice], b['confidence'][b_slice][pos]]
        order = np.argsort(staged)
        staged, conf = staged[order], conf[order]
        prior = np.isin(staged, a['indices'][old_slice])
        mask = np.isin(staged, ids[point | candidate]) | prior
        keep = np.zeros(len(staged), bool)
        keep[mask] = connected_growth(ply, run.meters_per_scene_unit, staged[mask], conf[mask], prior[mask],
                                     geometry[oid]['rotation_world_from_box'], config['refinement'])
        pool = np.intersect1d(staged[keep], ids[candidate])
        pool = np.setdiff1d(pool, actual['indices'])
        if not len(pool):
            continue
        actual_slice = bank_rows(actual, oid)
        veto, pixel_report = source_pixel_veto(get_gs(), run, manifest, config, oid, pool,
                                               actual['indices'][actual_slice])
        pool = pool[~veto]
        if len(pool):
            pos = np.searchsorted(native_ids, pool)
            staged = np.r_[actual['indices'][actual_slice], pool]
            conf = np.r_[actual['confidence'][actual_slice], b['confidence'][b_slice][pos]]
            order = np.argsort(staged)
            staged, conf = staged[order], conf[order]
            prior = np.isin(staged, actual['indices'][actual_slice])
            keep = connected_growth(ply, run.meters_per_scene_unit, staged, conf, prior,
                                    geometry[oid]['rotation_world_from_box'], config['refinement'])
            pool = staged[keep & ~prior]
        additions[oid] = pool
        source_rows = []
        for rid in pool:
            q, t = np.searchsorted(item.indices, rid), np.searchsorted(old_item.indices, rid)
            source_rows.append(dict(original_row_id=int(rid),
                original_source_P=int(old_item.positive_timestamps[t]),
                source_P=int(item.positive_timestamps[q]),
                original_source_N=int(old_item.negative_timestamps[t]),
                source_N=int(item.negative_timestamps[q]),
                source_purity=float(item.positive_weight[q] / max(
                    item.positive_weight[q] + item.negative_weight[q], 1e-12)),
                source_parallax_proved=True, point_negative=0, point_conflicted=0))
        reports.append(dict(object_id=oid, added=len(pool), source_core_rows=pool.tolist(),
                            rows=source_rows,
                            guard=guard_report, pixel_guard=pixel_report,
                            original_source_N_preserved=True, source='source_render',
                            virtual_evidence_is_veto_only=True, heldout_opened=False))
    fields = ('indices', 'confidence', 'timestamp_support')
    values, ptr = {k: [] for k in fields}, [0]
    for oid0 in actual['object_ids']:
        oid = int(oid0)
        sl = bank_rows(actual, oid)
        extra = additions.get(oid, np.empty(0, np.int64))
        bs = bank_rows(b, oid)
        pos = np.searchsorted(b['indices'][bs], extra)
        combined = {k: np.r_[actual[k][sl], b[k][bs][pos]] for k in fields}
        order = np.argsort(combined['indices'])
        for key in fields:
            values[key].append(combined[key][order].astype(actual[key].dtype, copy=False))
        ptr.append(ptr[-1] + len(combined['indices']))
    result = {k: np.concatenate(v) if v else np.empty(0, actual[k].dtype) for k, v in values.items()}
    result.update(object_ids=actual['object_ids'].copy(), indptr=np.asarray(ptr, dtype=actual['indptr'].dtype))
    if len(np.unique(result['indices'])) != len(result['indices']):
        raise ValueError('source-core confirmation must preserve exclusive ownership')
    if not np.isin(actual['indices'], result['indices']).all():
        raise ValueError('original point-confirmed rows must all survive')
    return result, reports
