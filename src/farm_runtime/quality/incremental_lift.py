"""Reuse immutable capture aggregates without losing votes on new candidates.

New candidates still need the old observations. New source observations must
add independent captures for their object. An alias at its existing capture is
rejected: aggregate archives cannot reconstruct immutable per-capture history.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json

import numpy as np

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file
from tools.farm_shaper_bridge import gaussian_lift as lift


FIELDS = ('positive_weight', 'negative_weight', 'visible_weight',
          'positive_timestamps', 'negative_timestamps', 'depth_gate_rejected_views')


def append_only_inputs(previous, current):
    """Check every old pixel/camera/mask binding before aggregate reuse."""
    if (previous['source_ply'] != current['source_ply']
            or previous['frames'] != current['frames'][:len(previous['frames'])]
            or previous['split']['heldout_timestamps'] != current['split']['heldout_timestamps']
            or not set(previous['split']['build_timestamps']) <= set(current['split']['build_timestamps'])):
        raise ValueError('incremental lift requires unchanged source, old frames and capture roles')
    old_objects = {o['object_id']: o for o in previous['objects']}
    new_objects = {o['object_id']: o for o in current['objects']}
    if old_objects.keys() != new_objects.keys():
        raise ValueError('incremental lift requires unchanged object identities')
    old_splits = {o['object_id']: o for o in previous['split']['objects']}
    new_splits = {o['object_id']: o for o in current['split']['objects']}
    if old_splits.keys() != new_splits.keys():
        raise ValueError('incremental per-object capture roles changed')
    for oid, old in old_splits.items():
        new = new_splits[oid]
        if (not set(old['build_timestamps']) <= set(new['build_timestamps'])
                or {k: v for k, v in old.items() if k != 'build_timestamps'}
                != {k: v for k, v in new.items() if k != 'build_timestamps'}):
            raise ValueError('incremental per-object capture roles changed')
    captures = {f['image_id']: str(f['physical_timestamp_ns']) for f in current['frames']}
    for oid, old in old_objects.items():
        new = new_objects[oid]
        if ({k: v for k, v in old.items() if k != 'masks'}
                != {k: v for k, v in new.items() if k != 'masks'}
                or old['masks'] != new['masks'][:len(old['masks'])]):
            raise ValueError('incremental lift requires unchanged old masks and object geometry')
        original_captures = {captures[m['image_id']] for m in old['masks']}
        extra_captures = {captures[m['image_id']] for m in new['masks'][len(old['masks']):]}
        if original_captures & extra_captures:
            raise ValueError('incremental observations must add new physical captures per object; '
                             'old-capture aliases cannot preserve archived source history')
    old_captures = set(previous['split']['build_timestamps'])
    added = current['frames'][len(previous['frames']):]
    # An additional mask on an existing frame is also an old-capture update.
    old_image_ids = {f['image_id'] for f in previous['frames']}
    alias = any(str(f['physical_timestamp_ns']) in old_captures for f in added)
    alias |= any(m['image_id'] in old_image_ids
                 for oid, old in old_objects.items()
                 for m in new_objects[oid]['masks'][len(old['masks']):])
    return not alias


def _empty_subset(item, local):
    fields = {k: np.zeros(len(local), getattr(item, k).dtype)
              if getattr(item, k) is not None else None for k in FIELDS}
    return replace(item, indices=item.indices[local], radius_m=item.radius_m[local], **fields)


def accumulate_incremental(gaussians, run, split, evidence, config, previous_run,
                           previous_split, previous_evidence):
    """Reuse shared rows; measure old captures for every newly proposed row."""
    missing, reused = {}, 0
    for oid, item in evidence.items():
        old = previous_evidence[oid]
        _, local, prior = np.intersect1d(item.indices, old.indices, return_indices=True)
        if not np.array_equal(item.radius_m[local], old.radius_m[prior]):
            raise ValueError('incremental candidate radii changed')
        for field in FIELDS:
            target, source = getattr(item, field), getattr(old, field)
            if target is not None and source is not None:
                target[local] = source[prior]
        fresh = np.ones(len(item.indices), bool)
        fresh[local] = False
        missing[oid] = _empty_subset(item, np.flatnonzero(fresh))
        reused += len(local)
    old_timestamps = set(previous_split['build_timestamps'])
    new_timestamps = set(split['build_timestamps']) - old_timestamps
    rows, timings = [], dict(render_and_vjp=0.)
    new_ids = {oid for oid, item in missing.items() if len(item.indices)}
    if new_ids:
        # Restrict work to changed domains, but decode the full original scene
        # masks so "other object" negatives keep their exact previous meaning.
        all_masks = defaultdict(lambda: defaultdict(list))
        for obj in previous_run.objects:
            for obs in obj.observations:
                all_masks[obs.image_id][obj.object_id].append(obs)
        def load_masks(unused, frame, requested, cfg):
            decoded, surface, audit, depth = lift._load_view_masks(
                previous_run, previous_run.frame(frame.image_id), all_masks[frame.image_id], cfg)
            return {oid: decoded[oid] for oid in requested if oid in decoded}, surface, audit, depth
        changed_run = replace(previous_run, objects=tuple(o for o in previous_run.objects if o.object_id in new_ids))
        measured, timing = lift.accumulate_build_evidence(gaussians, changed_run,
            previous_split, missing, config, view_mask_loader=load_masks)
        rows.extend(measured)
        timings['render_and_vjp'] += timing['render_and_vjp']
        for oid in new_ids:
            item, delta = evidence[oid], missing[oid]
            local = np.searchsorted(item.indices, delta.indices)
            for field in FIELDS:
                target, source = getattr(item, field), getattr(delta, field)
                if target is not None and source is not None:
                    target[local] = source
    # A capture already observed by another object is still new for this one.
    # Keep old objects' measurements immutable, including their other-mask N.
    original_captures = {o.object_id: {previous_run.frame(v.image_id).physical_timestamp
                         for v in o.observations} for o in previous_run.objects}
    added_objects = []
    for obj in run.objects:
        observations = tuple(v for v in obj.observations
                             if run.frame(v.image_id).physical_timestamp in split['build_timestamps']
                             and run.frame(v.image_id).physical_timestamp not in original_captures[obj.object_id])
        if observations:
            added_objects.append(replace(obj, observations=observations))
    if added_objects:
        all_current_masks = defaultdict(lambda: defaultdict(list))
        for obj in run.objects:
            for obs in obj.observations:
                all_current_masks[obs.image_id][obj.object_id].append(obs)

        def load_new_masks(unused, frame, requested, cfg):
            decoded, surface, audit, depth = lift._load_view_masks(
                run, frame, all_current_masks[frame.image_id], cfg)
            return {oid: decoded[oid] for oid in requested if oid in decoded}, surface, audit, depth

        added_run = replace(run, objects=tuple(added_objects))
        measured, timing = lift.accumulate_build_evidence(gaussians, added_run,
            split, evidence, config, view_mask_loader=load_new_masks)
        rows.extend(measured)
        timings['render_and_vjp'] += timing['render_and_vjp']
    return rows, timings, dict(reused_candidate_rows=reused,
        new_candidate_rows=sum(len(i.indices) for i in missing.values()),
        old_capture_count=len(old_timestamps), new_capture_count=len(new_timestamps),
        new_object_capture_count=sum(len({run.frame(v.image_id).physical_timestamp
                                         for v in obj.observations}) for obj in added_objects),
        old_votes_preserved=True, aggregation='max within capture, sum across captures')


def measure_with_previous(path, gaussians, run, split, manifest, evidence, config, mode):
    from farm_runtime.quality.native_observations import load_prepared, load_evidence
    native = json.loads(path.read_text())
    old_input = checked_file(native['input'])
    old_run, old_split, old_manifest = load_prepared(old_input)
    append_only_inputs(old_manifest, manifest)
    if mode != 'exclusions_on':
        raise ValueError('incremental lift currently requires exclusions_on')
    reports = [json.loads(checked_file(r).read_text()) for r in native['reports']]
    report, = [r for r in reports if r['mode'] == mode]
    # Contributor recovery uses a different domain/gate. Reuse its saved original
    # measurement, then let recovery execute on the extended run as usual.
    old_evidence, _, _ = load_evidence(report['evidence'], old_run, old_manifest,
        config, source_input=describe_file(old_input), mode=mode, for_confirmation=True)
    rows, timing, audit = accumulate_incremental(gaussians, run, split, evidence,
        config, old_run, old_split, old_evidence)
    return rows, timing, dict(audit, reused=True, remeasured_old_capture_object_ids=[],
                             source_native=describe_file(path))


def replacement_ids(previous, current, policy):
    """Object-local background and equal depth policies make votes independent."""
    if (policy.get('other_mask_negative_policy') != 'background'
            or policy.get('positive_depth_policy', 'stable') != policy.get('negative_depth_policy', 'stable')):
        raise ValueError('replacement requires object-independent pixel weights')
    def shared(doc):
        return {k: v for k, v in doc.items() if k not in ('objects', 'label_refinement')}

    if shared(previous) != shared(current):
        raise ValueError('mask replacement changed shared inputs or capture split')
    changed = set()
    for old, new in zip(previous['objects'], current['objects'], strict=True):
        if {**old, 'masks': new['masks']} != new:
            raise ValueError('mask replacement changed object identity or geometry')
        if old['masks'] != new['masks']:
            changed.add(old['object_id'])
    return changed


def measure_replacements(path, gaussians, run, split, manifest, config):
    """Reuse only pre-ownership source votes. Resolve all conflicts and peel again."""
    from farm_runtime.quality.native_observations import load_prepared, load_evidence

    native = json.loads(path.read_text())
    old_input = checked_file(native['input'])
    old_run, _, previous = load_prepared(old_input)
    changed = replacement_ids(previous, manifest, config['mask'])
    reports = [json.loads(checked_file(r).read_text()) for r in native['reports']]
    report, = [r for r in reports if r['mode'] == 'exclusions_on']
    original, _, _ = load_evidence(report['evidence'], old_run, previous, config,
        source_input=describe_file(old_input), for_confirmation=True)
    subset = replace(run, objects=tuple(obj for obj in run.objects if obj.object_id in changed))
    measured, candidates = lift.build_candidates(subset, gaussians, split, config)
    rows, timings = lift.accumulate_build_evidence(gaussians, subset, split, measured, config)
    searches = {row['object_id']: row for row in report['candidates']}
    searches.update({row['object_id']: row for row in candidates})
    evidence = {}
    for obj in run.objects:
        oid = obj.object_id
        evidence[oid] = measured[oid] if oid in changed else replace(original[oid], obj=obj)
        if searches[oid]['candidate_gaussians'] != len(evidence[oid].indices):
            raise ValueError('candidate audit differs from source measurement')
    audit = dict(reused=True, source_native=describe_file(path),
                 reused_object_ids=sorted(set(evidence) - changed),
                 remeasured_old_capture_object_ids=sorted(changed))
    return evidence, [searches[oid] for oid in evidence], rows, timings, audit
