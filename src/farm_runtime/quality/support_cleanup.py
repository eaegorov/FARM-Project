"""Remove small remote native-support islands before the final observed OBB.

This is a conservative geometric prior, not proof of physical identity. Whole
assemblies may have multiple components. Nearby parts, substantial remote parts,
and objects without a dominant surface are retained. Removed source rows remain
recoverable in a separate bank; no new points or owners are introduced.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from farm_runtime.instance_bank import filter_instance_bank
from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality_baseline import describe_file, write_json
from tools.farm_shaper_bridge.lift_refinement import remote_component_mask

# Reuse the already tested native-refinement connectivity policy. Distances use
# the same scaled coordinates as lifting, without claiming verified metric scale.
CONNECTION = dict(connection_radius_multiplier=2.0,
                  minimum_connection_radius_m=0.025, maximum_connection_radius_m=0.12)
POLICY = dict(neighbors=16, minimum_dominant_fraction=0.6,
              maximum_component_fraction=0.05, maximum_removed_fraction=0.15,
              minimum_relative_separation=0.25)


def subset_bank(bank, keep):
    """Keep slots/attributes aligned, including empty and assembled-away slots."""
    result = {key: value.copy() for key, value in bank.items()}
    if keep.dtype != bool or keep.shape != bank['indices'].shape:
        raise ValueError('one boolean per native bank row required')
    offsets = np.r_[0, np.cumsum(keep, dtype=np.int64)]
    result['indptr'] = offsets[bank['indptr']]
    for key in ('indices', 'confidence', 'timestamp_support'):
        result[key] = bank[key][keep].copy()
    return result


def export(catalog_path, output):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply
    started = time.monotonic()
    catalog_path, output = Path(catalog_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('new support cleanup output required')
    catalog = json.loads(catalog_path.read_text())
    if catalog.get('closed_test_opened') is not False or catalog.get('schema') not in (
            'farm.quality-scene-catalog.v1', 'farm.quality-object-assembly.v1'):
        raise ValueError('development quality catalog required')
    scale = catalog['meters_per_scene_unit']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('positive finite reconstruction scale required')
    bp = resolve_catalog_file(catalog['native_mask_bank'], catalog_path)
    source_ply = resolve_catalog_file(catalog['source_ply'], catalog_path)
    ply = open_graphdeco_ply(source_ply)
    if ply.count != catalog['source_gaussian_count']:
        raise ValueError('native source count mismatch')
    with np.load(bp, allow_pickle=False) as archive:
        bank = {k: archive[k] for k in archive.files}
    filter_instance_bank(bank, bank['object_ids'], source_count=ply.count)
    if set(bank) != {'object_ids', 'indptr', 'indices', 'confidence', 'timestamp_support'}:
        raise ValueError('unrecognized native bank attributes; cannot drop or misalign them')
    result = deepcopy(catalog)
    objects = {o['object_id']: o for o in result['objects']}
    if len(objects) != len(result['objects']):
        raise ValueError('duplicate catalog IDs')
    slots = {int(g): j for j, g in enumerate(bank['object_ids'])}
    if any(o['native_gaussians'] or o.get('observed_obb') is not None
           for g, o in objects.items() if g not in slots):
        raise ValueError('nonempty catalog record missing from bank')
    keep = np.ones(len(bank['indices']), bool)
    audit = []
    for gid, j in slots.items():
        sl = slice(int(bank['indptr'][j]), int(bank['indptr'][j+1]))
        ids = bank['indices'][sl]
        if gid not in objects:
            if len(ids):
                raise ValueError('owned source rows lack catalog identity')
            continue
        row = objects[gid]
        if len(ids) != row['native_gaussians']:
            raise ValueError('native count differs from catalog')
        box = row.get('observed_obb')
        if not len(ids):
            if box is not None:
                raise ValueError('empty mask has a box')
            audit.append(dict(object_id=gid, before=0, removed=0, reason='empty'))
            continue
        if box is None:
            raise ValueError('nonempty mask lacks observed geometry')
        xyz = np.column_stack([ply.data[k][ids] for k in ('x','y','z')]).astype(np.float32) * scale
        opacity = 1 / (1 + np.exp(-np.clip(ply.data['opacity'][ids].astype(np.float32), -30, 30)))
        weights = opacity * bank['confidence'][sl]
        prior = fit_native_obb(xyz, weights, box['rotation_world_from_box'], tail_fraction=box['tail_fraction'])
        if box['source_points'] != len(ids) or any(not np.allclose(box[k], prior[k], rtol=1e-6, atol=1e-7)
                                                 for k in ('center_m','dimensions_m')):
            raise ValueError('stored OBB does not match exact native support')
        radii = np.exp(np.column_stack([ply.data[k][ids] for k in ('scale_0','scale_1','scale_2')]).astype(np.float64)).max(axis=1) * scale
        removed, decision = remote_component_mask(xyz, radii, CONNECTION, POLICY)
        keep[sl] = ~removed
        record = dict(object_id=gid, label=row.get('label'), before=len(ids), **decision,
                      before_dimensions=box['dimensions_m'], after_dimensions=box['dimensions_m'])
        if removed.any():
            fitted = fit_native_obb(xyz[~removed], weights[~removed], box['rotation_world_from_box'],
                                    tail_fraction=box['tail_fraction'])
            row.update(native_gaussians=int((~removed).sum()), observed_obb=fitted)
            quality = row.setdefault('quality', {})
            flags = set(quality.get('flags', [])) - {'observed_extent_tail_sensitive'}
            if fitted['extent_stability']['sensitive_axes']:
                flags.add('observed_extent_tail_sensitive')
            quality.update(flags=sorted(flags), physical_size_validated=False, mask_completeness_validated=False)
            row['support_cleanup'] = dict(removed_gaussians=int(removed.sum()), reason=decision['reason'])
            record['after_dimensions'] = fitted['dimensions_m']
        elif decision['reason'] in ('no_dominant_surface', 'removal_budget_exceeded'):
            row['support_cleanup'] = dict(removed_gaussians=0, reason=decision['reason'], needs_review=True)
        audit.append(record)
    retained, removed_bank = subset_bank(bank, keep), subset_bank(bank, ~keep)
    filter_instance_bank(retained, retained['object_ids'], source_count=ply.count)
    # Make ancillary bank references unambiguous when this catalog moves.
    for row in result['objects']:
        alternative = row.get('alternative_scope')
        if alternative:
            alternative['bank'] = describe_file(resolve_catalog_file(alternative['bank'], catalog_path))
    if result.get('raw_native_mask_bank'):
        result['raw_native_mask_bank'] = describe_file(resolve_catalog_file(result['raw_native_mask_bank'], catalog_path))
    summary = dict(schema='farm.native-support-cleanup.v1', source_catalog=describe_file(catalog_path),
                   source_bank=describe_file(bp), source_ply=describe_file(source_ply),
                   policy=POLICY, connection=CONNECTION, objects=audit, records=len(objects),
                   changed_objects=sum(r['removed'] > 0 for r in audit), removed_gaussians=int((~keep).sum()),
                   retained_gaussians=int(keep.sum()), decisions=dict(Counter(r['reason'] for r in audit)),
                   geometric_prior_not_identity_proof=True, labels_and_identities_preserved=True,
                   physical_size_validated=False, closed_test_opened=False,
                   seconds=time.monotonic()-started)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.native-support-', dir=output.parent) as tmp:
        staged = Path(tmp)/'result'; staged.mkdir()
        for name, data in [('object_masks.npz', retained), ('removed_masks.npz', removed_bank)]:
            np.savez_compressed(staged/name, **data)
        write_json(staged/'support_review.json', summary)
        result.update(source_catalog=describe_file(catalog_path),
                      native_mask_bank=dict(describe_file(staged/'object_masks.npz'), path='object_masks.npz'),
                      source_memberships_preserved_exactly=not (~keep).any().item(),
                      native_bank_stage='support_cleanup',
                      support_cleanup=dict(describe_file(staged/'support_review.json'), path=str(output/'support_review.json')))
        if 'final_geometry' in result:
            result['prior_final_geometry'] = result.pop('final_geometry')
        write_json(staged/'catalog.json', result)
        if output.exists():
            raise ValueError('support cleanup output appeared during export')
        os.rename(staged, output)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    result = export(args.catalog, args.output)
    print(json.dumps({k:result[k] for k in ('records','changed_objects','removed_gaussians','seconds')}), flush=True)
    return 0

if __name__ == '__main__':
    main()
