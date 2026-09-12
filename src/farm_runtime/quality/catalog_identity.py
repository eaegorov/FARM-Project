"""Apply view-consensus identities after surface selection, without growing masks.

The source association is replayed, not trusted from a list of proposed IDs.
Scope-changing refinements invalidate earlier identity evidence. Unconfirmed
observations never acquire points through this operation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from farm_runtime.instance_bank import filter_instance_bank
from farm_runtime.native_object_geometry import fit_native_obb, propose_native_yaw
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.native_association import run_cached
from farm_runtime.quality_baseline import describe_file, write_json


def select_catalog_families(catalog, geometry, merged_groups, cannot_links):
    """Project disjoint observation components into current physical identities.

    Existing object families cannot be split or used to bridge proposals.
    A changed scope needs new evidence; an old broad mask is insufficient.
    """
    namespace = catalog['object_id_namespace']['geometry']['sha256']
    objects = {o['object_id']: o for o in catalog['objects']}
    if len(objects) != len(catalog['objects']):
        raise ValueError('duplicate catalog identities')
    groups = {g['id']: set(g['members']) for g in geometry['groups']}
    owner, source_families = {}, {}
    for oid, obj in objects.items():
        if obj['source_group']['namespace_sha256'] != namespace:
            raise ValueError('catalog object namespace differs from geometry')
        family = obj.get('object_family', {}).get('member_ids', [obj['source_group']['id']])
        if not family or len(set(family)) != len(family) or not set(family) <= groups.keys():
            raise ValueError('invalid existing source family')
        if any(g in owner for g in family):
            raise ValueError('overlapping existing source families')
        source_families[oid] = set(family)
        owner.update({g: oid for g in family})
    proposals, seen_groups = [], set()
    for merged in merged_groups:
        gids = set(merged['old_ids'])
        if len(gids) < 2 or not gids <= groups.keys() or gids & seen_groups:
            raise ValueError('disjoint valid source components required')
        seen_groups.update(gids)
        ids = sorted({owner[g] for g in gids if g in owner})
        active = [oid for oid in ids if objects[oid]['native_gaussians'] > 0]
        reason = None
        if len(active) < 2:
            reason = 'fewer_than_two_nonempty_catalog_records'
        elif any(not source_families[oid] <= gids for oid in active):
            reason = 'would_split_or_bridge_existing_family'
        elif any(objects[oid].get('label_refinement') for oid in ids):
            reason = 'scope_changed_since_source_association'
        elif any(objects[oid].get('alternative_scope') or objects[oid].get('competing_scope_ids') for oid in ids):
            reason = 'unresolved_competing_scope'
        else:
            nodes = set().union(*(groups[g] for oid in active for g in source_families[oid]))
            if any(a in nodes and b in nodes for a, b in cannot_links):
                reason = 'explicit_separate_object_evidence'
        # Empty candidates remain unchanged; they cannot be promoted by a merge.
        canonical = None if reason else max(active, key=lambda oid: (
            bool(objects[oid].get('label')),
            objects[oid]['native_gaussians'], -oid))
        proposals.append(dict(source_groups=sorted(gids), catalog_ids=ids,
                              nonempty_ids=active, canonical_id=canonical,
                              accepted=reason is None, reason=reason or 'same_object_existing_surface_union'))
    families = {r['canonical_id']: r['nonempty_ids'] for r in proposals if r['accepted']}
    flat = [oid for family in families.values() for oid in family]
    if len(flat) != len(set(flat)):
        raise ValueError('overlapping catalog identity proposals')
    return families, proposals


def export(catalog_path, anchors_path, output, world_up, *, visible_observations=False, excluded_timestamps=()):
    from farm_runtime.quality.scope_assembly import coalesce_owned_memberships, remap_scope_relations
    from farm_runtime.quality.scene_catalog import geometry_status
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    started = time.monotonic()
    catalog_path, output = Path(catalog_path).resolve(), Path(output).resolve()
    anchors_path = Path(anchors_path).resolve() if anchors_path is not None else None
    if not visible_observations and anchors_path is None:
        raise ValueError("source anchors required for original consensus")
    if excluded_timestamps and not visible_observations:
        raise ValueError("timestamp exclusions apply to visible observations only")
    if output.exists():
        raise ValueError('new catalog identity output required')
    source = describe_file(catalog_path)
    catalog = json.loads(catalog_path.read_text())
    if catalog.get('schema') not in {'farm.quality-scene-catalog.v1', 'farm.quality-object-assembly.v1'} or catalog.get('closed_test_opened') is not False:
        raise ValueError('development catalog required')
    up = np.asarray(world_up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or not np.linalg.norm(up):
        raise ValueError('finite nonzero world-up required')
    scale = catalog['meters_per_scene_unit']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('positive reconstruction scale required')
    geometry_path = checked_file(catalog['object_id_namespace']['geometry'])
    geometry = json.loads(geometry_path.read_text())
    evidence = json.loads(checked_file(geometry['evidence_artifact']).read_text())
    bank_path = resolve_catalog_file(catalog['native_mask_bank'], catalog_path)
    with np.load(bank_path, allow_pickle=False) as raw:
        bank = {k: raw[k].copy() for k in raw.files}
    filter_instance_bank(bank, bank['object_ids'], source_count=catalog['source_gaussian_count'])
    positions = {int(oid): j for j, oid in enumerate(bank['object_ids'])}
    rows = {o['object_id']: o for o in catalog['objects']}
    for oid, j in positions.items():
        count = int(bank['indptr'][j+1] - bank['indptr'][j])
        if oid not in rows:
            if count:
                raise ValueError('owned points lack a catalog record')
        elif rows[oid]['native_gaussians'] != count:
            raise ValueError('catalog point count differs from bank')
    if any(oid not in positions and row['native_gaussians'] for oid, row in rows.items()):
        raise ValueError('nonempty catalog record lacks a bank row')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.catalog-identity-', dir=output.parent) as scratch:
        scratch = Path(scratch)
        # Rechecks original inputs, array self-identities, independent times,
        # witness scope, all cannot-links, and source-component preservation.
        if visible_observations:
            from farm_runtime.quality.catalog_observations import build_observation_evidence
            merged_groups, proof = build_observation_evidence(
                catalog_path, catalog, geometry, bank, excluded_timestamps=excluded_timestamps)
        else:
            run_cached(geometry_path, anchors_path, scratch/'association')
            comparison = json.loads((scratch/'association/comparison.json').read_text())
            proof = json.loads((scratch/'association/evidence.json').read_text())['native_view_consensus']
            merged_groups = comparison['merged_groups']
        families, decisions = select_catalog_families(catalog, geometry, merged_groups, evidence['cannot_link_pairs'])
        merged = coalesce_owned_memberships(bank, families) if families else bank
        old_order, new_order = np.argsort(bank['indices']), np.argsort(merged['indices'])
        for field in ('indices', 'confidence', 'timestamp_support'):
            if not np.array_equal(bank[field][old_order], merged[field][new_order]):
                raise AssertionError('identity update changed original point attributes')
        staged = scratch/'result'
        staged.mkdir()
        if families:
            np.savez_compressed(staged/'object_masks.npz', **merged)
        else:
            shutil.copyfile(bank_path, staged/'object_masks.npz')
        result = deepcopy(catalog)
        canonical = {oid: root for root, family in families.items() for oid in family}
        absorbed = set(canonical) - families.keys()
        native = None
        if families:
            descriptor = catalog.get('confirmed_native_output') or catalog.get('native_output') or catalog.get('source_native_output')
            if descriptor:
                native = json.loads(checked_file(json.loads(checked_file(descriptor).read_text())['input']).read_text())
            elif catalog.get('source_native_input'):
                native = json.loads(checked_file(catalog['source_native_input']).read_text())
            else:
                raise ValueError('bound native observations required for merged identities')
            if native['source_geometry']['sha256'] != catalog['object_id_namespace']['geometry']['sha256']:
                raise ValueError('native observations use another source namespace')
        native_objects = {o['object_id']: o for o in native['objects']} if native else {}
        source_groups = {g['id']: g for g in geometry['groups']}
        nodes = {n['id']: n for n in geometry['nodes']}
        merged_positions = {int(oid): j for j, oid in enumerate(merged['object_ids'])}
        ply = open_graphdeco_ply(resolve_catalog_file(catalog['source_ply'], catalog_path)) if families else None
        if ply is not None and ply.count != catalog['source_gaussian_count']:
            raise ValueError('source Gaussian count changed')
        objects, changed_boxes = [], []
        for original in catalog['objects']:
            oid = original['object_id']
            if oid in absorbed:
                continue
            row = deepcopy(original)
            if oid in families:
                family = families[oid]
                source_ids = sorted({g for member in family for g in rows[member].get('object_family', {}).get('member_ids', [rows[member]['source_group']['id']])})
                j = merged_positions[oid]
                selection = slice(merged['indptr'][j], merged['indptr'][j+1])
                ids = merged['indices'][selection]
                points = np.column_stack([ply.data[k][ids] for k in ('x', 'y', 'z')]).astype(np.float32) * scale
                opacity = 1/(1+np.exp(-np.clip(ply.data['opacity'][ids].astype(np.float32), -30, 30)))
                prior = original['observed_obb']
                if prior is None:
                    raise ValueError('merged object requires an existing observed orientation')
                weights = opacity * merged['confidence'][selection]
                box = fit_native_obb(points, weights, prior['rotation_world_from_box'], tail_fraction=prior['tail_fraction'])
                orientation = propose_native_yaw(points, weights, prior['rotation_world_from_box'], up, tail_fraction=prior['tail_fraction'])
                if orientation['accepted']:
                    box = orientation['candidate']
                if not set(source_ids) <= native_objects.keys():
                    raise ValueError('missing native observations for a source family')
                native_times = {str(mask['physical_timestamp_ns']) for g in source_ids for mask in native_objects[g]['masks']}
                row.update(native_gaussians=len(ids), observed_obb=box,
                           candidate_labels=sorted({label for member in family for label in rows[member]['candidate_labels']}),
                           independent_timestamps=len({nodes[n]['timestamp'] for g in source_ids for n in source_groups[g]['members']}),
                           native_independent_timestamps=len(native_times),
                           object_family=dict(member_ids=source_ids, policy=('visible_observation_identity_only' if visible_observations else 'native_consensus_identity_only'),
                                              catalog_member_ids=family, source_catalog=source),
                           identity_semantics=dict(inherited_from_object_id=oid, description_regenerated=False,
                                                   verification='Prior annotation retained; geometry agreement is not semantic validation.'),
                           quality=geometry_status(box, competing_scopes=[]))
                changed_boxes.append(dict(object_id=oid, member_ids=family, orientation=orientation))
            objects.append(row)
        result['objects'] = objects
        result['scope_relations'] = remap_scope_relations(catalog.get('scope_relations', []), canonical)
        # Resolve portable auxiliary banks before leaving the source directory.
        for row in objects:
            extra = row.get('alternative_scope')
            if not extra:
                continue
            descriptor = extra['bank']
            path = resolve_catalog_file(descriptor, catalog_path)
            relative = Path(descriptor['path'])
            if not relative.is_absolute():
                if '..' in relative.parts or relative == Path('object_masks.npz'):
                    raise ValueError('invalid alternative bank path')
                target = staged/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        audit = dict(schema='farm.catalog-identity-review.v1', source_catalog=source,
                     source_geometry=catalog['object_id_namespace']['geometry'], source_anchors=describe_file(anchors_path) if anchors_path is not None else None,
                     source_bank=describe_file(bank_path), association_proof=proof, decisions=decisions,
                     families=families, old_to_canonical={str(oid): canonical.get(oid, oid) for oid in rows},
                     original_records=len(rows), final_records=len(objects), merged_families=len(families),
                     removed_duplicate_records=len(absorbed), selected_gaussian_count=len(merged['indices']),
                     indices_confidence_timestamp_support_preserved_exactly=True,
                     new_gaussians=0, removed_gaussians=0, unrelated_records_preserved=True,
                     mask_completeness_improved=False, names_regenerated=False, geometry=changed_boxes,
                     seconds=time.monotonic()-started, closed_test_opened=False, release_eligible=False)
        write_json(staged/'identity_review.json', audit)
        result.update(source_catalog=source, schema='farm.quality-object-assembly.v1',
                      native_mask_bank=dict(describe_file(staged/'object_masks.npz'), path='object_masks.npz'),
                      native_bank_source=dict(describe_file(staged/'object_masks.npz'), path=str(output/'object_masks.npz')),
                      native_bank_stage='identity_only_final_catalog',
                      catalog_identity=dict(describe_file(staged/'identity_review.json'), path=str(output/'identity_review.json')),
                      status='DEVELOPMENT_IDENTITY_ONLY_CATALOG', release_eligible=False)
        # A previous final-geometry review describes the prior catalog only.
        if families and 'final_geometry' in result:
            result['prior_final_geometry'] = result.pop('final_geometry')
        write_json(staged/'catalog.json', result)
        if output.exists():
            raise ValueError('output appeared during identity export')
        os.rename(staged, output)
    return audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('catalog', 'anchors', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--world-up', type=float, nargs=3, required=True)
    args = p.parse_args(argv)
    audit = export(args.catalog, args.anchors, args.output, args.world_up)
    print(json.dumps({k: audit[k] for k in ('original_records', 'final_records', 'merged_families', 'seconds')}), flush=True)
    return 0
