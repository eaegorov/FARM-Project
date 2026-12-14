"""Audit broad source-image regions before treating them as inventory objects.

Only independently confirmed building surfaces are routed to context.
No point is relabelled as another object, deleted, or grown. Small/uncertain
selections and whole equipment assemblies retain their exact prior records.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
from farm_runtime.angular_discovery import rotate_image
from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.native_observations import load_prepared
from farm_runtime.quality.proposal_admission import _isolated_selected_crop
from farm_runtime.quality.support_cleanup import subset_bank
from farm_runtime.quality_baseline import describe_file, write_json
from tools.farm_shaper_bridge.common import load_mask_pair

MINIMUM_IMAGE_FRACTION = 0.15
FLOOR_NAMES = frozenset({'floor', 'concrete floor', 'floor surface', 'ground',
                        'concrete ground', 'warehouse floor', 'factory floor',
                        'floor region', 'concrete floor region', 'road surface'})
# The free-text description is a contradiction guard, not a material selector.
# Keep this grammar bounded: equipment names such as "floor scrubber" and
# "cart floor" must not pass merely because the structured answer says floor.
FLOOR_MODIFIERS = frozenset({
    'wood', 'wooden', 'hardwood', 'laminate', 'tile', 'tiled', 'ceramic',
    'stone', 'marble', 'granite', 'concrete', 'cement', 'vinyl', 'linoleum',
    'carpet', 'carpeted', 'asphalt', 'brick', 'paved', 'unpaved', 'earthen',
    'dirt', 'gravel', 'bare', 'painted', 'polished', 'textured', 'rough',
    'smooth', 'worn', 'dirty', 'wet', 'dry', 'indoor', 'outdoor', 'interior',
    'exterior', 'industrial', 'warehouse', 'factory',
})
BUILDING_MODIFIERS = FLOOR_MODIFIERS | frozenset({
    'plaster', 'plastered', 'drywall', 'gypsum', 'glass', 'metal',
    'corrugated', 'block', 'cinder', 'suspended',
    'white', 'gray', 'grey', 'black', 'brown', 'red', 'blue', 'beige', 'yellow',
})


def is_floor_name(label):
    if not isinstance(label, str) or len(label) > 120:
        return False
    name = ' '.join(label.casefold().replace('_', ' ').replace('-', ' ').split())
    if name in FLOOR_NAMES:
        return True
    words = name.split()
    # Only material/appearance/location modifiers preceding the surface noun
    # are allowed. Unknown or compound object names remain unclassified.
    for noun in (('floor',), ('ground',), ('floor', 'surface'),
                 ('floor', 'region'), ('ground', 'surface'),
                 ('ground', 'region'), ('road', 'surface')):
        modifiers = words[:-len(noun)]
        if (tuple(words[-len(noun):]) == noun and 1 <= len(modifiers) <= 3
                and all(word in FLOOR_MODIFIERS for word in modifiers)):
            return True
    return False


PROMPT = '''Inspect only the visible selected photograph pixels in each image. Gray is hidden background, not a physical material. These are two independent views of a candidate region; do not assume the region is an object. Name the actual selected region, not a nearby object excluded from it. Judge each image separately. Use building_surface for floors, walls, windows, columns, ceilings and ground including roads and paths. Use scene_context for vegetation. Use the exact role object and surface none for all equipment, appliances, furniture, vehicles, signs and tools. If uncertain use unclear. Never infer a whole object from a selected patch of floor beside it. Return ONLY JSON: {"views":[{"image_id":integer,"label":"short English name of selected region","role":"object|building_surface|scene_context|unclear","surface":"floor|wall|ceiling|ground|pillar|vegetation|none","confidence":"high|medium|low","reason":"one short sentence about selected visible pixels"}, ...]}. Include exactly the supplied image IDs. No old labels are provided.'''


def validate_response(raw, ids):
    from farm_runtime.quality.object_admission import _unique_json_fields
    result = json.loads(raw, object_pairs_hook=_unique_json_fields)
    if not isinstance(result, dict) or set(result) != {'views'}:
        raise ValueError('exact region-review response required')
    rows = result['views']
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError('one response per source view required')
    seen = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'image_id','label','role','surface','confidence','reason'}:
            raise ValueError('exact region-review fields required')
        if type(row['image_id']) is not int:
            raise ValueError('integer source image ID required')
        seen.append(row['image_id'])
        if row['role'] not in ('object','building_surface','scene_context','unclear') or row['surface'] not in ('floor','wall','ceiling','ground','pillar','vegetation','none') or row['confidence'] not in ('high','medium','low'):
            raise ValueError('invalid region-review enum')
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ('label','reason')):
            raise ValueError('nonempty region-review text required')
    if len(set(seen)) != len(seen) or sorted(seen) != sorted(ids):
        raise ValueError('source view IDs differ')
    return result


CONTEXT_NOUNS = {
    "ground": {"path", "sidewalk", "walkway", "trail", "road", "pavement", "asphalt",
               "driveway", "street", "alley", "avenue", "soil", "dirt", "gravel"},
    "pillar": {"pillar", "column", "post"},
    "vegetation": {"vegetation", "tree", "trees", "bush", "bushes", "hedge", "foliage", "grass", "lawn"},
    "wall": {"facade", "building", "window", "door"},
    "ceiling": {"roof"},
}


def context_kind(label):
    """Match head nouns with bounded modifiers, never embedded object names."""
    if not isinstance(label, str):
        return None
    words = label.lower().replace("-", " ").replace("_", " ").split()
    if not words:
        return None
    if words[-1] in ("surface", "region") and len(words) > 1:
        words.pop()
    modifiers = BUILDING_MODIFIERS | {"palm", "pine", "green", "support", "structural", "tree"}
    if len(words) <= 4 and all(w in modifiers for w in words[:-1]):
        for kind, terms in CONTEXT_NOUNS.items():
            if words[-1] in terms:
                return kind
    return None


def suspicious_region(obj):
    dims = (obj.get("observed_obb") or {}).get("dimensions_m", [])
    labels = [obj.get("label"), *obj.get("candidate_labels", [])]
    return (max(dims, default=0) > 4.5 or any(
        context_kind(label) or any(is_building_surface_name(label, kind)
                                   for kind in ("floor", "wall", "ceiling"))
        for label in labels))


def is_building_surface_name(label, surface):
    if context_kind(label) == surface:
        return True
    if surface in ('floor', 'ground'):
        return is_floor_name(label)
    if surface not in ('wall', 'ceiling') or not isinstance(label, str) or len(label) > 120:
        return False
    words = ' '.join(label.casefold().replace('_', ' ').replace('-', ' ').split()).split()
    for noun in ((surface,), (surface, 'surface'), (surface, 'region')):
        modifiers = words[:-len(noun)]
        if (tuple(words[-len(noun):]) == noun and len(modifiers) <= 3
                and all(word in BUILDING_MODIFIERS for word in modifiers)):
            return True
    return False


def confirmed_surface(views, response):
    if len(views) != 2 or len({v['physical_timestamp'] for v in views}) != 2:
        return None
    triggered = all(v.get('size_or_label_review') is True for v in views)
    if any(not np.isfinite(v['mask_fraction']) or not 0 < v['mask_fraction'] <= 1
           or (not triggered and v['mask_fraction'] < MINIMUM_IMAGE_FRACTION) for v in views):
        return None
    if response.get('validation_error') or not response.get('parsed'):
        return None
    try:
        parsed = validate_response(json.dumps(response['parsed']), [v['image_id'] for v in views])
    except (TypeError, ValueError, KeyError):
        return None
    if not all(v['role'] == ('scene_context' if v['surface'] == 'vegetation' else 'building_surface')
               and v['confidence'] == 'high'
               and is_building_surface_name(v['label'], v['surface'])
               for v in parsed['views']):
        return None
    kinds = {'floor' if v['surface'] in ('floor', 'ground') else v['surface']
             for v in parsed['views']}
    return kinds.pop() if len(kinds) == 1 else None


def route_floor(views, response):
    # Historical public name is retained for existing saved-response consumers.
    return confirmed_surface(views, response) is not None


def context_record(obj, surface):
    if surface not in ('floor', 'wall', 'ceiling', 'pillar', 'vegetation', 'ground'):
        raise ValueError('independently confirmed building surface required')
    return dict(object_id=obj['object_id'], role='scene_surface_hypothesis',
                label=f'{surface} region', caption=f'The selected region covers part of the {surface}.',
                physical_role_validated=False, prior_object_record=deepcopy(obj),
                native_gaussians=obj['native_gaussians'])


def observations(catalog, path):
    descriptor = catalog.get('confirmed_native_output') or catalog.get('source_native_output')
    native_path = resolve_catalog_file(descriptor, path)
    native = json.loads(native_path.read_text())
    input_path = resolve_catalog_file(native['input'], native_path)
    run, _, inputs = load_prepared(input_path)
    objects = {r['object_id']:r for r in inputs['objects']}
    frames = {r['image_id']:r for r in inputs['frames']}
    for obj in catalog['objects']:
        masks, sources = {}, {}
        for member in obj.get('object_family', {}).get('member_ids', [obj['object_id']]):
            for row in objects.get(member, {}).get('masks', []):
                fid = row['image_id']
                mask = load_mask_pair(checked_file(row['mask']), run.frame(fid).depth_size)[0]
                masks[fid] = mask if fid not in masks else masks[fid] | mask
                sources.setdefault(fid, []).append(row['mask'])
        by_time = {}
        for fid, mask in sorted(masks.items()):
            stamp = str(run.frame(fid).physical_timestamp)
            if mask.any() and (stamp not in by_time or mask.sum() > masks[by_time[stamp]].sum()):
                by_time[stamp] = fid
        chosen = sorted(by_time.values(), key=lambda fid:(-int(masks[fid].sum()), frames[fid]['name']))[:2]
        views = [dict(image_id=fid, physical_timestamp=str(run.frame(fid).physical_timestamp),
                      mask_fraction=float(masks[fid].mean()), source_name=frames[fid]['name'],
                      source=frames[fid]['source'], masks=sources[fid]) for fid in chosen]
        images = []
        triggered = suspicious_region(obj)
        if triggered:
            for view in views:
                view['size_or_label_review'] = True
        eligible = len(views) == 2 and (
            triggered or all(v['mask_fraction'] >= MINIMUM_IMAGE_FRACTION for v in views))
        if eligible:
            for fid in chosen:
                turns = frames[fid]['applied_quarter_turns']
                with Image.open(checked_file(frames[fid]['source'])) as photo:
                    rgb = Image.fromarray(rotate_image(np.asarray(photo.convert('RGB')), turns))
                mask = rotate_image(masks[fid], turns)
                isolated, _ = _isolated_selected_crop(rgb, mask, size=(768,768))
                images.append(isolated)
        yield obj, views, images, describe_file(input_path)


def partition(catalog, bank, routed):
    """Move complete record memberships to context, preserving every attribute."""
    ids = {o['object_id'] for o in catalog['objects']}
    if len(ids) != len(catalog['objects']) or not set(routed) <= ids:
        raise ValueError('unique catalog IDs and known routed IDs required')
    slots = {int(oid):i for i,oid in enumerate(bank['object_ids'])}
    for row in catalog['objects']:
        i=slots.get(row['object_id']);n=0 if i is None else int(bank['indptr'][i+1]-bank['indptr'][i])
        if n != row['native_gaussians']:
            raise ValueError('native membership differs from catalog')
    for oid,i in slots.items():
        if oid not in ids and bank['indptr'][i+1] != bank['indptr'][i]:
            raise ValueError('unlisted nonempty native owner')
    keep=np.ones(len(bank['indices']),bool)
    for oid in routed:
        if oid in slots:
            i=slots[oid];keep[int(bank['indptr'][i]):int(bank['indptr'][i+1])]=False
    return subset_bank(bank,keep), subset_bank(bank,~keep)


def export(catalog_path, model_path, output):
    started=time.monotonic();catalog_path=Path(catalog_path).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('new region-audit output required')
    catalog=json.loads(catalog_path.read_text())
    if catalog.get('closed_test_opened') is not False:
        raise ValueError('development catalog required')
    bp=resolve_catalog_file(catalog['native_mask_bank'],catalog_path)
    with np.load(bp,allow_pickle=False) as data:bank={k:data[k] for k in data.files}
    validate_instance_bank(bank,source_count=catalog['source_gaussian_count'])
    if set(bank)!={'object_ids','indptr','indices','confidence','timestamp_support'}:
        raise ValueError('unrecognized native bank columns')
    result=deepcopy(catalog);reviews=[];routed=[];reviewer=None;surfaces={}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.region-audit-',dir=output.parent) as tmp:
        stage=Path(tmp)/'result';stage.mkdir();(stage/'views').mkdir()
        requests = []
        for obj,views,images,source in observations(catalog,catalog_path):
            audit=dict(object_id=obj['object_id'],views=views,source_native_input=source,
                       selected_for_review=bool(images),routed_to_context=False)
            if images:
                for view,image in zip(views,images):
                    name=f"views/{obj['object_id']:06d}_{view['image_id']:06d}.jpg";image.save(stage/name,quality=94)
                    view['selected_photo']=dict(describe_file(stage/name),path=str(output/name))
                if reviewer is None:
                    from farm_runtime.semantic_refinement import LocalObjectReviewer
                    reviewer=LocalObjectReviewer(model_path)
                requests.append((audit, dict(prompt=PROMPT, images=images,
                                             image_ids=[v["image_id"] for v in views])))
            reviews.append(audit)
        batch = int(os.environ.get("FARM_VLM_BATCH_SIZE", "1"))
        if not 1 <= batch <= 8:
            raise ValueError("review batch must be in 1..8")
        for start in range(0, len(requests), batch):
            audits, group = zip(*requests[start:start + batch])
            answers = (reviewer.ask_many(group, validate_response, max_new_tokens=330)
                       if batch > 1 else [reviewer.ask(PROMPT, group[0]["images"],
                          group[0]["image_ids"], validate_response, max_new_tokens=330)])
            for audit, answer in zip(audits, answers, strict=True):
                kind = confirmed_surface(audit["views"], answer)
                audit.update(response=answer, routed_to_context=kind is not None)
                if kind:
                    routed.append(audit["object_id"])
                    surfaces[audit["object_id"]] = kind
        retained,context=partition(catalog,bank,routed)
        context_rows=[]
        for obj in result['objects']:
            if obj['object_id'] in routed:
                context_rows.append(context_record(obj, surfaces[obj['object_id']]))
            elif obj.get('alternative_scope'):
                obj['alternative_scope']['bank']=describe_file(resolve_catalog_file(obj['alternative_scope']['bank'],catalog_path))
        result['objects']=[o for o in result['objects'] if o['object_id'] not in routed]
        result['scene_context']=result.get('scene_context',[])+context_rows
        result['source_catalog']=describe_file(catalog_path)
        result['source_memberships_preserved_exactly']=bool(catalog.get('source_memberships_preserved_exactly')) and not routed
        result['native_bank_stage']='region_semantics'
        if result.get('raw_native_mask_bank'):
            result['raw_native_mask_bank']=describe_file(resolve_catalog_file(result['raw_native_mask_bank'],catalog_path))
        for name,data in [('object_masks.npz',retained),('context_masks.npz',context)]:np.savez_compressed(stage/name,**data)
        result['native_mask_bank']=dict(describe_file(stage/'object_masks.npz'),path='object_masks.npz')
        summary=dict(schema='farm.region-semantics-audit.v1',source_catalog=describe_file(catalog_path),
            source_bank=describe_file(bp),minimum_image_fraction=MINIMUM_IMAGE_FRACTION,model=str(model_path),
            model_config=describe_file(Path(model_path)/'config.json'),prompt=PROMPT,objects=reviews,
            reviewed_count=sum(r['selected_for_review'] for r in reviews),routed_object_ids=routed,
            context_records=context_rows,scene_specific_rules=False,ids_used_for_binding_only=True,
            original_memberships_preserved_across_banks=True,missing_objects_recovered=False,
            seconds=time.monotonic()-started)
        write_json(stage/'region_review.json',summary)
        result['region_semantics']=dict(review=dict(describe_file(stage/'region_review.json'),path=str(output/'region_review.json')),
            context_bank=dict(describe_file(stage/'context_masks.npz'),path=str(output/'context_masks.npz')),
            routed_object_ids=routed,source_points_deleted=False)
        if 'final_geometry' in result:result['prior_final_geometry']=result.pop('final_geometry')
        write_json(stage/'catalog.json',result)
        if output.exists():raise ValueError('region-audit output appeared during export')
        os.rename(stage,output)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);result=export(args.catalog,args.model,args.output)
    print(json.dumps({k:result[k] for k in ('reviewed_count','routed_object_ids','seconds')}),flush=True)
    return 0
