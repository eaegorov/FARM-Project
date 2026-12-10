"""Unsafe optional proposals never replace current evidence or native authority."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from farm_runtime.quality import confirmation_views
from farm_runtime.quality import label_refinement_catalog
from farm_runtime.quality.label_refinement_catalog import (
    RefinementRejected, effective_native_path, export, rebase_banks,
)
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality.surface_confirmation import load_bank
from farm_runtime.quality_baseline import describe_file, write_json
from test_label_refinement import bank, profile_args


def fixture(root, *, proposed=None, current=None, changed=None):
    original = bank({1: list(range(12)), 2: list(range(20, 30))})
    current = deepcopy(original) if current is None else current
    proposed = bank({1: list(range(10)), 2: list(range(20, 30))}) if proposed is None else proposed
    changed = [1] if changed is None else changed
    fields = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.zeros(40, dtype=[(field, '<f4') for field in fields])
    data['x'] = np.arange(40) % 4
    data['y'] = np.arange(40) // 4 % 3
    data['z'] = np.arange(40) // 12
    data['rot_0'] = 1
    ply = root / 'scene.ply'
    header = ['ply', 'format binary_little_endian 1.0', 'element vertex 40', *['property float '+field for field in fields], 'end_header']
    ply.write_bytes(('\n'.join(header)+'\n').encode()+data.tobytes())
    geometry, config = root/'geometry.json', root/'config.json'
    write_json(geometry, {'groups': []})
    write_json(config, {'policy': 'unchanged'})
    source_input = root/'original_input.json'
    input_value = dict(schema='farm.native-observation-input.v1', closed_test_opened=False,
                       source_ply=describe_file(ply), meters_per_scene_unit=1.0,
                       source_geometry=describe_file(geometry))
    write_json(source_input, input_value)
    proposal_input = root/'proposed_input.json'
    write_json(proposal_input, dict(input_value, proposal_marker=True))
    natives = []
    for name, values, input_path in [('original', original, source_input), ('proposed', proposed, proposal_input)]:
        masks = root/(name+'_bank.npz')
        np.savez_compressed(masks, **values)
        report = root/(name+'_report.json')
        write_json(report, dict(mode='exclusions_on', bank=describe_file(masks), source_row_order_preserved=True))
        native = root/(name+'_native.json')
        write_json(native, dict(schema='farm.native-observation-pilot.v1', closed_test_opened=False,
                                input=describe_file(input_path), config=describe_file(config),
                                source_ply=describe_file(ply), reports=[describe_file(report)]))
        natives.append(native)
    current_path, catalog_bank = root/'current.npz', root/'catalog_bank.npz'
    np.savez_compressed(current_path, **current)
    np.savez_compressed(catalog_bank, **current)
    catalog = root/'catalog.json'
    objects = [dict(object_id=gid, label='unchanged category '+str(gid), native_gaussians=len(values),
                    observed_obb={'rotation_world_from_box': np.eye(3).tolist()},
                    quality={'flags': ['control'], 'physical_size_validated': False},
                    custom_attribute={'must': 'survive verbatim'}) for gid, values in {1:list(range(12)),2:list(range(20,30))}.items()]
    write_json(catalog, dict(schema='farm.quality-scene-catalog.v1', closed_test_opened=False,
                            objects=objects, source_ply=describe_file(ply), meters_per_scene_unit=1.0,
                            object_id_namespace={'geometry': describe_file(geometry)},
                            native_mask_bank=dict(describe_file(catalog_bank), path=catalog_bank.name),
                            source_native_output=describe_file(natives[0]), source_native_input=describe_file(source_input),
                            status='ORIGINAL_DEVELOPMENT', release_eligible=False))
    selection = root/'selection.json'
    write_json(selection, dict(schema='farm.label-refinement-selection.v1', closed_test_opened=False,
                              source_native=describe_file(natives[0]), source_catalog=describe_file(catalog),
                              source_current_bank=describe_file(current_path), input=describe_file(source_input),
                              config=describe_file(config), output_input=describe_file(proposal_input), changed_object_ids=changed))
    return dict(selection=selection, original=natives[0], proposed=natives[1], catalog=catalog,
                current=current_path, catalog_bank=catalog_bank, source_input=source_input,
                proposal_input=proposal_input, geometry=geometry, config=config, ply=ply, output=root/'export')


def read(path):
    return json.loads(path.read_text())


def rejected_fixture(root):
    case = fixture(root, proposed=bank({1:list(range(10)),2:list(range(20,29))}))
    export(case['selection'], case['proposed'], case['output'])
    return case


def test_accepted_candidate_keeps_previous_semantics_and_exact_native_bytes(tmp_path):
    case = fixture(tmp_path)
    export(case['selection'], case['proposed'], case['output'])
    result, manifest = read(case['output']/'catalog.json'), read(case['output']/'manifest.json')
    assert result['label_refinement_outcome'] == manifest['refinement_outcome'] == 'applied'
    assert (case['output']/'effective_native.json').read_bytes() == case['proposed'].read_bytes()
    assert result['source_native_input'] == read(case['selection'])['output_input']
    assert result['source_native_output'] == describe_file(case['output']/'effective_native.json')
    assert result['objects'][1] == read(case['catalog'])['objects'][1]
    assert result['objects'][0]['native_gaussians'] == 10
    old, new = load_bank(case['current']), load_bank(case['output']/'raw_object_masks.npz')
    for field in ['indices', 'confidence', 'timestamp_support']:
        np.testing.assert_array_equal(old[field][12:], new[field][10:])


def test_unrelated_change_is_typed_rejection_preserving_every_current_row_and_attribute(tmp_path):
    case = rejected_fixture(tmp_path)
    result, manifest = read(case['output']/'catalog.json'), read(case['output']/'manifest.json')
    assert result['objects'] == read(case['catalog'])['objects']
    assert result['status'] == 'ORIGINAL_DEVELOPMENT'
    assert manifest['changes'] == [] and manifest['refinement_outcome'] == 'rejected'
    assert manifest['refinement_rejection']['code'] == 'unrelated_native_change'
    assert manifest['refinement_rejection']['requested_object_ids'] == [1]
    assert manifest['refinement_rejection']['conflicting_object_ids'] == [2]
    assert manifest['refinement_rejection']['proposed_native'] == describe_file(case['proposed'])
    assert (case['output']/'raw_object_masks.npz').read_bytes() == case['current'].read_bytes()
    assert (case['output']/'object_masks.npz').read_bytes() == case['catalog_bank'].read_bytes()
    assert (case['output']/'effective_native.json').read_bytes() == case['original'].read_bytes()
    assert result['source_native_input'] == read(case['original'])['input']
    assert effective_native_path(case['proposed'], case['output']/'catalog.json') == case['output']/'effective_native.json'
    assert effective_native_path(case['output']/'effective_native.json', case['output']/'catalog.json') == case['output']/'effective_native.json'


def test_ownership_collision_remains_typed_and_incompatible_prior_current_is_hard_error(tmp_path):
    original = bank({1:list(range(12)),2:list(range(20,30))})
    current = bank({1:list(range(12)),2:[*range(20,30),34]})
    proposed = bank({1:[*range(10),34],2:list(range(20,30))})
    with pytest.raises(RefinementRejected) as caught:
        rebase_banks(original, current, proposed, [1])
    assert caught.value.code == 'ownership_collision'
    case = fixture(tmp_path, current=current, proposed=proposed)
    with pytest.raises(ValueError, match='reproduce native memberships'):
        export(case['selection'], case['proposed'], case['output'])
    assert not case['output'].exists()


@pytest.mark.parametrize('field',['source_input','proposal_input','config','catalog_bank','geometry','ply'])
def test_corrupt_source_is_hard_failure_before_optional_rejection(tmp_path, field):
    case = fixture(tmp_path, proposed=bank({1:list(range(10)),2:list(range(20,29))}))
    with case[field].open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError, match='hash mismatch'):
        export(case['selection'], case['proposed'], case['output'])
    assert not case['output'].exists()


@pytest.mark.parametrize('field',['input','config','source_ply'])
def test_matching_declared_sha_cannot_copy_missing_actual_revised_reference(tmp_path,field):
    case = fixture(tmp_path)
    revised = read(case['proposed'])
    revised[field]['path'] = str(tmp_path/'missing-actual-native-reference')
    write_json(case['proposed'],revised)
    with pytest.raises(FileNotFoundError):
        export(case['selection'],case['proposed'],case['output'])
    assert not case['output'].exists()


def test_cli_logs_typed_rejection_with_bounded_ids_and_effective_sha(tmp_path,capsys):
    case = fixture(tmp_path,proposed=bank({1:list(range(10)),2:list(range(20,29))}))
    label_refinement_catalog.main(['--selection',str(case['selection']),'--native',str(case['proposed']),
                                   '--output',str(case['output'])])
    output = json.loads(capsys.readouterr().out)
    assert output == dict(stage='label_catalog',refinement_outcome='rejected',
                         rejection_code='unrelated_native_change',conflicting_object_ids=[2],
                         conflicting_object_count=1,effective_native_sha256=describe_file(case['original'])['sha256'])
    assert str(tmp_path) not in json.dumps(output)


def test_family_contract_error_does_not_fall_back(tmp_path):
    case = fixture(tmp_path, proposed=bank({1:list(range(10)),2:list(range(20,29))}))
    catalog = read(case['catalog'])
    catalog['objects'][0]['object_family'] = {'member_ids':[1,2]}
    write_json(case['catalog'], catalog)
    selection = read(case['selection'])
    selection['source_catalog'] = describe_file(case['catalog'])
    write_json(case['selection'], selection)
    with pytest.raises(ValueError, match='catalog no longer matches|families cannot be retargeted'):
        export(case['selection'], case['proposed'], case['output'])
    assert not case['output'].exists()


@pytest.mark.parametrize('bad',['requested','selection','catalog','raw_bank','effective','current'])
def test_rejection_handoff_rejects_wrong_native_and_tampered_evidence(tmp_path,bad):
    case = rejected_fixture(tmp_path)
    output = case['output']
    requested = case['proposed']
    if bad == 'requested':
        requested = tmp_path/'foreign.json'
        requested.write_text('{}')
    elif bad == 'selection':
        with case['selection'].open('ab') as stream: stream.write(b' ')
    elif bad == 'catalog':
        catalog = read(output/'catalog.json')
        catalog['objects'][1]['label'] = 'tampered owner'
        write_json(output/'catalog.json', catalog)
    else:
        path = {'raw_bank':output/'raw_object_masks.npz','effective':output/'effective_native.json','current':case['current']}[bad]
        with path.open('ab') as stream: stream.write(b'corruption')
    with pytest.raises(ValueError):
        effective_native_path(requested, output/'catalog.json')


@pytest.mark.parametrize('phase,action',[('settings','prepare_settings'),('measure','measure'),('plan','plan_cameras'),
    ('prepare','prepare'),('register','register'),('segment','segment'),('match','match'),('lift','lift_extended'),('finish','finish')])
def test_every_legacy_sealed_profile_phase_resolves_before_action_or_metadata(tmp_path,monkeypatch,phase,action):
    case = rejected_fixture(tmp_path)
    seen = []
    def record(args):
        seen.append({'native':args.native,'metadata_native':describe_file(args.native)})
    monkeypatch.setattr(confirmation_views, action, record)
    confirmation_views.main([phase,'--native',str(case['proposed']),'--catalog',str(case['output']/'catalog.json'),
                             '--settings',str(tmp_path/'settings.json'),'--output',str(tmp_path/'confirmation')])
    assert seen == [{'native':case['output']/'effective_native.json','metadata_native':describe_file(case['output']/'effective_native.json')}]


def test_new_profile_declares_handoff_and_all_confirmation_argv_use_it(tmp_path):
    args = profile_args(tmp_path)
    args.label_refinement = True
    args.surface_confirmation = True
    plan = compile_plan(args)
    stages = {stage['id']:stage for stage in plan['pipeline']['stages']}
    effective = '${run_dir}/quality/label_refinement/catalog/effective_native.json'
    assert effective in stages['label_catalog']['outputs']
    for stage in stages.values():
        if stage['id'].startswith('confirmation_'):
            assert stage['command'][stage['command'].index('--native')+1] == effective
            assert effective in stage['inputs']
