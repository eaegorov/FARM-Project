"""Forward preparation reuse selects the same group/frame domain without mask copies."""
import json

import pytest

from farm_runtime.quality import native_observations as native
from farm_runtime.quality_baseline import describe_file


def prepared(tmp_path, monkeypatch):
    geometry = tmp_path / 'geometry.json'
    geometry.write_text('{}')
    path = tmp_path / 'prepared.json'
    config = dict(mask=dict(erosion_pixels=1))
    objects = [dict(object_id=oid, masks=[dict(image_id=i, mask=dict(path=f'original/{oid}-{i}.npz'))
                                        for i in ids]) for oid, ids in [(10, [0, 2]), (20, [1, 2])]]
    split = dict(build_timestamps=['1', '2', '3'], heldout_timestamps=['4'],
                 objects=[dict(object_id=o['object_id'], build_timestamps=[str(r['image_id']+1)
                           for r in o['masks']]) for o in objects])
    manifest = dict(source_geometry=describe_file(geometry),
        geometry_preparation=native.geometry_preparation_policy(config, [0, -1, 0]),
        capture_partition=dict(excluded_capture_ids=['000004']), objects=objects,
        frames=[dict(image_id=i, name=n, physical_timestamp_ns=i+1) for i, n in enumerate('abc')],
        split=split)
    path.write_text(json.dumps(manifest))

    def load(p):
        m = json.loads(p.read_text())
        return None, m['split'], m

    monkeypatch.setattr(native, 'load_prepared', load)
    return path, geometry, config, manifest


def test_group_subset_renumbers_frames_and_keeps_source_masks_and_holdout(tmp_path, monkeypatch):
    path, geometry, config, original = prepared(tmp_path, monkeypatch)
    before = path.read_bytes()
    output = tmp_path / 'selected'
    _, split, result = native.prepare_cached_geometry(path, geometry, config, output,
                            [0, -1, 0], [20], exclude_capture_ids=['000004'])
    assert [r['name'] for r in result['frames']] == ['b', 'c']
    assert [r['image_id'] for r in result['frames']] == [0, 1]
    assert [r['image_id'] for r in result['objects'][0]['masks']] == [0, 1]
    assert [r['mask'] for r in result['objects'][0]['masks']] == [
        r['mask'] for r in original['objects'][1]['masks']]
    assert split['build_timestamps'] == ['2', '3'] and split['heldout_timestamps'] == ['4']
    assert result['capture_partition'] == original['capture_partition']
    assert result['prepared_from'] == describe_file(path) and path.read_bytes() == before
    assert [p.name for p in output.iterdir()] == ['manifest.json']


def test_requested_group_order_is_preserved(tmp_path, monkeypatch):
    path, geometry, config, _ = prepared(tmp_path, monkeypatch)
    _, _, result = native.prepare_cached_geometry(path, geometry, config, tmp_path/'selected',
                            [0, -1, 0], [20, 10], exclude_capture_ids=['000004'])
    assert [r['object_id'] for r in result['objects']] == [20, 10]
    assert [r['object_id'] for r in result['split']['objects']] == [20, 10]


@pytest.mark.parametrize('change', ['geometry', 'config', 'gravity', 'holdout'])
def test_binding_drift_is_rejected_before_output(tmp_path, monkeypatch, change):
    path, geometry, config, _ = prepared(tmp_path, monkeypatch)
    up, excluded = [0, -1, 0], ['000004']
    if change == 'geometry':
        geometry.write_text('{"changed":true}')
    elif change == 'config':
        config['mask']['erosion_pixels'] = 2
    elif change == 'gravity':
        up = [0, 0, 1]
    else:
        excluded = []
    output = tmp_path / 'selected'
    with pytest.raises(ValueError, match='binding differs|partition differs'):
        native.prepare_cached_geometry(path, geometry, config, output, up, [10],
                                       exclude_capture_ids=excluded)
    assert not output.exists()


@pytest.mark.parametrize('groups', [[], [10, 10], [999]])
def test_unknown_or_duplicate_group_selection_is_rejected(tmp_path, monkeypatch, groups):
    path, geometry, config, _ = prepared(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='unique prepared object groups'):
        native.prepare_cached_geometry(path, geometry, config, tmp_path/'selected',
                            [0, -1, 0], groups, exclude_capture_ids=['000004'])
