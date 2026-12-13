"""Source corroboration must not erase negatives or borrow virtual positives."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from farm_runtime.quality import native_observations
from farm_runtime.quality.source_core_confirmation import (
    extend_source_cores,
    parallax_certificate,
    verify_source_reobservation,
)
from farm_runtime.quality.surface_confirmation import confirm
from farm_runtime.quality_baseline import describe_file


def cameras(angles):
    return {str(i): [np.array([np.sin(np.radians(a)), 0., np.cos(np.radians(a))])]
            for i, a in enumerate(angles)}


@pytest.mark.parametrize('angles,count,expected', [
    ([0, 2, 4, 30], 4, True), ([0, 2, 4, 30], 3, False),
    ([0, 10], 2, True), ([0, 2], 2, False),
])
def test_positive_count_proves_parallax_only_if_every_possible_subset_has_it(angles, count, expected):
    assert bool(parallax_certificate(np.zeros(3), cameras(angles), set(), 0, count)) == expected


def test_original_zero_P_identifies_two_fresh_physical_directions():
    centres = cameras([0, 1, 0, 15])
    assert parallax_certificate(np.zeros(3), centres, {'0', '1'}, 0, 2)
    centres['3'] = centres['2']
    assert not parallax_certificate(np.zeros(3), centres, {'0', '1'}, 0, 2)


def test_extra_aliases_cannot_invent_fresh_positive_capture_count():
    centres = cameras([0, 20])
    centres['0'] *= 10
    assert not parallax_certificate(np.zeros(3), centres, {'0', '1'}, 1, 3)


def setup_case(monkeypatch, *, new_negative=1, point_negative=0, new_row=8):
    oid = 23
    obs = [SimpleNamespace(image_id=i) for i in range(4)]
    matrices = []
    for angle in [0, 1, 30, 40]:
        pose = np.eye(4)
        pose[:3, 3] = [np.sin(np.radians(angle)), 0., np.cos(np.radians(angle))]
        matrices.append(pose)
    frames = [SimpleNamespace(physical_timestamp=str(i), T_world_cam=m) for i, m in enumerate(matrices)]
    obj = SimpleNamespace(object_id=oid, observations=obs)
    old_obj = SimpleNamespace(object_id=oid, observations=obs[:2])
    run = SimpleNamespace(objects=[obj], frame=lambda i: frames[i], meters_per_scene_unit=1.)
    old_run = SimpleNamespace(objects=[old_obj], frame=lambda i: frames[i], meters_per_scene_unit=1.)

    def evidence(object_, row, p, n):
        return SimpleNamespace(obj=object_, indices=np.array([row], np.int64),
            positive_timestamps=np.array([p], np.uint16), negative_timestamps=np.array([n], np.uint16),
            positive_weight=np.array([3.], np.float32), negative_weight=np.array([1.], np.float32))

    old_ev, new_ev = {oid: evidence(old_obj, 8, 1, 1)}, {oid: evidence(obj, new_row, 3, new_negative)}
    monkeypatch.setattr(native_observations, 'load_evidence',
                        lambda descriptor, *a, **kw: (old_ev if descriptor == 'old' else new_ev, {}, {}))

    def bank(count):
        return dict(object_ids=np.array([oid], np.int32), indptr=np.array([0, count], np.int64),
            indices=np.arange(count, dtype=np.int64), confidence=np.full(count, .8, np.float32),
            timestamp_support=np.full(count, 2, np.uint16))

    actual, extended_bank = bank(8), bank(9)
    old_manifest = dict(split=dict(build_timestamps=['0', '1'],
        objects=[dict(object_id=oid, build_timestamps=['0', '1'])]))
    manifest = dict(split=dict(build_timestamps=['0', '1', '2', '3'],
        objects=[dict(object_id=oid, build_timestamps=['0', '1', '2', '3'])]),
        objects=[dict(object_id=oid, geometry=dict(rotation_world_from_box=np.eye(3)))])
    original = dict(input={}), old_run, old_manifest, dict(evidence='old'), actual
    extended = dict(input={}), run, manifest, dict(evidence='new'), extended_bank
    support = {str(oid) + '_' + k: np.array([v]) for k, v in dict(indices=8, positive=0,
        negative=point_negative, conflicted=0, new_positive=0, accepted=False).items()}
    config = dict(peeling=dict(enabled=True, background_plane_guard=True,
        envelope_policy='observed_surface', view_policy='angular_coverage'),
        build=dict(minimum_gaussian_timestamps=2, minimum_timestamp_margin=1, minimum_global_purity=.58))
    ply = SimpleNamespace(data={k: np.zeros(9, np.float32) for k in ['x', 'y', 'z']})
    return original, extended, actual, support, config, ply, old_ev, new_ev


def test_source_negative_history_loss_is_an_error(monkeypatch):
    args = setup_case(monkeypatch, new_negative=0)
    with pytest.raises(ValueError, match='negative history was lost'):
        extend_source_cores(*args[:6])


def test_point_negative_is_never_waived_by_source_footprint(monkeypatch):
    args = setup_case(monkeypatch, new_negative=0, point_negative=1)
    bank, rows = extend_source_cores(*args[:6])
    assert rows == []
    for key in args[2]:
        np.testing.assert_array_equal(bank[key], args[2][key])


def test_missing_original_source_domain_cannot_supply_positive_corroboration(monkeypatch):
    args = setup_case(monkeypatch, new_row=9)
    bank, rows = extend_source_cores(*args[:6])
    assert rows == []
    np.testing.assert_array_equal(bank['indices'], args[2]['indices'])


def test_virtual_peeling_is_not_source_positive_evidence(monkeypatch, tmp_path):
    args = setup_case(monkeypatch, new_negative=0)
    path = tmp_path / 'peeling.npz'
    np.savez_compressed(path, object_ids=np.array([23]), indptr=np.array([0, 1]), indices=np.array([8]))
    args[1][3]['peeling_evidence'] = describe_file(path)
    bank, rows = extend_source_cores(*args[:6])
    assert rows == []
    np.testing.assert_array_equal(bank['indices'], args[2]['indices'])


def test_unresolved_original_volume_abstains_and_keeps_source_N(monkeypatch):
    from farm_runtime.quality import source_core_confirmation as module
    args = setup_case(monkeypatch)
    old_n, new_n = args[6][23].negative_timestamps.copy(), args[7][23].negative_timestamps.copy()
    monkeypatch.setattr(module, 'frozen_source_models', lambda *a: (None, dict(reason='unresolved')))
    bank, rows = extend_source_cores(*args[:6])
    assert rows[0]['added'] == 0
    for key in args[2]:
        np.testing.assert_array_equal(bank[key], args[2][key])
    np.testing.assert_array_equal(args[6][23].negative_timestamps, old_n)
    np.testing.assert_array_equal(args[7][23].negative_timestamps, new_n)


def test_opt_in_rejects_weak_candidate_pool_before_reading_any_inputs(tmp_path):
    with pytest.raises(ValueError, match='extended-native'):
        confirm(None, None, None, tmp_path / 'out', source_core=True)


def test_source_reobservation_provenance_cannot_be_borrowed(tmp_path):
    path = tmp_path / 'validation.json'
    validation = dict(schema='farm.additional-surface-confirmation-diagnostic.v1',
        source_input=dict(sha256='original'), registered_extension=dict(sha256='extension'),
        acquisition_purpose='independent_source_reobservation', negative_observations_retained=True,
        minimum_source_parallax_degrees=6, manual_control_masks_consumed=False,
        original_masks_or_groups_changed=False, labels_used_for_identity=False, closed_test_opened=False)
    original_doc = dict(input=dict(sha256='original'))
    original = dict(frames=[0])
    for changed in [None, ('source_input', dict(sha256='another-run')),
                    ('registered_extension', dict(sha256='another-extension')),
                    ('acquisition_purpose', 'weak_surface_confirmation'),
                    ('negative_observations_retained', False), ('minimum_source_parallax_degrees', 4),
                    ('manual_control_masks_consumed', True), ('original_masks_or_groups_changed', True),
                    ('labels_used_for_identity', True), ('closed_test_opened', True)]:
        payload = dict(validation)
        if changed:
            payload[changed[0]] = changed[1]
        path.write_text(json.dumps(payload))
        extended = dict(frames=[0, 1], registered_extension=dict(sha256='extension'),
                        confirmation_validation=describe_file(path))
        if changed:
            with pytest.raises(ValueError, match='provenance changed'):
                verify_source_reobservation(original_doc, original, extended)
        else:
            verify_source_reobservation(original_doc, original, extended)
    with pytest.raises(ValueError, match='verified independent'):
        verify_source_reobservation(original_doc, original, dict(frames=[0, 1]))
    verify_source_reobservation(original_doc, original, dict(frames=[0]))
