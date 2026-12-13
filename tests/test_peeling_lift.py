"""Peeling must fail closed on flat extents, aliases and unverified metric scale."""

import numpy as np
import pytest
from tools.farm_shaper_bridge.peeling_lift import (
    frozen_hull, inside_hull, independent_support, unknown_hull_candidates, retain_negative_veto,
)


def cube():
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (2, 3)], float)


def test_frozen_hull_excludes_wall_floor_and_corner_outside_actual_volume():
    planes = frozen_hull(cube())
    queries = np.array([[0, 0, 2.5], [0, 0, 3.01], [0, 1.01, 2.5]])
    assert inside_hull(queries, planes).tolist() == [True, False, False]
    tetrahedron = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    assert not inside_hull(np.array([[.9, .9, .9]]), frozen_hull(tetrahedron))[0]


def test_flat_poster_does_not_invent_depth_or_fall_back_to_box():
    flat = cube()[:4].copy()
    flat[:, 2] = 2
    assert frozen_hull(flat) is None
    assert not inside_hull(np.array([[0, 0, 2.01]]), None).any()


def test_virtual_views_and_two_captures_without_parallax_do_not_qualify():
    points = np.array([[0, 0, 2.0]])
    positive = np.ones((2, 1), bool)
    centres = np.array([[-.2, 0, 0], [.2, 0, 0]])
    assert not independent_support(points, positive, ['100', '100'], centres).any()
    assert independent_support(points, positive, ['100', '200'], centres).all()
    assert not independent_support(points, positive, ['100', '200'], centres * .01).any()
    positive[1] = False
    assert not independent_support(points, positive, ['100', '200'], centres).any()


def test_uncalibrated_scene_does_not_use_a_nominal_four_centimetre_baseline():
    points = np.array([[0, 0, 100.]])
    positive = np.ones((2, 1), bool)
    centres = np.array([[0, 0, 0], [.05, 0, 0]])
    assert not independent_support(points, positive, ['100', '200'], centres).any()
    assert independent_support(points, positive, ['100', '200'], centres,
                               metric_scale_verified=True).all()


@pytest.mark.parametrize('core', [np.zeros((3, 2)), np.full((4, 3), np.nan)])
def test_bad_core_is_rejected(core):
    with pytest.raises(ValueError, match='finite Nx3'):
        frozen_hull(core)


def test_unknown_conflict_and_foreign_owner_inside_hull_are_never_proposed():
    points = np.array([[0, 0, 2.5], [.1, 0, 2.5], [.2, 0, 2.5], [0, 0, 4.]])
    owners = np.array([-1, -1, 7, -1], np.int32)
    candidates, reason = unknown_hull_candidates(points, owners, cube(), np.array([1]))
    assert reason == 'frozen_hull'
    assert candidates.tolist() == [0]


@pytest.mark.parametrize('offset', [0., 1e6])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_indexed_peeling_candidates_equal_exhaustive_with_boundaries_and_blocked_rows(offset, dtype):
    from tools.farm_shaper_bridge.lift_candidates import CandidateSpatialIndex
    rng = np.random.default_rng(20261211)
    core = cube() + offset
    points = np.r_[rng.uniform([-3, -3, 0], [3, 3, 5], (10000, 3)) + offset, core].astype(dtype)
    owner = rng.choice([-1, 7], len(points), p=[.9, .1]).astype(np.int32)
    blocked = np.array([3, 10, 500, len(points)-1], np.int64)
    index = CandidateSpatialIndex(points)
    for envelope in (None, cube() * [1.2, 1.2, 1.] + offset):
        expected, reason = unknown_hull_candidates(points, owner, core, blocked, envelope_points=envelope)
        actual, indexed_reason = unknown_hull_candidates(points, owner, core, blocked,
            envelope_points=envelope, spatial_index=index)
        assert indexed_reason == reason
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='same immutable'):
        unknown_hull_candidates(points.copy(), owner, core, blocked, spatial_index=index)


def test_indexed_candidate_budget_is_not_truncated_or_bypassed():
    from tools.farm_shaper_bridge.lift_candidates import CandidateSpatialIndex
    points = np.tile([[0., 0, 2.5]], (65537, 1))
    owner = np.full(len(points), -1, np.int32)
    for index in (None, CandidateSpatialIndex(points)):
        rows, reason = unknown_hull_candidates(points, owner, cube(), np.zeros(0, np.int64), spatial_index=index)
        assert not len(rows) and reason == 'candidate_budget_exceeded'


def test_second_pass_cannot_forget_a_strong_negative_from_the_first_pass():
    first = retain_negative_veto(np.zeros(2, bool), np.array([True, False]))
    second = retain_negative_veto(first, np.zeros(2, bool))
    assert second.tolist() == [True, False]
    assert first.tolist() == [True, False]


def test_strong_votes_keep_native_purity_rule_and_never_erase_a_prior_veto():
    from tools.farm_shaper_bridge.gaussian_lift import strong_timestamp_votes
    policy = dict(minimum_positive_weight=.012, minimum_negative_weight=.01,
                  minimum_per_timestamp_purity=.55)
    p, n = strong_timestamp_votes(np.array([1., .05, .45, .451]),
                                 np.array([.05, 1., .55, .549]), policy)
    assert p.tolist() == [True, False, False, False]
    assert n.tolist() == [False, True, True, False]
    # A virtual pass with stronger P cannot retroactively cancel observed N.
    _, first = strong_timestamp_votes(np.array([.05]), np.array([1.]), policy)
    _, second = strong_timestamp_votes(np.array([1.]), np.array([.05]), policy)
    assert retain_negative_veto(first, second).tolist() == [True]
    # Two aliases of the same capture contribute maxima, never independent votes.
    _, alias_negative = strong_timestamp_votes(np.array([[.3], [.1]]).max(0),
        np.array([[.01], [.4]]).max(0), policy)
    assert alias_negative.tolist() == [True]


def test_shared_timestamp_vote_definition_is_exactly_the_original_source_predicate():
    from tools.farm_shaper_bridge.gaussian_lift import strong_timestamp_votes
    rng = np.random.default_rng(20261211)
    p, n = rng.uniform(0, .05, (2, 10000)).astype(np.float32)
    policy = dict(minimum_positive_weight=.012, minimum_negative_weight=.01,
                  minimum_per_timestamp_purity=.55)
    actual = strong_timestamp_votes(p, n, policy)
    expected = ((p >= .012) & (p / np.maximum(p+n, p+1e-8) >= .55),
                (n >= .01) & (n / np.maximum(p+n, n+1e-8) >= .55))
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_observed_envelope_can_recover_extent_missing_from_core_but_flat_core_abstains():
    core = cube() * [0.5, 0.5, 1]
    points = np.array([[.8, 0, 2.5], [0, 0, 3.1], [.8, 0, 2.5]])
    owner = np.array([-1, -1, 7])
    blocked = np.array([], np.int64)
    assert unknown_hull_candidates(points, owner, core, blocked)[0].size == 0
    got, _ = unknown_hull_candidates(points, owner, core, blocked, envelope_points=cube())
    assert got.tolist() == [0]
    flat = core.copy()
    flat[:, 2] = 2
    got, reason = unknown_hull_candidates(points, owner, flat, blocked, envelope_points=cube())
    assert not len(got) and reason == 'no_volumetric_strong_core'


def test_peeling_proposals_merge_simultaneously_and_competitors_abstain(monkeypatch):
    from tools.farm_shaper_bridge import peeling_lift as module
    from types import SimpleNamespace
    owner = np.array([-1, -1, -1, 9], np.int32)
    calls = []
    def propose(gs, run, split, item, original_owner, config, **kwargs):
        np.testing.assert_array_equal(original_owner, owner)
        unique = item.obj.object_id - 4
        calls.append(unique)
        return dict(indices=np.array([unique, 2]), confidence=np.array([.9, .8]),
                    support=np.array([2, 3])), dict(added=2)
    monkeypatch.setattr(module, 'peel_object', propose)
    evidence = {oid: SimpleNamespace(obj=SimpleNamespace(object_id=oid),
        indices=np.array([oid - 4, 2], np.int64),
        negative_timestamps=np.zeros(2, np.uint16)) for oid in (4, 5)}
    new, confidence, support, report = module.apply_peeling(None, None, None,
        evidence, owner, np.zeros(4), np.zeros(4),
        dict(peeling=dict(enabled=True, passes=1, envelope_policy='strong_core')),
        blocked_indices=np.array([], np.int64))
    assert calls == [0, 1] and new.tolist() == [4, 5, -1, 9]
    assert owner.tolist() == [-1, -1, -1, 9]
    assert support.tolist() == [2, 2, 0, 0]
    assert report['conflict_rows'] == 1


def test_capture_coverage_does_not_spend_every_slot_on_nearby_early_poses():
    from tools.farm_shaper_bridge.peeling_lift import coverage_captures
    from types import SimpleNamespace
    angles = np.deg2rad([0, 1, 2, 3, 90, 180])
    frames=[]
    for angle in angles:
        pose=np.eye(4)
        pose[:3,3]=[np.cos(angle),np.sin(angle),0]
        frames.append(SimpleNamespace(T_world_cam=pose))
    run=SimpleNamespace(frame=lambda i:frames[i])
    captures={str(100*(i+1)):[i,i] for i in range(len(angles))}
    selected=coverage_captures(captures,run,np.zeros(3))
    assert len(selected)==4 and selected==coverage_captures(dict(reversed(list(captures.items()))),run,np.zeros(3))
    assert {'100','500','600'} <= set(selected)
    assert set(selected)<=captures.keys()


def test_virtual_evidence_sink_contains_only_uncontested_merged_original_rows(monkeypatch):
    from tools.farm_shaper_bridge import peeling_lift as module
    from tools.farm_shaper_bridge.gaussian_lift import ObjectEvidence
    from types import SimpleNamespace
    evidence = {oid: SimpleNamespace(obj=SimpleNamespace(object_id=oid),
        indices=np.array([oid - 4, 2], np.int64),
        negative_timestamps=np.zeros(2, np.uint16),
        build_timestamp_count=3) for oid in (4, 5)}
    def propose(gs, run, split, item, owner, config, **kwargs):
        unique = item.obj.object_id - 4
        return dict(indices=np.array([unique, 2]), confidence=np.array([.9, .8]),
            support=np.array([2, 3]), evidence=dict(positive_weight=np.array([1., 2.], np.float32),
                negative_weight=np.array([0., .1], np.float32), visible_weight=np.array([1., 3.], np.float32),
                positive_timestamps=np.array([2, 3], np.uint16), negative_timestamps=np.zeros(2, np.uint16))), {}
    monkeypatch.setattr(module, 'peel_object', propose)
    sink = {}
    owner, _, _, _ = module.apply_peeling(SimpleNamespace(radius_m=np.full(4, .01)), None, None,
        evidence, np.full(4, -1), np.zeros(4), np.zeros(4),
        dict(peeling=dict(enabled=True, passes=1, envelope_policy='strong_core')),
        blocked_indices=np.zeros(0, np.int64), evidence_sink=sink)
    for oid in (4, 5):
        assert isinstance(sink[oid], ObjectEvidence)
        assert sink[oid].indices.tolist() == [oid - 4]
        assert sink[oid].positive_weight.tolist() == [1.]
        assert sink[oid].positive_timestamps.tolist() == [2]
        assert sink[oid].build_timestamp_count == 3
    assert owner.tolist() == [4, 5, -1, -1]


def _source_record(oid, indices, negative):
    from tools.farm_shaper_bridge.gaussian_lift import ObjectEvidence
    from types import SimpleNamespace
    count = len(indices)
    return ObjectEvidence(SimpleNamespace(object_id=oid), np.asarray(indices, np.int64),
        np.full(count, .01, np.float32), 3, np.zeros(count, np.float32),
        np.zeros(count, np.float32), np.zeros(count, np.float32),
        np.zeros(count, np.uint16), np.asarray(negative, np.uint16),
        np.zeros(count, np.uint32))


def test_missing_source_negative_is_measured_before_peeling_ownership(monkeypatch):
    from tools.farm_shaper_bridge import peeling_lift as module
    from types import SimpleNamespace
    source = _source_record(4, [4, 8], [0, 1])
    original = source.negative_timestamps.copy()
    proof = _source_record(4, [5, 9], [1, 0])
    calls = []

    def measure(gs, run, split, evidence, missing, config):
        calls.append(missing[4].tolist())
        assert evidence[4] is source
        return {4: proof}

    def propose(*args, **kwargs):
        return dict(indices=np.array([4, 5, 8, 9], np.int64),
            confidence=np.full(4, .9, np.float32), support=np.full(4, 2, np.uint16),
            evidence=dict(positive_weight=np.ones(4, np.float32),
                negative_weight=np.zeros(4, np.float32), visible_weight=np.ones(4, np.float32),
                positive_timestamps=np.full(4, 2, np.uint16),
                negative_timestamps=np.zeros(4, np.uint16))), {}

    monkeypatch.setattr(module, '_measure_missing_source', measure)
    monkeypatch.setattr(module, 'peel_object', propose)
    virtual_sink, source_sink = {}, {}
    original_owner = np.full(10, -1, np.int32)
    owner, _, _, report = module.apply_peeling(
        SimpleNamespace(radius_m=np.full(10, .01)), None, None, {4: source},
        original_owner, np.zeros(10), np.zeros(10),
        dict(peeling=dict(enabled=True, passes=1, envelope_policy='strong_core')),
        blocked_indices=np.empty(0, np.int64), evidence_sink=virtual_sink,
        source_evidence_sink=source_sink)
    assert calls == [[5, 9]]
    assert np.flatnonzero(owner == 4).tolist() == [4, 9]
    assert np.all(original_owner == -1)
    np.testing.assert_array_equal(source.negative_timestamps, original)
    assert virtual_sink[4].indices.tolist() == [4, 9]
    assert source_sink[4] is proof
    guard = report['objects'][0]['source_negative_guard']
    assert guard['backfilled_source_rows'] == 2
    assert guard['strong_negative_vetoed_rows'] == 2
    assert guard['unknown_source_rows_accepted'] == 0


@pytest.mark.parametrize('bad', ['wrong_domain', 'overflow_dtype'])
def test_source_backfill_cannot_leave_an_unknown_domain_or_wrap_counts(monkeypatch, bad):
    from tools.farm_shaper_bridge import peeling_lift as module
    source = _source_record(4, [4], [0])
    proof = _source_record(4, [9] if bad == 'wrong_domain' else [5], [1])
    if bad == 'overflow_dtype':
        proof.negative_timestamps = np.array([65536], np.uint64)
    monkeypatch.setattr(module, '_measure_missing_source', lambda *args: {4: proof})
    with pytest.raises(ValueError, match='source backfill|source negative counts'):
        module._source_negative_guards(None, None, None, {4: source},
            [(4, dict(indices=np.array([5], np.int64)))], {}, {})


def test_complete_source_domain_never_requests_another_render(monkeypatch):
    from tools.farm_shaper_bridge import peeling_lift as module
    def fail(*args):
        pytest.fail('complete source evidence must not be rerendered')
    monkeypatch.setattr(module, '_measure_missing_source', fail)
    source = _source_record(4, [4, 8], [0, 1])
    guards, _ = module._source_negative_guards(None, None, None, {4: source},
        [(4, dict(indices=np.array([4, 8], np.int64)))], {}, {})
    assert guards[4].tolist() == [True, False]


def test_source_backfill_preserves_full_mask_context_and_capture_count(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace
    from tools.farm_shaper_bridge import peeling_lift as module
    from tools.farm_shaper_bridge import gaussian_lift as lift

    @dataclass(frozen=True)
    class Run:
        objects: tuple

    first, second = (_source_record(oid, [oid], [0]) for oid in (4, 5))
    for source in (first, second):
        source.obj.observations = (SimpleNamespace(image_id=0),)
    run = Run((first.obj, second.obj))
    calls = []
    def masks(actual_run, frame, observations, config):
        assert actual_run is run and set(observations) == {4, 5}
        calls.append('all_masks')
        return {4: 'first', 5: 'second'}, 'visible', 'mask_audit', 'depth_audit'
    def accumulate(gs, variant, split, measured, config, *, view_mask_loader):
        assert variant.objects == (first.obj,)
        assert set(measured) == {4, 5}
        decoded, visible, _, _ = view_mask_loader(variant,
            SimpleNamespace(image_id=0), {4: first.obj.observations}, config)
        assert decoded == {4: 'first'} and visible == 'visible'
        measured[4].negative_timestamps[:] = 1
    monkeypatch.setattr(lift, '_load_view_masks', masks)
    monkeypatch.setattr(lift, 'accumulate_build_evidence', accumulate)
    measured = module._measure_missing_source(SimpleNamespace(radius_m=np.ones(10)),
        run, {}, {4: first, 5: second}, {4: np.array([9], np.int64)}, {})
    assert calls == ['all_masks']
    assert measured[4].indices.tolist() == [9]
    assert measured[4].negative_timestamps.tolist() == [1]
    assert measured[4].build_timestamp_count == first.build_timestamp_count == 3
    assert measured[4].depth_gate_rejected_views.dtype == np.uint32
    assert not len(measured[5].indices)
    assert first.indices.tolist() == [4] and first.negative_timestamps.tolist() == [0]
