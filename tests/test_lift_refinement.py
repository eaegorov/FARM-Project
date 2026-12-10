from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.farm_shaper_bridge import gaussian_lift as lift
from tools.farm_shaper_bridge import lift_refinement
from tools.farm_shaper_bridge.common import UNKNOWN_ID
from tools.farm_shaper_bridge.lift_refinement import (
    apply_provisional_geometry_gate,
    refine_connected_claims,
)


def _config() -> dict:
    return {
        "refinement": {
            "enabled": True,
            "minimum_positive_timestamps": 1,
            "maximum_negative_timestamps": 0,
            "minimum_timestamp_margin": 1,
            "minimum_positive_weight": 0.1,
            "minimum_global_purity": 0.7,
            "minimum_visible_share": 0.1,
            "minimum_core_neighbors": 2,
            "maximum_growth_steps": 2,
            "minimum_connection_radius_m": 0.016,
            "maximum_connection_radius_m": 0.016,
            "connection_radius_multiplier": 1.0,
            "maximum_growth_ratio": 2.0,
            "score_log_weight": 0.08,
            "minimum_winner_margin": 0.2,
            "minimum_winner_ratio": 1.1,
        },
        "build": {
            "minimum_object_gaussians": 2,
            "maximum_object_fraction": 0.8,
        },
    }


def _evidence(object_id: int = 1):
    return SimpleNamespace(
        indices=np.arange(5, dtype=np.int64),
        positive_weight=np.ones(5, dtype=np.float32),
        negative_weight=np.zeros(5, dtype=np.float32),
        visible_weight=np.ones(5, dtype=np.float32),
        positive_timestamps=np.ones(5, dtype=np.uint16),
        negative_timestamps=np.zeros(5, dtype=np.uint16),
        build_timestamp_count=4,
        obj=SimpleNamespace(object_id=object_id, category="fixture"),
    )


def _run_refinement(labels: np.ndarray, *, blocked=()):
    means = np.asarray([
        [0.000, 0, 0],
        [0.010, 0, 0],
        [0.014, 0, 0],
        [0.025, 0, 0],
        [0.200, 0, 0],
    ], dtype=np.float32)
    confidence = np.where(labels >= 0, 0.9, 0).astype(np.float32)
    support = np.where(labels >= 0, 2, 0).astype(np.uint16)
    return refine_connected_claims(
        means,
        np.full(5, 0.001, dtype=np.float32),
        {1: _evidence()},
        labels.copy(),
        confidence,
        support,
        np.asarray(blocked, dtype=np.int64),
        _config(),
    )


def test_refinement_grows_two_hops_but_not_a_disconnected_island() -> None:
    labels, confidence, support, audit = _run_refinement(
        np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32)
    )
    assert labels.tolist() == [1, 1, 1, 1, UNKNOWN_ID]
    assert confidence[2] > 0 and confidence[3] > 0 and confidence[4] == 0
    assert support.tolist() == [2, 2, 1, 1, 0]
    assert audit["added"] == 2
    assert audit["objects_grown"] == 1
    assert audit["heldout_masks_opened"] is False
    assert audit["strong_labels_overwritten"] == 0
    assert audit["objects"][0]["maximum_growth_step"] == 2


def test_refinement_never_promotes_a_strong_unresolved_conflict() -> None:
    labels, _, _, audit = _run_refinement(
        np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32),
        blocked=[2],
    )
    assert labels[2] == UNKNOWN_ID
    assert labels[3] == UNKNOWN_ID
    assert audit["blocked_strong_conflicts"] == 1


def test_refinement_never_overwrites_another_object() -> None:
    labels, _, _, audit = _run_refinement(
        np.asarray([1, 1, 2, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32)
    )
    assert labels[2] == 2
    assert labels[3] == UNKNOWN_ID
    assert audit["strong_labels_overwritten"] == 0


def test_refinement_rejects_negative_or_low_purity_growth() -> None:
    evidence = _evidence()
    evidence.negative_timestamps[2] = 1
    evidence.negative_weight[3] = 2.0
    labels = np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32)
    means = np.asarray([[0, 0, 0], [.01, 0, 0], [.014, 0, 0], [.015, 0, 0], [.2, 0, 0]])
    refined, _, _, audit = refine_connected_claims(
        means,
        np.full(5, .001),
        {1: evidence},
        labels,
        np.asarray([.9, .9, 0, 0, 0], dtype=np.float32),
        np.asarray([2, 2, 0, 0, 0], dtype=np.uint16),
        np.zeros(0, dtype=np.int64),
        _config(),
    )
    assert refined.tolist() == [1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID]
    assert audit["eligible"] == 1  # only the distant row survives evidence gates
    assert audit["added"] == 0


def test_geometry_gate_runs_after_growth_and_zeros_rejected_rows() -> None:
    labels = np.asarray([1, 1, 1, 2, UNKNOWN_ID], dtype=np.int32)
    confidence = np.asarray([.9, .8, .7, .6, 0], dtype=np.float32)
    support = np.asarray([2, 2, 1, 1, 0], dtype=np.uint16)
    rows = [
        {"object_id": 1, "seed_gaussians": 2},
        {"object_id": 2, "seed_gaussians": 1},
    ]
    labels, confidence, support, audit = apply_provisional_geometry_gate(
        labels, confidence, support, rows, len(labels), _config()
    )
    assert labels.tolist() == [1, 1, 1, UNKNOWN_ID, UNKNOWN_ID]
    assert confidence[3] == 0 and support[3] == 0
    assert rows[0]["geometry_gate"] == "PASS"
    assert rows[1]["geometry_gate"] == "REJECT"
    assert audit["rejected_object_ids"] == [2]


def test_refinement_is_deterministic_in_source_row_order() -> None:
    initial = np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32)
    first = _run_refinement(initial)
    second = _run_refinement(initial)
    for left, right in zip(first[:3], second[:3], strict=True):
        assert np.array_equal(left, right)
    assert first[3] == second[3]


def test_growth_does_not_reintroduce_rejected_build_visible_share():
    item = _evidence()
    item.visible_weight[2:] = 5.0  # Share 0.2: passes weak 0.1, fails build 0.3.
    labels = np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], dtype=np.int32)
    means = np.asarray([[0, 0, 0], [.01, 0, 0], [.014, 0, 0], [.015, 0, 0], [.2, 0, 0]])
    config = _config()
    config["build"]["minimum_visible_share"] = 0.3
    result, _, _, audit = refine_connected_claims(
        means, np.full(5, .001), {1: item}, labels.copy(),
        np.where(labels >= 0, .9, 0).astype(np.float32),
        np.where(labels >= 0, 2, 0).astype(np.uint16),
        np.zeros(0, np.int64), config,
    )
    np.testing.assert_array_equal(result, labels)
    assert audit["eligible"] == 0

def _remote_policy():
    return dict(enabled=True, neighbors=16, minimum_dominant_fraction=0.6,
                maximum_component_fraction=0.05, maximum_removed_fraction=0.15,
                minimum_relative_separation=0.25)


def _remote_fixture():
    x, y = np.meshgrid(np.arange(10) * .01, np.arange(10) * .01)
    core = np.column_stack([x.ravel(), y.ravel(), np.zeros(100)])
    def island(x, count):
        return np.column_stack([x + np.arange(count) * .005,
                                np.zeros(count), np.zeros(count)])
    # A nearby part and a substantial remote part must remain.
    points = np.concatenate([core, island(.25, 5), island(2, 4), island(4, 10)])
    connection = dict(connection_radius_multiplier=2.,
                      minimum_connection_radius_m=.025,
                      maximum_connection_radius_m=.06)
    return points, np.full(len(points), .012), connection


def test_remote_components_preserve_nearby_and_substantial_separate_parts():
    from tools.farm_shaper_bridge.lift_refinement import remote_component_mask
    points, radii, connection = _remote_fixture()
    removed, audit = remote_component_mask(points, radii, connection, _remote_policy())
    assert np.flatnonzero(removed).tolist() == list(range(105, 109))
    assert audit["removed"] == 4
    assert audit["reason"] == "remote_small_components"


def test_remote_components_abstain_when_fragmented_or_over_budget():
    from tools.farm_shaper_bridge.lift_refinement import remote_component_mask
    points, radii, connection = _remote_fixture()
    policy = _remote_policy()
    policy["maximum_removed_fraction"] = .02
    removed, audit = remote_component_mask(points, radii, connection, policy)
    assert not removed.any()
    assert audit["reason"] == "removal_budget_exceeded"
    separated = np.column_stack([np.arange(50), np.zeros(50), np.zeros(50)])
    removed, audit = remote_component_mask(separated, np.full(50, .01), connection, _remote_policy())
    assert not removed.any()
    assert audit["reason"] == "no_dominant_surface"


def test_remote_components_are_rotation_translation_and_scale_equivariant():
    from tools.farm_shaper_bridge.lift_refinement import remote_component_mask
    points, radii, connection = _remote_fixture()
    expected, _ = remote_component_mask(points, radii, connection, _remote_policy())
    angle = .71
    rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = (points @ rot.T) * 17 + [23, -61, 14]
    connection = {k: v * 17 if k.endswith("_m") else v for k, v in connection.items()}
    actual, _ = remote_component_mask(moved, radii * 17, connection, _remote_policy())
    np.testing.assert_array_equal(actual, expected)


def test_remote_component_removal_clears_evidence_without_reassigning_other_objects():
    points, radii, connection = _remote_fixture()
    n = len(points)
    item = SimpleNamespace(
        indices=np.arange(n), positive_weight=np.ones(n), negative_weight=np.zeros(n),
        visible_weight=np.ones(n), positive_timestamps=np.full(n, 2, np.uint16),
        negative_timestamps=np.zeros(n, np.uint16), build_timestamp_count=3,
    )
    config = _config()
    config["refinement"].update(connection, remote_components=_remote_policy())
    labels = np.full(n, 41, np.int32)
    labels[-1] = 73
    conf = np.full(n, .9, np.float32)
    support = np.full(n, 2, np.uint16)
    result, conf, support, audit = refine_connected_claims(
        points, radii, {41: item}, labels, conf, support,
        np.array([], np.int64), config,
    )
    assert result[-1] == 73
    assert np.flatnonzero(result == UNKNOWN_ID).tolist() == list(range(105, 109))
    assert not conf[105:109].any() and not support[105:109].any()
    assert audit["objects"][0]["remote_components"]["removed"] == 4
    assert audit["strong_labels_overwritten"] == 0


def test_remote_component_disabled_preserves_membership_exactly():
    points, radii, connection = _remote_fixture()
    n = len(points)
    item = SimpleNamespace(
        indices=np.arange(n), positive_weight=np.ones(n), negative_weight=np.zeros(n),
        visible_weight=np.ones(n), positive_timestamps=np.full(n, 2, np.uint16),
        negative_timestamps=np.zeros(n, np.uint16), build_timestamp_count=3,
    )
    initial = np.full(n, 41, np.int32)
    config = _config()
    config["refinement"].update(connection)
    result, conf, support, audit = refine_connected_claims(
        points, radii, {41: item}, initial.copy(), np.full(n, .9),
        np.full(n, 2, np.uint16), np.array([], np.int64), config,
    )
    np.testing.assert_array_equal(result, initial)
    assert "remote_components" not in audit["objects"][0]


def _native_conflict_case(
    *,
    bridges=((.020, 0, 0), (.020, .001, 0)),
    leaves=((.044, .0005, 0),),
    competing_bridges=(0, 1),
    competing_weight=.02,
):
    """Use the production policy, including its seed and object-size gates."""
    config, _ = lift.load_config(
        Path(__file__).resolve().parents[1] / "configs/quality/native_rendered_v1.json"
    )
    count = 1400  # The unchanged 5% object cap allows at most 70 owned rows.
    means = np.full((count, 3), 9., dtype=np.float64)
    core_a = np.arange(64, dtype=np.int64)
    core_b = np.arange(64, 128, dtype=np.int64)
    bridge_indices = np.arange(128, 128 + len(bridges), dtype=np.int64)
    leaf_indices = np.arange(128 + len(bridges), 128 + len(bridges) + len(leaves))
    means[core_a] = np.column_stack([
        np.zeros(64), np.arange(64) * .00001, np.zeros(64),
    ])
    means[core_b] = np.column_stack([
        np.full(64, .020), -.020 + np.arange(64) * .00001, np.zeros(64),
    ])
    means[bridge_indices] = np.asarray(bridges).reshape(-1, 3)
    means[leaf_indices] = np.asarray(leaves).reshape(-1, 3)
    radii = np.full(count, .001)

    def evidence(object_id, core, extra, weak_weight):
        indices = np.r_[core, extra].astype(np.int64)
        strong = np.isin(indices, core)
        weight = np.where(strong, 1., weak_weight).astype(np.float32)
        return lift.ObjectEvidence(
            obj=SimpleNamespace(object_id=object_id, category="synthetic"),
            indices=indices, radius_m=radii[indices], build_timestamp_count=3,
            positive_weight=weight, negative_weight=np.zeros(len(indices), np.float32),
            visible_weight=weight.copy(),
            positive_timestamps=np.where(strong, 2, 1).astype(np.uint16),
            negative_timestamps=np.zeros(len(indices), np.uint16),
        )

    items = {
        1: evidence(1, core_a, np.r_[bridge_indices, leaf_indices], .02),
        2: evidence(2, core_b, bridge_indices[list(competing_bridges)], competing_weight),
    }
    owner, confidence, support, rows, _, blocked = lift.make_claims(items, count, config)
    assert blocked.size == 0
    assert [row["seed_gate"] for row in rows] == ["PASS", "PASS"]
    return SimpleNamespace(
        config=config, means=means, radii=radii, evidence=items,
        owner=owner, confidence=confidence, support=support,
        rows=rows, blocked=blocked, cores=np.r_[core_a, core_b],
        bridges=bridge_indices, leaves=leaf_indices,
    )


def _refine_native_case(case):
    return refine_connected_claims(
        case.means, case.radii, case.evidence, case.owner.copy(),
        case.confidence.copy(), case.support.copy(), case.blocked, case.config,
    )


@pytest.mark.parametrize("competing_weight, bridge_owner", [(.02, UNKNOWN_ID), (100., 2)])
def test_native_policy_prunes_descendant_of_ambiguous_or_foreign_bridges(
    competing_weight, bridge_owner,
):
    case = _native_conflict_case(competing_weight=competing_weight)
    owner, confidence, support, audit = _refine_native_case(case)
    np.testing.assert_array_equal(owner[case.bridges], bridge_owner)
    np.testing.assert_array_equal(owner[case.leaves], UNKNOWN_ID)
    np.testing.assert_array_equal(confidence[case.leaves], 0)
    np.testing.assert_array_equal(support[case.leaves], 0)
    np.testing.assert_array_equal(owner[case.cores], case.owner[case.cores])
    np.testing.assert_array_equal(confidence[case.cores], case.confidence[case.cores])
    np.testing.assert_array_equal(support[case.cores], case.support[case.cores])
    assert audit["post_conflict_rechecked_objects"] == 1
    assert audit["post_conflict_pruned_gaussians"] == 1
    assert audit["objects"][0]["post_conflict_pruned_gaussians"] == 1
    assert audit["objects"][0]["connected_proposals"] == 3
    assert audit["objects"][0]["maximum_growth_step"] == 2
    assert audit["objects"][0]["added_gaussians"] == 0
    owner, _, _, geometry = apply_provisional_geometry_gate(
        owner, confidence, support, case.rows, len(owner), case.config,
    )
    assert geometry["rejected_object_ids"] == []
    np.testing.assert_array_equal(owner[case.cores], case.owner[case.cores])


def test_conflict_replay_requires_both_configured_neighbors():
    case = _native_conflict_case(competing_bridges=(0,))
    owner, _, _, audit = _refine_native_case(case)
    assert owner[case.bridges[0]] == UNKNOWN_ID
    assert owner[case.bridges[1]] == 1
    assert owner[case.leaves[0]] == UNKNOWN_ID
    # One surviving bridge gives a path, but the policy requires two neighbors.
    assert np.linalg.norm(case.means[case.bridges[1]] - case.means[case.leaves[0]]) < .025
    assert audit["post_conflict_pruned_gaussians"] == 1
    assert audit["added"] == 1


def test_conflict_replay_preserves_descendant_with_alternate_winning_anchors():
    case = _native_conflict_case(
        bridges=((.020, 0, 0), (.020, .001, 0), (.020, .002, 0), (.020, .003, 0)),
        leaves=((.044, .0015, 0),),
    )
    owner, _, _, audit = _refine_native_case(case)
    np.testing.assert_array_equal(owner[case.bridges[:2]], UNKNOWN_ID)
    np.testing.assert_array_equal(owner[case.bridges[2:]], 1)
    np.testing.assert_array_equal(owner[case.leaves], 1)
    assert audit["post_conflict_rechecked_objects"] == 1
    assert audit["post_conflict_pruned_gaussians"] == 0
    assert audit["added"] == 3


def test_conflict_replay_uses_adaptive_radius_above_25mm():
    case = _native_conflict_case()
    case.radii[:] = .012
    owner, _, _, audit = _refine_native_case(case)
    np.testing.assert_array_equal(owner[case.bridges], UNKNOWN_ID)
    np.testing.assert_array_equal(owner[case.leaves], 1)
    distance = np.linalg.norm(case.means[case.cores[:64]] - case.means[case.leaves[0]], axis=1)
    assert distance.min() > case.config["refinement"]["minimum_connection_radius_m"]
    assert distance.max() < 2 * (.012 + .012)
    assert audit["post_conflict_rechecked_objects"] == 1
    assert audit["post_conflict_pruned_gaussians"] == 0


def test_conflict_replay_does_not_bootstrap_a_disconnected_winner_cycle():
    case = _native_conflict_case(
        leaves=((.044, .0005, 0), (.0441, .0005, 0), (.0442, .0005, 0)),
    )
    owner, confidence, support, audit = _refine_native_case(case)
    # All three leaves have two same-owner peers, but none reaches an original core.
    np.testing.assert_array_equal(owner[case.leaves], UNKNOWN_ID)
    np.testing.assert_array_equal(confidence[case.leaves], 0)
    np.testing.assert_array_equal(support[case.leaves], 0)
    assert audit["post_conflict_pruned_gaussians"] == 3
    assert audit["added"] == 0


def test_refinement_does_not_grow_without_an_owned_core():
    case = _native_conflict_case()
    missing_core = case.owner == 1
    case.owner[missing_core] = UNKNOWN_ID
    case.confidence[missing_core] = 0
    case.support[missing_core] = 0
    owner, _, _, audit = _refine_native_case(case)
    assert not np.any(owner == 1)
    np.testing.assert_array_equal(owner[case.leaves], UNKNOWN_ID)
    assert audit["objects"][0]["connected_proposals"] == 0


def _extra_hop_case():
    return _native_conflict_case(
        bridges=((.015, 0, 0), (.015, .001, 0), (.024, 0, 0), (.024, .001, 0)),
        leaves=((.038, 0, 0), (.038, .001, 0), (.048, .0005, 0)),
        competing_bridges=(2, 3),
    )


def test_conflict_replay_does_not_allow_an_extra_growth_hop():
    case = _extra_hop_case()
    owner, _, _, audit = _refine_native_case(case)
    np.testing.assert_array_equal(owner[case.bridges[:2]], 1)
    np.testing.assert_array_equal(owner[case.bridges[2:]], UNKNOWN_ID)
    np.testing.assert_array_equal(owner[case.leaves], [1, 1, UNKNOWN_ID])
    # The last leaf could be reached via the retained .038m pair only on hop 3.
    assert audit["post_conflict_pruned_gaussians"] == 1
    assert audit["added"] == 4


def test_uncontested_growth_keeps_exact_values_without_extra_trees(monkeypatch):
    trees = []
    actual_tree = lift_refinement.cKDTree

    def counted_tree(*args, **kwargs):
        trees.append(len(args[0]))
        return actual_tree(*args, **kwargs)

    monkeypatch.setattr(lift_refinement, "cKDTree", counted_tree)
    initial = np.asarray([1, 1, UNKNOWN_ID, UNKNOWN_ID, UNKNOWN_ID], np.int32)
    owner, confidence, support, audit = _run_refinement(initial)
    np.testing.assert_array_equal(owner, [1, 1, 1, 1, UNKNOWN_ID])
    np.testing.assert_array_equal(confidence, np.array([.9, .9, .775, .775, 0], np.float32))
    np.testing.assert_array_equal(support, [2, 2, 1, 1, 0])
    assert trees == [2, 3]
    assert audit["post_conflict_rechecked_objects"] == 0
    assert audit["post_conflict_pruned_gaussians"] == 0


def test_objects_with_no_winning_proposals_do_not_build_replay_trees(monkeypatch):
    case = _native_conflict_case(leaves=())
    trees = []
    actual_tree = lift_refinement.cKDTree

    def counted_tree(*args, **kwargs):
        trees.append(len(args[0]))
        return actual_tree(*args, **kwargs)

    monkeypatch.setattr(lift_refinement, "cKDTree", counted_tree)
    owner, _, _, audit = _refine_native_case(case)
    np.testing.assert_array_equal(owner[case.bridges], UNKNOWN_ID)
    assert trees == [64, 64]
    assert audit["post_conflict_rechecked_objects"] == 0
    assert audit["post_conflict_pruned_gaussians"] == 0


def test_conflict_pruning_is_deterministic_from_the_same_original_cores():
    case = _extra_hop_case()
    first = _refine_native_case(case)
    second = _refine_native_case(case)
    for left, right in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(left, right)
    assert first[3] == second[3]


def test_winners_are_idempotent_under_replay_with_fixed_original_cores():
    case = _extra_hop_case()
    owner, _, _, _ = _refine_native_case(case)
    item = case.evidence[1]
    original_cores = np.flatnonzero(case.owner[item.indices] == 1)
    winners = np.flatnonzero(
        (case.owner[item.indices] == UNKNOWN_ID) & (owner[item.indices] == 1)
    )
    purity = item.positive_weight / np.maximum(
        item.positive_weight + item.negative_weight, item.positive_weight + 1e-8,
    )
    first = lift_refinement._connected_growth(
        case.means, case.radii, item, original_cores, winners, purity, case.config["refinement"],
    )
    second = lift_refinement._connected_growth(
        case.means, case.radii, item, original_cores, first[0], purity, case.config["refinement"],
    )
    np.testing.assert_array_equal(np.sort(first[0]), np.sort(winners))
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)
