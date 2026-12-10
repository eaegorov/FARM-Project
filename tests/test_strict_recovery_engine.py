from copy import deepcopy
from dataclasses import FrozenInstanceError
import numpy as np
import pytest
from farm_runtime.quality.strict_recovery_engine import (
    POLICY,
    strict_raw_eligibility,
    select_scene_recovery,
)


def fixture(n=3, m=16):
    angles = np.arange(m) * 2 * np.pi / max(m, 1)
    trace = {
        "source_rows": np.arange(1000, 1000 + n, dtype=np.int64),
        "xyz_m": np.zeros((n, 3)),
        "radius_m": np.full(n, 0.01),
        "opacity": np.ones(n),
        "baseline_rows": np.arange(m, dtype=np.int64),
        "baseline_xyz_m": np.column_stack(
            (0.008 * np.cos(angles), 0.008 * np.sin(angles), np.zeros(m))
        ),
        "baseline_radius_m": np.full(m, 0.01),
    }
    for i in [1, 2]:
        trace[f"view{i}_contributions"] = np.tile([1.0, 0.0, 1.0], (n, 1))
        trace[f"view{i}_mean_inside_raw"] = np.ones(n, bool)
        trace[f"view{i}_depth_gate"] = np.zeros(n, bool)
    frames = [
        {"image_id": 1, "timestamp": "10", "camera_center": [-1.0, 0.0, -1.0]},
        {"image_id": 2, "timestamp": "20", "camera_center": [1.0, 0.0, -1.0]},
    ]
    config = {
        "candidate": {"maximum_radius_m": 0.3, "minimum_opacity": 0.005},
        "refinement": {
            "minimum_core_neighbors": 2,
            "minimum_connection_radius_m": 0.025,
            "maximum_connection_radius_m": 0.12,
            "connection_radius_multiplier": 2.0,
            "maximum_growth_ratio": 1.0,
        },
        "build": {
            "minimum_positive_weight": 0.012,
            "minimum_negative_weight": 0.01,
            "minimum_per_timestamp_purity": 0.55,
            "maximum_object_fraction": 0.05,
        },
        "split": {
            "build_minimum_baseline_m": 0.04,
            "build_minimum_angular_span_degrees": 6.0,
        },
    }
    return (trace, frames, config, np.arange(m, dtype=np.int64))


NAMESPACE = "a" * 64


def catalog_for(counts):
    return {
        "source_gaussian_count": 2000,
        "object_id_namespace": {"geometry": {"sha256": NAMESPACE}},
        "objects": [
            {
                "object_id": oid,
                "native_gaussians": count,
                "label": "object",
                "source_group": {"id": oid, "namespace_sha256": NAMESPACE},
            }
            for oid, count in counts.items()
        ],
    }


def one_scene(t, f, c, p):
    baseline = {
        "source_rows": t["baseline_rows"],
        "xyz_m": t["baseline_xyz_m"],
        "radius_m": t["baseline_radius_m"],
    }
    return select_scene_recovery(
        {7: t}, {7: f}, {7: baseline}, c, p, catalog_for({7: len(t["baseline_rows"])})
    )


def select_strict_recovery(t, f, c, p):
    return one_scene(t, f, c, p)["proposals"][7]


def selected(f):
    return select_strict_recovery(*f)["source_rows"]


def test_policy_is_frozen_and_positive_control_has_two_supported_views():
    f = fixture()
    result = select_strict_recovery(*f)
    assert result["source_rows"].tolist() == [1000, 1001, 1002]
    assert result["confidence"].dtype == np.float32
    assert (
        result["timestamp_support"].dtype == np.uint16
        and (result["timestamp_support"] == 2).all()
    )
    assert all(
        (
            v["strong_positive_rows_rejected_by_old_depth_gate"] == 3
            for v in strict_raw_eligibility(*f)["audit"]["frames"]
        )
    )
    with pytest.raises(FrozenInstanceError):
        POLICY.minimum_global_purity = 0.5


def test_protected_unknown_rule_never_restores_cleanup_or_reassigns():
    t, f, c, p = fixture()
    p = np.r_[p, 1000, 1002]
    assert selected((t, f, c, p)).tolist() == [1001]


@pytest.mark.parametrize("field,value", [("radius_m", 0.30001), ("opacity", 0.00499)])
def test_actual_source_eligibility(field, value):
    t, f, c, p = fixture()
    t[field][1] = value
    assert selected((t, f, c, p)).tolist() == [1000, 1002]


def test_perview_mean_mask_required_for_each_counted_timestamp():
    t, f, c, p = fixture()
    t["view2_mean_inside_raw"][0] = False
    assert selected((t, f, c, p)).tolist() == [1001, 1002]


def test_perview_positive_weight_and_visibility_are_not_weak_one_view_growth():
    t, f, c, p = fixture()
    t["view1_contributions"][0] = [0.011999, 0, 0.011999]
    t["view1_contributions"][1] = [0.95, 0, 1.000001]
    assert selected((t, f, c, p)).tolist() == [1002]


def test_perview_purity_boundary_and_global_purity_boundary():
    t, f, c, p = fixture()
    t["view1_contributions"][:] = [0.95, 0.05, 1.0]
    t["view2_contributions"][:] = [100, 0, 100]
    assert len(selected((t, f, c, p))) == 3
    t["view1_contributions"][0] = [0.94999, 0.05001, 1.0]
    assert selected((t, f, c, p)).tolist() == [1001, 1002]
    t, f, c, p = fixture()
    t["view1_contributions"][:] = [0.98, 0.02, 1.0]
    t["view2_contributions"][:] = [0.98, 0.02, 1.0]
    assert len(selected((t, f, c, p))) == 3
    t["view1_contributions"][0] = [0.97999, 0.02001, 1.0]
    assert selected((t, f, c, p)).tolist() == [1001, 1002]


def test_any_strong_background_view_rejects_even_if_global_purity_passes():
    t, f, c, p = fixture()
    f.append({"image_id": 3, "timestamp": "30", "camera_center": [0, 0, -1]})
    t["view3_contributions"] = np.tile([0.0, 0.01, 0.01], (3, 1))
    t["view3_mean_inside_raw"] = np.zeros(3, bool)
    t["view3_depth_gate"] = np.ones(3, bool)
    assert not len(selected((t, f, c, p)))


def test_native_background_contradiction_is_not_weakened_by_positive_purity_threshold():
    t, f, c, p = fixture()
    f.append({"image_id": 3, "timestamp": "30", "camera_center": [0, 0, -1]})
    t["view3_contributions"] = np.tile([0.002, 0.02, 0.022], (3, 1))
    t["view3_mean_inside_raw"] = np.ones(3, bool)
    t["view3_depth_gate"] = np.zeros(3, bool)
    result = select_strict_recovery(t, f, c, p)
    assert not len(result["source_rows"])
    raw = strict_raw_eligibility(t, f, c, p)
    assert raw["audit"]["strong_background_purity"] == 0.55
    assert raw["audit"]["frames"][2]["strong_background_rows"] == 3


def test_conflicted_claim_from_unpublished_hypothesis_remains_protected():
    t, f, c, p = fixture()
    complete_quarantine = np.r_[p, 1000]
    assert selected((t, f, c, complete_quarantine)).tolist() == [1001, 1002]


def test_same_physical_timestamp_does_not_count_as_two_votes():
    t, f, c, p = fixture()
    f[1]["timestamp"] = f[0]["timestamp"]
    assert not len(selected((t, f, c, p)))


def test_camera_baseline_and_perpoint_view_angle_both_required():
    t, f, c, p = fixture()
    f[1]["camera_center"] = [-0.999, 0, -1]
    assert not len(selected((t, f, c, p)))
    t, f, c, p = fixture()
    t["xyz_m"][:, 2] = 1000
    t["baseline_xyz_m"][:, 2] = 1000
    assert not len(selected((t, f, c, p)))


def test_direct_spatial_baseline_requires_two_neighbors_and_no_new_point_chain():
    t, f, c, p = fixture(m=1)
    assert not len(selected((t, f, c, p)))
    t, f, c, p = fixture()
    t["xyz_m"][0] = [0.2, 0, 0]
    assert selected((t, f, c, p)).tolist() == [1001, 1002]


def test_rank_and_budget_are_stable_under_candidate_permutation():
    t, f, c, p = fixture(n=40)
    snapshot = {k: v.tobytes() for k, v in t.items()}
    first = select_strict_recovery(t, f, c, p)
    assert first["source_rows"].tolist() == list(range(1000, 1016))
    for k, v in t.items():
        assert v.tobytes() == snapshot[k]
    order = np.arange(40)[::-1]
    permuted = {
        k: v[order] if not k.startswith("baseline_") else v.copy() for k, v in t.items()
    }
    assert np.array_equal(first["source_rows"], selected((permuted, f, c, p)))


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "nonfinite",
        "negative",
        "boolean_float",
        "bad_timestamp",
        "growth_over_one",
    ],
)
def test_malformed_trace_fails_closed(change):
    t, f, c, p = fixture()
    if change == "duplicate":
        t["source_rows"][1] = t["source_rows"][0]
    elif change == "nonfinite":
        t["xyz_m"][0, 0] = np.nan
    elif change == "negative":
        t["view1_contributions"][0, 1] = -1
    elif change == "boolean_float":
        t["view1_mean_inside_raw"] = np.ones(3, float)
    elif change == "bad_timestamp":
        f[0]["timestamp"] = None
    elif change == "growth_over_one":
        c["refinement"]["maximum_growth_ratio"] = 1.1
    with pytest.raises(ValueError):
        select_strict_recovery(t, f, c, p)


def baseline(trace):
    return {
        "source_rows": trace["baseline_rows"],
        "xyz_m": trace["baseline_xyz_m"],
        "radius_m": trace["baseline_radius_m"],
    }


def test_global_conflicts_use_all_eligible_rows_before_budget():
    a, f, c, p = fixture(n=2)
    b = deepcopy(a)
    a["source_rows"] = np.array([1001, 1002])
    b["source_rows"] = np.array([1000, 1001])
    b["baseline_rows"] += 100
    p = np.r_[p, b["baseline_rows"]]
    c["refinement"]["maximum_growth_ratio"] = 1 / 16
    for view in (1, 2):
        a[f"view{view}_contributions"][:] = [[10, 0, 10], [1, 0, 1]]
        b[f"view{view}_contributions"][:] = [[10, 0, 10], [1, 0, 1]]
    result = select_scene_recovery(
        {7: a, 9: b},
        {7: f, 9: f},
        {7: baseline(a), 9: baseline(b)},
        c,
        p,
        catalog_for({7: 16, 9: 16}),
    )
    assert result["conflicting_source_rows"].tolist() == [1001]
    assert result["proposals"][7]["source_rows"].tolist() == [1002]
    assert result["proposals"][9]["source_rows"].tolist() == [1000]
    assert result["proposals"][7]["eligible_source_rows"].tolist() == [1001, 1002]


def test_unpublished_hypothesis_without_anchors_still_vetoes_final_claim():
    a, f, c, p = fixture(n=1)
    b = deepcopy(a)
    b["baseline_rows"] = np.empty(0, np.int64)
    b["baseline_xyz_m"] = np.empty((0, 3))
    b["baseline_radius_m"] = np.empty(0)
    result = select_scene_recovery(
        {7: a, 99: b}, {7: f, 99: f}, {7: baseline(a)}, c, p, catalog_for({7: 16})
    )
    assert result["raw_eligibility"][99]["eligible_source_rows"].tolist() == [1000]
    assert result["conflicting_source_rows"].tolist() == [1000]
    assert not len(result["proposals"][7]["source_rows"])


def test_same_family_shares_one_best_complete_proof_without_self_conflict():
    a, f, c, p = fixture(n=1)
    b = deepcopy(a)
    for view in (1, 2):
        b[f"view{view}_contributions"][:] = [10, 0, 10]
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery(
        {7: a, 9: b}, {7: f, 9: f}, {7: baseline(a)}, c, p, catalog
    )
    proposal = result["proposals"][7]
    assert not len(result["conflicting_source_rows"])
    assert proposal["source_rows"].tolist() == [1000]
    assert proposal["raw_hypothesis"].tolist() == [9] and proposal[
        "timestamp_support"
    ].tolist() == [2]


def test_same_family_does_not_pool_separate_weak_single_timestamp_evidence():
    a, f, c, p = fixture(n=1)
    b = deepcopy(a)
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery(
        {7: a, 9: b}, {7: f[:1], 9: f[1:]}, {7: baseline(a)}, c, p, catalog
    )
    assert not len(result["proposals"][7]["source_rows"])


def test_total_object_limit_caps_additions_and_preserves_existing_overcap_baseline():
    t, f, c, p = fixture(n=40)
    c["build"]["maximum_object_fraction"] = 0.01
    result = select_strict_recovery(t, f, c, p)
    assert (
        len(result["source_rows"]) == 4
        and result["audit"]["total_object_limit_rows"] == 20
    )
    c["build"]["maximum_object_fraction"] = 0.005
    result = select_strict_recovery(t, f, c, p)
    assert (
        not len(result["source_rows"])
        and result["audit"]["baseline_already_over_object_limit"]
    )
    assert len(t["baseline_rows"]) == 16


def test_overcap_competitor_still_conflicts_before_its_zero_budget():
    a, f, c, p = fixture(n=1, m=3)
    b, _, _, _ = fixture(n=1, m=16)
    b["baseline_rows"] += 100
    p = np.r_[p, b["baseline_rows"]]
    c["build"]["maximum_object_fraction"] = 0.005
    result = select_scene_recovery(
        {7: a, 9: b},
        {7: f, 9: f},
        {7: baseline(a), 9: baseline(b)},
        c,
        p,
        catalog_for({7: 3, 9: 16}),
    )
    assert result["conflicting_source_rows"].tolist() == [1000]
    assert not len(result["proposals"][7]["source_rows"]) and not len(
        result["proposals"][9]["source_rows"]
    )


@pytest.mark.parametrize("malformation", ["namespace", "overlap", "family_shape"])
def test_malformed_family_lineage_fails_closed(malformation):
    t, f, c, p = fixture(n=1)
    catalog = catalog_for({7: 16})
    if malformation == "namespace":
        catalog["objects"][0]["source_group"]["namespace_sha256"] = "b" * 64
    elif malformation == "family_shape":
        catalog["objects"][0]["object_family"] = "not a mapping"
    else:
        catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
        catalog["objects"].append(catalog_for({9: 0})["objects"][0])
    with pytest.raises(ValueError):
        select_scene_recovery({7: t}, {7: f}, {7: baseline(t)}, c, p, catalog)


def test_completely_empty_scene_and_no_eligible_rows_are_valid_noops():
    t, f, c, p = fixture(n=0, m=0)
    result = select_scene_recovery({}, {}, {}, c, p, catalog_for({}))
    assert not result["proposals"] and result["audit"]["selected_rows"] == 0
    t, f, c, p = fixture(n=2)
    for view in (1, 2):
        t[f"view{view}_contributions"][:] = 0
    assert not len(select_strict_recovery(t, f, c, p)["source_rows"])


def test_native_pool_out_of_source_range_rejected_even_if_ineligible():
    t, f, c, p = fixture(n=1)
    t["source_rows"][0] = 2001
    for view in (1, 2):
        t[f"view{view}_contributions"][:] = 0
    with pytest.raises(ValueError):
        one_scene(t, f, c, p)


def test_same_family_background_overrides_another_members_complete_positive_proof():
    positive, frames, config, protected = fixture(n=1)
    negative = deepcopy(positive)
    negative["view1_contributions"][:] = [0.0, 0.02, 0.02]
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery(
        {7: positive, 9: negative},
        {7: frames, 9: frames[:1]},
        {7: baseline(positive)},
        config,
        protected,
        catalog,
    )
    assert result["raw_eligibility"][7]["eligible_source_rows"].tolist() == [1000]
    assert result["raw_eligibility"][9]["strong_background_source_rows"].tolist() == [1000]
    assert not len(result["proposals"][7]["source_rows"])
    assert result["proposals"][7]["audit"][
        "same_family_strong_background_vetoed_source_rows"
    ] == [1000]
    assert result["audit"]["same_family_strong_background_vetoed_claims"] == 1


def test_unrelated_family_background_does_not_veto_positive_object():
    positive, frames, config, protected = fixture(n=1)
    negative = deepcopy(positive)
    negative["view1_contributions"][:] = [0.0, 0.02, 0.02]
    result = select_scene_recovery(
        {7: positive, 9: negative},
        {7: frames, 9: frames[:1]},
        {7: baseline(positive)},
        config,
        protected,
        catalog_for({7: 16}),
    )
    assert result["proposals"][7]["source_rows"].tolist() == [1000]
    assert result["audit"]["same_family_strong_background_vetoed_claims"] == 0


def test_same_family_unknown_or_below_threshold_background_is_not_a_veto():
    positive, frames, config, protected = fixture(n=2)
    weak = deepcopy(positive)
    weak["view1_contributions"][:] = [[0.0, 0.0, 0.0], [0.0, 0.009, 0.009]]
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery(
        {7: positive, 9: weak},
        {7: frames, 9: frames[:1]},
        {7: baseline(positive)},
        config,
        protected,
        catalog,
    )
    assert result["proposals"][7]["source_rows"].tolist() == [1000, 1001]
    assert not len(result["raw_eligibility"][9]["strong_background_source_rows"])


def test_family_member_domain_missing_row_abstains_before_background():
    positive, frames, config, protected = fixture(n=2)
    partial, _, _, _ = fixture(n=1)
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery({7:positive, 9:partial}, {7:frames, 9:frames},
        {7:baseline(positive)},config,protected,catalog)
    assert result["proposals"][7]["source_rows"].tolist() == [1000]
    assert result["proposals"][7]["audit"]["family_candidate_domain_coverage_rejected_source_rows"] == [1001]


def test_family_member_without_observations_does_not_create_coverage_requirement():
    positive, frames, config, protected = fixture(n=2)
    empty, _, _, _ = fixture(n=0)
    catalog = catalog_for({7: 16})
    catalog["objects"][0]["object_family"] = {"member_ids": [7, 9]}
    result = select_scene_recovery({7:positive, 9:empty}, {7:frames, 9:[]},
        {7:baseline(positive)},config,protected,catalog)
    assert result["proposals"][7]["source_rows"].tolist() == [1000,1001]
