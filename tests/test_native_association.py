"""Behavioral checks for view identity, unknown evidence and component conflicts."""

import copy
import numpy as np
import pytest
from farm_runtime.quality.native_association import associate


def case(size=4):
    nodes = [
        dict(id=i, frame=f"cam{i}", timestamp=f"t{i}", labels=["cabinet"])
        for i in range(size)
    ]
    groups = [
        dict(
            id=i,
            members=list(range(2 * i, min(2 * i + 2, size))),
            independent_timestamps=min(2, size - 2 * i),
            candidate_labels=["cabinet"],
        )
        for i in range((size + 1) // 2)
    ]
    matrix = np.full((size, size), 100.0)
    return (
        dict(nodes=nodes, groups=groups),
        dict(
            candidate_pairs=[dict(a=0, b=2, decision="unknown")], cannot_link_pairs=[]
        ),
        matrix.copy(),
        matrix.copy(),
        np.full(size, 100.0),
        [n["frame"] for n in nodes],
    )


def test_two_other_views_join_without_splitting_old_groups():
    g, e, s, v, c, n = case()
    groups, aliases, edges = associate(g, e, s, v, c, n)
    assert aliases[0] == aliases[1]
    assert groups[0]["members"] == [0, 1, 2, 3]
    assert edges[0]["support_timestamps"] == ["t1", "t3"]


def test_broad_shared_mask_is_not_an_identity_witness():
    g, e, s, v, c, n = case()
    for k in (1, 3):
        c[k] = 1000
        v[k, :] = 1000
        s[k, :] = 100
        s[k, k] = 1000
    groups, aliases, edges = associate(g, e, s, v, c, n)
    assert aliases[0] != aliases[1] and not edges


def test_continuous_surface_cannot_confirm_an_object_pair():
    g, e, s, v, c, n = case()
    for k in (1, 3):
        g["nodes"][k]["labels"] = ["ceiling"]
    assert not associate(g, e, s, v, c, n)[2]


def test_missing_detection_is_unknown_not_negative():
    g, e, s, v, c, n = case(5)
    s[4, :] = 0
    s[:, 4] = 0
    s[4, 4] = 100
    assert associate(g, e, s, v, c, n)[1][0] == associate(g, e, s, v, c, n)[1][1]
    assert "t4" not in associate(g, e, s, v, c, n)[2][0]["observer_timestamps"]


def test_small_witness_is_unknown_not_a_vote():
    g, e, s, v, c, n = case(5)
    c[4] = 10
    v[4, :] = 10
    s[4, :] = 10
    edges = associate(g, e, s, v, c, n)[2]
    assert edges and "t4" not in edges[0]["support_timestamps"]
    assert "t4" not in edges[0]["observer_timestamps"]


def test_two_cameras_at_one_time_are_only_one_witness():
    g, e, s, v, c, n = case()
    g["nodes"][3]["timestamp"] = "t1"
    assert not associate(g, e, s, v, c, n)[2]


def test_source_timestamps_do_not_count_as_confirmation():
    g, e, s, v, c, n = case()
    g["nodes"][1]["timestamp"] = "t0"
    g["groups"][0]["independent_timestamps"] = 1
    g["nodes"][3]["timestamp"] = "t2"
    g["groups"][1]["independent_timestamps"] = 1
    assert not associate(g, e, s, v, c, n)[2]


def test_old_cannot_link_blocks_direct_union():
    g, e, s, v, c, n = case()
    e["cannot_link_pairs"] = [[0, 2]]
    assert associate(g, e, s, v, c, n)[1][0] != associate(g, e, s, v, c, n)[1][1]


def test_cannot_link_survives_transitive_component_merges():
    g, e, s, v, c, n = case(6)
    e["candidate_pairs"].append(dict(a=2, b=4, decision="unknown"))
    e["cannot_link_pairs"] = [[0, 4]]
    groups, aliases, edges = associate(g, e, s, v, c, n)
    assert aliases[0] != aliases[2]
    assert any(row["decision"] == "blocked_transitively" for row in edges)


def test_existing_context_component_is_preserved():
    g, e, s, v, c, n = case()
    for i in (0, 1):
        g["nodes"][i]["labels"] = ["floor"]
    g["groups"][0]["candidate_labels"] = ["floor"]
    groups, aliases, _ = associate(g, e, s, v, c, n)
    assert groups[aliases[0]]["members"] == [0, 1]


def test_recorded_negative_geometry_is_not_overridden():
    g, e, s, v, c, n = case()
    e["candidate_pairs"][0]["decision"] = "different"
    assert not associate(g, e, s, v, c, n)[2]


@pytest.mark.parametrize(
    "corruption",
    [
        "negative",
        "fractional",
        "nan",
        "diagonal",
        "shared",
        "cameras",
        "partition",
        "timestamps",
    ],
)
def test_inconsistent_inputs_fail_closed(corruption):
    g, e, s, v, c, n = case()
    if corruption == "negative":
        s[0, 1] = -1
    elif corruption == "fractional":
        s[0, 1] = 1.5
    elif corruption == "nan":
        s[0, 1] = np.nan
    elif corruption == "diagonal":
        s[0, 0] = 99
    elif corruption == "shared":
        s[0, 1] = 101
    elif corruption == "cameras":
        n[0] = "missing"
    elif corruption == "partition":
        g["groups"][1]["members"].append(0)
    elif corruption == "timestamps":
        g["groups"][0]["independent_timestamps"] = 8
    with pytest.raises(ValueError):
        associate(g, e, s, v, c, n)


def test_locally_matching_but_globally_inconsistent_witness_cannot_merge():
    g, e, s, v, c, n = case(8)
    # Two broad masks contain both sources, but their own extent repeatedly
    # disagrees with masks on other views. Local reciprocity alone accepts them.
    s[0, 4:] = 20
    s[2, 4:] = 20
    for k in (1, 3):
        s[k, :] = 40
        s[k, k] = 100
        s[k, 0] = 100
    audit = []
    groups, aliases, edges = associate(g, e, s, v, c, n, witness_audit=audit)
    assert not edges and aliases[0] != aliases[1]
    assert not audit[1]["reliable"] and not audit[3]["reliable"]
    assert len(audit[1]["agreeing_timestamps"]) == 1
    assert groups[aliases[0]]["members"] == [0, 1]


def test_absent_detections_do_not_make_a_consistent_witness_unreliable():
    g, e, s, v, c, n = case(9)
    s[:, 4:] = 0
    s[4:, :] = 0
    np.fill_diagonal(s, 100)
    audit = []
    assert associate(g, e, s, v, c, n, witness_audit=audit)[2]
    assert audit[1]["reliable"]
    assert audit[1]["disagreeing_timestamps"] == []


def test_scope_votes_count_capture_times_once_and_ignore_own_capture():
    from farm_runtime.quality.native_association import (
        ConsensusPolicy,
        witness_scope_consistency,
    )

    g, e, s, v, c, n = case(8)
    times = ["self", "same", "same", "same", "same", "bad1", "bad2", "self"]
    for node, t in zip(g["nodes"], times):
        node["timestamp"] = t
    s[0, 5:7] = 40
    reliable, audit = witness_scope_consistency(
        g["nodes"], s, v, c, np.arange(8), times, ConsensusPolicy()
    )
    assert audit[0]["agreeing_timestamps"] == ["same"]
    assert audit[0]["disagreeing_timestamps"] == ["bad1", "bad2"]
    assert not reliable[0]


def test_explicit_environment_is_not_positive_scope_confirmation():
    g, e, s, v, c, n = case(6)
    for k in range(1, 6):
        g["nodes"][k]["labels"] = ["floor"]
    audit = []
    associate(g, e, s, v, c, n, witness_audit=audit)
    assert audit[0]["agreeing_timestamps"] == []
    assert not audit[0]["reliable"]


def test_rejected_witness_keeps_its_observation_in_consensus_denominator(monkeypatch):
    from farm_runtime.quality import native_association

    g, e, s, v, c, n = case(6)
    assert associate(g, e, s, v, c, n)[2]
    # Three of the four other times remain positive. The fourth still counts
    # as an observation, so 3/4 cannot pass the existing 80% consensus rule.
    monkeypatch.setattr(
        native_association,
        "witness_scope_consistency",
        lambda *args: (np.array([True, True, True, True, False, True]), []),
    )
    assert not associate(g, e, s, v, c, n)[2]


def test_small_target_core_does_not_discard_sufficient_source_projection():
    from farm_runtime.quality.native_association import (
        ConsensusPolicy,
        witness_scope_consistency,
    )

    g, e, s, v, c, n = case()
    c[2] = 10
    v[2, :] = 10
    s[2, :] = 10
    # Mask 2 has little stable eroded core, but explains all 100 visible
    # Gaussian of source 0. It remains valid positive scope evidence.
    reliable, audit = witness_scope_consistency(
        g["nodes"],
        s,
        v,
        c,
        np.arange(4),
        [x["timestamp"] for x in g["nodes"]],
        ConsensusPolicy(),
    )
    assert reliable[0]
    assert "t2" in audit[0]["agreeing_timestamps"]
    assert not reliable[2]
