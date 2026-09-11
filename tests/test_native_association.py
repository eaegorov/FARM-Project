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
