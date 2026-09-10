import copy
import json

import pytest

from farm_runtime.quality.crossview_scope import (
    find_candidates,
    pair_accepted,
    validate_response,
)


def fixture():
    nodes = [
        dict(id=i, timestamp=str(i), frame=f"frame{i}", labels=["irrelevant"])
        for i in range(4)
    ]
    geometry = dict(
        nodes=nodes,
        groups=[
            dict(id=10, members=[0, 1], independent_timestamps=2),
            dict(id=20, members=[2, 3], independent_timestamps=2),
        ],
    )
    direction = lambda agreement: dict(
        surface_visible=100, visible_fraction=0.8, mask_agreement=agreement
    )
    evidence = dict(
        candidate_pairs=[
            dict(
                a=a,
                b=b,
                directions=[direction(0.5), direction(0.97)],
                surface_agreement=[0.5, 0.9],
            )
            for a in (0, 1)
            for b in (2, 3)
        ]
    )
    return geometry, evidence


def test_containment_requires_two_times_for_both_scopes():
    g, e = fixture()
    assert [(r["whole_id"], r["partial_id"]) for r in find_candidates(g, e)] == [
        (10, 20)
    ]
    e["candidate_pairs"] = e["candidate_pairs"][:2]
    assert find_candidates(g, e) == []


def test_sibling_cameras_do_not_create_independent_support():
    g, e = fixture()
    g["nodes"][1]["timestamp"] = g["nodes"][0]["timestamp"]
    assert find_candidates(g, e) == []


def test_same_image_scopes_and_unknown_depth_are_not_crossview_evidence():
    g, e = fixture()
    g["nodes"][2]["frame"] = g["nodes"][0]["frame"]
    assert find_candidates(g, e) == []
    g, e = fixture()
    for row in e["candidate_pairs"]:
        row["directions"][1]["visible_fraction"] = 0.01
    assert find_candidates(g, e) == []


def test_context_labels_do_not_establish_or_veto_identity():
    g, e = fixture()
    before = find_candidates(g, e)
    for node in g["nodes"]:
        node["labels"] = ["floor", "cabinet", "different labels"]
    assert find_candidates(g, e) == before
    assert find_candidates(g, e, {10}) == []


def response(order, relation, scopes):
    value = dict(
        observation_a="Visible casing",
        observation_b="Selected front panel",
        scope_a=scopes[0],
        scope_b=scopes[1],
        relation=relation,
        confidence="high",
        reason="The front panel is built into the same housing in both views.",
    )
    return dict(
        scope_order=order, raw=json.dumps(value), parsed=value, validation_error=None
    )


def test_order_consensus_preserves_integral_direction():
    a = response([10, 20], "integral_b_of_a", ["one_object", "integral_part"])
    b = response([20, 10], "integral_a_of_b", ["integral_part", "one_object"])
    assert pair_accepted([a, b], 10, 20)
    assert not pair_accepted([a, a], 10, 20)
    b["parsed"]["confidence"] = "low"
    b["raw"] = json.dumps(b["parsed"])
    assert not pair_accepted([a, b], 10, 20)


def test_independent_neighbor_and_multiple_objects_veto_merge():
    a = response(
        [10, 20], "same_object_different_coverage", ["one_object", "one_object"]
    )
    b = response([20, 10], "separate_objects", ["one_object", "one_object"])
    assert not pair_accepted([a, b], 10, 20)
    bad = response(
        [10, 20], "same_object_different_coverage", ["multiple_objects", "one_object"]
    )
    with pytest.raises(ValueError, match="contradicts"):
        validate_response(bad["raw"])


def test_raw_response_cannot_be_replaced_with_success():
    a = response(
        [10, 20], "same_object_different_coverage", ["one_object", "one_object"]
    )
    b = response(
        [20, 10], "same_object_different_coverage", ["one_object", "one_object"]
    )
    a["parsed"] = copy.deepcopy(a["parsed"])
    a["parsed"]["reason"] = "Changed reason"
    with pytest.raises(ValueError, match="raw output"):
        pair_accepted([a, b], 10, 20)
    with pytest.raises(ValueError, match="duplicate"):
        validate_response('{"scope_a":"one_object","scope_a":"structure"}')
