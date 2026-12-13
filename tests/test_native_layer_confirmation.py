"""A depth-unknown interior layer may survive; no negative or alias may pass."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.quality import native_observations
from farm_runtime.quality.native_layer_confirmation import (
    accept_native_layers, layer_parallax_certificate, load_native_layers, verify_layer_rows,
)


def evidence(ids=(8, 9), p=(2, 2), n=(0, 0)):
    obj = SimpleNamespace(object_id=17, observations=[SimpleNamespace(image_id=i) for i in range(2)])
    return SimpleNamespace(obj=obj, indices=np.asarray(ids, np.int64),
        positive_timestamps=np.asarray(p, np.uint32), negative_timestamps=np.asarray(n, np.uint32))


def bank():
    return dict(object_ids=np.array([17], np.int32), indptr=np.array([0, 2], np.int64),
        indices=np.array([8, 9], np.int64), timestamp_support=np.array([2, 2], np.uint16))


def report():
    return dict(merged_rows=2, core_volume=dict(certified=True), envelope="observed_surface",
        view_policy="angular_coverage", heldout_opened=False,
        background_plane_guard=dict(minimum_independent_captures=2),
        source_negative_guard=dict(unknown_source_rows_accepted=0),
        passes=[dict(pass_index=1, vjp_calls=2)], build_image_ids=[0, 1])


def test_unknown_point_is_not_a_negative_but_real_point_N_and_conflict_still_veto():
    counts = dict(positive=np.zeros(4, int), negative=np.array([0, 1, 0, 0]),
                  conflicted=np.array([0, 0, 1, 0]))
    np.testing.assert_array_equal(
        accept_native_layers(np.array([8, 9, 10, 11]), np.array([8, 9, 10]), counts),
        [True, False, False, False],
    )


def test_full_source_backfill_can_complete_but_never_override_negative():
    item = evidence()
    assert verify_layer_rows(item, bank(), evidence((8,), (0,), (0,)),
        evidence((9,), (0,), (0,)), report(), 2) == [8, 9]
    for source, extra in [
        (evidence((8,), (0,), (0,)), None),
        (evidence(n=(0, 1)), None),
        (evidence(n=(0, 1)), evidence(n=(0, 0))),
        (evidence(n=(0, 0)), evidence(n=(1, 0))),
    ]:
        with pytest.raises(ValueError, match="source N"):
            verify_layer_rows(item, bank(), source, extra, report(), 2)


@pytest.mark.parametrize("change", [
    lambda r: r.update(merged_rows=1),
    lambda r: r["core_volume"].update(certified=False),
    lambda r: r.update(envelope="strong_core"),
    lambda r: r.update(view_policy="chronological"),
    lambda r: r.update(heldout_opened=True),
    lambda r: r["background_plane_guard"].update(minimum_independent_captures=1),
    lambda r: r["source_negative_guard"].update(unknown_source_rows_accepted=1),
])
def test_incomplete_or_weaker_peeling_proof_is_rejected(change):
    r = report()
    change(r)
    with pytest.raises(ValueError, match="certified peeling proof"):
        verify_layer_rows(evidence(), bank(), evidence(), None, r, 2)


def test_native_owner_support_and_virtual_N_must_match():
    for modified in [evidence(p=(1, 2)), evidence(n=(0, 1))]:
        with pytest.raises(ValueError):
            verify_layer_rows(modified, bank(), evidence(), None, report(), 2)
    for key, value in [("indices", np.array([7, 9])),
                       ("timestamp_support", np.array([2, 3]))]:
        b = bank()
        b[key] = value
        with pytest.raises(ValueError):
            verify_layer_rows(evidence(), b, evidence(), None, report(), 2)


def setup_load(monkeypatch, *, original_negative=0, angle=30., alias=False):
    poses = [np.eye(4) for _ in range(2)]
    poses[0][:3, 3] = [0, 0, 1]
    poses[1][:3, 3] = [np.sin(np.radians(angle)), 0, np.cos(np.radians(angle))]
    frames = [SimpleNamespace(physical_timestamp=str(0 if alias else i), T_world_cam=p)
              for i, p in enumerate(poses)]
    run = SimpleNamespace(frame=lambda i: frames[i])
    manifest = dict(split=dict(build_timestamps=["0", "1"], heldout_timestamps=[],
        objects=[dict(object_id=17, build_timestamps=["0", "1"])]))
    cfg = dict(peeling=dict(enabled=True, passes=2, envelope_policy="observed_surface",
        background_plane_guard=True, view_policy="angular_coverage"),
        build=dict(minimum_gaussian_timestamps=2))
    documents = dict(peel={17: evidence()}, source={17: evidence()},
                     original={17: evidence(n=(0, original_negative))})
    calls = []

    def load(descriptor, *args, **kwargs):
        calls.append((descriptor, kwargs))
        return documents[descriptor], np.array([8, 9], np.int64), np.zeros((2, 3), np.float32)

    monkeypatch.setattr(native_observations, "load_evidence", load)
    original = dict(input="old-input"), run, manifest, dict(evidence="original"), bank()
    extended = dict(input="new-input"), run, manifest, dict(evidence="source",
        peeling_evidence="peel", peeling=dict(objects=[dict(object_id=17, **report())])), bank()
    return original, extended, cfg, calls


def test_valid_layer_keeps_virtual_origin_and_reads_no_GPU(monkeypatch):
    args = setup_load(monkeypatch)
    verified, proof = load_native_layers(*args[:3])
    np.testing.assert_array_equal(verified[17], [8, 9])
    assert proof["virtual_positives_counted_as_source"] is False
    assert proof["point_negatives_remain_binding"] is True
    assert args[3][0][1]["expected_origin"] == "bounded_virtual_peeling"
    assert args[3][1][1].get("expected_origin", "source_render") == "source_render"


def test_original_source_negative_history_remains_binding(monkeypatch):
    args = setup_load(monkeypatch, original_negative=1)
    with pytest.raises(ValueError, match="original source negative history"):
        load_native_layers(*args[:3])


def test_alias_and_insufficient_parallax_cannot_supply_layer_proof(monkeypatch):
    args = setup_load(monkeypatch, alias=True)
    with pytest.raises(ValueError, match="independent BUILD"):
        load_native_layers(*args[:3])
    args = setup_load(monkeypatch, angle=2.)
    verified, proof = load_native_layers(*args[:3])
    assert len(verified[17]) == 0
    assert proof["objects"][0]["deferred_unproved_parallax"] == 2


def test_all_positive_captures_can_prove_parallax_despite_a_close_middle_view():
    centres = {str(i): [[np.sin(np.radians(a)), 0, np.cos(np.radians(a))]]
               for i, a in enumerate([0, 5, 10])}
    assert layer_parallax_certificate(np.zeros(3), centres, 3)
    assert not layer_parallax_certificate(np.zeros(3), centres, 2)
    centres["2"].append(centres["1"][0])
    assert not layer_parallax_certificate(np.zeros(3), centres, 3)


def test_heldout_and_unknown_view_are_not_layer_observations(monkeypatch):
    for mode in ["heldout", "foreign-view", "pass-budget"]:
        original, extended, cfg, _ = setup_load(monkeypatch)
        extended = deepcopy(extended)
        if mode == "heldout":
            extended[2]["split"]["heldout_timestamps"] = ["1"]
        elif mode == "foreign-view":
            extended[3]["peeling"]["objects"][0]["build_image_ids"] = [0, 0]
        else:
            extended[3]["peeling"]["objects"][0]["passes"] *= 3
        with pytest.raises(ValueError):
            load_native_layers(original, extended, cfg)
