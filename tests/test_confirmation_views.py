"""Integration contracts: current masks, no-op paths and isolated execution stages."""

from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np
import pytest
from farm_runtime.quality import confirmation_views as views
from farm_runtime.quality.surface_confirmation import preserve_current_evidence
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality_baseline import describe_file
from test_label_refinement import bank, profile_args


def test_preserved_float32_evidence_is_used_without_importing_rerender_noise():
    current = bank({1: [3, 4], 2: [7]})
    native = deepcopy(current)
    native["confidence"][0] += np.finfo(np.float32).eps
    assert preserve_current_evidence(native, current) is current


@pytest.mark.parametrize("field", ["indices", "timestamp_support", "confidence"])
def test_prior_bank_cannot_change_ownership_or_meaningful_evidence(field):
    a = bank({1: [3, 4], 2: [7]})
    b = deepcopy(a)
    b[field][0] += 1
    with pytest.raises(ValueError):
        preserve_current_evidence(a, b)


def test_profile_preserves_prefix_and_confirmation_uses_refined_native(tmp_path):
    args = profile_args(tmp_path)
    args.label_refinement = True
    before = compile_plan(args)
    args.confirmation_settings = tmp_path / "scene.json"
    after = compile_plan(args)
    assert (
        after["pipeline"]["stages"][: len(before["pipeline"]["stages"])]
        == before["pipeline"]["stages"]
    )
    extra = after["pipeline"]["stages"][len(before["pipeline"]["stages"]) :]
    assert len(extra) == 8
    for stage in extra:
        c = stage["command"]
        assert c[c.index("--native") + 1].endswith(
            "/label_refinement/native/manifest.json"
        )
        assert c[c.index("--catalog") + 1].endswith(
            "/label_refinement/catalog/catalog.json"
        )
        assert str(args.confirmation_settings) in stage["fingerprint_inputs"]
    assert extra[4]["command"][0] == "detector-python"
    assert extra[2]["command"][0] == "geometry-python"
    assert after["artifacts"]["catalog"].endswith(
        "/surface_confirmation/catalog/catalog.json"
    )


@pytest.mark.parametrize("budget", [0, 17, True])
def test_confirmation_budget_is_bounded(tmp_path, budget):
    args = profile_args(tmp_path)
    args.confirmation_settings = tmp_path / "scene.json"
    args.confirmation_views = budget
    with pytest.raises(ValueError, match="budget"):
        compile_plan(args)


def test_empty_registered_selection_skips_inference_and_records_why(tmp_path):
    (tmp_path / "registration_status.json").write_text(
        json.dumps(dict(status="not_needed", reason="no_additional_views"))
    )
    views.segment(SimpleNamespace(output=tmp_path))
    d = json.loads((tmp_path / "segmentation_status.json").read_text())
    assert d == dict(status="not_needed", reason="no_additional_views")
    assert not (tmp_path / "segmentation").exists()


def test_source_prefers_current_native_provenance_over_legacy_field(
    tmp_path, monkeypatch
):
    native = tmp_path / "native.json"
    native.write_text("{}")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            dict(
                source_native_output=describe_file(native),
                native_output=dict(sha256="old"),
                closed_test_opened=False,
                source_ply=dict(sha256="scene"),
            )
        )
    )
    empty = bank({1: []})
    monkeypatch.setattr(
        views,
        "_native",
        lambda p: (
            {},
            None,
            dict(source_ply=dict(sha256="scene"), objects=[dict(object_id=1)]),
            {},
            empty,
        ),
    )
    result = views.source(SimpleNamespace(native=native, catalog=catalog))
    assert (
        result[-1]["source_native_output"]["sha256"] == describe_file(native)["sha256"]
    )
    d = json.loads(catalog.read_text())
    d["source_native_output"]["sha256"] = "different"
    catalog.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="current native"):
        views.source(SimpleNamespace(native=native, catalog=catalog))


def test_zero_surface_deferred_id_may_remain_in_canonical_bank():
    native = bank({1: [3, 4]})
    current = bank({1: [3, 4], 2: []})
    assert preserve_current_evidence(native, current) is current
    with pytest.raises(ValueError):
        preserve_current_evidence(native, bank({1: [3, 4], 2: [7]}))


def test_image_root_is_inferred_from_verified_colmap_relative_names(tmp_path):
    image = tmp_path / "images/sub/frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"input image")
    frames = [dict(name="sub/frame.jpg", source=describe_file(image))]
    assert views.infer_image_root(frames) == tmp_path / "images"
    frames[0]["name"] = "another.jpg"
    with pytest.raises(ValueError, match="COLMAP name"):
        views.infer_image_root(frames)


def test_mixed_source_roots_and_traversing_names_are_rejected(tmp_path):
    frames = []
    for name in ["a", "b"]:
        image = tmp_path / name / "frame.jpg"
        image.parent.mkdir()
        image.write_bytes(b"image")
        frames.append(dict(name="frame.jpg", source=describe_file(image)))
    with pytest.raises(ValueError, match="one source image root"):
        views.infer_image_root(frames)
    frames[0]["name"] = "../frame.jpg"
    with pytest.raises(ValueError, match="relative COLMAP"):
        views.infer_image_root(frames)


def test_automatic_scene_settings_are_a_regular_dag_stage(tmp_path):
    args = profile_args(tmp_path)
    args.surface_confirmation = True
    args.label_refinement = True
    plan = compile_plan(args)
    extra = plan["pipeline"]["stages"][-9:]
    assert extra[0]["id"] == "confirmation_settings"
    generated = extra[0]["outputs"][0]
    for stage in extra[1:]:
        cmd = stage["command"]
        assert cmd[cmd.index("--settings") + 1] == generated
        assert generated in stage["inputs"]


def test_prepared_view_can_confirm_an_object_but_not_repeat_its_capture():
    prepared = {"left.jpg", "right.jpg"}
    camera = {"name": "right.jpg", "timestamp": "200"}
    assert not views.camera_is_new_for_object(camera, {"100"}, prepared)
    assert views.camera_is_new_for_object(
        camera, {"100"}, prepared, reuse_registered=True
    )
    # The other sensor from an already observed capture is not a second vote.
    assert not views.camera_is_new_for_object(
        camera, {"100", "200"}, prepared, reuse_registered=True
    )
    assert views.camera_is_new_for_object(
        {"name": "new.jpg", "timestamp": "300"}, {"100", "200"}, prepared
    )


def test_confirmation_reuse_changes_only_camera_planning(tmp_path):
    args = profile_args(tmp_path)
    args.surface_confirmation = True
    before = compile_plan(args)
    args.confirmation_reuse_registered = True
    after = compile_plan(args)
    old = before["pipeline"]["stages"]
    new = after["pipeline"]["stages"]
    assert [s["id"] for s in old] == [s["id"] for s in new]
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(changed) == 1
    assert changed[0][0]["id"] == "confirmation_plan"
    assert "--reuse-registered-views" in changed[0][1]["command"]
    assert after["quality_profile"]["surface_confirmation"]["views"] == 16


def test_confirmation_reuse_requires_confirmation_stage(tmp_path):
    args = profile_args(tmp_path)
    args.confirmation_reuse_registered = True
    with pytest.raises(ValueError, match="requires surface confirmation"):
        compile_plan(args)
