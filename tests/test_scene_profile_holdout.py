"""Capture exclusion must precede every RGB consumer and cover sibling views."""

import copy
import json

import numpy as np
import pytest
from PIL import Image

from farm_runtime.quality.scene_profile import capture_partition, compile_plan, prepare_inputs
from farm_runtime.quality.native_observations import prepare_geometry, load_prepared
from farm_runtime.quality_baseline import write_json
from test_label_refinement import profile_args
from test_native_geometry_adapter import geometry_fixture


def test_exclusion_closes_over_aliases_of_one_physical_time():
    frames = [dict(frame_id=cid, timestamp_ns=ts) for cid, ts in
              [("001", 100), ("001", 100), ("alias", 100), ("002", 200)]]
    assert capture_partition(dict(frames=frames), ["001", "not_prepared_yet"]) == dict(
        excluded_capture_ids=["001", "alias", "not_prepared_yet"], heldout_timestamps=["100"])


@pytest.mark.parametrize("ids", [[1], [True], [""], [" 001"], "001"])
def test_capture_ids_cannot_lose_leading_zero_identity(ids):
    with pytest.raises(ValueError, match="capture IDs"):
        capture_partition(dict(frames=[]), ids)


def test_excluded_rgb_is_never_opened_and_empty_exclusion_preserves_plan(tmp_path):
    rgbd = tmp_path / "rgbd"
    rgbd.mkdir()
    frames = []
    for i, cid in enumerate(["001", "002", "003", "003"]):
        name = f"camera_{i}.png"
        if cid != "003":
            Image.new("RGB", (12, 8)).save(rgbd / name)
        # Excluded images intentionally do not exist.
        frames.append(dict(source_image=name, frame_id=cid, timestamp_ns=int(cid) * 100,
                           camera="sensor", T_world_cam=np.eye(4).tolist()))
    index = dict(scene_id="synthetic", frames=frames, depth_units="metres",
                 pose_translation_units="metres", camera_registration=dict(
                     groups=[dict(trusted=True, source_images=[f["source_image"] for f in frames])]))
    write_json(rgbd / "frames.json", index)
    write_json(rgbd / "prep_summary.json", dict(status="complete", inputs=dict(image_root=str(rgbd))))
    prepare_inputs(rgbd, tmp_path / "heldout", ["003"])
    plan = json.loads((tmp_path / "heldout/plan.json").read_text())
    assert plan["timestamps"] == ["001", "002"]
    assert plan["capture_partition"]["heldout_timestamps"] == ["300"]
    assert len(plan["sources"]) == 2
    index["frames"] = frames[:2]
    write_json(rgbd / "frames.json", index)
    prepare_inputs(rgbd, tmp_path / "default")
    prepare_inputs(rgbd, tmp_path / "empty", [])
    assert (tmp_path / "default/plan.json").read_bytes() == (tmp_path / "empty/plan.json").read_bytes()


def test_profile_passes_partition_to_ingress_and_native_without_changing_empty_default(tmp_path):
    args = profile_args(tmp_path)
    default = compile_plan(args)
    args.exclude_capture_ids = []
    assert default == compile_plan(args)
    args.exclude_capture_ids = ["003", "001"]
    plan = compile_plan(args)
    for stage in plan["pipeline"]["stages"]:
        if stage["id"] in ("quality_inputs", "native"):
            cmd = stage["command"]
            pos = cmd.index("--exclude-capture-ids")
            assert cmd[pos + 1:pos + 3] == ["001", "003"]
    args.retained_primary_plan = tmp_path / "old.json"
    args.camera_policy = "progressive"
    with pytest.raises(ValueError, match="fresh discovery"):
        compile_plan(args)


def test_native_rejects_leaked_geometry_and_records_unprepared_exclusions(tmp_path):
    geometry, config = geometry_fixture(tmp_path / "source")
    with pytest.raises(ValueError, match="excluded physical capture leaked"):
        prepare_geometry(geometry, config, tmp_path / "leaked", [0, -1, 0], exclude_capture_ids=["001"])
    _, split, manifest = prepare_geometry(
        geometry, config, tmp_path / "clean", [0, -1, 0], exclude_capture_ids=["009"])
    assert split["heldout_timestamps"] == []
    assert manifest["capture_partition"]["excluded_capture_ids"] == ["009"]
    restored, _, _ = load_prepared(tmp_path / "clean/manifest.json")
    assert {f.frame_id for f in restored.frames} == {"001", "002"}


def test_native_reload_rejects_partition_retrofit(tmp_path):
    geometry, config = geometry_fixture(tmp_path / "source")
    _, _, manifest = prepare_geometry(geometry, config, tmp_path / "clean", [0, -1, 0])
    manifest["capture_partition"] = dict(excluded_capture_ids=["001"], heldout_timestamps=["100"])
    write_json(tmp_path / "clean/manifest.json", manifest)
    with pytest.raises(ValueError, match="capture holdout"):
        load_prepared(tmp_path / "clean/manifest.json")
