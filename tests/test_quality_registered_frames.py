import copy
import json

import numpy as np
import pytest

from farm_runtime.quality.registered_frames import merge_indices, verify_scene_sources


def frame(name, timestamp, camera="cam0"):
    return dict(
        source_image=name,
        frame_id=timestamp,
        timestamp_ns=100,
        camera=camera,
        depth_size=[10, 12],
        K=np.eye(3).tolist(),
        T_world_cam=np.eye(4).tolist(),
        rgb_path=name + ".jpg",
        depth_path=name + ".npy",
    )


def index(rows):
    return dict(
        depth_units="metres",
        pose_translation_units="metres",
        meters_per_scene_unit=1.0,
        frames=rows,
        camera_registration=dict(
            groups=[dict(trusted=True, source_images=[r["source_image"] for r in rows])]
        ),
    )


def test_extension_preserves_original_cameras_and_shares_new_physical_timestamp(
    tmp_path,
):
    old = index([frame("a", "t1"), dict(frame("b", "t2"), timestamp_ns=200)])
    new = index(
        [
            dict(frame("a", "t1"), timestamp_ns=900),
            frame("c", "t3"),
            frame("d", "t3", camera="cam1"),
            frame("e", "t2", camera="cam1"),
        ]
    )
    frozen = copy.deepcopy(old)
    merged, anchors = merge_indices(
        old, new, tmp_path / "old", tmp_path / "new", ["c", "d", "e"]
    )
    rows = {r["source_image"]: r for r in merged["frames"]}
    assert anchors == ["a"] and old == frozen
    assert merged["cameras"] == ["cam0", "cam1"]
    assert rows["a"]["timestamp_ns"] == 100 and rows["b"]["timestamp_ns"] == 200
    assert rows["c"]["timestamp_ns"] == rows["d"]["timestamp_ns"] > 200
    assert rows["e"]["timestamp_ns"] == 200
    assert rows["a"]["K"] == old["frames"][0]["K"]
    assert rows["c"]["depth_path"] == str(tmp_path / "new/c.npy")


def test_extension_remaps_additional_alias_and_keeps_original_capture_key(tmp_path):
    old = index([dict(frame("a", "t1"), physical_timestamp="42")])
    new = index(
        [
            dict(frame("a", "t1"), timestamp_ns=900, physical_timestamp="900"),
            dict(
                frame("b", "t1", camera="cam1"),
                timestamp_ns=900,
                physical_timestamp="900",
            ),
            dict(frame("c", "t2"), timestamp_ns=100, physical_timestamp="100"),
            dict(
                frame("d", "t2", camera="cam1"),
                timestamp_ns=100,
                physical_timestamp="100",
            ),
        ]
    )
    merged, _ = merge_indices(old, new, tmp_path, tmp_path, ["b", "c", "d"])
    rows = {r["source_image"]: r for r in merged["frames"]}
    assert rows["a"]["physical_timestamp"] == rows["b"]["physical_timestamp"] == "42"
    assert (
        rows["c"]["physical_timestamp"]
        == rows["d"]["physical_timestamp"]
        == str(rows["c"]["timestamp_ns"])
    )
    assert len({r["physical_timestamp"] for r in rows.values()}) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "scale",
        "anchor_pose",
        "untrusted",
        "no_anchor",
        "duplicate",
        "timestamp_collision",
        "identity_contract",
    ],
)
def test_invalid_extensions_do_not_create_a_merged_index(tmp_path, fault):
    old = index([frame("a", "t1")])
    new = index([frame("a", "t1"), frame("c", "t3")])
    if fault == "scale":
        new["meters_per_scene_unit"] = 2.0
    elif fault == "anchor_pose":
        new["frames"][0]["T_world_cam"][0][3] = 0.001
    elif fault == "untrusted":
        new["camera_registration"]["groups"][0]["trusted"] = False
    elif fault == "no_anchor":
        new["frames"] = new["frames"][1:]
    elif fault == "duplicate":
        new["frames"].append(copy.deepcopy(new["frames"][1]))
    elif fault == "identity_contract":
        new["identity_contract"] = {"regex": "different"}
    elif fault == "timestamp_collision":
        old["frames"].append(frame("b", "t2"))
    with pytest.raises(ValueError):
        merge_indices(old, new, tmp_path, tmp_path, ["c"])


def test_scene_source_optional_hash_metadata_does_not_hide_content_change(tmp_path):
    source = tmp_path / "scene.ply"
    source.write_bytes(b"original source")
    stat = source.stat()
    row = dict(path=str(source), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    old = dict(fingerprint_payload=dict(inputs=dict(ply=row, colmap=[])))
    new = copy.deepcopy(old)
    verified = verify_scene_sources(old, new)
    old["fingerprint_payload"]["inputs"]["ply"]["sha256"] = verified[0]["sha256"]
    assert verify_scene_sources(old, new) == verified
    old["fingerprint_payload"]["inputs"]["ply"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="content changed"):
        verify_scene_sources(old, new)


def reuse_case(tmp_path):
    """Two preparations of one registered capture, with different local clocks."""
    from farm_runtime.quality_baseline import describe_file

    old_root, new_root = tmp_path / "original", tmp_path / "additional"
    old_root.mkdir()
    new_root.mkdir()
    old = index([frame("a", "t1"), dict(frame("b", "t2"), timestamp_ns=200)])
    extra = index([dict(frame("a", "t1"), timestamp_ns=900)])
    for root, doc in [(old_root, old), (new_root, extra)]:
        for row in doc["frames"]:
            np.save(root / row["depth_path"], np.ones((10, 12), np.float32))
        (root / "frames.json").write_text(json.dumps(doc))
    source = tmp_path / "scene.ply"
    source.write_bytes(b"fixed scene contents")
    stat = source.stat()
    scene_record = dict(path=str(source), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    for root in [old_root, new_root]:
        (root / "run_manifest.json").write_text(
            json.dumps(
                dict(
                    status="complete",
                    qa_passed=True,
                    fingerprint="original",
                    fingerprint_payload=dict(inputs=dict(colmap=[], ply=scene_record)),
                )
            )
        )
    summary = old_root / "prep_summary.json"
    summary.write_text(json.dumps(dict(fingerprint="original")))
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps(
            dict(
                test_opened=False,
                inputs=dict(
                    frames=describe_file(old_root / "frames.json"),
                    prep_summary=describe_file(summary),
                ),
            )
        )
    )
    image = tmp_path / "a.jpg"
    image.write_bytes(b"fixed source image")
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                test_opened=False,
                sources={
                    "a": dict(timestamp="t1", source_image=describe_file(image)),
                },
            )
        )
    )
    packet = tmp_path / "packet.json"
    packet.write_text(json.dumps(dict(split_by_timestamp={"t1": "dev"})))
    output = tmp_path / "extension"
    args = [
        "--geometry",
        str(geometry),
        "--preparation",
        str(new_root),
        "--plan",
        str(plan),
        "--split-packet",
        str(packet),
        "--output",
        str(output),
        "--view-budget",
        "1",
    ]
    return args, old_root, new_root, output


def test_existing_capture_reuse_preserves_original_pose_clock_and_depth_path(tmp_path):
    from farm_runtime.quality.registered_frames import main, load_extension

    args, old_root, _, output = reuse_case(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        main(args)
    assert not output.exists()
    main([*args, "--reuse-registered"])
    document = load_extension(output / "manifest.json", tmp_path / "geometry.json")
    assert document["new_names"] == []
    assert document["reused_names"] == ["a"]
    assert document["anchor_camera_and_depth_exact"] is True
    merged = json.loads((output / "frames.json").read_text())
    original = json.loads((old_root / "frames.json").read_text())
    assert len(merged["frames"]) == len(original["frames"])
    for before, after in zip(original["frames"], merged["frames"], strict=True):
        for key in ["frame_id", "camera", "K", "T_world_cam", "timestamp_ns"]:
            assert before[key] == after[key]
        assert after["depth_path"] == str(old_root / before["depth_path"])


@pytest.mark.parametrize(
    "fault",
    ["pose", "depth", "untrusted", "closed", "excluded", "missing", "budget", "scene"],
)
def test_existing_capture_reuse_does_not_bypass_registration_or_partition(
    tmp_path, fault
):
    from farm_runtime.quality.registered_frames import main

    args, _, additional, output = reuse_case(tmp_path)
    frames_path = additional / "frames.json"
    frames = json.loads(frames_path.read_text())
    if fault == "pose":
        frames["frames"][0]["T_world_cam"][0][3] += 0.001
    elif fault == "depth":
        np.save(additional / "a.npy", np.full((10, 12), 1.01, np.float32))
    elif fault == "untrusted":
        frames["camera_registration"]["groups"][0]["trusted"] = False
    elif fault in {"closed", "excluded"}:
        (tmp_path / "packet.json").write_text(
            json.dumps(
                dict(
                    split_by_timestamp={"t1": "test" if fault == "closed" else "dev"},
                    excluded_timestamps=["t1"] if fault == "excluded" else [],
                )
            )
        )
    elif fault in {"missing", "budget"}:
        p = tmp_path / "plan.json"
        plan = json.loads(p.read_text())
        plan["sources"]["missing"] = plan["sources"]["a"]
        if fault == "missing":
            del plan["sources"]["a"]
        p.write_text(json.dumps(plan))
    elif fault == "scene":
        (tmp_path / "scene.ply").write_bytes(b"changed scene contents")
    frames_path.write_text(json.dumps(frames))
    with pytest.raises(ValueError):
        main([*args, "--reuse-registered"])
    assert not output.exists()
