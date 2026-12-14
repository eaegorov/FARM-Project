"""Final geometry must not change ownership or upstream pipeline decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.final_geometry import export, resolve_catalog_file
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality_baseline import describe_file


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def source(tmp_path, monkeypatch):
    from tools.farm_shaper_bridge import common

    rng = np.random.default_rng(701)
    points = rng.uniform([-2.5, -0.5, -1], [2.5, 0.5, 1], (1500, 3))
    a = np.deg2rad(27)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    points = (points @ rot.T).astype(np.float32)
    data = np.zeros(len(points), dtype=[(k, "f4") for k in ("x", "y", "z", "opacity")])
    for j, k in enumerate(("x", "y", "z")):
        data[k] = points[:, j]
    ply_path = tmp_path / "source.ply"
    ply_path.write_bytes(data.tobytes())
    monkeypatch.setattr(
        common,
        "open_graphdeco_ply",
        lambda _: SimpleNamespace(data=data, count=len(data)),
    )
    root = tmp_path / "input"
    root.mkdir()
    bank = root / "object_masks.npz"
    np.savez_compressed(
        bank,
        object_ids=np.array([7, 9, 13]),
        indptr=np.array([0, len(points), len(points), len(points)]),
        indices=np.arange(len(points)),
        confidence=np.ones(len(points), np.float32),
        timestamp_support=np.full(len(points), 2, np.uint16),
    )
    box = fit_native_obb(points, np.full(len(points), 0.5, np.float32), np.eye(3))
    catalog = dict(
        schema="farm.quality-scene-catalog.v1",
        closed_test_opened=False,
        scene_id="unseen",
        source_ply=describe_file(ply_path),
        source_gaussian_count=len(points),
        meters_per_scene_unit=1.0,
        native_mask_bank=dict(describe_file(bank), path=bank.name),
        objects=[
            dict(
                object_id=7,
                label="a whole cabinet",
                caption="one physical assembly",
                native_gaussians=len(points),
                observed_obb=box,
                quality=dict(
                    flags=["unresolved_nested_scope"], physical_size_validated=False
                ),
            ),
            dict(object_id=9, label="empty", native_gaussians=0, observed_obb=None),
        ],
    )
    catalog["objects"].append(
        dict(object_id=11, label="unconfirmed", native_gaussians=0, observed_obb=None)
    )
    return write(root / "catalog.json", catalog), catalog, bank


def test_export_preserves_exact_bank_texts_empty_objects_and_input(source, tmp_path):
    path, original, bank = source
    before = path.read_bytes()
    output = tmp_path / "output"
    summary = export(path, output, [0, 0, 1])
    result = json.loads((output / "catalog.json").read_text())
    assert summary["changed_boxes"] == 1
    assert (output / "object_masks.npz").read_bytes() == bank.read_bytes()
    assert path.read_bytes() == before
    for a, b in zip(original["objects"], result["objects"]):
        assert {k: v for k, v in a.items() if k not in ("observed_obb", "quality")} == {
            k: v for k, v in b.items() if k not in ("observed_obb", "quality")
        }
    assert result["objects"][1] == original["objects"][1]
    assert "unresolved_nested_scope" in result["objects"][0]["quality"]["flags"]
    assert result["objects"][0]["quality"]["physical_size_validated"] is False
    assert not list(tmp_path.glob(".final-geometry-*"))
    saved = (output / "catalog.json").read_bytes()
    with pytest.raises(ValueError, match="new final"):
        export(path, output, [0, 0, 1])
    assert saved == (output / "catalog.json").read_bytes()


def test_empty_slots_are_audited_separately_for_production(source, tmp_path):
    path, original, bank = source
    output = tmp_path / "production"
    export(path, output, [0, 0, 1], separate_empty=True)
    data = json.loads((output / "catalog.json").read_text())
    assert data["empty_candidates"] == original["objects"][1:]
    assert len(data["objects"]) == 1
    assert (output / "object_masks.npz").read_bytes() == bank.read_bytes()


def test_alternative_bank_is_copied_from_verified_ancestor(source, tmp_path):
    path, original, _ = source
    alternate = path.parent / "scope_alternatives/a.npz"
    alternate.parent.mkdir()
    alternate.write_bytes(b"unchanged alternative bank")
    original["objects"][0]["alternative_scope"] = dict(
        bank=dict(describe_file(alternate), path="scope_alternatives/a.npz")
    )
    write(path, original)
    child = dict(original, source_catalog=describe_file(path))
    child["native_mask_bank"] = describe_file(path.parent / "object_masks.npz")
    child_path = write(tmp_path / "child/catalog.json", child)
    export(child_path, tmp_path / "output", [0, 0, 1])
    assert (
        tmp_path / "output/scope_alternatives/a.npz"
    ).read_bytes() == alternate.read_bytes()
    result = json.loads((tmp_path / "output/catalog.json").read_text())
    assert (
        result["objects"][0]["alternative_scope"]
        == child["objects"][0]["alternative_scope"]
    )
    assert not alternate.is_relative_to(tmp_path / "output")


def test_changed_artifact_cannot_fall_back_to_an_ancestor(source, tmp_path):
    path, original, bank = source
    child = write(
        tmp_path / "child/catalog.json",
        dict(original, source_catalog=describe_file(path)),
    )
    (child.parent / bank.name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        resolve_catalog_file(original["native_mask_bank"], child)


@pytest.mark.parametrize("fault", ["box", "scale", "count", "up"])
def test_invalid_bound_inputs_leave_no_output(source, tmp_path, fault):
    path, original, _ = source
    if fault == "box":
        original["objects"][0]["observed_obb"]["dimensions_m"][0] += 1
    if fault == "scale":
        original["meters_per_scene_unit"] = 0
    if fault == "count":
        original["objects"][0]["native_gaussians"] += 1
    write(path, original)
    with pytest.raises(ValueError):
        export(path, tmp_path / "output", [0, 0, 0] if fault == "up" else [0, 0, 1])
    assert not (tmp_path / "output").exists()
    assert not list(tmp_path.glob(".final-geometry-*"))


def test_final_stage_follows_confirmation_without_modifying_any_earlier_stage(tmp_path):
    runtimes = write(
        tmp_path / "runtime.json",
        dict(
            main=["main-python"],
            geometry=["geometry-python"],
            detector=["detector-python"],
        ),
    )
    args = SimpleNamespace(
        initial_views=12,
        adaptive_views=8,
        vocabulary_views=8,
        native_groups=128,
        semantic_groups=64,
        alternatives=16,
        world_up=[0, -1, 0],
        runtimes=runtimes,
        rgbd=tmp_path / "rgbd",
        ply=tmp_path / "scene.ply",
        vlm_model=tmp_path / "vlm",
        project_root=tmp_path,
        scene_id="unseen",
        output_root=tmp_path / "runs",
        detector="yoloe",
        yoloe_model_root=tmp_path / "models",
        yoloe_checkpoint=tmp_path / "model.pt",
        surface_confirmation=True,
    )
    before = compile_plan(args)
    args.final_geometry = True
    after = compile_plan(args)
    assert before["pipeline"]["stages"] == after["pipeline"]["stages"][:-1]
    last = after["pipeline"]["stages"][-1]
    assert last["id"] == "final_geometry"
    assert last["needs"] == ["confirmation_finish"]
    assert before["artifacts"]["catalog"] in last["command"]
    assert last["command"][0] == "geometry-python"
    assert after["artifacts"]["catalog"].endswith("/final_geometry/catalog.json")


def test_repeated_final_stage_is_idempotent(source, tmp_path):
    path, _, _ = source
    export(path, tmp_path / "first", [0, 0, 1])
    result = export(tmp_path / "first/catalog.json", tmp_path / "second", [0, 0, 1])
    assert result["changed_boxes"] == 0
    assert (
        json.loads((tmp_path / "first/catalog.json").read_text())["objects"]
        == json.loads((tmp_path / "second/catalog.json").read_text())["objects"]
    )
