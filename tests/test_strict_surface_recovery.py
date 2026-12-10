"""CPU contract tests with real Gaussian PLY, CSR banks and sealed evidence."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.strict_surface_recovery import descriptor, export


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
    return descriptor(path)


def make_fixture(tmp_path, *, mode="add", overcap=False, unpublished=False):
    fields = (
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    )
    dtype = np.dtype([(key, "<f4") for key in fields])
    data = np.zeros(2000, dtype=dtype)
    count = 0 if mode == "empty" else 16
    angles = np.arange(count) * 2 * np.pi / max(count, 1)
    xyz = np.column_stack(
        (0.008 * np.cos(angles), 0.008 * np.sin(angles), np.zeros(count))
    ).astype(np.float32)
    for axis, key in enumerate(("x", "y", "z")):
        data[key][:count] = xyz[:, axis]
    data["opacity"] = np.float32(np.log(4.0))
    data["rot_0"] = 1
    for key in ("scale_0", "scale_1", "scale_2"):
        data[key] = np.float32(np.log(0.01))
    ply = tmp_path / "source.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 2000\n"
        + "".join(f"property float {key}\n" for key in fields)
        + "end_header\n"
    )
    ply.write_bytes(header.encode() + data.tobytes())
    source = descriptor(ply)
    bank = {
        "object_ids": np.array([7, 99], np.int32),
        "indptr": np.array([0, count, count], np.int64),
        "indices": np.arange(count, dtype=np.int64),
        "confidence": np.full(count, 0.9, np.float32),
        "timestamp_support": np.full(count, 2, np.uint16),
    }
    bank_path = tmp_path / "parent_masks.npz"
    np.savez_compressed(bank_path, **bank)
    geometry = json_file(
        tmp_path / "geometry.json", {"schema": "synthetic.geometry", "objects": [7]}
    )
    old_geometry = json_file(
        tmp_path / "prior_geometry.json", {"schema": "synthetic.prior-geometry"}
    )
    alpha = 1 / (
        1 + np.exp(-np.clip(data["opacity"][:count].astype(np.float32), -30, 30))
    )
    box = fit_native_obb(xyz, alpha * bank["confidence"], np.eye(3)) if count else None
    catalog = {
        "schema": "farm.quality-object-assembly.v1",
        "source_ply": source,
        "source_gaussian_count": len(data),
        "meters_per_scene_unit": 1.0,
        "source_row_order_preserved": True,
        "native_mask_bank": descriptor(bank_path),
        "closed_test_opened": False,
        "release_eligible": False,
        "quality_accepted": False,
        "object_id_namespace": {"geometry": geometry},
        "final_geometry": old_geometry,
        "objects": [
            {
                "object_id": 7,
                "label": "test object",
                "caption": "unchanged caption",
                "native_gaussians": count,
                "observed_obb": box,
                "source_group": {"id": 7, "namespace_sha256": geometry["sha256"]},
                "quality": {
                    "flags": [],
                    "physical_size_validated": False,
                    "mask_completeness_validated": False,
                },
                "semantic_status": "unverified_model_proposal",
            }
        ],
    }
    catalog_ref = json_file(tmp_path / "catalog.json", catalog)
    frames = [
        {"image_id": 1, "timestamp": "10", "camera_center": [-1, 0, -1]},
        {"image_id": 2, "timestamp": "20", "camera_center": [1, 0, -1]},
    ]
    config = {
        "candidate": {"maximum_radius_m": 0.3, "minimum_opacity": 0.005},
        "build": {
            "minimum_positive_weight": 0.012,
            "minimum_negative_weight": 0.01,
            "minimum_per_timestamp_purity": 0.55,
            "maximum_object_fraction": 0.005 if overcap else 0.05,
        },
        "refinement": {
            "minimum_core_neighbors": 2,
            "minimum_connection_radius_m": 0.025,
            "maximum_connection_radius_m": 0.12,
            "connection_radius_multiplier": 2.0,
            "maximum_growth_ratio": 1.0,
        },
        "split": {
            "build_minimum_baseline_m": 0.04,
            "build_minimum_angular_span_degrees": 6.0,
        },
    }
    config_ref = json_file(tmp_path / "config.json", config)
    trace = {
        "source_rows": np.array([1000, 1001], np.int64),
        "xyz_m": np.zeros((2, 3), np.float32),
        "radius_m": np.full(2, 0.01, np.float32),
        "opacity": np.full(2, 0.8, np.float32),
        "baseline_rows": np.arange(count, dtype=np.int64),
        "baseline_xyz_m": xyz,
        "baseline_radius_m": np.full(count, 0.01, np.float32),
    }
    for view in (1, 2):
        trace[f"view{view}_contributions"] = (
            np.tile([1.0, 0.0, 1.0], (2, 1)) if mode == "add" else np.zeros((2, 3))
        )
        trace[f"view{view}_mean_inside_raw"] = np.ones(2, bool)
        trace[f"view{view}_depth_gate"] = np.zeros(2, bool)
    trace_path = tmp_path / "object-0007.npz"
    np.savez_compressed(trace_path, **trace)
    native_objects = [{"object_id": 7}]
    trace_files = {"7": descriptor(trace_path)}
    frame_map = {"7": frames}
    if unpublished:
        competitor = deepcopy(trace)
        competitor.update(
            baseline_rows=np.empty(0, np.int64),
            baseline_xyz_m=np.empty((0, 3), np.float32),
            baseline_radius_m=np.empty(0, np.float32),
        )
        other = tmp_path / "object-0098.npz"
        np.savez_compressed(other, **competitor)
        trace_files["98"] = descriptor(other)
        frame_map["98"] = frames
        native_objects.append({"object_id": 98})
    native_ref = json_file(
        tmp_path / "native_input.json",
        {
            "objects": native_objects,
            "source_ply": source,
            "source_geometry": geometry,
            "meters_per_scene_unit": 1.0,
        },
    )
    protection_files = {}
    for key, values in [
        ("protected_source_rows", bank["indices"]),
        ("original_strong_claimed_source_rows", bank["indices"]),
        ("original_ambiguous_source_rows", np.empty(0, np.int64)),
    ]:
        path = tmp_path / (key + ".npy")
        np.save(path, values)
        protection_files[key] = descriptor(path)
    captured = {
        "schema": "farm.research-ungated-contributors.v3",
        "catalog": catalog_ref["path"],
        "input": native_ref["path"],
        "source_sha256": source["sha256"],
        "config": config,
        "objects": [7] if count else [],
        "hypothesis_objects": [x["object_id"] for x in native_objects],
        "frames": frame_map,
        "protection_scope": {
            "all_original_strong_claims_before_seed_gate": True,
            "all_raw_native_and_final_owned_rows": True,
            "all_input_objects_including_unpublished": True,
            "all_raw_hypothesis_contributions_captured": True,
        },
    }
    capture_ref = json_file(tmp_path / "captured.json", captured)
    capture_module = tmp_path / "capture.py"
    capture_module.write_text("# synthetic native evidence fixture\n")
    snapshot = json_file(
        tmp_path / "source_snapshot.json", {"scope": "synthetic fixture"}
    )
    command = json_file(tmp_path / "command.json", {"operation": "synthetic fixture"})
    seal = {
        "schema": "farm.native-contributor-evidence.v1",
        "capture_completed_before_sealing": True,
        "captured_manifest": capture_ref,
        "parent_catalog": catalog_ref,
        "parent_bank": descriptor(bank_path),
        "source_ply": source,
        "source_gaussian_count": len(data),
        "native_input": native_ref,
        "config": config_ref,
        "raw_native_bank": descriptor(bank_path),
        "trace_files": trace_files,
        "protection_files": protection_files,
        "producer": {
            "capture_module": descriptor(capture_module),
            "farm_source_snapshot": snapshot,
            "runtime_image": "synthetic:test",
            "command": command,
        },
    }
    seal_path = tmp_path / "sealed-evidence.json"
    json_file(seal_path, seal)
    return {
        "catalog_path": Path(catalog_ref["path"]),
        "catalog": catalog,
        "bank": bank,
        "bank_path": bank_path,
        "ply_path": ply,
        "seal_path": seal_path,
        "seal": seal,
        "trace_path": trace_path,
    }


def read_bank(path):
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def assert_same_bank(a, b):
    assert set(a) == set(b)
    for key in a:
        assert np.array_equal(a[key], b[key]), key


def test_real_ply_export_preserves_geometry_ownership_attributes_and_acyclic_bindings(
    tmp_path,
):
    fixture = make_fixture(tmp_path)
    source_sha = descriptor(fixture["ply_path"])["sha256"]
    output = tmp_path / "result"
    manifest = export(fixture["catalog_path"], fixture["seal_path"], output)
    assert manifest["added_gaussians"] == 2 and manifest["changed_objects"] == 1
    assert not manifest["quality_accepted"] and not manifest["release_eligible"]
    assert manifest["producer"]["recovery_runtime"]["numpy"] == np.__version__
    assert len(manifest["producer"]["recovery_dependencies"]) == 5
    assert descriptor(fixture["ply_path"])["sha256"] == source_sha
    assert_same_bank(read_bank(fixture["bank_path"]), fixture["bank"])
    catalog = json.loads((output / "catalog.json").read_text())
    audit = json.loads((output / "recovery_audit.json").read_text())
    row = catalog["objects"][0]
    assert row["native_gaussians"] == 18 and row["observed_obb"]["source_points"] == 18
    assert row["caption"] == fixture["catalog"]["objects"][0]["caption"]
    assert row["source_group"] == fixture["catalog"]["objects"][0]["source_group"]
    assert (
        not row["quality"]["physical_size_validated"]
        and not row["quality"]["mask_completeness_validated"]
    )
    assert catalog["source_catalog"] == fixture["seal"]["parent_catalog"]
    assert (
        catalog["prior_final_geometry"] == fixture["catalog"]["final_geometry"]
        and "final_geometry" not in catalog
    )
    assert (
        audit["admission_route"] == "raw_multiview_contribution"
        and not audit["old_depth_gate_applied_to_additions"]
    )
    assert "result_catalog" not in audit  # Catalog->audit is deliberately not circular.
    for key in ("result_catalog", "result_bank", "added_bank", "audit"):
        ref = manifest[key]
        assert descriptor(Path(ref["path"])) == ref
    current = read_bank(output / "object_masks.npz")
    positions = np.searchsorted(current["indices"], fixture["bank"]["indices"])
    for key in ("indices", "confidence", "timestamp_support"):
        assert np.array_equal(current[key][positions], fixture["bank"][key])
    assert current["object_ids"].tolist() == [7, 99] and current["indptr"].tolist() == [
        0,
        18,
        18,
    ]


@pytest.mark.parametrize(
    "mode,overcap", [("noadd", False), ("empty", False), ("add", True)]
)
def test_noadd_empty_and_existing_overcap_keep_prior_mask_and_box_exactly(
    tmp_path, mode, overcap
):
    fixture = make_fixture(tmp_path, mode=mode, overcap=overcap)
    output = tmp_path / "result"
    manifest = export(fixture["catalog_path"], fixture["seal_path"], output)
    assert manifest["added_gaussians"] == 0
    assert_same_bank(read_bank(output / "object_masks.npz"), fixture["bank"])
    catalog = json.loads((output / "catalog.json").read_text())
    assert (
        catalog["objects"][0]["observed_obb"]
        == fixture["catalog"]["objects"][0]["observed_obb"]
    )


def test_unpublished_strict_hypothesis_cannot_be_silently_ignored_by_export(tmp_path):
    fixture = make_fixture(tmp_path, unpublished=True)
    output = tmp_path / "result"
    manifest = export(fixture["catalog_path"], fixture["seal_path"], output)
    assert manifest["added_gaussians"] == 0
    audit = json.loads((output / "recovery_audit.json").read_text())
    assert audit["conflicting_source_rows"] == [1000, 1001]


@pytest.mark.parametrize("target", ["trace", "ply", "capture", "module", "protected"])
def test_tampered_sealed_inputs_fail_without_publishing_or_touching_parent(
    tmp_path, target
):
    fixture = make_fixture(tmp_path)
    before = descriptor(fixture["bank_path"])
    output = tmp_path / "result"
    path = {
        "trace": fixture["trace_path"],
        "ply": fixture["ply_path"],
        "capture": Path(fixture["seal"]["captured_manifest"]["path"]),
        "module": Path(fixture["seal"]["producer"]["capture_module"]["path"]),
        "protected": Path(
            fixture["seal"]["protection_files"]["protected_source_rows"]["path"]
        ),
    }[target]
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError):
        export(fixture["catalog_path"], fixture["seal_path"], output)
    assert not output.exists() and descriptor(fixture["bank_path"]) == before


def test_wrong_parent_and_existing_output_are_rejected(tmp_path):
    fixture = make_fixture(tmp_path)
    copy = tmp_path / "other_catalog.json"
    copy.write_bytes(fixture["catalog_path"].read_bytes())
    with pytest.raises(ValueError):
        export(copy, fixture["seal_path"], tmp_path / "result")
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep").write_text("user data")
    with pytest.raises(ValueError):
        export(fixture["catalog_path"], fixture["seal_path"], output)
    assert (output / "keep").read_text() == "user data"


def test_complete_empty_catalog_and_bank_export_as_noop(tmp_path):
    fixture = make_fixture(tmp_path, mode="empty")
    fixture["catalog"]["objects"] = []
    empty = {
        **fixture["bank"],
        "object_ids": np.empty(0, np.int32),
        "indptr": np.array([0], np.int64),
    }
    np.savez_compressed(fixture["bank_path"], **empty)
    fixture["catalog"]["native_mask_bank"] = descriptor(fixture["bank_path"])
    json_file(fixture["catalog_path"], fixture["catalog"])
    seal = fixture["seal"]
    seal["parent_catalog"] = descriptor(fixture["catalog_path"])
    seal["parent_bank"] = descriptor(fixture["bank_path"])
    seal["raw_native_bank"] = seal["parent_bank"]
    capture_path = Path(seal["captured_manifest"]["path"])
    capture = json.loads(capture_path.read_text())
    capture["objects"] = []
    seal["captured_manifest"] = json_file(capture_path, capture)
    json_file(fixture["seal_path"], seal)
    result = export(fixture["catalog_path"], fixture["seal_path"], tmp_path / "result")
    assert result["added_gaussians"] == 0
    assert_same_bank(read_bank(tmp_path / "result/object_masks.npz"), empty)


def test_quality_command_is_explicit_and_routes_without_changing_existing_profiles(
    monkeypatch,
):
    from farm_runtime.quality import cli, strict_surface_recovery

    observed = []
    monkeypatch.setattr(
        strict_surface_recovery, "main", lambda argv: observed.append(argv) or 37
    )
    assert cli.main(["strict-surface-recovery", "--catalog", "parent.json"]) == 37
    assert observed == [["--catalog", "parent.json"]]


def test_numeric_scale_binding_is_checked_even_when_no_rows_would_be_added(tmp_path):
    fixture = make_fixture(tmp_path, mode="noadd")
    native_path = Path(fixture["seal"]["native_input"]["path"])
    native = json.loads(native_path.read_text())
    native["meters_per_scene_unit"] = 2.0
    fixture["seal"]["native_input"] = json_file(native_path, native)
    json_file(fixture["seal_path"], fixture["seal"])
    with pytest.raises(ValueError, match="different reconstruction scales"):
        export(fixture["catalog_path"], fixture["seal_path"], tmp_path / "result")
    assert not (tmp_path / "result").exists()
