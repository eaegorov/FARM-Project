import json
from pathlib import Path

import numpy as np
import pytest

from farm_runtime.quality import studio_result
from farm_runtime.quality_baseline import describe_file


def make_catalog(tmp_path, *, producer=None):
    keys = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    vertices = np.zeros(12, dtype=[(key, "<f4") for key in keys])
    vertices["rot_0"] = 1
    source = tmp_path / "source.ply"
    source.write_bytes((
        "ply\nformat binary_little_endian 1.0\nelement vertex 12\n"
        + "".join(f"property float {key}\n" for key in keys) + "end_header\n"
    ).encode() + vertices.tobytes())
    bank = dict(
        object_ids=np.array([-2, 7, 9], dtype=np.int32),
        indptr=np.array([0, 1, 3, 3], dtype=np.int64),
        indices=np.array([4, 1, 7], dtype=np.int64),
        confidence=np.array([.5, .25, 1], dtype=np.float32),
        timestamp_support=np.array([2, 3, 4], dtype=np.uint16),
    )
    bank_path = tmp_path / "bank.npz"
    np.savez_compressed(bank_path, **bank)
    catalog = dict(
        schema="farm.quality-object-assembly.v1",
        source_row_order_preserved=True,
        source_ply=describe_file(source), source_gaussian_count=12,
        meters_per_scene_unit=2.0,
        native_mask_bank={**describe_file(bank_path), "path": bank_path.name},
        objects=[dict(object_id=-2, label="control", native_gaussians=1),
                 dict(object_id=7, label="thin object", native_gaussians=2),
                 dict(object_id=10, label="empty hypothesis", native_gaussians=0)],
    )
    if producer is not None:
        catalog["producer"] = producer
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    return path, bank


def rewrite_bank(catalog_path, bank):
    doc = json.loads(catalog_path.read_text())
    target = catalog_path.parent / doc["native_mask_bank"]["path"]
    np.savez_compressed(target, **bank)
    doc["native_mask_bank"] = {**describe_file(target), "path": target.name}
    catalog_path.write_text(json.dumps(doc))


def test_export_preserves_original_rows_attributes_and_provenance(tmp_path):
    catalog, bank = make_catalog(tmp_path)
    original = catalog.read_bytes()
    output = tmp_path / "bundle"
    result = studio_result.export(catalog, output)
    assert (output / "catalog.json").read_bytes() == original
    assert set(p.name for p in output.iterdir()) == {
        "catalog.json", "manifest.json", *(f"{key}.npy" for key in bank),
    }
    assert result["coordinate_frame"] == "original_source_ply"
    assert result["source_row_addressing"] == "original_ply_row"
    assert result["meters_per_scene_unit"] == 2.0
    assert result["scale_verified"] is False
    assert result["provenance"]["processing_source_status"] == "not_recorded"
    assert result["provenance"]["processing_source"] is None
    for key, values in bank.items():
        path = output / f"{key}.npy"
        loaded = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(loaded, values)
        assert loaded.dtype == np.dtype(studio_result.ARRAY_DTYPES[key])
        ref = result["arrays"][key]
        assert ref["count"] == len(values)
        assert ref["sha256"] == describe_file(path)["sha256"]
        assert ref["path"] == path.name


def test_recorded_producer_not_replaced_by_exporter(tmp_path):
    producer = {"snapshot_tree_sha256": "a" * 64, "processing_ref": "old-run"}
    catalog, _ = make_catalog(tmp_path, producer=producer)
    provenance = studio_result.export(catalog, tmp_path / "bundle")["provenance"]
    assert provenance["processing_source"] == producer
    assert provenance["processing_source_status"] == "catalog_recorded"
    assert "src/farm_runtime/quality/studio_result.py" in provenance["exporter"]["implementation_sha256"]


@pytest.mark.parametrize("column,values", [
    ("indices", np.array([4, 4, 7], np.int64)),
    ("indices", np.array([4, 1, 12], np.int64)),
    ("confidence", np.array([.5, np.nan, 1], np.float32)),
    ("confidence", np.array([.5, 1.1, 1], np.float32)),
    ("confidence", np.array([.5, .1, 1], np.float64)),
    ("timestamp_support", np.array([2, -1, 4], np.int32)),
    ("timestamp_support", np.array([2, 65536, 4], np.uint32)),
    ("timestamp_support", np.array([2., 3., 4.], np.float32)),
])
def test_invalid_or_lossy_bank_is_not_exported(tmp_path, column, values):
    catalog, bank = make_catalog(tmp_path)
    bank[column] = values
    rewrite_bank(catalog, bank)
    with pytest.raises(ValueError):
        studio_result.export(catalog, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
    assert not list(tmp_path.glob(".farm-studio-export-*"))


@pytest.mark.parametrize("change", [
    {"source_row_order_preserved": False}, {"source_gaussian_count": 11},
    {"source_gaussian_count": True}, {"meters_per_scene_unit": True},
    {"meters_per_scene_unit": float("inf")},
    {"objects": [dict(object_id=7, native_gaussians=1)]},
    {"objects": [dict(object_id=True, native_gaussians=3)]},
])
def test_invalid_binding_is_not_exported(tmp_path, change):
    catalog, _ = make_catalog(tmp_path)
    doc = json.loads(catalog.read_text())
    doc.update(change)
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        studio_result.export(catalog, tmp_path / "bundle")


def test_source_reordering_cannot_reuse_old_bank(tmp_path):
    catalog, _ = make_catalog(tmp_path)
    source = tmp_path / "source.ply"
    data = bytearray(source.read_bytes())
    data[-1] ^= 1
    source.write_bytes(data)
    with pytest.raises(ValueError):
        studio_result.export(catalog, tmp_path / "bundle")


def test_export_forces_full_source_hash_with_a_run_cache(monkeypatch, tmp_path):
    catalog, _ = make_catalog(tmp_path)
    calls = []
    original = studio_result.describe_file
    def describe(path, **kwargs):
        calls.append((Path(path).name, kwargs.get('force_full', False)))
        return original(path, **kwargs)
    monkeypatch.setattr(studio_result, 'describe_file', describe)
    monkeypatch.setenv('FARM_RUN_FINGERPRINT_CACHE', str(tmp_path/'cache'))
    studio_result.export(catalog, tmp_path/'bundle')
    assert ('source.ply', True) in calls


@pytest.mark.parametrize("target", ["source_ply", "native_mask_bank"])
@pytest.mark.parametrize("bad_size", [1, True, 1.0, -1])
def test_invalid_bound_byte_count_is_rejected(tmp_path, target, bad_size):
    catalog, _ = make_catalog(tmp_path)
    doc = json.loads(catalog.read_text())
    doc[target]["bytes"] = bad_size
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        studio_result.export(catalog, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("invalid_producer", ["old-run", ["old-run"], False])
def test_invalid_producer_is_rejected(tmp_path, invalid_producer):
    catalog, _ = make_catalog(tmp_path, producer=invalid_producer)
    with pytest.raises(ValueError, match="producer must be an object"):
        studio_result.export(catalog, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("invalid", [
    '"source_gaussian_count": 999, "source_gaussian_count": 12',
    '"extra": NaN, "source_gaussian_count": 12',
    '"extra": 1e999, "source_gaussian_count": 12',
])
def test_ambiguous_or_nonfinite_catalog_json_is_rejected(tmp_path, invalid):
    catalog, _ = make_catalog(tmp_path)
    catalog.write_text(catalog.read_text().replace('"source_gaussian_count": 12', invalid))
    with pytest.raises(ValueError):
        studio_result.export(catalog, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_existing_output_is_untouched(tmp_path):
    catalog, _ = make_catalog(tmp_path)
    output = tmp_path / "bundle"
    output.mkdir()
    marker = output / "user-file"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="new studio-result"):
        studio_result.export(catalog, output)
    assert marker.read_text() == "keep"


def test_failed_publication_cleans_only_new_bundle(tmp_path, monkeypatch):
    catalog, _ = make_catalog(tmp_path)
    output = tmp_path / "bundle"
    rename = studio_result.os.rename

    def failing_rename(source, target):
        if Path(target).name == "indices.npy":
            raise OSError("simulated I/O failure")
        return rename(source, target)

    monkeypatch.setattr(studio_result.os, "rename", failing_rename)
    with pytest.raises(OSError, match="simulated I/O"):
        studio_result.export(catalog, output)
    assert not output.exists()
    assert catalog.exists()
    assert (tmp_path / "source.ply").exists()
    assert not list(tmp_path.glob(".farm-studio-export-*"))
