"""Export exact FARM ownership for native consumers; no inference or approvals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality_baseline import describe_file
from tools.farm_shaper_bridge.common import open_graphdeco_ply


ARRAY_DTYPES = {
    "object_ids": "<i4", "indptr": "<i8", "indices": "<i8",
    "confidence": "<f4", "timestamp_support": "<u2",
}


def _parse_catalog(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate catalog key: {key}")
            result[key] = value
        return result

    def finite(token):
        value = float(token)
        if not np.isfinite(value):
            raise ValueError("nonfinite catalog number")
        return value

    return json.loads(data, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)


def _checked_artifact(descriptor, catalog_path):
    if (
        not isinstance(descriptor, dict)
        or not isinstance(descriptor.get("path"), str)
        or not descriptor["path"] or "\0" in descriptor["path"]
        or type(descriptor.get("bytes")) is not int or descriptor["bytes"] < 0
        or not isinstance(descriptor.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", descriptor["sha256"])
    ):
        raise ValueError("invalid catalog artifact descriptor")
    path = resolve_catalog_file(descriptor, catalog_path)
    if path.stat().st_size != descriptor["bytes"]:
        raise ValueError("catalog artifact byte count differs")
    return path


def _stable_stat(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _integer(value, name, *, positive=False):
    if type(value) is not int or not (int(positive) <= value <= 2**53 - 1):
        raise ValueError(f"invalid {name}")
    return value


def _canonical_bank(bank, count):
    validate_instance_bank(bank, source_count=count)
    confidence, support = bank["confidence"], bank["timestamp_support"]
    if (
        confidence.dtype.kind != "f" or not np.isfinite(confidence).all()
        or np.any(confidence < 0) or np.any(confidence > 1)
        or support.dtype.kind not in "iu" or np.any(support < 0)
        or np.any(support > np.iinfo(np.uint16).max)
    ):
        raise ValueError("invalid ownership confidence or timestamp support")
    result = {}
    for key, dtype in ARRAY_DTYPES.items():
        values = bank[key].astype(dtype)
        if not np.array_equal(values, bank[key]):
            raise ValueError(f"lossy conversion of {key}")
        result[key] = values
    return result


def _check_objects(catalog, bank):
    slots = {
        int(oid): int(bank["indptr"][i + 1] - bank["indptr"][i])
        for i, oid in enumerate(bank["object_ids"])
    }
    seen = set()
    for item in catalog["objects"]:
        oid = item["object_id"]
        if type(oid) is not int or not -(2**31) <= oid < 2**31 or oid in seen:
            raise ValueError("invalid or duplicate catalog object ID")
        seen.add(oid)
        n = _integer(item["native_gaussians"], "catalog membership count")
        if slots.get(oid, 0) != n:
            raise ValueError("catalog membership count differs from bank")
    if any(n and oid not in seen for oid, n in slots.items()):
        raise ValueError("nonempty bank slot has no catalog identity")


def _exporter_provenance(catalog):
    root = Path(__file__).resolve().parents[3]
    files = [
        Path(__file__).resolve(),
        root / "src/farm_runtime/instance_bank.py",
        root / "src/farm_runtime/quality/final_geometry.py",
        root / "src/farm_runtime/quality_baseline.py",
        root / "tools/farm_shaper_bridge/common.py",
    ]
    exporter = {"implementation_sha256": {
        p.relative_to(root).as_posix(): describe_file(p)["sha256"] for p in files
    }}
    for key, args in (("git_head", ["rev-parse", "HEAD"]),
                      ("git_branch", ["branch", "--show-current"])):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True,
                text=True, timeout=5, check=False,
            )
            exporter[key] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            exporter[key] = None
    producer = catalog.get("producer")
    if producer is not None and not isinstance(producer, dict):
        raise ValueError("recorded producer must be an object")
    return {
        "processing_source_status": "catalog_recorded" if producer is not None else "not_recorded",
        "processing_source": producer,
        "exporter": exporter,
    }


def export(catalog_path, output):
    catalog_path, output = Path(catalog_path).resolve(strict=True), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("new studio-result output required")
    catalog_bytes = catalog_path.read_bytes()
    catalog = _parse_catalog(catalog_bytes)
    if catalog.get("schema") not in (
        "farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1",
    ) or catalog.get("source_row_order_preserved") is not True:
        raise ValueError("catalog must preserve original source rows")
    count = _integer(catalog["source_gaussian_count"], "source Gaussian count", positive=True)
    scale = catalog["meters_per_scene_unit"]
    if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("positive finite recorded reconstruction scale required")
    source_path = _checked_artifact(catalog["source_ply"], catalog_path)
    if describe_file(source_path, force_full=True)['sha256'] != catalog['source_ply']['sha256']:
        raise ValueError('source PLY content differs from catalog at final export')
    source_stat = _stable_stat(source_path)
    ply = open_graphdeco_ply(source_path)
    if ply.count != count:
        raise ValueError("source PLY count differs from catalog")
    bank_path = _checked_artifact(catalog["native_mask_bank"], catalog_path)
    with np.load(bank_path, allow_pickle=False) as raw:
        bank = _canonical_bank({key: raw[key] for key in ARRAY_DTYPES}, count)
    if describe_file(bank_path)["sha256"] != catalog["native_mask_bank"]["sha256"]:
        raise ValueError("bank changed during export")
    _check_objects(catalog, bank)
    if catalog_path.read_bytes() != catalog_bytes or _stable_stat(source_path) != source_stat:
        raise ValueError("source or catalog changed during export")
    manifest = {
        "schema": "farm.studio-result.v1",
        "source_ply": {key: (str(source_path) if key == "path" else catalog["source_ply"][key])
                       for key in ("path", "bytes", "sha256")},
        "source_gaussian_count": count,
        "source_row_addressing": "original_ply_row",
        "coordinate_frame": "original_source_ply",
        "meters_per_scene_unit": scale,
        "scale_verified": False,
        "provenance": _exporter_provenance(catalog),
        "arrays": {},
        "catalog": {
            "path": "catalog.json", "bytes": len(catalog_bytes),
            "sha256": hashlib.sha256(catalog_bytes).hexdigest(),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".farm-studio-export-", dir=output.parent) as tmp:
        stage = Path(tmp)
        (stage / "catalog.json").write_bytes(catalog_bytes)
        for key, values in bank.items():
            path = stage / f"{key}.npy"
            np.save(path, values, allow_pickle=False)
            manifest["arrays"][key] = {
                **describe_file(path), "path": path.name,
                "dtype": ARRAY_DTYPES[key], "count": len(values),
            }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        output.mkdir()
        published = []
        try:
            for name in ("catalog.json", *(f"{key}.npy" for key in ARRAY_DTYPES), "manifest.json"):
                os.rename(stage / name, output / name)
                published.append(output / name)
        except BaseException:
            for path in reversed(published):
                path.unlink()
            output.rmdir()
            raise
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = export(args.catalog, args.output)
    print(json.dumps({
        "manifest": str(args.output / "manifest.json"),
        "objects": result["arrays"]["object_ids"]["count"],
        "memberships": result["arrays"]["indices"]["count"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
