"""Explicit post-catalog CPU surface recovery from sealed native evidence.

No capture/model execution, depth-gate replacement or automatic quality approval.
"""

import argparse
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import scipy

from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality_baseline import write_json
from tools.farm_shaper_bridge.common import open_graphdeco_ply

from . import strict_recovery_engine as recovery_engine


def descriptor(path):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(8 * 1024**2):
            h.update(data)
    after = path.stat()
    fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if fields(before) != fields(after):
        raise ValueError("evidence changed while hashing")
    return {"path": str(path), "bytes": after.st_size, "sha256": h.hexdigest()}


def checked(ref):
    actual = descriptor(Path(ref["path"]))
    if actual["bytes"] != ref["bytes"] or actual["sha256"] != ref["sha256"]:
        raise ValueError("sealed evidence content differs: " + str(ref["path"]))
    return Path(actual["path"])


def identity(ref):
    return str(Path(ref["path"]).resolve()), ref["bytes"], ref["sha256"]


class TraceFiles(Mapping):
    def __init__(self, paths):
        self.paths = paths

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, key):
        with np.load(self.paths[key], allow_pickle=False) as data:
            return {name: data[name] for name in data.files}


def load_evidence(seal_path, *, verify_source=True):
    seal_path = Path(seal_path)
    seal = json.loads(seal_path.read_text())
    if (
        seal.get("schema") != "farm.native-contributor-evidence.v1"
        or seal.get("capture_completed_before_sealing") is not True
    ):
        raise ValueError("completed sealed contributor evidence required")
    manifest = json.loads(checked(seal["captured_manifest"]).read_text())
    required = (
        "all_original_strong_claims_before_seed_gate",
        "all_raw_native_and_final_owned_rows",
        "all_input_objects_including_unpublished",
        "all_raw_hypothesis_contributions_captured",
    )
    if manifest.get("schema") != "farm.research-ungated-contributors.v3" or any(
        manifest.get("protection_scope", {}).get(key) is not True for key in required
    ):
        raise ValueError(
            "all original native hypotheses and quarantine must be captured"
        )
    catalog_path = checked(seal["parent_catalog"])
    catalog = json.loads(catalog_path.read_text())
    bank_path = checked(seal["parent_bank"])
    source_ref = seal["source_ply"]
    if (
        identity(catalog["source_ply"]) != identity(source_ref)
        or catalog["source_gaussian_count"] != seal["source_gaussian_count"]
    ):
        raise ValueError("source catalog/evidence binding differs")
    if verify_source:
        checked(source_ref)
    native = json.loads(checked(seal["native_input"]).read_text())
    if identity(native["source_ply"]) != identity(source_ref):
        raise ValueError("native source binding differs")
    if native.get("meters_per_scene_unit") != catalog.get("meters_per_scene_unit"):
        raise ValueError(
            "native evidence and parent catalog use different reconstruction scales"
        )
    config = json.loads(checked(seal["config"]).read_text())
    if config != manifest["config"]:
        raise ValueError("captured embedded configuration differs")
    namespace = catalog["object_id_namespace"]["geometry"]["sha256"]
    if native["source_geometry"]["sha256"] != namespace:
        raise ValueError("native geometry namespace differs")
    raw_ids = [row["object_id"] for row in native["objects"]]
    if len(raw_ids) != len(set(raw_ids)) or set(raw_ids) != set(
        manifest["hypothesis_objects"]
    ):
        raise ValueError("not every original native hypothesis was captured")
    if set(map(str, raw_ids)) != set(manifest["frames"]) or set(
        map(str, raw_ids)
    ) != set(seal["trace_files"]):
        raise ValueError("trace/frame coverage differs from the complete native input")
    active = {
        row["object_id"] for row in catalog["objects"] if row["native_gaussians"] > 0
    }
    if active != set(manifest["objects"]):
        raise ValueError("active canonical target set differs")
    if Path(manifest["catalog"]).resolve() != catalog_path:
        raise ValueError("capture parent catalog path differs")
    if (
        Path(manifest["input"]).resolve()
        != Path(seal["native_input"]["path"]).resolve()
    ):
        raise ValueError("capture native input differs")
    if manifest["source_sha256"] != source_ref["sha256"]:
        raise ValueError("capture source SHA differs")
    parent_ref = catalog["native_mask_bank"]
    parent_path = Path(parent_ref["path"])
    if not parent_path.is_absolute():
        parent_path = catalog_path.parent / parent_path
    if identity({**parent_ref, "path": str(parent_path)}) != identity(
        seal["parent_bank"]
    ):
        raise ValueError("parent bank binding differs")
    paths = {int(key): checked(ref) for key, ref in seal["trace_files"].items()}
    traces = TraceFiles(paths)
    protections = {
        key: np.load(checked(ref), allow_pickle=False)
        for key, ref in seal["protection_files"].items()
    }
    protected = protections["protected_source_rows"]
    for key in (
        "original_strong_claimed_source_rows",
        "original_ambiguous_source_rows",
    ):
        if not np.isin(protections[key], protected).all():
            raise ValueError("original claim quarantine is incomplete")
    if seal.get("raw_native_bank"):
        checked(seal["raw_native_bank"])
    producer = seal["producer"]
    for key in ("capture_module", "farm_source_snapshot", "command"):
        checked(producer[key])
    if not producer.get("runtime_image"):
        raise ValueError("capture runtime provenance required")
    with np.load(bank_path, allow_pickle=False) as data:
        bank = {name: data[name] for name in data.files}
    if not np.isin(bank["indices"], protected).all():
        raise ValueError("existing owners absent from protection")
    slots = {int(oid): i for i, oid in enumerate(bank["object_ids"])}
    baselines = {}
    for owner in active:
        if owner not in paths or owner not in slots:
            raise ValueError("canonical baseline geometry is unavailable")
        with np.load(paths[owner], allow_pickle=False) as data:
            baseline = {
                new: data[old]
                for new, old in [
                    ("source_rows", "baseline_rows"),
                    ("xyz_m", "baseline_xyz_m"),
                    ("radius_m", "baseline_radius_m"),
                ]
            }
        i = slots[owner]
        ids = bank["indices"][bank["indptr"][i] : bank["indptr"][i + 1]]
        if not np.array_equal(ids, baseline["source_rows"]):
            raise ValueError("canonical trace anchors differ from bank")
        baselines[owner] = baseline
    return {
        "seal": seal,
        "seal_ref": descriptor(seal_path),
        "manifest": manifest,
        "catalog": catalog,
        "catalog_path": catalog_path,
        "bank": bank,
        "traces": traces,
        "frames": {int(key): value for key, value in manifest["frames"].items()},
        "baselines": baselines,
        "config": config,
        "protected": protected,
        "source_verified_by_this_load": verify_source,
    }


def assemble_banks(bank, proposals):
    columns = ("indices", "confidence", "timestamp_support")
    full = {key: [] for key in columns}
    new = {key: [] for key in columns}
    counts = []
    new_counts = []
    for i, owner in enumerate(bank["object_ids"]):
        sl = slice(bank["indptr"][i], bank["indptr"][i + 1])
        proposal = proposals.get(int(owner))
        addition = (
            {
                "indices": proposal["source_rows"],
                "confidence": proposal["confidence"],
                "timestamp_support": proposal["timestamp_support"],
            }
            if proposal
            else {key: np.empty(0, dtype=bank[key].dtype) for key in columns}
        )
        rows = np.r_[bank["indices"][sl], addition["indices"]]
        order = np.argsort(rows, kind="stable")
        for key in columns:
            full[key].append(
                np.r_[bank[key][sl], addition[key]].astype(bank[key].dtype, copy=False)[
                    order
                ]
            )
            new[key].append(addition[key].astype(bank[key].dtype, copy=False))
        counts.append(len(rows))
        new_counts.append(len(addition["indices"]))
    complete = {
        "object_ids": bank["object_ids"].copy(),
        "indptr": np.r_[0, np.cumsum(counts)].astype(bank["indptr"].dtype),
    }
    added = {
        "object_ids": bank["object_ids"].copy(),
        "indptr": np.r_[0, np.cumsum(new_counts)].astype(bank["indptr"].dtype),
    }
    for key in columns:
        complete[key] = (
            np.concatenate(full[key])
            if full[key]
            else np.empty(0, dtype=bank[key].dtype)
        )
        added[key] = (
            np.concatenate(new[key]) if new[key] else np.empty(0, dtype=bank[key].dtype)
        )
    if len(np.unique(complete["indices"])) != len(complete["indices"]):
        raise ValueError("recovery ownership conflict")
    for i in range(len(bank["object_ids"])):
        old = slice(bank["indptr"][i], bank["indptr"][i + 1])
        current = slice(complete["indptr"][i], complete["indptr"][i + 1])
        positions = np.searchsorted(complete["indices"][current], bank["indices"][old])
        for key in columns:
            if not np.array_equal(complete[key][current][positions], bank[key][old]):
                raise ValueError("old row or attribute changed")
    return complete, added


def _sync_directory(path):
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _source_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _result_ref(staged, output):
    return {**descriptor(staged), "path": str(output / staged.name)}


def _validated_parent(catalog, bank):
    if catalog.get("schema") not in (
        "farm.quality-object-assembly.v1",
        "farm.quality-scene-catalog.v1",
    ):
        raise ValueError("supported native quality catalog required")
    if (
        catalog.get("closed_test_opened") is not False
        or catalog.get("release_eligible") is not False
        or catalog.get("source_row_order_preserved") is not True
    ):
        raise ValueError(
            "development catalog preserving the original source row namespace required"
        )
    if set(bank) != {
        "object_ids",
        "indptr",
        "indices",
        "confidence",
        "timestamp_support",
    }:
        raise ValueError("unknown bank attributes cannot be silently discarded")
    validate_instance_bank(bank, source_count=catalog["source_gaussian_count"])
    if (
        not np.isfinite(bank["confidence"]).all()
        or np.any(bank["confidence"] < 0)
        or np.any(bank["confidence"] > 1)
        or bank["timestamp_support"].dtype.kind not in "iu"
    ):
        raise ValueError("finite confidence and integer timestamp support required")
    counts = {
        int(oid): int(bank["indptr"][i + 1] - bank["indptr"][i])
        for i, oid in enumerate(bank["object_ids"])
    }
    records = {row["object_id"]: row for row in catalog["objects"]}
    if len(records) != len(catalog["objects"]):
        raise ValueError("duplicate catalog identities")
    if any(count and oid not in records for oid, count in counts.items()):
        raise ValueError("nonempty native bank slot lacks catalog identity")
    for oid, row in records.items():
        if counts.get(oid, 0) != row["native_gaussians"]:
            raise ValueError("catalog counts differ from parent memberships")
        if row["native_gaussians"] and row.get("observed_obb") is None:
            raise ValueError("nonempty parent mask lacks its observed orientation")
        if not row["native_gaussians"] and row.get("observed_obb") is not None:
            raise ValueError("empty parent mask has stale observed geometry")
    scale = catalog.get("meters_per_scene_unit")
    if type(scale) not in (float, int) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("finite positive reconstruction-coordinate scale required")


def export(catalog_path, evidence_path, output):
    """Publish a new immutable development result; never replace the parent."""
    started = time.monotonic()
    catalog_path = Path(catalog_path).resolve(strict=True)
    evidence_path = Path(evidence_path).resolve(strict=True)
    output = Path(output).resolve(strict=False)
    if output.exists() or output.is_symlink():
        raise ValueError("new recovery output directory required")
    ctx = load_evidence(evidence_path, verify_source=True)
    parent_ref = descriptor(catalog_path)
    if identity(parent_ref) != identity(ctx["seal"]["parent_catalog"]):
        raise ValueError("explicit parent catalog differs from sealed capture")
    catalog, bank = ctx["catalog"], ctx["bank"]
    _validated_parent(catalog, bank)
    scene = recovery_engine.select_scene_recovery(
        ctx["traces"],
        ctx["frames"],
        ctx["baselines"],
        ctx["config"],
        ctx["protected"],
        catalog,
    )
    recovered, added = assemble_banks(bank, scene["proposals"])
    validate_instance_bank(recovered, source_count=catalog["source_gaussian_count"])
    source_path = Path(ctx["seal"]["source_ply"]["path"]).resolve(strict=True)
    source_identity = _source_identity(source_path)
    ply = open_graphdeco_ply(source_path)
    if ply.count != catalog["source_gaussian_count"]:
        raise ValueError("source PLY count differs")
    result = deepcopy(catalog)
    scale = float(catalog["meters_per_scene_unit"])
    slots = {int(oid): i for i, oid in enumerate(recovered["object_ids"])}
    old_slots = {int(oid): i for i, oid in enumerate(bank["object_ids"])}
    changed = []
    for row in result["objects"]:
        owner = row["object_id"]
        proposal = scene["proposals"].get(owner)
        if proposal is None or not len(proposal["source_rows"]):
            continue
        i = slots[owner]
        sl = slice(recovered["indptr"][i], recovered["indptr"][i + 1])
        ids = recovered["indices"][sl]
        raw = ply.data[ids]
        xyz = (
            np.column_stack([raw[key] for key in ("x", "y", "z")]).astype(np.float32)
            * scale
        )
        opacity = 1 / (
            1 + np.exp(-np.clip(raw["opacity"].astype(np.float32), -30.0, 30.0))
        )
        old_i = old_slots[owner]
        old = slice(bank["indptr"][old_i], bank["indptr"][old_i + 1])
        prior_positions = np.searchsorted(ids, bank["indices"][old])
        box = row["observed_obb"]
        prior = fit_native_obb(
            xyz[prior_positions],
            opacity[prior_positions] * bank["confidence"][old],
            box["rotation_world_from_box"],
            tail_fraction=box["tail_fraction"],
        )
        if box["source_points"] != len(prior_positions) or any(
            not np.allclose(box[key], prior[key], rtol=1e-6, atol=1e-7)
            for key in ("center_m", "dimensions_m")
        ):
            raise ValueError("parent OBB does not match exact source memberships")
        selected_positions = np.searchsorted(ids, proposal["source_rows"])
        if not np.allclose(
            xyz[selected_positions], proposal["xyz_m"], rtol=1e-6, atol=1e-7
        ):
            raise ValueError("admitted trace source geometry differs from PLY rows")
        fitted = fit_native_obb(
            xyz,
            opacity * recovered["confidence"][sl],
            box["rotation_world_from_box"],
            tail_fraction=box["tail_fraction"],
        )
        row["native_gaussians"] = len(ids)
        row["observed_obb"] = fitted
        quality = row.setdefault("quality", {})
        flags = set(quality.get("flags", [])) - {"observed_extent_tail_sensitive"}
        if fitted["extent_stability"]["sensitive_axes"]:
            flags.add("observed_extent_tail_sensitive")
        quality.update(
            flags=sorted(flags),
            physical_size_validated=False,
            mask_completeness_validated=False,
        )
        row["strict_surface_recovery"] = {
            "added_gaussians": len(proposal["source_rows"]),
            "admission_route": "raw_multiview_contribution",
            "old_depth_gate_applied_to_additions": False,
            "quality_accepted": False,
        }
        changed.append(owner)
    if _source_identity(source_path) != source_identity:
        raise ValueError("source changed during recovery export")
    for row in result["objects"]:
        alternative = row.get("alternative_scope")
        if alternative:
            path = resolve_catalog_file(alternative["bank"], catalog_path)
            alternative["bank"] = descriptor(path)
    if result.get("raw_native_mask_bank"):
        result["raw_native_mask_bank"] = descriptor(
            resolve_catalog_file(result["raw_native_mask_bank"], catalog_path)
        )
    if "final_geometry" in result:
        result["prior_final_geometry"] = result.pop("final_geometry")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".strict-surface-recovery-", dir=output.parent
    ) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        np.savez_compressed(staged / "object_masks.npz", **recovered)
        np.savez_compressed(staged / "added_masks.npz", **added)
        result_bank = _result_ref(staged / "object_masks.npz", output)
        added_bank = _result_ref(staged / "added_masks.npz", output)
        objects = []
        for owner, proposal in scene["proposals"].items():
            objects.append(
                {
                    "object_id": owner,
                    "added_source_rows": proposal["source_rows"].tolist(),
                    "proof_raw_hypotheses": proposal["raw_hypothesis"].tolist(),
                    **proposal["audit"],
                }
            )
        audit = {
            "schema": "farm.strict-contributor-recovery-audit.v1",
            "parent_catalog": parent_ref,
            "parent_bank": ctx["seal"]["parent_bank"],
            "source_ply": ctx["seal"]["source_ply"],
            "evidence": ctx["seal_ref"],
            "result_bank": result_bank,
            "added_bank": added_bank,
            "scene": scene["audit"],
            "objects": objects,
            "conflicting_source_rows": scene["conflicting_source_rows"].tolist(),
            "inactive_eligible_source_rows": scene[
                "inactive_eligible_source_rows"
            ].tolist(),
            "raw_hypothesis_audits": {
                str(raw_id): proof["audit"]
                for raw_id, proof in scene["raw_eligibility"].items()
            },
            "admission_route": "raw_multiview_contribution",
            "old_depth_gate_applied_to_additions": False,
            "baseline_depth_gate_unchanged": True,
            "all_prior_memberships_retained": True,
            "all_prior_attributes_retained": True,
            "quality_accepted": False,
            "release_eligible": False,
        }
        write_json(staged / "recovery_audit.json", audit)
        audit_ref = _result_ref(staged / "recovery_audit.json", output)
        result.update(
            source_catalog=parent_ref,
            native_mask_bank={**result_bank, "path": "object_masks.npz"},
            native_bank_source=ctx["seal"]["parent_bank"],
            native_bank_stage="strict_surface_recovery",
            source_memberships_preserved_exactly=not len(added["indices"]),
            all_prior_memberships_retained=True,
            all_prior_attributes_retained=True,
            strict_surface_recovery={**audit_ref, "path": "recovery_audit.json"},
            quality_accepted=False,
            release_eligible=False,
        )
        write_json(staged / "catalog.json", result)
        manifest = {
            "schema": "farm.strict-contributor-recovery.v1",
            "status": "completed",
            "operation": "strict_surface_recovery",
            "parent_catalog": parent_ref,
            "parent_bank": ctx["seal"]["parent_bank"],
            "source_ply": ctx["seal"]["source_ply"],
            "native_input": ctx["seal"]["native_input"],
            "config": ctx["seal"]["config"],
            "evidence": ctx["seal_ref"],
            "result_catalog": _result_ref(staged / "catalog.json", output),
            "result_bank": result_bank,
            "added_bank": added_bank,
            "audit": audit_ref,
            "source_gaussian_count": ply.count,
            "added_gaussians": len(added["indices"]),
            "changed_objects": len(changed),
            "producer": {
                "native_source_snapshot": ctx["seal"]["producer"][
                    "farm_source_snapshot"
                ],
                "native_capture": ctx["seal"]["producer"],
                "recovery_modules": [
                    descriptor(Path(__file__)),
                    descriptor(Path(recovery_engine.__file__)),
                ],
                "recovery_dependencies": [
                    descriptor(Path(sys.modules[function.__module__].__file__))
                    for function in (
                        fit_native_obb,
                        validate_instance_bank,
                        resolve_catalog_file,
                        write_json,
                        open_graphdeco_ply,
                    )
                ],
                "recovery_runtime": {
                    "python": sys.version,
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                },
                "source_snapshot_scope": "Native capture source; current recovery code/dependencies are bound by their module hashes.",
            },
            "all_prior_memberships_retained": True,
            "all_prior_attributes_retained": True,
            "quality_accepted": False,
            "release_eligible": False,
            "closed_test_opened": False,
            "seconds": time.monotonic() - started,
        }
        write_json(staged / "manifest.json", manifest)
        for path in staged.iterdir():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        _sync_directory(staged)
        if output.exists() or output.is_symlink():
            raise ValueError("recovery output appeared during export")
        os.rename(staged, output)
        _sync_directory(output.parent)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = export(args.catalog, args.evidence, args.output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "operation",
                    "added_gaussians",
                    "changed_objects",
                    "quality_accepted",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
