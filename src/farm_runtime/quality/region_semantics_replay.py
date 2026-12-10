"""Replay saved region-review answers against their exact immutable inputs.

This command performs no model inference. It can only move complete memberships
to scene context using the current region routing rule. Observation selection is
recomputed from registered evidence so a saved answer cannot be paired with a
different object, image, timestamp or mask. Inputs and prior results stay intact.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np

from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.quality import region_semantics as regions
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality_baseline import describe_file, write_json

REQUEST_SCHEMA = "farm.region-semantics-replay-request.v1"
REPLAY_SCHEMA = "farm.region-semantics-replay.v1"
MAX_JSON_BYTES = 32 * 1024**2
MAX_BANK_BYTES = 256 * 1024**2
MAX_BANK_EXPANDED_BYTES = 1024**3
BANK_COLUMNS = {"object_ids", "indptr", "indices", "confidence", "timestamp_support"}


def _json(path):
    path = Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("region replay JSON exceeds its byte budget")
    from farm_runtime.quality.object_admission import _unique_json_fields
    return json.loads(path.read_text(), object_pairs_hook=_unique_json_fields)


def _checked_ref(ref, parent, *, maximum=MAX_JSON_BYTES):
    if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str)
            or not isinstance(ref.get("sha256"), str) or len(ref["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in ref["sha256"])):
        raise ValueError("an exact SHA256 file reference is required")
    path = Path(ref["path"])
    if not path.is_absolute():
        if ".." in path.parts:
            raise ValueError("relative replay references may not escape their parent")
        path = Path(parent) / path
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("replay input must be a bounded ordinary file")
    found = describe_file(path)
    if found["sha256"] != ref["sha256"] or ref.get("bytes", found["bytes"]) != found["bytes"]:
        raise ValueError("saved replay input changed")
    return path.absolute(), found


def _load_bank(path, source_count):
    # Reject compression bombs and unknown arrays before NumPy allocates them.
    with zipfile.ZipFile(path) as archive:
        rows = archive.infolist()
        if (len(rows) != len(BANK_COLUMNS)
                or {r.filename for r in rows} != {k + ".npy" for k in BANK_COLUMNS}
                or sum(r.file_size for r in rows) > MAX_BANK_EXPANDED_BYTES):
            raise ValueError("unrecognized or oversized region replay bank")
        declared = {}
        for row in rows:
            with archive.open(row) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("unsupported region bank array header")
                key = row.filename.removesuffix(".npy")
                expected_kind = "f" if key == "confidence" else "iu"
                if (len(shape) != 1 or dtype.hasobject or dtype.kind not in expected_kind
                        or dtype.itemsize > 8 or dtype.itemsize * shape[0] > MAX_BANK_EXPANDED_BYTES
                        or stream.tell() + dtype.itemsize * shape[0] != row.file_size):
                    raise ValueError("invalid or oversized region bank array declaration")
                declared[key] = shape[0]
        if (declared["indptr"] != declared["object_ids"] + 1
                or any(declared[k] != declared["indices"] for k in ("confidence", "timestamp_support"))):
            raise ValueError("misaligned region bank array declarations")
    with np.load(path, allow_pickle=False) as archive:
        bank = {k: archive[k] for k in archive.files}
    validate_instance_bank(bank, source_count=source_count)
    if (not np.isfinite(bank["confidence"]).all()
            or np.any(bank["confidence"] < 0) or np.any(bank["confidence"] > 1)
            or not np.issubdtype(bank["timestamp_support"].dtype, np.integer)
            or np.any(bank["timestamp_support"] < 0)):
        raise ValueError("invalid region replay row attributes")
    return bank


def _same_reference(left, left_parent, right, right_parent, *, maximum=MAX_JSON_BYTES):
    lp, lr = _checked_ref(left, left_parent, maximum=maximum)
    rp, rr = _checked_ref(right, right_parent, maximum=maximum)
    if lp != rp or lr["sha256"] != rr["sha256"]:
        raise ValueError("saved region review belongs to different inputs")
    return lp, lr


def export(request_path, output):
    started = time.monotonic()
    request_path = Path(request_path).absolute()
    request_ref = describe_file(request_path)
    request = _json(request_path)
    if (not isinstance(request, dict) or set(request) != {"schema", "catalog", "native_bank", "saved_review"}
            or request.get("schema") != REQUEST_SCHEMA):
        raise ValueError("exact region semantics replay request required")
    output = Path(output).absolute()
    if output.exists():
        raise ValueError("new region replay output required")
    catalog_path, catalog_ref = _checked_ref(request["catalog"], request_path.parent)
    review_path, review_ref = _checked_ref(request["saved_review"], request_path.parent)
    bank_path, bank_ref = _checked_ref(request["native_bank"], request_path.parent, maximum=MAX_BANK_BYTES)
    catalog, review = _json(catalog_path), _json(review_path)
    if (catalog.get("schema") not in ("farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1")
            or catalog.get("closed_test_opened") is not False or catalog.get("release_eligible") is not False
            or type(catalog.get("source_gaussian_count")) is not int
            or not 0 < catalog["source_gaussian_count"] <= 1_000_000_000):
        raise ValueError("bounded development catalog required")
    if (review.get("schema") != "farm.region-semantics-audit.v1"
            or review.get("prompt") != regions.PROMPT
            or review.get("minimum_image_fraction") != regions.MINIMUM_IMAGE_FRACTION
            or review.get("scene_specific_rules") is not False
            or review.get("ids_used_for_binding_only") is not True
            or review.get("missing_objects_recovered") is not False
            or review.get("original_memberships_preserved_across_banks") is not True):
        raise ValueError("saved region review uses a different protocol")
    _same_reference(request["catalog"], request_path.parent, review["source_catalog"], review_path.parent)
    _same_reference(request["native_bank"], request_path.parent, review["source_bank"], review_path.parent,
                    maximum=MAX_BANK_BYTES)
    resolved_bank = resolve_catalog_file(catalog["native_mask_bank"], catalog_path).absolute()
    if resolved_bank != bank_path or describe_file(resolved_bank)["sha256"] != bank_ref["sha256"]:
        raise ValueError("catalog bank differs from the saved review bank")
    bank = _load_bank(bank_path, catalog["source_gaussian_count"])
    records = review.get("objects")
    ids = [row["object_id"] for row in catalog["objects"]]
    if (not isinstance(records, list) or len(records) != len(ids) or len(ids) > 100_000
            or any(type(oid) is not int for oid in ids) or len(set(ids)) != len(ids)
            or any(not isinstance(row, dict) or type(row.get("object_id")) is not int for row in records)
            or len({row["object_id"] for row in records}) != len(records)
            or {row["object_id"] for row in records} != set(ids)):
        raise ValueError("saved region review must cover each exact catalog object once")
    saved = {row["object_id"]: row for row in records}
    result, audits, routed, changed = deepcopy(catalog), [], [], []
    old_routed = []
    dependencies = {}

    def dependency(ref, parent):
        key = (str(parent), ref.get("path"), ref.get("sha256"))
        if key not in dependencies:
            _, found = _checked_ref(ref, parent)
            dependencies[key] = found
        return dependencies[key]

    # The existing selector verifies original photos/masks and derives timestamps
    # from registered native frames. It never invokes the model.
    for obj, views, images, native_input in regions.observations(catalog, catalog_path):
        row = saved[obj["object_id"]]
        eligible = bool(images)
        clean_views = [{k: v for k, v in view.items() if k != "selected_photo"}
                       for view in row.get("views", [])]
        if (clean_views != views or row.get("source_native_input") != native_input
                or row.get("selected_for_review") is not eligible
                or type(row.get("routed_to_context")) is not bool):
            raise ValueError("saved review view/mask/timestamp binding changed")
        if any(not math.isfinite(v["mask_fraction"]) or not 0 <= v["mask_fraction"] <= 1 for v in views):
            raise ValueError("invalid observed mask fraction")
        dependency(native_input, catalog_path.parent)
        for view in row["views"]:
            dependency(view["source"], catalog_path.parent)
            for mask in view["masks"]:
                dependency(mask, catalog_path.parent)
            if eligible:
                dependency(view["selected_photo"], review_path.parent)
        answer = row.get("response", {})
        if not isinstance(answer, dict):
            raise ValueError("saved region response must be a structured envelope")
        if not eligible and answer:
            raise ValueError("saved answer exists for an ineligible source selection")
        if eligible:
            if not isinstance(answer, dict) or not isinstance(answer.get("raw"), str):
                raise ValueError("eligible saved observation has no original model answer")
            if not answer.get("validation_error"):
                parsed = regions.validate_response(answer["raw"], [v["image_id"] for v in views])
                if parsed != answer.get("parsed"):
                    raise ValueError("saved parsed region answer differs from its raw response")
        decision = regions.route_floor(views, answer)
        if row["routed_to_context"]:
            old_routed.append(obj["object_id"])
        if decision:
            routed.append(obj["object_id"])
        if decision != row["routed_to_context"]:
            changed.append(obj["object_id"])
        audit = deepcopy(row)
        audit.update(prior_routed_to_context=row["routed_to_context"], routed_to_context=decision)
        audits.append(audit)
    if sorted(old_routed) != sorted(review.get("routed_object_ids", [])):
        raise ValueError("saved per-object and aggregate routing decisions differ")
    if sum(row["selected_for_review"] for row in audits) != review.get("reviewed_count"):
        raise ValueError("saved selected-review count differs")
    retained, context = regions.partition(catalog, bank, routed)
    for j, oid in enumerate(bank["object_ids"]):
        target, other = (context, retained) if int(oid) in routed else (retained, context)
        a, b = bank["indptr"][j:j+2]
        c, d = target["indptr"][j:j+2]
        if other["indptr"][j] != other["indptr"][j+1]:
            raise ValueError("routing produced a duplicate owner")
        for key in ("indices", "confidence", "timestamp_support"):
            if not np.array_equal(bank[key][a:b], target[key][c:d]):
                raise ValueError("routing changed a membership or its row attributes")
    context_rows = [dict(object_id=obj["object_id"], role="scene_surface_hypothesis",
                         label="floor region", caption="The selected region covers part of the floor.",
                         physical_role_validated=False, prior_object_record=deepcopy(obj),
                         native_gaussians=obj["native_gaussians"])
                    for obj in result["objects"] if obj["object_id"] in routed]
    for obj in result["objects"]:
        if obj["object_id"] not in routed and obj.get("alternative_scope"):
            obj["alternative_scope"]["bank"] = describe_file(resolve_catalog_file(obj["alternative_scope"]["bank"], catalog_path))
    result["objects"] = [obj for obj in result["objects"] if obj["object_id"] not in routed]
    result["scene_context"] = result.get("scene_context", []) + context_rows
    result["source_catalog"] = catalog_ref
    result["source_memberships_preserved_exactly"] = bool(catalog.get("source_memberships_preserved_exactly")) and not routed
    result["native_bank_stage"] = "region_semantics"
    if result.get("raw_native_mask_bank"):
        result["raw_native_mask_bank"] = describe_file(resolve_catalog_file(result["raw_native_mask_bank"], catalog_path))
    replay = dict(schema=REPLAY_SCHEMA, request=request_ref, saved_review=review_ref,
                  protocol_unchanged=True, model_inference_performed=False,
                  routing_code=describe_file(Path(regions.__file__)),
                  replay_code=describe_file(Path(__file__)), changed_route_ids=changed,
                  source_evidence=list(dependencies.values()), original_source_rows_preserved=True)
    summary = {k: deepcopy(v) for k, v in review.items() if k not in ("objects", "context_records", "seconds")}
    summary.update(source_catalog=catalog_ref, source_bank=bank_ref, objects=audits,
                   routed_object_ids=routed, context_records=context_rows, replay=replay,
                   seconds=time.monotonic() - started)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".region-replay-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for name, data in (("object_masks.npz", retained), ("context_masks.npz", context)):
            np.savez_compressed(stage / name, **data)
        write_json(stage / "region_review.json", summary)
        result["native_mask_bank"] = dict(describe_file(stage / "object_masks.npz"), path="object_masks.npz")
        result["region_semantics"] = dict(
            review=dict(describe_file(stage / "region_review.json"), path=str(output / "region_review.json")),
            context_bank=dict(describe_file(stage / "context_masks.npz"), path=str(output / "context_masks.npz")),
            routed_object_ids=routed, source_points_deleted=False, replayed_saved_answers=True)
        if "final_geometry" in result:
            result["prior_final_geometry"] = result.pop("final_geometry")
        write_json(stage / "catalog.json", result)
        # Recheck bounded authoritative files after preparing the result.
        for ref in (request_ref, catalog_ref, review_ref, bank_ref):
            if describe_file(Path(ref["path"]))["sha256"] != ref["sha256"]:
                raise ValueError("replay inputs changed before publication")
        if output.exists():
            raise ValueError("region replay output appeared during export")
        os.rename(stage, output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = export(args.request, args.output)
    print(json.dumps({"routed_object_ids": result["routed_object_ids"],
                      "changed_route_ids": result["replay"]["changed_route_ids"],
                      "model_inference_performed": False, "seconds": result["seconds"]}), flush=True)
    return 0
