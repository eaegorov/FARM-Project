"""Adapt validated development observations to FARM's existing exact native lift.

The adapter creates no production success/acceptance marker. It preserves the
source PLY row order, registered native depth and existing contribution gates.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
import json
import re
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from farm_runtime.binary_morphology import binary_dilation4 as binary_dilation, binary_erosion4 as binary_erosion

from farm_runtime.angular_discovery import rotate_image
from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.proposal_geometry import read_masks, read_observations
from farm_runtime.quality.surface_evidence import SurfaceInputs
from farm_runtime.quality.registered_frames import extension_kwargs
from farm_runtime.quality_baseline import describe_file, json_digest, write_json
from tools.farm_shaper_bridge import gaussian_lift as lift
from tools.farm_shaper_bridge.common import (
    Frame,
    FarmObject,
    MaskObservation,
    RunData,
    build_verified_csr,
    open_graphdeco_ply,
)
from tools.farm_shaper_bridge.lift_refinement import (
    refine_connected_claims,
    apply_provisional_geometry_gate,
)


def _pack_evidence(evidence, object_rows):
    ids = sorted(evidence)
    items = [evidence[oid] for oid in ids]
    ptr = np.r_[0, np.cumsum([len(item.indices) for item in items])].astype(np.int64)
    arrays = dict(object_ids=np.asarray(ids, np.int32), indptr=ptr,
                  build_timestamp_count=np.asarray(
                      [item.build_timestamp_count for item in items], np.int64))
    for field, dtype in (
        ("indices", np.int64), ("positive_weight", np.float32),
        ("negative_weight", np.float32), ("visible_weight", np.float32),
        ("positive_timestamps", np.uint16), ("negative_timestamps", np.uint16),
    ):
        arrays[field] = (np.concatenate([getattr(item, field) for item in items])
                         if items else np.empty(0, dtype=dtype))
    arrays["depth_gate_rejected_views"] = (
        np.concatenate([
            item.depth_gate_rejected_views if item.depth_gate_rejected_views is not None
            else np.zeros(len(item.indices), np.uint32) for item in items
        ]) if items else np.empty(0, np.uint32)
    )
    arrays["radius_m"] = (np.concatenate([item.radius_m for item in items])
                          if items else np.empty(0, np.float32))
    rows = {r["object_id"]: r for r in object_rows}
    counter_names = ("depth_gate_rejected", "negative_rejected",
                     "purity_rejected", "conflict_rejected")
    arrays["rejection_counts"] = np.asarray([
        [int(np.count_nonzero(
            arrays["depth_gate_rejected_views"][ptr[i]:ptr[i + 1]])),
         *[rows[oid][key] for key in counter_names[1:]]]
        for i, oid in enumerate(ids)
    ], np.uint64).reshape(len(ids), 4)
    return arrays


def save_evidence(path, evidence, means_m, *, source_input, source_ply, config,
                  split, mode, object_rows, measurement_evidence=None, measurement_rows=(),
                  evidence_origin='source_render', coordinate_indices=None):
    """Persist lossless evidence and sparse coordinates, never a PLY copy.

    Recovery can replace the candidate domain and depth policy. Preserve the
    original measurement only for those changed objects, in the same archive,
    so confirmation planning still matches its former pre-recovery GPU pass.
    """
    if evidence_origin not in ('source_render', 'bounded_virtual_peeling'):
        raise ValueError('known evidence origin required')
    arrays = _pack_evidence(evidence, object_rows)
    overrides = {oid: item for oid, item in (measurement_evidence or {}).items()
                 if item is not evidence[oid]}
    extra_indices = np.empty(0, np.int64)
    if overrides:
        extra = _pack_evidence(overrides, measurement_rows)
        extra_indices = extra['indices']
        arrays.update({"measurement_" + key: value for key, value in extra.items()})
    point_indices = np.union1d(arrays["indices"], extra_indices)
    ownership_coordinates = np.empty(0, np.int64)
    if coordinate_indices is not None:
        coordinates = np.asarray(coordinate_indices)
        if (coordinates.ndim != 1 or coordinates.dtype.kind not in 'iu'
                or np.any(coordinates < 0) or np.any(coordinates >= len(means_m))):
            raise ValueError('original-row coordinate IDs required')
        ownership_coordinates = np.setdiff1d(coordinates, point_indices).astype(np.int64)
        point_indices = np.union1d(point_indices, ownership_coordinates)
    arrays['ownership_coordinate_indices'] = ownership_coordinates
    arrays.update(point_indices=point_indices, points_m=means_m[point_indices])
    metadata = dict(
        schema="farm.object-evidence.v1", source_input=source_input,
        evidence_origin=evidence_origin,
        source_ply_sha256=source_ply["sha256"], config_sha256=json_digest(config),
        source_gaussian_count=len(means_m), split=split, mode=mode,
        rejection_counters=["depth_gate_rejected", "negative_rejected", "purity_rejected", "conflict_rejected"],
        measurement_override_ids=sorted(overrides),
        ownership_coordinate_count=len(ownership_coordinates),
        ownership_coordinates_are_measurements=False,
        depth_counter_unit="candidate rows rejected in at least one source view with nonzero contribution",
        counters_overlap=True, timestamp_aggregation="maximum within capture, sum across captures",
    )
    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **arrays)
    return describe_file(path)


def load_evidence(record, run, manifest, config, *, source_input, mode="exclusions_on",
                  for_confirmation=False, expected_origin='source_render'):
    """Read a SHA-bound CPU cache; reject legacy/mismatched caches explicitly."""
    if not record:
        raise ValueError("saved ObjectEvidence required; rerun native with evidence export")
    with np.load(checked_file(record), allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        arrays = {key: archive[key] for key in archive.files if key != "metadata"}
    if (
        metadata.get("schema") != "farm.object-evidence.v1"
        or metadata.get("source_input") != source_input
        or metadata.get("source_ply_sha256") != manifest["source_ply"]["sha256"]
        or metadata.get("config_sha256") != json_digest(config)
        or metadata.get("split") != manifest["split"]
        or metadata.get("mode") != mode
        or metadata.get('evidence_origin', 'source_render') != expected_origin
        or (for_confirmation and expected_origin != 'source_render')
    ):
        raise ValueError("ObjectEvidence input/config/PLY/split/mode binding changed")
    count = metadata["source_gaussian_count"]
    result = _unpack_evidence(arrays, run, manifest, count, sorted(o.object_id for o in run.objects))
    overrides = metadata.get('measurement_override_ids', [])
    if (not isinstance(overrides, list) or overrides != sorted(set(overrides))
            or not set(overrides) <= result.keys()):
        raise ValueError('invalid ObjectEvidence measurement overrides')
    extra_indices = np.empty(0, np.int64)
    if overrides:
        extra = {key.removeprefix('measurement_'): value for key, value in arrays.items()
                 if key.startswith('measurement_')}
        original = _unpack_evidence(extra, run, manifest, count, overrides)
        extra_indices = extra['indices']
        if for_confirmation:
            result.update(original)
    elif any(key.startswith('measurement_') for key in arrays):
        raise ValueError('unbound ObjectEvidence measurement overrides')
    point_ids, points = arrays["point_indices"], arrays["points_m"]
    ownership_coordinates = arrays.get('ownership_coordinate_indices', np.empty(0, np.int64))
    if (ownership_coordinates.dtype != np.int64 or ownership_coordinates.ndim != 1
            or len(ownership_coordinates) != metadata.get('ownership_coordinate_count', 0)
            or np.any(ownership_coordinates < 0) or np.any(ownership_coordinates >= count)
            or np.any(np.diff(ownership_coordinates) <= 0)):
        raise ValueError('invalid ownership coordinate domain')
    if (point_ids.dtype != np.int64 or not np.array_equal(
            point_ids, np.union1d(np.union1d(arrays['indices'], extra_indices), ownership_coordinates))
            or points.dtype not in (np.float32, np.float64)
            or points.shape != (len(point_ids), 3) or not np.isfinite(points).all()):
        raise ValueError("invalid ObjectEvidence coordinates")
    return result, point_ids, points


def _unpack_evidence(arrays, run, manifest, count, expected_ids):
    ids, ptr, indices = (arrays[k] for k in ("object_ids", "indptr", "indices"))
    if (
        type(count) is not int or count < 0
        or ids.dtype != np.int32 or ids.ndim != 1
        or ids.tolist() != expected_ids
        or len(np.unique(ids)) != len(ids)
        or ptr.dtype != np.int64 or ptr.shape != (len(ids) + 1,)
        or ptr[0] != 0 or ptr[-1] != len(indices) or np.any(np.diff(ptr) < 0)
        or indices.dtype != np.int64 or indices.ndim != 1
        or np.any(indices < 0) or np.any(indices >= count)
    ):
        raise ValueError("invalid ObjectEvidence candidate CSR")
    for key, dtype in (
        ("positive_weight", np.float32), ("negative_weight", np.float32),
        ("visible_weight", np.float32), ("positive_timestamps", np.uint16),
        ("negative_timestamps", np.uint16), ("depth_gate_rejected_views", np.uint32),
    ):
        value = arrays[key]
        if (value.dtype != dtype or value.shape != indices.shape
                or not np.isfinite(value).all() or np.any(value < 0)):
            raise ValueError(f"invalid ObjectEvidence {key}")
    radius = arrays["radius_m"]
    if (radius.dtype.kind != "f" or radius.shape != indices.shape
            or not np.isfinite(radius).all() or np.any(radius < 0)):
        raise ValueError("invalid ObjectEvidence radii")
    counts = arrays["build_timestamp_count"]
    if counts.dtype != np.int64 or counts.shape != ids.shape or np.any(counts < 0):
        raise ValueError("invalid ObjectEvidence capture counts")
    rejected = arrays["rejection_counts"]
    if rejected.dtype != np.uint64 or rejected.shape != (len(ids), 4):
        raise ValueError("invalid ObjectEvidence rejection counters")
    splits = {r["object_id"]: r for r in manifest["split"]["objects"]}
    objects = {o.object_id: o for o in run.objects}
    result = {}
    for i, oid in enumerate(ids):
        part = slice(ptr[i], ptr[i + 1])
        if (np.any(np.diff(indices[part]) <= 0)
                or counts[i] != len(splits[int(oid)]["build_timestamps"])
                or any(np.any(arrays[k][part] > counts[i])
                       for k in ("positive_timestamps", "negative_timestamps"))):
            raise ValueError("ObjectEvidence row order or physical support changed")
        result[int(oid)] = lift.ObjectEvidence(
            obj=objects[int(oid)], indices=indices[part], radius_m=radius[part],
            build_timestamp_count=int(counts[i]),
            **{k: arrays[k][part] for k in (
                "positive_weight", "negative_weight", "visible_weight",
                "positive_timestamps", "negative_timestamps", "depth_gate_rejected_views")},
        )
    return result


def write_native_mask(path, mask, shape, erosion_pixels):
    """Encode the same bit-packed raw/inlier contract used by FARM masks.

    Nearest resampling preserves the observed binary proposal; it does not
    claim new native-resolution segmentation detail. Inlier is a 2D interior.
    """
    h, w = shape
    raw = np.asarray(
        Image.fromarray(np.asarray(mask, bool)).resize((w, h), Image.Resampling.NEAREST)
    )
    inlier = (
        binary_erosion(raw, iterations=erosion_pixels) if erosion_pixels else raw.copy()
    )
    arrays = {"image_shape": np.asarray(shape, np.int32)}
    for name, values in [("raw", raw), ("inlier", inlier)]:
        arrays[name + "_shape"] = np.asarray(shape, np.int32)
        arrays[name + "_bbox_xyxy"] = np.asarray([0, 0, w, h], np.int32)
        arrays[name + "_bits"] = np.packbits(values.ravel(), bitorder="little")
    np.savez_compressed(path, **arrays)
    return describe_file(path)


def validation_observations(validation_path, geometry_path=None):
    """Read accepted observations with the original geometry ID namespace."""
    validation = json.loads(validation_path.read_text())
    if (
        validation.get("closed_test_opened") is not False
        or validation.get("release_eligible") is not False
    ):
        raise ValueError("explicit development-only validation required")
    audit_path = checked_file(validation["source_audit"])
    audit = json.loads(audit_path.read_text())
    source_geometry = checked_file(audit["source_geometry"])
    if geometry_path is not None and (
        describe_file(geometry_path)["sha256"] != audit["source_geometry"]["sha256"]
    ):
        raise ValueError("recovery belongs to a different geometry namespace")
    inputs = SurfaceInputs(source_geometry, **extension_kwargs(audit))
    extra_path = checked_file(validation["source_proposals"])
    _, extras = read_observations(extra_path)
    extra = {r["name"]: r for r in extras}
    masks = {name: read_masks(row, extra_path.parent) for name, row in extra.items()}
    for descriptor in validation.get("supplements", []):
        path = checked_file(descriptor)
        _, rows = read_observations(path)
        for row in rows:
            name = row["name"]
            base = extra[name]
            if any(
                row[k] != base[k]
                for k in (
                    "timestamp",
                    "source_image",
                    "grid_shape_hw",
                    "applied_quarter_turns",
                )
            ):
                raise ValueError("supplement frame/grid mismatch")
            extra[name] = dict(base, detections=base["detections"] + row["detections"])
            masks[name] += read_masks(row, path.parent)
    groups = {g["id"]: g for g in inputs.geometry["groups"]}
    observations = {}
    source_rows = {}
    selected_ids = [row["group_id"] for row in validation["groups"]]
    if (
        len(set(selected_ids)) != len(selected_ids)
        or not set(selected_ids) <= groups.keys()
    ):
        raise ValueError("unique known recovery group IDs required")
    for row in validation["groups"]:
        oid = row["group_id"]
        group = groups[oid]
        for node_id in group["members"]:
            node = inputs.nodes[node_id]
            name = node["frame"]
            if (oid, name) in observations:
                raise ValueError("duplicate group/frame observation")
            observations[oid, name] = dict(
                mask=inputs.mask(node), source_kind="original_geometry", node_id=node_id
            )
            source_rows[name] = inputs.observations[name]
        for match in row["extra_matches"]:
            if match["selected_detection"] is None:
                continue
            name = match["name"]
            index = match["selected_detection"]
            eligible = {
                c["detection_index"]
                for c in match["candidates"]
                if c["eligible"] is True
            }
            if (
                match["decision"] != "matched_static_surface"
                or type(index) is not int
                or index not in eligible
                or name not in extra
                or not 0 <= index < len(masks[name])
                or extra[name]["detections"][index]["label"] == "person"
            ):
                raise ValueError("geometrically accepted extra object mask required")
            if (
                name not in inputs.trusted
                or match["timestamp"] != extra[name]["timestamp"]
                or extra[name]["timestamp"] != str(inputs.frames[name]["frame_id"])
                or not any(q["prompt"] == "person" for q in extra[name]["queries"])
            ):
                raise ValueError(
                    "registered recovery timestamp and person query required"
                )
            if (oid, name) in observations:
                raise ValueError("duplicate group/frame observation")
            observations[oid, name] = dict(
                mask=masks[name][index],
                source_kind="validated_additional_view",
                detection_index=index,
            )
            source_rows[name] = extra[name]
    return inputs, validation, observations, source_rows, extra, masks


def recovery_observations(validation_path, geometry_path, supplements=()):
    if not supplements:
        return validation_observations(validation_path, geometry_path)
    from farm_runtime.quality.recovery_observations import combine_recovery_batches

    paths = [validation_path, *supplements]
    if len({Path(p).resolve() for p in paths}) != len(paths):
        raise ValueError("unique recovery validation sources required")
    if len(paths) > 4:
        raise ValueError("at most four recovery validations required")
    return combine_recovery_batches(
        [validation_observations(p, geometry_path) for p in paths],
        [describe_file(p) for p in paths],
    )


def confirmed_recovery_groups(geometry_path, validation_path, supplements=()):
    """Add a bounded recovery cohort without displacing the original native budget."""
    inputs, validation, observations, _, _, _ = recovery_observations(
        validation_path, geometry_path, supplements
    )
    if len(validation["groups"]) > 16:
        raise ValueError("recovery cohort must contain at most 16 groups")
    result = []
    for row in validation["groups"]:
        oid = row["group_id"]
        evidence = [
            (name, obs) for (gid, name), obs in observations.items() if gid == oid
        ]
        timestamps = {inputs.frames[name]["timestamp_ns"] for name, _ in evidence}
        if len(timestamps) >= 2 and any(
            obs["source_kind"] == "validated_additional_view" for _, obs in evidence
        ):
            result.append(oid)
    return sorted(result)


def prepare(validation_path, config, output):
    inputs, validation, observations, source_rows, extra, masks = (
        validation_observations(validation_path)
    )
    return _prepare_native(
        inputs,
        validation["groups"],
        observations,
        source_rows,
        extra,
        masks,
        config,
        output,
        source_validation=describe_file(validation_path),
    )


def geometry_preparation_policy(config, world_up):
    root = Path(__file__).resolve().parents[3]
    sources = [Path(__file__).resolve(), root / 'src/farm_runtime/obb_proposals.py',
               root / 'src/farm_runtime/native_object_geometry.py',
               root / 'src/farm_runtime/robust_obb.py']
    return dict(config_sha256=json_digest(config), world_up=[float(x) for x in world_up],
                numpy_version=np.__version__, producer_sources=[describe_file(p) for p in sources])


def prepare_geometry(
    geometry_path,
    config,
    output,
    world_up,
    group_ids=None,
    *,
    recovery_validation=None,
    recovery_supplements=(),
    exclude_capture_ids=(),
):
    """Freeze observed multi-timestamp groups without inventing validation data.

    Geometric association is an identity hypothesis, not verified object scope.
    The resulting masks and boxes remain development-only.
    """
    from farm_runtime.obb_proposals import fit_surface_envelope, z_up_rotation
    from farm_runtime.robust_obb import _fit_robust_obb

    z_up_rotation(world_up)  # Validate before using gravity in the existing fitter.
    recovery, extra, extra_masks = {}, {}, {}
    if recovery_validation:
        inputs, validation, recovery, _, extra, extra_masks = recovery_observations(
            recovery_validation, geometry_path, recovery_supplements
        )
        if len(validation["groups"]) > 16:
            raise ValueError("recovery cohort must contain at most 16 groups")
    else:
        inputs = SurfaceInputs(geometry_path)
    from farm_runtime.quality.scene_profile import capture_partition

    partition = capture_partition(
        json.loads(inputs.frames_path.read_text()), exclude_capture_ids
    )
    excluded = set(partition["excluded_capture_ids"])
    consumed = set(inputs.observations) | set(inputs.transients) | set(extra)
    if excluded and not consumed <= inputs.frames.keys():
        raise ValueError("trusted registration required for capture exclusion")
    if excluded and any(str(inputs.frames[name]["frame_id"]) in excluded for name in consumed):
        raise ValueError("excluded physical capture leaked into geometry/discovery")
    if (
        inputs.geometry.get("schema") != "farm.proposal-surface-association.v1"
        or inputs.geometry.get("release_eligible") is not False
    ):
        raise ValueError("development surface association required")
    groups = {g["id"]: g for g in inputs.geometry["groups"]}
    selected = (
        sorted(
            gid
            for gid, g in groups.items()
            if g["independent_timestamps"] >= 2
            or len(
                {
                    inputs.frames[name]["timestamp_ns"]
                    for (oid, name) in recovery
                    if oid == gid
                }
            )
            >= 2
        )
        if group_ids is None
        else list(dict.fromkeys(group_ids))
    )
    if not selected or not set(selected) <= groups.keys():
        raise ValueError("nonempty known group IDs required")
    selection, observations, source_rows = [], {}, {}
    for oid in selected:
        group = groups[oid]
        members, points, timestamps, _ = inputs.support(group)
        actual_timestamps = {n["timestamp"] for n in members}
        added = {
            name: obs
            for (gid, name), obs in recovery.items()
            if gid == oid and obs["source_kind"] == "validated_additional_view"
        }
        names = {n["frame"] for n in members} | added.keys()
        if not names <= inputs.trusted:
            raise ValueError("trusted registration required")
        effective_timestamps = {inputs.frames[name]["timestamp_ns"] for name in names}
        if (
            len(effective_timestamps) < 2
            or len(actual_timestamps) != group["independent_timestamps"]
            or len({n["frame"] for n in members}) != len(members)
        ):
            raise ValueError(
                "two independent timestamps and unique group/frame required"
            )
        if not np.isfinite(points).all():
            raise ValueError("finite registered object support required")
        rotation = _fit_robust_obb(
            points,
            0.005,
            orientation_mode="gravity_yaw",
            up_vector=world_up,
        )["rotation_matrix"]
        weights = np.zeros(len(points))
        for timestamp in np.unique(timestamps):
            selected_points = timestamps == timestamp
            weights[selected_points] = 1 / selected_points.sum()
        box = fit_surface_envelope(
            points,
            weights,
            rotation,
            "FARM gravity-PCA; original observed support",
        )
        selection.append(dict(group_id=oid, boxes={"all_observed": box}))
        for node in members:
            name = node["frame"]
            transient = inputs.transients.get(name)
            if (
                transient is None
                or not (
                    any(q["prompt"] == "person" for q in transient.get("queries", []))
                    or (
                        "queries" not in transient
                        and inputs.transient_manifest.get("person_query_present")
                        is True
                    )
                )
                or any(d["label"] != "person" for d in transient["detections"])
            ):
                raise ValueError("explicit person-only transient evidence required")
            observations[oid, name] = dict(
                mask=inputs.mask(node),
                source_kind="original_geometry",
                node_id=node["id"],
            )
            source_rows[name] = inputs.observations[name]
        for name, obs in added.items():
            if (oid, name) in observations:
                raise ValueError("duplicate group/frame observation")
            observations[oid, name] = obs
            source_rows[name] = extra[name]
    result = _prepare_native(
        inputs,
        selection,
        observations,
        source_rows,
        extra,
        extra_masks,
        config,
        output,
        source_validation=(
            describe_file(recovery_validation) if recovery_validation else None
        ),
        recovery_validations=(
            [describe_file(p) for p in [recovery_validation, *recovery_supplements]]
            if recovery_supplements
            else []
        ),
        capture_roles=partition if excluded else None,
    )
    result[2]['geometry_preparation'] = geometry_preparation_policy(config, world_up)
    write_json(output / 'manifest.json', result[2])
    return result


def prepare_cached_geometry(path, geometry, config, output, world_up, group_ids,
                            *, exclude_capture_ids=()):
    """Select groups from an exact earlier preparation without copying masks."""
    original = describe_file(path)
    _, _, manifest = load_prepared(path)
    policy = geometry_preparation_policy(config, world_up)
    if (manifest.get('source_geometry') != describe_file(geometry)
            or manifest.get('geometry_preparation') != policy):
        raise ValueError('cached geometry/config/world-up binding differs')
    excluded = set(manifest.get('capture_partition', {}).get('excluded_capture_ids', []))
    if excluded != set(exclude_capture_ids):
        raise ValueError('cached physical capture partition differs')
    objects = {row['object_id']: row for row in manifest['objects']}
    chosen = list(objects) if group_ids is None else list(group_ids)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= objects.keys():
        raise ValueError('unique prepared object groups required')
    frame_ids = {row['image_id'] for oid in chosen for row in objects[oid]['masks']}
    frames = [row for row in manifest['frames'] if row['image_id'] in frame_ids]
    renumber = {row['image_id']: i for i, row in enumerate(frames)}
    selected_objects = [dict(objects[oid], masks=[dict(row, image_id=renumber[row['image_id']])
                        for row in objects[oid]['masks']]) for oid in chosen]
    split_rows = {row['object_id']: row for row in manifest['split']['objects']}
    selected_split = dict(manifest['split'],
        objects=[split_rows[oid] for oid in chosen],
        build_timestamps=sorted({str(row['physical_timestamp_ns']) for row in frames}, key=int))
    selected = dict(manifest, objects=selected_objects,
        frames=[dict(row, image_id=renumber[row['image_id']]) for row in frames],
        split=selected_split, prepared_from=original)
    if describe_file(path) != original:
        raise ValueError('cached native input changed while selecting groups')
    output.mkdir(parents=True)
    target = output / 'manifest.json'
    write_json(target, selected)
    return load_prepared(target)


def freeze_source_ply(record):
    """Upgrade a matching preparation stat fingerprint to a content binding.

    Older RGBD preparations used size/mtime. Checking those before hashing
    preserves their original guarantee; the new SHA does not retroactively
    claim that the old preparation had a content hash.
    """
    path = Path(record["path"])
    stat = path.stat()
    if "sha256" not in record:
        if (
            record.get("size") != stat.st_size
            or record.get("mtime_ns") != stat.st_mtime_ns
        ):
            raise ValueError(
                "source PLY no longer matches preparation stat fingerprint"
            )
    current = describe_file(path)
    if "sha256" in record and current["sha256"] != record["sha256"]:
        raise ValueError("source PLY changed since preparation")
    return {
        **record,
        **current,
        "preparation_binding": (
            "sha256" if "sha256" in record else "size_mtime_then_sha256"
        ),
    }


def registered_identity(row, config):
    """Decode the identity using the frozen RGBD preparation contract."""
    match = re.fullmatch(config["identity_regex"], row["source_image"])
    if match is None:
        raise ValueError("source frame identity cannot be decoded")
    if match[config.get("timestamp_group", "timestamp")] != str(row["frame_id"]):
        raise ValueError("registered timestamp identity mismatch")
    return match[config["sensor_group"]], match[config["family_group"]]


def _prepare_native(
    inputs,
    selected_groups,
    observations,
    source_rows,
    extra,
    masks,
    config,
    output,
    *,
    source_validation=None,
    recovery_validations=(),
    capture_roles=None,
):
    prep_path = getattr(
        inputs, "prep_manifest_path", inputs.frames_path.parent / "run_manifest.json"
    )
    prep = json.loads(prep_path.read_text())
    summary = json.loads(
        checked_file(inputs.geometry["inputs"]["prep_summary"]).read_text()
    )
    if (
        prep.get("status") != "complete"
        or not prep.get("qa_passed")
        or prep["fingerprint"] != summary["fingerprint"]
    ):
        raise ValueError("matching completed RGBD manifest required")
    rgbd = prep["fingerprint_payload"]["config"]
    groups = {g["id"]: g for g in inputs.geometry["groups"]}
    source_ply = freeze_source_ply(prep["fingerprint_payload"]["inputs"]["ply"])
    if capture_roles and any(
        str(inputs.frames[name]["frame_id"]) in capture_roles["excluded_capture_ids"]
        for name in source_rows
    ):
        raise ValueError("excluded physical capture leaked into native observations")
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    (output / "exclusions").mkdir()
    frames = []
    exclusions = {}
    frame_rows = []
    for image_id, name in enumerate(sorted(source_rows)):
        if name not in inputs.trusted:
            raise ValueError("untrusted registration")
        row = inputs.frames[name]
        source = source_rows[name]
        sensor, family = registered_identity(row, rgbd)
        if (
            source.get("sensor", sensor) != sensor
            or source.get("family", family) != family
        ):
            raise ValueError(
                "proposal metadata conflicts with registered sensor/family"
            )
        f = inputs.frame(name, grid_shape_hw=source["grid_shape_hw"])
        if name not in inputs.trusted or str(row["frame_id"]) != source["timestamp"]:
            raise ValueError("untrusted registration or timestamp mismatch")
        checked_file(source["source_image"])
        excluded = f["excluded"].copy()
        if name in extra:
            if not any(q["prompt"] == "person" for q in extra[name]["queries"]):
                raise ValueError("missing transient exclusion query")
            people = [
                m
                for m, d in zip(masks[name], extra[name]["detections"])
                if d["label"] == "person"
            ]
            if people:
                excluded |= binary_dilation(np.logical_or.reduce(people), iterations=2)
        shape = tuple(row["depth_size"])
        native_excluded = np.asarray(
            Image.fromarray(excluded).resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST
            )
        )
        path = output / "exclusions" / f"{image_id:06d}.npy"
        np.save(path, native_excluded, allow_pickle=False)
        exclusions[image_id] = describe_file(path)
        frame = Frame(
            image_id,
            str(row["frame_id"]),
            int(row["timestamp_ns"]),
            row["camera"],
            sensor,
            family,
            name,
            shape,
            np.asarray(row["K"], float),
            np.asarray(row["T_world_cam"], float),
            inputs.frames_path.parent / row["rgb_path"],
            inputs.frames_path.parent / row["depth_path"],
        )
        frames.append(frame)
        frame_rows.append(
            dict(
                image_id=image_id,
                name=name,
                physical_timestamp_ns=frame.timestamp_ns,
                source=source["source_image"],
                depth=describe_file(frame.depth_path),
                exclusion=exclusions[image_id],
                applied_quarter_turns=source["applied_quarter_turns"],
            )
        )
    by_name = {f.source_image: f for f in frames}
    objects = []
    overrides = {}
    object_rows = []
    split_rows = []
    for row in selected_groups:
        oid = row["group_id"]
        group = groups[oid]
        object_observations = []
        mask_rows = []
        for (object_id, name), evidence in observations.items():
            if object_id != oid:
                continue
            frame = by_name[name]
            path = output / "masks" / f"{oid:06d}_{frame.image_id:06d}.npz"
            descriptor = write_native_mask(
                path,
                evidence["mask"],
                frame.depth_size,
                int(config["mask"]["erosion_pixels"]),
            )
            overrides[oid, frame.image_id] = path
            object_observations.append(
                MaskObservation(oid, frame.image_id, path.name, {"path": str(path)})
            )
            mask_rows.append(
                dict(
                    image_id=frame.image_id,
                    source_name=name,
                    physical_timestamp_ns=frame.timestamp_ns,
                    mask=descriptor,
                    source_grid_hw=list(evidence["mask"].shape),
                    **{k: v for k, v in evidence.items() if k != "mask"},
                )
            )
        # Use original observed geometry. Extra-view point pruning is not a
        # shortcut to ownership, and no compact-box gate pre-deletes points.
        box = row["boxes"]["all_observed"]
        objects.append(
            FarmObject(
                oid,
                " / ".join(group["candidate_labels"]),
                "",
                np.asarray(box["center_m"]),
                np.asarray(box["dimensions_m"]),
                np.asarray(box["rotation_world_from_box"]),
                tuple(object_observations),
            )
        )
        timestamps = sorted(
            {str(by_name[m["source_name"]].timestamp_ns) for m in mask_rows}, key=int
        )
        object_rows.append(
            dict(
                object_id=oid,
                candidate_labels=group["candidate_labels"],
                geometry=box,
                masks=mask_rows,
            )
        )
        split_rows.append(
            dict(
                object_id=oid,
                build_timestamps=timestamps,
                heldout_timestamps=(capture_roles or {}).get("heldout_timestamps", []),
                strict_eligible=False,
                eligibility="development_build_only",
            )
        )
    index = json.loads(inputs.frames_path.read_text())
    scale = float(index["meters_per_scene_unit"])
    rgbd = prep["fingerprint_payload"]["config"]
    if scale != float(rgbd["meters_per_scene_unit"]):
        raise ValueError("scene scale mismatch")
    split = dict(
        build_timestamps=sorted({f.physical_timestamp for f in frames}, key=int),
        heldout_timestamps=(capture_roles or {}).get("heldout_timestamps", []),
        objects=split_rows,
    )
    manifest = dict(
        schema="farm.native-observation-input.v1",
        source_validation=source_validation,
        **(
            {"recovery_validations": recovery_validations}
            if recovery_validations
            else {}
        ),
        source_geometry=describe_file(inputs.geometry_path),
        observation_origin=(
            "validated_additional_views"
            if source_validation
            else "geometric_association_only"
        ),
        source_frames=describe_file(inputs.frames_path),
        **(
            {"registered_extension": inputs.registered_extension}
            if getattr(inputs, "registered_extension", None)
            else {}
        ),
        source_prep_manifest=describe_file(prep_path),
        source_ply=source_ply,
        object_id_namespace="source geometry group IDs; distinct from legacy FARM IDs",
        timestamp_authority="Registered frames.json; nominal timestamps are local to this preparation. Source frame ID is the cross-run identity.",
        frames=frame_rows,
        objects=object_rows,
        split=split,
        **(dict(capture_partition=capture_roles) if capture_roles else {}),
        meters_per_scene_unit=scale,
        mask_resampling="nearest binary observation grid to native registered depth grid; no new detail inferred",
        inlier_semantics="2D eroded mask interior; not independent 3D inlier ground truth",
        closed_test_opened=False,
        release_eligible=False,
    )
    write_json(output / "manifest.json", manifest)
    run = RunData(
        output,
        index["scene_id"],
        index,
        tuple(frames),
        tuple(objects),
        scale,
        rgbd,
        "",
        None,
        {},
        {},
        True,
        mask_overrides=overrides,
        observation_exclusions=exclusions,
    )
    return run, split, manifest


def load_prepared(path):
    """Reload a frozen development input without rerunning segmentation."""
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema") != "farm.native-observation-input.v1"
        or manifest.get("closed_test_opened") is not False
    ):
        raise ValueError("development native-observation input required")
    if manifest.get("registered_extension"):
        from farm_runtime.quality.registered_frames import load_extension

        extension = load_extension(
            checked_file(manifest["registered_extension"]),
            checked_file(manifest["source_geometry"]),
        )
        if (
            extension["merged_frames"] != manifest["source_frames"]
            or extension["source_prep_manifest"] != manifest["source_prep_manifest"]
        ):
            raise ValueError("native registered extension binding changed")
    index = json.loads(checked_file(manifest["source_frames"]).read_text())
    if manifest.get("capture_partition"):
        from farm_runtime.quality.scene_profile import capture_partition

        partition = capture_partition(
            index, manifest["capture_partition"]["excluded_capture_ids"]
        )
        excluded_names = {f["source_image"] for f in index["frames"]
                          if str(f["frame_id"]) in partition["excluded_capture_ids"]}
        if (partition != manifest["capture_partition"]
                or partition["heldout_timestamps"] != manifest["split"]["heldout_timestamps"]
                or set(partition["heldout_timestamps"]) & set(manifest["split"]["build_timestamps"])
                or any(f["name"] in excluded_names for f in manifest["frames"])):
            raise ValueError("native capture holdout changed or leaked")
    prep = json.loads(checked_file(manifest["source_prep_manifest"]).read_text())
    config = prep["fingerprint_payload"]["config"]
    registered = {f["source_image"]: f for f in index["frames"]}
    trusted = {
        name
        for group in index["camera_registration"]["groups"]
        if group["trusted"]
        for name in group["source_images"]
    }
    frames, exclusions = [], {}
    for record in manifest["frames"]:
        name = record["name"]
        if record["image_id"] != len(frames) or name not in trusted:
            raise ValueError(
                "contiguous local frame IDs and trusted registration required"
            )
        row = registered[name]
        if int(row["timestamp_ns"]) != record["physical_timestamp_ns"]:
            raise ValueError("registered timestamp mapping changed")
        sensor, family = registered_identity(row, config)
        source_frames = checked_file(manifest["source_frames"]).parent
        depth = checked_file(record["depth"])
        if depth.resolve() != (source_frames / row["depth_path"]).resolve():
            raise ValueError("native depth identity changed")
        checked_file(record["source"])
        checked_file(record["exclusion"])
        frame = Frame(
            len(frames),
            str(row["frame_id"]),
            int(row["timestamp_ns"]),
            row["camera"],
            sensor,
            family,
            name,
            tuple(row["depth_size"]),
            np.asarray(row["K"], float),
            np.asarray(row["T_world_cam"], float),
            source_frames / row["rgb_path"],
            depth,
        )
        frames.append(frame)
        exclusions[frame.image_id] = record["exclusion"]
    overrides, objects = {}, []
    for row in manifest["objects"]:
        oid = row["object_id"]
        observations = []
        for item in row["masks"]:
            frame = frames[item["image_id"]]
            if (
                frame.source_image != item["source_name"]
                or frame.timestamp_ns != item["physical_timestamp_ns"]
            ):
                raise ValueError("mask/frame identity mismatch")
            key = oid, frame.image_id
            if key in overrides:
                raise ValueError("duplicate object/frame mask")
            mask = checked_file(item["mask"])
            overrides[key] = mask
            observations.append(
                MaskObservation(oid, frame.image_id, mask.name, {"path": str(mask)})
            )
        box = row["geometry"]
        objects.append(
            FarmObject(
                oid,
                " / ".join(row["candidate_labels"]),
                "",
                np.asarray(box["center_m"]),
                np.asarray(box["dimensions_m"]),
                np.asarray(box["rotation_world_from_box"]),
                tuple(observations),
            )
        )
    scale = float(manifest["meters_per_scene_unit"])
    if scale != float(index["meters_per_scene_unit"]) or scale != float(
        config["meters_per_scene_unit"]
    ):
        raise ValueError("registered metric scale changed")
    run = RunData(
        path.parent,
        index["scene_id"],
        index,
        tuple(frames),
        tuple(objects),
        scale,
        config,
        "",
        None,
        {},
        {},
        True,
        mask_overrides=overrides,
        observation_exclusions=exclusions,
    )
    return run, manifest["split"], manifest


def reverse_review(gaussians, run, bank, config, input_manifest, output):
    """Render bounded batches of objects sharing a frame; retain output order."""
    by_id = {
        int(oid): bank["indices"][bank["indptr"][i] : bank["indptr"][i + 1]]
        for i, oid in enumerate(bank["object_ids"])
    }
    frames = {r["image_id"]: r for r in input_manifest["frames"]}
    jobs = {}
    order = []
    for obj in run.objects:
        if obj.object_id not in by_id:
            continue
        timestamps = set()
        for obs in obj.observations:
            frame = run.frame(obs.image_id)
            if frame.physical_timestamp in timestamps:
                continue
            timestamps.add(frame.physical_timestamp)
            jobs.setdefault(obs.image_id, []).append((obj.object_id, obs))
            order.append((obj.object_id, obs.image_id))
    rows = {}
    for image_id, items in jobs.items():
        frame = run.frame(image_id)
        with Image.open(checked_file(frames[image_id]["source"])) as im:
            rgb = np.asarray(
                im.convert("RGB").resize((frame.depth_size[1], frame.depth_size[0]))
            )
        # Eight objects use17 render channels, within lift's32-channel contract.
        # Keep memory bounded independently of the scene's total object count.
        for start in range(0, len(items), 8):
            batch = items[start : start + 8]
            object_ids = [oid for oid, _ in batch]
            decoded, _, _, _ = lift._load_view_masks(
                run, frame, {oid: [obs] for oid, obs in batch}, config
            )
            masses = lift.reverse_render(gaussians, run, frame, object_ids, by_id)[0]
            for column, (oid, obs) in enumerate(batch):
                raw = decoded[oid]["raw"]
                predicted = masses[..., column] >= config["heldout"]["alpha_threshold"]
                layers = []
                for mask, color in [
                    (None, None),
                    (raw, [30, 205, 255]),
                    (predicted, [240, 170, 35]),
                ]:
                    panel = rgb.copy()
                    if mask is not None:
                        panel[mask] = (
                            panel[mask] * 0.5 + np.asarray(color) * 0.5
                        ).astype(np.uint8)
                    panel = Image.fromarray(
                        rotate_image(panel, frames[image_id]["applied_quarter_turns"])
                    )
                    panel.thumbnail((640, 640))
                    layers.append(panel)
                sheet = Image.new("RGB", (1920, 680), "#111827")
                draw = ImageDraw.Draw(sheet)
                draw.text(
                    (8, 8),
                    f"group {oid} | {frame.source_image} | BUILD consistency, not heldout accuracy",
                    fill="white",
                )
                for i, (panel, label) in enumerate(
                    zip(
                        layers,
                        ["RGB", "2D source mask", "Native Gaussian reverse render"],
                    )
                ):
                    draw.text((i * 640 + 8, 27), label, fill="white")
                    sheet.paste(panel, (i * 640, 40))
                path = output / f"group_{oid:04d}_view_{image_id:04d}.jpg"
                sheet.save(path, quality=94)
                rows[oid, image_id] = describe_file(path)
    return [rows[key] for key in order]


def retained_timestamp_counts(path, geometry_path):
    """Count effective native views after recovery or quarantine."""
    run, _, doc = load_prepared(path)
    record = doc.get("source_geometry")
    if not record or record["sha256"] != describe_file(geometry_path)["sha256"]:
        raise ValueError("native masks belong to a different geometry namespace")
    checked_file(record)
    counts = {
        obj.object_id: len(
            {run.frame(obs.image_id).physical_timestamp for obs in obj.observations}
        )
        for obj in run.objects
    }
    if len(counts) != len(run.objects):
        raise ValueError("unique native object IDs required")
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation", type=Path)
    source.add_argument(
        "--geometry", type=Path, help="Freeze geometric groups directly"
    )
    parser.add_argument("--group-id", type=int, action="append")
    parser.add_argument('--prepared-input', type=Path,
                        help='Reuse an exact earlier geometry preparation, selecting the requested groups')
    parser.add_argument("--exclude-capture-ids", nargs="*", default=[])
    parser.add_argument("--world-up", type=float, nargs=3)
    parser.add_argument("--recovery-validation", type=Path)
    parser.add_argument("--recovery-supplement", type=Path, action="append", default=[])
    source.add_argument("--input", type=Path, help="Reuse a frozen prepared input")
    for name in ("ply", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument('--replacement-source', type=Path,
                        help='Reuse unchanged measurements after object-local mask replacements')
    parser.add_argument('--reuse-evidence-from', type=Path,
                        help='Reuse exact append-only capture evidence from an earlier native manifest')
    parser.add_argument(
        "--mode", choices=("both", "exclusions_on", "exclusions_off"), default="both"
    )
    parser.add_argument(
        "--scope-alternative-budget",
        type=int,
        default=0,
        help="Preserve up to 16 nested scope hypotheses from cached VJP",
    )
    args = parser.parse_args(argv)
    if args.prepared_input and (not args.geometry or args.recovery_validation or args.recovery_supplement):
        raise ValueError('cached preparation requires geometry without new recovery observations')
    if args.replacement_source and (not args.input or args.mode != 'exclusions_on' or args.reuse_evidence_from):
        raise ValueError('mask replacement requires one prepared input in exclusions_on mode')
    if args.reuse_evidence_from and args.mode != 'exclusions_on':
        raise ValueError('incremental lift requires --mode exclusions_on')
    if args.output.exists():
        raise ValueError("new output required")
    if bool(args.geometry) != bool(args.world_up) or (
        args.group_id and not args.geometry
    ):
        raise ValueError(
            "--world-up is required only with --geometry; --group-id requires --geometry"
        )
    if args.recovery_supplement and not args.recovery_validation:
        raise ValueError("recovery supplements require a primary validation")
    if args.recovery_validation and not args.geometry:
        raise ValueError("--recovery-validation requires --geometry")
    if args.exclude_capture_ids and args.validation:
        raise ValueError("capture holdout requires fresh geometry or a partitioned native input")
    if not 0 <= args.scope_alternative_budget <= 16:
        raise ValueError("scope alternative budget must be from 0 to 16")
    started = time.monotonic()
    config, _ = lift.load_config(args.config)
    args.output.mkdir(parents=True)
    if args.input:
        run, split, input_manifest = load_prepared(args.input)
        if args.exclude_capture_ids and not set(args.exclude_capture_ids) <= set(
            input_manifest.get("capture_partition", {}).get("excluded_capture_ids", [])
        ):
            raise ValueError("cannot retrofit capture holdout onto an existing native input")
        input_path = args.input
    elif args.geometry:
        prepare_function = prepare_cached_geometry if args.prepared_input else prepare_geometry
        prefix = (args.prepared_input,) if args.prepared_input else ()
        recovery = ({} if args.prepared_input else dict(
            recovery_validation=args.recovery_validation,
            recovery_supplements=args.recovery_supplement))
        run, split, input_manifest = prepare_function(
            *prefix,
            args.geometry,
            config,
            args.output / "input",
            args.world_up,
            args.group_id,
            **recovery,
            exclude_capture_ids=args.exclude_capture_ids,
        )
        input_path = args.output / "input" / "manifest.json"
    else:
        run, split, input_manifest = prepare(
            args.validation, config, args.output / "input"
        )
        input_path = args.output / "input" / "manifest.json"
    if args.scope_alternative_budget and not input_manifest.get("source_geometry"):
        raise ValueError("scope alternatives require frozen source geometry")
    source = describe_file(args.ply)
    if source["sha256"] != input_manifest["source_ply"]["sha256"]:
        raise ValueError("source PLY changed")
    write_json(args.output / "config.json", config)
    if args.prepare_only:
        print(
            json.dumps(
                dict(
                    frames=len(run.frames),
                    objects=len(run.objects),
                    seconds=time.monotonic() - started,
                )
            ),
            flush=True,
        )
        return 0
    table = open_graphdeco_ply(args.ply)
    gaussians = lift.load_gaussians(table, run.meters_per_scene_unit)
    alignment = lift.alignment_guard(gaussians, run, config)
    import torch

    reports = []
    modes = ("exclusions_off", "exclusions_on") if args.mode == "both" else (args.mode,)
    for mode in modes:
        dest = args.output / mode
        dest.mkdir()
        (dest / "visuals").mkdir()
        variant = (
            replace(run, observation_exclusions=None)
            if mode == "exclusions_off"
            else run
        )
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        incremental = None
        if args.replacement_source:
            from farm_runtime.quality.incremental_lift import measure_replacements
            evidence, candidates, build_rows, timing, incremental = measure_replacements(
                args.replacement_source, gaussians, variant, split, input_manifest, config)
        else:
            evidence, candidates = lift.build_candidates(variant, gaussians, split, config)
            if args.reuse_evidence_from:
                from farm_runtime.quality.incremental_lift import measure_with_previous
                build_rows, timing, incremental = measure_with_previous(args.reuse_evidence_from,
                    gaussians, variant, split, input_manifest, evidence, config, mode)
            else:
                build_rows, timing = lift.accumulate_build_evidence(
                    gaussians, variant, split, evidence, config)
        owner, confidence, support, object_rows, conflicts, blocked = lift.make_claims(
            evidence, table.count, config
        )
        measurement_evidence, measurement_rows = dict(evidence), object_rows
        contributor_recovery = None
        if config["candidate"].get("rendered_recovery_budget", 0):
            from farm_runtime.quality.contributor_recovery import (
                recover_contributor_candidates,
            )

            contributor_recovery = recover_contributor_candidates(
                variant, gaussians, split, evidence, config, object_rows
            )
            if contributor_recovery["updated_object_ids"]:
                for candidate in candidates:
                    oid = candidate["object_id"]
                    if oid in contributor_recovery["updated_object_ids"]:
                        candidate["initial_spatial_candidate_gaussians"] = candidate[
                            "candidate_gaussians"
                        ]
                        candidate["candidate_gaussians"] = len(evidence[oid].indices)
                        candidate["search"]["rendered_recovery"] = True
                owner, confidence, support, object_rows, conflicts, blocked = (
                    lift.make_claims(evidence, table.count, config)
                )
        owner, confidence, support, refinement = refine_connected_claims(
            gaussians.means_m,
            gaussians.radius_m,
            evidence,
            owner,
            confidence,
            support,
            blocked,
            config,
        )
        owner, confidence, support, geometry = apply_provisional_geometry_gate(
            owner, confidence, support, object_rows, table.count, config
        )
        containment, residual_review = None, None
        if config.get("scope", {}).get("defer_conflict_residuals", False):
            from farm_runtime.quality.scope_assembly import defer_conflict_residuals
            from farm_runtime.quality.scope_ownership import current_scope_containment
            containment = current_scope_containment(variant, split, evidence.keys())
            owner, confidence, support, review_bank, requests = defer_conflict_residuals(
                evidence, owner, confidence, support, config, containment[1])
            np.savez_compressed(dest / "scope_review_bank.npz", **review_bank)
            residual_review = dict(schema="farm.conflict-residual-review.v1",
                requests=requests, bank=describe_file(dest / "scope_review_bank.npz"),
                physical_relation="unresolved", ownership_transferred=False,
                claims_preserved_in_evidence=True, closed_test_opened=False)
        from tools.farm_shaper_bridge.peeling_lift import apply_peeling
        peeling_evidence, peeling_source_evidence = {}, {}
        owner, confidence, support, peeling = apply_peeling(
            gaussians, variant, split, evidence, owner, confidence, support, config,
            blocked_indices=blocked, evidence_sink=peeling_evidence,
            source_evidence_sink=peeling_source_evidence)
        peeling_record, peeling_source_record = None, None
        if peeling_source_evidence:
            peeling_source_record = save_evidence(
                dest / 'peeling_source_evidence.npz', peeling_source_evidence,
                gaussians.means_m, source_input=describe_file(input_path), source_ply=source,
                config=config, split=split, mode=mode,
                object_rows=[dict(object_id=oid, negative_rejected=int(np.count_nonzero(
                    item.negative_timestamps)), purity_rejected=0, conflict_rejected=0)
                    for oid, item in peeling_source_evidence.items()],
                evidence_origin='source_render')
        if peeling is not None:
            peeling_record = save_evidence(dest / 'peeling_evidence.npz', peeling_evidence,
                gaussians.means_m, source_input=describe_file(input_path), source_ply=source,
                config=config, split=split, mode=mode,
                object_rows=[dict(object_id=oid, negative_rejected=0, purity_rejected=0,
                                  conflict_rejected=0) for oid in peeling_evidence],
                evidence_origin='bounded_virtual_peeling')
        bank = build_verified_csr(owner, confidence, support)
        np.savez_compressed(dest / "proposal_bank.npz", **bank)
        alternatives = None
        if args.scope_alternative_budget:
            from farm_runtime.quality.scope_ownership import preserve_scope_alternatives

            alternatives = preserve_scope_alternatives(
                input_manifest,
                evidence,
                gaussians,
                config,
                bank,
                object_rows,
                dest / "scope_alternatives",
                args.scope_alternative_budget,
                run=variant,
                split=split,
                containment=containment,
            )
        native_geometry = []
        for obj in run.objects:
            indices = np.flatnonzero(owner == obj.object_id)
            if not len(indices):
                continue
            weights = gaussians.opacity_cpu[indices] * confidence[indices]
            box = fit_native_obb(gaussians.means_m[indices], weights, obj.rotation)
            native_geometry.append(
                dict(
                    object_id=obj.object_id,
                    native_gaussians=len(indices),
                    geometry=box,
                    physical_extent_validated=False,
                )
            )
        elapsed = time.monotonic() - tick
        visuals = reverse_review(
            gaussians, variant, bank, config, input_manifest, dest / "visuals"
        ) if os.environ.get('FARM_EMIT_DEBUG_VISUALS', '1') == '1' else []
        report = dict(
            mode=mode,
            native_build_seconds=elapsed,
            total_with_visuals_seconds=time.monotonic() - tick,
            timing=timing,
            source_gaussian_count=table.count,
            source_row_order_preserved=True,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            candidates=candidates,
            objects=object_rows,
            conflicts=conflicts,
            refinement=refinement,
            geometry_gate=geometry,
            native_geometry=native_geometry,
            bank=describe_file(dest / "proposal_bank.npz"),
            evidence=save_evidence(
                dest / "evidence.npz", evidence, gaussians.means_m,
                source_input=describe_file(input_path), source_ply=source,
                config=config, split=split, mode=mode, object_rows=object_rows,
                measurement_evidence=measurement_evidence, measurement_rows=measurement_rows,
                coordinate_indices=bank['indices'],
            ),
            scope_alternatives=alternatives,
            conflict_residual_review=residual_review,
            contributor_recovery=contributor_recovery,
            peeling=peeling,
            peeling_evidence=peeling_record,
            peeling_source_evidence=peeling_source_record,
            incremental=incremental,
            visuals=visuals,
            closed_test_opened=False,
            release_eligible=False,
        )
        write_json(dest / "evidence_sources.json", dict(build=build_rows))
        write_json(dest / "report.json", report)
        reports.append(describe_file(dest / "report.json"))
        print(
            json.dumps(
                dict(
                    mode=mode,
                    native_build_seconds=elapsed,
                    counts={
                        r["object_id"]: r["native_gaussians"] for r in native_geometry
                    },
                )
            ),
            flush=True,
        )
        del evidence, measurement_evidence, owner, confidence, support, bank
        torch.cuda.empty_cache()
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.native-observation-pilot.v1",
            input=describe_file(input_path),
            config=describe_file(args.output / "config.json"),
            source_ply=source,
            reports=reports,
            alignment=alignment,
            total_seconds=time.monotonic() - started,
            modes=list(modes),
            interpretation="Existing exact FARM lift with explicit transient-exclusion modes. Reverse images use build observations, not heldout evaluation. Production bank unchanged.",
            closed_test_opened=False,
            release_eligible=False,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
