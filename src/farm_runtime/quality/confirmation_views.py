"""Bounded additional views for native surface confirmation.

Production extraction of the tested camera-selection and matching mechanism.
Scene paths, partitions and preparation settings are explicit inputs. This module
never reads evaluation masks and never changes existing object identities.
"""

from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import time
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file, write_json
from farm_runtime.quality.surface_confirmation import (
    _native,
    load_bank,
    preserve_current_evidence,
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    write_json(path, data)


def source(args):
    native, run, manifest, report, bank = _native(args.native)
    catalog = read(args.catalog)
    actual = catalog.get("source_native_output", catalog.get("native_output", {}))
    if actual.get("sha256") != describe_file(args.native)["sha256"]:
        raise ValueError("catalog must reference the current native result")
    if (
        catalog.get("closed_test_opened") is not False
        or catalog["source_ply"]["sha256"] != manifest["source_ply"]["sha256"]
    ):
        raise ValueError("development catalog and native PLY binding required")
    current = catalog.get("raw_native_mask_bank")
    if current:
        bank = preserve_current_evidence(bank, load_bank(checked_file(current)))
    if not set(map(int, bank["object_ids"])) <= {
        o["object_id"] for o in manifest["objects"]
    }:
        raise ValueError("accepted bank contains identities outside the native input")
    return native, run, manifest, report, bank, catalog


def infer_image_root(frames):
    """Recover one image root from verified source paths and relative COLMAP names."""
    roots = set()
    for row in frames:
        name = Path(row["name"])
        if name.is_absolute() or ".." in name.parts or not name.parts:
            raise ValueError("relative COLMAP image names required")
        image = checked_file(row["source"]).resolve()
        if (
            len(image.parts) < len(name.parts)
            or image.parts[-len(name.parts) :] != name.parts
        ):
            raise ValueError("source image does not end in its COLMAP name")
        root = image
        for _ in name.parts:
            root = root.parent
        roots.add(root)
    if len(roots) != 1:
        raise ValueError(
            "one source image root required; provide explicit confirmation settings"
        )
    return roots.pop()


def prepare_settings(args):
    native, _, manifest, _, _, _ = source(args)
    geometry = read(checked_file(manifest["source_geometry"]))
    frames_path = checked_file(geometry["inputs"]["frames"])
    prep_path = frames_path.parent / "run_manifest.json"
    prep = read(prep_path)
    if prep.get("status") != "complete" or prep.get("qa_passed") is not True:
        raise ValueError("completed registered preparation required")
    payload = prep["fingerprint_payload"]
    parents = {
        str(Path(r["path"]).parent.resolve()) for r in payload["inputs"]["colmap"]
    }
    if len(parents) != 1:
        raise ValueError("one COLMAP model directory required")
    heldout = set(map(str, manifest["split"]["heldout_timestamps"]))
    excluded = sorted(
        {
            str(f["frame_id"])
            for f in read(frames_path)["frames"]
            if str(f["timestamp_ns"]) in heldout
        } | set(manifest.get("capture_partition", {}).get("excluded_capture_ids", []))
    )
    settings = dict(
        preparation_config=payload["config"],
        colmap_model=parents.pop(),
        image_root=str(infer_image_root(manifest["frames"])),
        source_ply=manifest["source_ply"],
        excluded_timestamps=excluded,
        historical_split_packet=None,
        exclude_control_neighborhood=False,
        control_cameras=[],
        source_native=describe_file(args.native),
        source_preparation=describe_file(prep_path),
        external_evaluation_partition_inferred=False,
    )
    write(args.output / "scene.json", settings)


def settings_for(args, manifest):
    settings = read(args.settings)
    geometry = read(checked_file(manifest["source_geometry"]))
    index_path = checked_file(geometry["inputs"]["frames"])
    preparation = read(index_path.parent / "run_manifest.json")
    payload = preparation["fingerprint_payload"]
    if (
        preparation.get("qa_passed") is not True
        or preparation.get("status") != "complete"
    ):
        raise ValueError("completed verified preparation required")
    if settings["preparation_config"] != payload["config"]:
        raise ValueError("additional views must preserve original preparation settings")
    colmap = {Path(r["path"]).parent.resolve() for r in payload["inputs"]["colmap"]}
    if colmap != {Path(settings["colmap_model"]).resolve()}:
        raise ValueError("additional COLMAP model differs from original")
    if settings["source_ply"]["sha256"] != manifest["source_ply"]["sha256"]:
        raise ValueError("additional source Gaussian scene differs")
    if Path(settings["image_root"]).resolve() != infer_image_root(manifest["frames"]):
        raise ValueError(
            "additional source image root differs from verified observations"
        )
    heldout = set(map(str, manifest["split"]["heldout_timestamps"]))
    required_exclusions = {
        str(f["frame_id"]) for f in read(index_path)["frames"]
        if str(f["timestamp_ns"]) in heldout
    } | set(
        manifest.get("capture_partition", {}).get("excluded_capture_ids", [])
    )
    if not required_exclusions <= set(map(str, settings.get("excluded_timestamps", []))):
        raise ValueError("confirmation settings removed excluded physical captures")
    if not 1 <= args.view_budget <= 16:
        raise ValueError("confirmation view budget must be in 1..16")
    return settings


def sample_voxels(points, limit=2048):
    if not len(points):
        return np.empty(0, np.int64)
    _, indices = np.unique(
        np.floor(points / 0.015).astype(np.int64), axis=0, return_index=True
    )
    indices.sort()
    if limit is not None and len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return indices


def candidate_rows(item, all_owned, config, *, evidence_pool='weak'):
    """Schedule observations, never turn a source contradiction into ownership."""
    if evidence_pool not in ('weak', 'source-conflicts'):
        raise ValueError('known confirmation evidence pool required')
    purity = item.positive_weight / np.maximum(
        item.positive_weight + item.negative_weight, 1e-8)
    share = item.positive_weight / np.maximum(item.visible_weight, 1e-8)
    mask = ((item.positive_timestamps == 1) & (item.negative_timestamps == 0)
            & (purity >= config['refinement']['minimum_global_purity'])
            & (share >= config['refinement']['minimum_visible_share']))
    if evidence_pool == 'source-conflicts':
        # A conflicting footprint may have no *strong* P timestamp precisely
        # because N dominates it. Measured P mass can request another photo;
        # it cannot admit that row or clear its original N history.
        mask |= ((item.negative_timestamps >= 1)
                 & (item.positive_weight >= config['build']['minimum_positive_weight']))
    return np.setdiff1d(item.indices[mask], all_owned, assume_unique=True)


def independent_source_view(core_points, center, previous_centers):
    """At least six degrees to another source capture, without a metric fallback."""
    points = np.asarray(core_points, float)
    center = np.asarray(center, float)
    previous = np.asarray(previous_centers, float).reshape(-1, 3)
    if (points.ndim != 2 or points.shape[1] != 3 or center.shape != (3,)
            or not len(points) or not np.isfinite(points).all()
            or not np.isfinite(center).all() or not np.isfinite(previous).all()):
        raise ValueError('finite source core and camera centres required')
    target = np.median(points, axis=0)
    ray, rays = target - center, target - previous
    valid = (np.linalg.norm(rays, axis=1) > 0) & (np.linalg.norm(ray) > 0)
    angles = np.arctan2(np.linalg.norm(np.cross(rays[valid], ray), axis=1),
                        rays[valid] @ ray)
    return bool(np.any(angles >= np.radians(6.)))


def confirmation_decision(selected, decision, preservation, count, fraction, *,
                          reobservation=False, parallax=False):
    """Keep physical matching/preservation gates for both acquisition purposes."""
    if selected is None:
        return selected, decision
    if any(r['source_foreground_contradicted'] for r in preservation):
        return None, 'contradicts_existing_observation'
    if reobservation:
        if not parallax:
            return None, 'insufficient_source_parallax'
        return selected, 'matched_independent_source_reobservation'
    if count < 20 or fraction < .1:
        return None, 'insufficient_weak_surface_confirmation'
    return selected, decision


def measure(args):
    from farm_runtime.quality.native_observations import load_evidence
    from farm_runtime.quality_baseline import describe_file
    from tools.farm_shaper_bridge import gaussian_lift as lift

    output = args.output
    started = time.monotonic()
    if output.exists():
        raise ValueError("confirmation output must be new")
    native, run, manifest, report, bank, catalog = source(args)
    settings = settings_for(args, manifest)
    inp = checked_file(native["input"])
    config_path = checked_file(native["config"])
    config, config_hash = lift.load_config(config_path)
    known = {
        g
        for o in catalog["objects"]
        for g in o.get("object_family", {}).get("member_ids", [o["object_id"]])
    }
    owned = {
        int(g): bank["indices"][bank["indptr"][i] : bank["indptr"][i + 1]].copy()
        for i, g in enumerate(bank["object_ids"])
    }
    all_owned = np.sort(bank["indices"].copy())
    evidence, point_ids, points = load_evidence(
        report.get("evidence"), run, manifest, config, source_input=native["input"],
        for_confirmation=True,
    )
    supplemental_coordinates = None
    missing = np.setdiff1d(all_owned, point_ids, assume_unique=True)
    if len(missing) and report.get('peeling_evidence'):
        # Older native outputs kept the new owned rows only in this separately
        # bound archive. Read their geometry, never their virtual P/N votes.
        _, extra_ids, extra_points = load_evidence(report['peeling_evidence'],
            run, manifest, config, source_input=native['input'],
            expected_origin='bounded_virtual_peeling')
        _, left, right = np.intersect1d(point_ids, extra_ids, return_indices=True)
        if not np.array_equal(points[left], extra_points[right]):
            raise ValueError('source and peeling coordinates disagree')
        take = ~np.isin(extra_ids, point_ids, assume_unique=True)
        order = np.argsort(np.r_[point_ids, extra_ids[take]])
        point_ids = np.r_[point_ids, extra_ids[take]][order]
        points = np.concatenate((points, extra_points[take]))[order]
        supplemental_coordinates = report['peeling_evidence']

    def coordinates(indices):
        positions = np.searchsorted(point_ids, indices)
        if np.any(positions >= len(point_ids)) or not np.array_equal(
            point_ids[positions], indices
        ):
            raise ValueError("current ownership is outside the saved evidence domain")
        return points[positions]

    rows = []
    clouds = {}
    for obj in run.objects:
        oid = obj.object_id
        item = evidence[oid]
        core = owned.get(oid, np.empty(0, np.int64))
        if oid not in known or len(core) < 64:
            continue
        weak = candidate_rows(item, all_owned, config,
                              evidence_pool=getattr(args, 'evidence_pool', 'weak'))
        if len(weak) < 128 or len(weak) < 0.15 * len(core):
            continue
        core_points = coordinates(core)
        weak_points = coordinates(weak)
        cs_all = sample_voxels(core_points, None)
        ws_all = sample_voxels(weak_points, None)
        cs = cs_all[np.linspace(0, len(cs_all) - 1, min(2048, len(cs_all)), dtype=int)]
        ws = ws_all[np.linspace(0, len(ws_all) - 1, min(2048, len(ws_all)), dtype=int)]
        clouds[f"core_{oid}"] = core_points[cs].astype("float32")
        clouds[f"weak_{oid}"] = weak_points[ws].astype("float32")
        clouds[f"weak_indices_{oid}"] = weak
        timestamps = sorted(
            {str(run.frame(o.image_id).frame_id) for o in obj.observations}
        )
        rows.append(
            dict(
                object_id=oid,
                owned_gaussians=len(core),
                weak_unowned_gaussians=len(weak),
                core_sample_points=len(cs),
                weak_sample_points=len(ws),
                scheduling_priority=len(ws_all) / max(1, len(ws_all) + len(cs_all)),
                core_voxels=len(cs_all),
                weak_voxels=len(ws_all),
                existing_timestamps=timestamps,
            )
        )
    rows.sort(key=lambda r: (-r["scheduling_priority"], r["object_id"]))
    output.mkdir(parents=True)
    cloud_path = output / "weak_surface.npz"
    np.savez_compressed(cloud_path, **clouds)
    result = dict(
        schema="farm.surface-confirmation-candidates.v1",
        scene=catalog["scene_id"],
        partition_restricted=bool(settings.get("excluded_timestamps")),
        source_input=describe_file(inp),
        source_config=describe_file(config_path),
        source_catalog=describe_file(args.catalog),
        source_ply=manifest["source_ply"],
        point_clouds=describe_file(cloud_path),
        candidates=rows,
        excluded_timestamps=list(settings.get("excluded_timestamps", [])),
        alignment=native["alignment"],
        policy=dict(
            minimum_owned=64,
            minimum_weak=128,
            minimum_weak_to_owned_ratio=0.15,
            minimum_purity=config["refinement"]["minimum_global_purity"],
            minimum_visible_share=config["refinement"]["minimum_visible_share"],
            positive_timestamps=('1 for weak; measured P mass for source conflicts'
                                 if getattr(args, 'evidence_pool', 'weak') == 'source-conflicts' else 1),
            negative_timestamps=('0 for weak; >=1 for source conflicts'
                                 if getattr(args, 'evidence_pool', 'weak') == 'source-conflicts' else 0),
            already_owned_by_any_object_excluded=True,
            voxel_sampling_m=0.015,
            **(dict(evidence_pool='source-conflicts',
                    source_conflicts_schedule_observations_only=True,
                    ownership_and_negative_veto_unchanged=True)
               if getattr(args, 'evidence_pool', 'weak') == 'source-conflicts' else {}),
        ),
        seconds=time.monotonic() - started,
        no_new_memberships_assigned=True,
        **(dict(supplemental_coordinates=supplemental_coordinates,
                supplemental_virtual_measurements_used=False)
           if supplemental_coordinates else {}),
        manual_controls_consumed=False,
        quality_score_claimed=False,
    )
    write(output / "candidates.json", result)
    print(
        json.dumps(
            dict(
                scene=catalog["scene_id"],
                candidates=len(rows),
                leading=rows[:12],
                seconds=result["seconds"],
            )
        ),
        flush=True,
    )


def registration_cohort(row, camera_rows, old_frames):
    """Preserve the rig context that established trust for a reused view."""
    timestamp = row["timestamp"]
    if row["name"] in old_frames:
        # Registration accepts/rejects the whole capture. Reducing a multi-family
        # rig to one pair can invalidate an otherwise verified reused camera.
        return [
            name for name, frame in old_frames.items()
            if str(frame["frame_id"]) == timestamp
        ]
    return sorted(
        name for name, camera in camera_rows.items()
        if camera["timestamp"] == timestamp and camera["family"] == row["family"]
    )


def plan_cameras(args):
    import re
    from farm_runtime.quality.confirmation_prefetch import consume
    from farm_runtime.quality.camera_completion import camera_candidate
    from farm_runtime.quality_baseline import describe_file
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    output = args.output
    native_doc, _, native, _, _, catalog = source(args)
    document = read(output / "candidates.json")
    settings = settings_for(args, native)
    config = settings["preparation_config"]
    scale = config["meters_per_scene_unit"]
    index = read(Path(native["source_frames"]["path"]))
    old_frames = {r["source_image"]: r for r in index["frames"]}
    original_names = {r["name"] for r in native["frames"]}
    excluded = set(document["excluded_timestamps"])
    allowed = None
    if settings.get("historical_split_packet"):
        allowed = {
            str(ts)
            for ts, role in read(Path(settings["historical_split_packet"]))[
                "split_by_timestamp"
            ].items()
            if role in ("train", "dev")
        }
    started = time.monotonic()
    (pose_data, sparse), prefetch_audit = consume(settings['colmap_model'], scale)
    fmt, cameras, images, files = pose_data
    pattern = re.compile(config["identity_regex"])
    camera_rows = {}
    blocked = dict(
        identity=0,
        historical_split=0,
        control_timestamp=0,
        near_control=0,
        missing_rgb=0,
    )
    for image in images:
        match = pattern.fullmatch(image.name)
        if match is None:
            blocked["identity"] += 1
            continue
        ts = match[config["timestamp_group"]]
        if allowed is not None and ts not in allowed:
            blocked["historical_split"] += 1
            continue
        if ts in excluded:
            blocked["control_timestamp"] += 1
            continue
        pose = np.asarray(image.camera_from_world, float).copy()
        pose[:, 3] *= scale
        center = -pose[:, :3].T @ pose[:, 3]
        if settings.get("exclude_control_neighborhood", False) and any(
            np.linalg.norm(center - np.asarray(c["T_world_cam"])[:3, 3]) < 0.20
            for c in settings["control_cameras"]
        ):
            blocked["near_control"] += 1
            continue
        if not (Path(settings["image_root"]) / image.name).is_file():
            blocked["missing_rgb"] += 1
            continue
        camera = cameras[image.camera_id]
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            fx, cx, cy = camera.params
            fy = fx
        else:
            raise ValueError("Pinhole cameras required")
        K = np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
        camera_rows[image.name] = dict(
            name=image.name,
            image_id=image.image_id,
            timestamp=ts,
            sensor=match[config["sensor_group"]],
            family=match[config["family_group"]],
            K=K,
            pose=pose,
            center_m=center,
            shape=(camera.height, camera.width),
        )
    with np.load(output / "weak_surface.npz") as archive:
        clouds = {k: archive[k].copy() for k in archive.files}
    # Sparse tracks screen implausible line-of-sight candidates before spending
    # registration/rendering budget. Actual depth visibility is still required.
    def track_counts(points):
        return sparse.counts(points, distance_upper_bound=.10)

    candidates = []
    by_name = {}
    for obj in document["candidates"]:
        oid = obj["object_id"]
        core = clouds[f"core_{oid}"]
        weak = clouds[f"weak_{oid}"]
        points = np.vstack([core, weak])
        priority = np.r_[np.zeros(len(core), bool), np.ones(len(weak), bool)]
        existing = set(obj["existing_timestamps"])
        previous_centers = [
            np.asarray(f["T_world_cam"])[:3, 3]
            for f in old_frames.values()
            if str(f["frame_id"]) in existing
        ]
        core_tracks, core_matched = track_counts(core)
        weak_tracks, weak_matched = track_counts(weak)
        rows = []
        centre = np.median(points, axis=0)
        for camera in camera_rows.values():
            if camera["timestamp"] in existing or camera["name"] in original_names:
                continue
            wc = weak_tracks.get(camera["image_id"], 0)
            cc = core_tracks.get(camera["image_id"], 0)
            if wc < 3 and not (weak_matched < 3 and cc >= 6):
                continue
            if any(
                np.linalg.norm(camera["center_m"] - c) < 0.15 for c in previous_centers
            ):
                continue
            if getattr(args, 'independent_reobservation', False) and not independent_source_view(
                    core, camera['center_m'], previous_centers):
                continue
            p = centre @ camera["pose"][:, :3].T + camera["pose"][:, 3]
            if p[2] <= 0.05:
                continue
            uv = camera["K"] @ p
            uv = uv[:2] / uv[2]
            h, w = camera["shape"]
            if not (0 < uv[0] < w and 0 < uv[1] < h):
                continue
            metrics = camera_candidate(
                points, priority, camera["K"], camera["pose"], camera["shape"]
            )
            if metrics is not None:
                metrics["frustum_score"] = metrics["score"]
                metrics["score"] *= 0.5 + 0.5 * wc / max(
                    1, max(weak_tracks.values(), default=0)
                )
                rows.append(
                    dict(
                        name=camera["name"],
                        timestamp=camera["timestamp"],
                        sensor=camera["sensor"],
                        family=camera["family"],
                        weak_sparse_tracks=wc,
                        core_sparse_tracks=cc,
                        **metrics,
                    )
                )
        rows.sort(key=lambda r: (-r["score"], r["name"]))
        rows = rows[:40]
        candidates.append(
            dict(
                **obj,
                camera_candidates=rows,
                weak_matched_sparse_points=weak_matched,
                core_matched_sparse_points=core_matched,
            )
        )
        for row in rows:
            by_name.setdefault(row["name"], {})[oid] = row
    selected = []
    times = {r["object_id"]: set() for r in document["candidates"]}
    centers = {r["object_id"]: [] for r in document["candidates"]}
    weights = {
        r["object_id"]: r["scheduling_priority"] / len(r["existing_timestamps"])
        for r in document["candidates"]
    }
    used = set()
    view_budget = args.view_budget
    for _ in range(view_budget):
        opportunities = []
        for name, groups in by_name.items():
            if name in used or camera_rows[name]["timestamp"] in {
                r["timestamp"] for r in selected
            }:
                continue
            eligible = {
                g: r
                for g, r in groups.items()
                if len(times[g]) < 2
                and r["timestamp"] not in times[g]
                and all(
                    np.linalg.norm(np.asarray(r["center_m"]) - c) >= 0.15
                    for c in centers[g]
                )
            }
            if eligible:
                opportunities.append(
                    (
                        sum(weights[g] * r["score"] / 3.5 for g, r in eligible.items()),
                        name,
                        eligible,
                    )
                )
        if not opportunities:
            break
        gain, name, groups = max(opportunities, key=lambda r: (r[0], r[1]))
        camera = camera_rows[name]
        selected.append(
            dict(
                name=name,
                timestamp=camera["timestamp"],
                sensor=camera["sensor"],
                family=camera["family"],
                gain=gain,
                object_ids=sorted(groups),
            )
        )
        used.add(name)
        for gid, row in groups.items():
            times[gid].add(row["timestamp"])
            centers[gid].append(row["center_m"])
    # Include paired sensors for rig validation, but segmentation remains bounded
    # to the selected view list. All anchor views of one old capture are retained.
    anchors_by_ts = {}
    for name in sorted(original_names):
        ts = str(old_frames[name]["frame_id"])
        if ts not in excluded and (allowed is None or ts in allowed):
            anchors_by_ts.setdefault(ts, []).append(name)
    if not anchors_by_ts:
        raise ValueError(
            "no preserved physical capture available as registration anchor"
        )
    anchor_ts = min(anchors_by_ts)
    anchors = [
        r["source_image"] for r in index["frames"] if str(r["frame_id"]) == anchor_ts
    ]
    preparation = list(anchors)
    for row in selected:
        preparation.extend(registration_cohort(row, camera_rows, old_frames))
    preparation = list(dict.fromkeys(preparation))
    (output / "preparation_names.txt").write_text("\n".join(preparation) + "\n")
    (output / "selected_names.txt").write_text(
        "\n".join(r["name"] for r in selected) + ("\n" if selected else "")
    )
    result = dict(
        schema="farm.weak-surface-camera-plan.v1",
        scene=catalog["scene_id"],
        source_candidates=describe_file(output / "candidates.json"),
        settings=describe_file(args.settings),
        source_colmap=[
            describe_file(p)
            for p in [*files, Path(settings["colmap_model"]) / "points3D.bin"]
        ],
        sparse_track_match_distance_m=0.10,
        minimum_weak_tracks=3,
        sparse_tracks_are_visibility_proxy=True,
        **(dict(acquisition_purpose='independent_source_reobservation',
                minimum_source_parallax_degrees=6)
           if getattr(args, 'independent_reobservation', False) else {}),
        sparse_track_lookup=sparse.audit(),
        sparse_geometry_loading=prefetch_audit,
        camera_count=len(images),
        eligible_camera_count=len(camera_rows),
        excluded=blocked,
        control_center_exclusion_m=(
            0.20 if settings.get("exclude_control_neighborhood", False) else None
        ),
        minimum_new_center_distance_m=0.15,
        selected=selected,
        view_budget=view_budget,
        unique_physical_capture_per_selected_view=True,
        preparation_names=preparation,
        anchors=anchors,
        candidates=candidates,
        seconds=time.monotonic() - started,
        rgb_decoded=0,
        depth_visibility_verified=False,
        registration_verified=False,
        mask_ownership_changed=False,
        closed_test_opened=False,
    )
    write(output / "camera_plan.json", result)
    print(
        json.dumps(
            dict(
                scene=catalog["scene_id"],
                selected=selected,
                preparation=len(preparation),
                blocked=blocked,
                seconds=result["seconds"],
            )
        ),
        flush=True,
    )


def register(args):
    from farm_runtime.quality.registered_frames import main as extend

    output = args.output
    _, _, original, _, _, _ = source(args)
    settings = settings_for(args, original)
    plan = read(output / "camera_plan.json")
    if not plan["selected"]:
        write(
            output / "registration_status.json",
            dict(status="not_needed", reason="no_additional_views"),
        )
        return
    prep = read(output / "rgbd/frames.json")
    frames = {f["source_image"]: f for f in prep["frames"]}
    selected = [r["name"] for r in plan["selected"] if r["name"] in frames]
    if not selected:
        write(
            output / "registration_status.json",
            dict(status="not_needed", reason="no_registered_selected_views"),
        )
        return
    sources = {}
    for name in selected:
        f = frames[name]
        path = Path(settings["image_root"]) / name
        with Image.open(path) as image:
            w, h = image.size
        sources[name] = dict(
            name=name,
            timestamp=str(f["frame_id"]),
            camera=f["camera"],
            shape_hw=[h, w],
            source_image=describe_file(path),
            camera_from_world_rotation=np.asarray(f["T_world_cam"])[:3, :3].T.tolist(),
        )
    geometry = Path(original["source_geometry"]["path"])
    doc = dict(
        schema="farm.additional-confirmation-plan.v1",
        scene_id=prep["scene_id"],
        sources=sources,
        variants=[
            dict(
                name="balanced_upright",
                views=selected,
                upright=True,
                resolution=640,
                allow_upscale=True,
            )
        ],
        test_opened=False,
        camera_plan=describe_file(output / "camera_plan.json"),
        prep_summary=describe_file(output / "rgbd/run_manifest.json"),
    )
    write(output / "segmentation_plan.json", doc)
    packet = dict(
        split_by_timestamp={str(f["frame_id"]): "dev" for f in frames.values()},
        excluded_timestamps=read(output / "candidates.json")["excluded_timestamps"],
    )
    if set(packet["split_by_timestamp"]) & set(packet["excluded_timestamps"]):
        raise ValueError("control capture leaked")
    if settings.get("historical_split_packet"):
        historical = read(Path(settings["historical_split_packet"]))[
            "split_by_timestamp"
        ]
        if any(
            historical.get(t) not in ("train", "dev")
            for t in packet["split_by_timestamp"]
        ):
            raise ValueError("closed historical capture leaked")
    write(output / "split_packet.json", packet)
    extend(
        [
            "--geometry",
            str(geometry),
            "--preparation",
            str(output / "rgbd"),
            "--plan",
            str(output / "segmentation_plan.json"),
            "--split-packet",
            str(output / "split_packet.json"),
            "--output",
            str(output / "extension"),
            "--view-budget",
            str(len(selected)),
            "--reuse-registered",
        ]
    )
    write(
        output / "registration_status.json",
        dict(
            status="success",
            selected=len(selected),
            extension=describe_file(output / "extension/manifest.json"),
        ),
    )


def match(args):
    started = time.monotonic()
    from farm_runtime.quality.surface_evidence import SurfaceInputs
    from farm_runtime.quality.surface_validation import (
        select_observation,
        source_support_conflicts,
    )
    from farm_runtime.quality.proposal_geometry import read_masks, read_observations
    from farm_runtime.surface_evidence import point_observation
    from farm_runtime.quality.native_observations import (
        write_native_mask,
        load_prepared,
    )

    output = args.output
    native, original_run, original_manifest, _, _, _ = source(args)
    original_path = checked_file(native["input"])
    if read(output / "registration_status.json")["status"] == "not_needed":
        write(
            output / "matching.json",
            dict(
                schema="farm.additional-surface-confirmation-diagnostic.v1",
                accepted=0,
                objects=0,
                matches=[],
                source_input=describe_file(original_path),
                no_change_reason="no_registered_additional_views",
                closed_test_opened=False,
            ),
        )
        return
    original = read(original_path)
    inputs = SurfaceInputs(
        Path(original["source_geometry"]["path"]),
        registered_extension=output / "extension/manifest.json",
    )
    proposals = output / "segmentation/manifest.json"
    _, observations = read_observations(proposals)
    frozen = set((output / "selected_names.txt").read_text().splitlines())
    allowed = set(read(output / "segmentation_plan.json")["sources"])
    if not allowed <= frozen or any(n in inputs.trusted for n in frozen - allowed):
        raise ValueError("unexpected omission from registered selection")
    if {r["name"] for r in observations} != allowed:
        raise ValueError("frozen view budget changed")
    with np.load(output / "weak_surface.npz") as a:
        clouds = {k: a[k].copy() for k in a.files}
    candidates = read(output / "candidates.json")["candidates"]
    groups = {g["id"]: g for g in inputs.geometry["groups"]}
    info = {}
    prepared = {}
    matches = []
    for obj in candidates:
        oid = obj["object_id"]
        core = clouds[f"core_{oid}"]
        weak = clouds[f"weak_{oid}"]
        points = np.vstack([core, weak])
        is_core = np.arange(len(points)) < len(core)
        members, source_points, ts, radii = inputs.support(groups[oid])
        info[oid] = (
            points,
            is_core,
            source_points,
            [(n["frame"], len(inputs.clouds[f"node_{n['id']:04d}"])) for n in members],
            max(0.04, float(np.median(radii))),
        )
    for obs in observations:
        name = obs["name"]
        masks = read_masks(obs, Path(obs["mask_artifact"]["path"]).parent.parent)
        if not any(q["prompt"] == "person" for q in obs["queries"]):
            raise ValueError("person query required")
        frame = dict(inputs.frame(name, grid_shape_hw=obs["grid_shape_hw"]))
        people = [m for m, d in zip(masks, obs["detections"]) if d["label"] == "person"]
        if people:
            frame["excluded"] = frame["excluded"] | binary_dilation(
                np.logical_or.reduce(people), iterations=2
            )
        prepared[name] = (obs, masks, frame)
        for obj in candidates:
            oid = obj["object_id"]
            if str(inputs.frames[name]["frame_id"]) in obj["existing_timestamps"]:
                continue
            points, core, source_points, source_counts, radius = info[oid]
            visible = point_observation(
                points, np.ones(frame["depth"].shape, bool), **frame
            )["visible"]
            if int(visible[core].sum()) < 20 or np.mean(visible[core]) < 0.25:
                continue
            selected, rows, decision = select_observation(
                points, core, masks, obs["detections"], frame, None, radius
            )
            extras = {}
            if selected is not None:
                preservation = source_support_conflicts(
                    point_observation(source_points, masks[selected], **frame),
                    source_counts,
                )
                evidence = point_observation(points, masks[selected], **frame)
                count = int(evidence["positive"][~core].sum())
                fraction = count / max(1, int((~core).sum()))
                extras = dict(
                    source_preservation=preservation,
                    weak_positive_points=count,
                    weak_positive_fraction=fraction,
                )
                reobservation = getattr(args, 'independent_reobservation', False)
                parallax = False
                if reobservation:
                    original_object = next(o for o in original_run.objects if o.object_id == oid)
                    build = set(original_manifest['split']['build_timestamps'])
                    centers = [original_run.frame(o.image_id).T_world_cam[:3, 3]
                               for o in original_object.observations
                               if original_run.frame(o.image_id).physical_timestamp in build]
                    parallax = independent_source_view(points[core], frame['T_world_cam'][:3, 3], centers)
                    extras.update(independent_source_parallax=parallax,
                                  weak_surface_confirmed=count >= 20 and fraction >= .1)
                selected, decision = confirmation_decision(selected, decision, preservation,
                    count, fraction, reobservation=reobservation, parallax=parallax)
            matches.append(
                dict(
                    object_id=oid,
                    name=name,
                    timestamp=obs["timestamp"],
                    selected_detection=selected,
                    decision=decision,
                    candidates=rows,
                    **extras,
                )
            )
    counts = Counter(
        (m["name"], m["selected_detection"])
        for m in matches
        if m["selected_detection"] is not None
    )
    for m in matches:
        if (
            m["selected_detection"] is not None
            and counts[m["name"], m["selected_detection"]] > 1
        ):
            m["selected_detection"] = None
            m["decision"] = "ambiguous_across_existing_objects"
    timestamps = {}
    for m in matches:
        if m["selected_detection"] is None:
            continue
        used = timestamps.setdefault(m["object_id"], set())
        if len(used) >= 2 or m["timestamp"] in used:
            m["selected_detection"] = None
            m["decision"] = "bounded_confirmation_budget"
        else:
            used.add(m["timestamp"])
    accepted = [m for m in matches if m["selected_detection"] is not None]
    validation = dict(
        schema="farm.additional-surface-confirmation-diagnostic.v1",
        source_input=describe_file(original_path),
        registered_extension=describe_file(output / "extension/manifest.json"),
        source_candidates=describe_file(output / "candidates.json"),
        source_camera_plan=describe_file(output / "camera_plan.json"),
        source_proposals=describe_file(proposals),
        matches=matches,
        registration_omitted_names=sorted(frozen - allowed),
        accepted=len(accepted),
        objects=len({m["object_id"] for m in accepted}),
        models_changed=False,
        labels_used_for_identity=False,
        original_masks_or_groups_changed=False,
        **(dict(acquisition_purpose='independent_source_reobservation',
                negative_observations_retained=True,
                minimum_source_parallax_degrees=6)
           if getattr(args, 'independent_reobservation', False) else {}),
        manual_control_masks_consumed=False,
        seconds=time.monotonic() - started,
        closed_test_opened=False,
        release_eligible=False,
    )
    write(output / "matching.json", validation)
    if not accepted:
        print("No accepted confirmations", flush=True)
        return
    dest = output / "input"
    dest.mkdir()
    (dest / "masks").mkdir()
    (dest / "exclusions").mkdir()
    doc = copy.deepcopy(original)
    extension = read(output / "extension/manifest.json")
    doc["source_frames"] = extension["merged_frames"]
    doc["registered_extension"] = describe_file(output / "extension/manifest.json")
    doc["confirmation_validation"] = describe_file(output / "matching.json")
    doc["original_input"] = describe_file(original_path)
    doc["observation_origin"] = "original_geometry_plus_surface_confirmations"
    frames = {r["name"]: r["image_id"] for r in doc["frames"]}
    objects = {o["object_id"]: o for o in doc["objects"]}
    splits = {o["object_id"]: o for o in doc["split"]["objects"]}
    config = read(checked_file(native["config"]))
    for name in sorted({m["name"] for m in accepted}):
        if name in frames:
            raise ValueError("must append only new frames")
        image_id = len(doc["frames"])
        frames[name] = image_id
        row = inputs.frames[name]
        obs, masks, frame = prepared[name]
        h, w = row["depth_size"]
        excluded = np.asarray(
            Image.fromarray(frame["excluded"]).resize((w, h), Image.Resampling.NEAREST)
        )
        path = dest / "exclusions" / f"{image_id:06d}.npy"
        np.save(path, excluded, allow_pickle=False)
        doc["frames"].append(
            dict(
                image_id=image_id,
                name=name,
                physical_timestamp_ns=row["timestamp_ns"],
                source=obs["source_image"],
                depth=describe_file(Path(row["depth_path"])),
                exclusion=describe_file(path),
                applied_quarter_turns=obs["applied_quarter_turns"],
            )
        )
    for m in accepted:
        oid = m["object_id"]
        name = m["name"]
        index = m["selected_detection"]
        row = inputs.frames[name]
        mask = prepared[name][1][index]
        iid = frames[name]
        descriptor = write_native_mask(
            dest / "masks" / f"{oid:06d}_{iid:06d}.npz",
            mask,
            tuple(row["depth_size"]),
            int(config["mask"]["erosion_pixels"]),
        )
        objects[oid]["masks"].append(
            dict(
                image_id=iid,
                source_name=name,
                physical_timestamp_ns=row["timestamp_ns"],
                mask=descriptor,
                source_grid_hw=list(mask.shape),
                source_kind="validated_additional_view",
                detection_index=index,
            )
        )
        splits[oid]["build_timestamps"] = sorted(
            set(splits[oid]["build_timestamps"]) | {str(row["timestamp_ns"])}, key=int
        )
    doc["split"]["build_timestamps"] = sorted(
        {str(f["physical_timestamp_ns"]) for f in doc["frames"]}, key=int
    )
    write(dest / "manifest.json", doc)
    load_prepared(dest / "manifest.json")
    print(
        json.dumps(
            dict(
                scene=args.output.name,
                accepted=len(accepted),
                objects=sorted({m["object_id"] for m in accepted}),
                seconds=time.monotonic() - started,
            )
        ),
        flush=True,
    )


def prepare(args):
    from scripts.prepare_colmap_3dgs_rgbd import main as render_rgbd

    native, _, manifest, _, _, _ = source(args)
    settings = settings_for(args, manifest)
    plan = read(args.output / "camera_plan.json")
    if not plan["selected"]:
        write(
            args.output / "preparation_status.json",
            dict(status="not_needed", reason="no_additional_views"),
        )
        return
    argv = [
        "--colmap-model",
        settings["colmap_model"],
        "--image-root",
        settings["image_root"],
        "--ply",
        str(checked_file(manifest["source_ply"])),
        "--selected-names",
        str(args.output / "preparation_names.txt"),
        "--output-dir",
        str(args.output / "rgbd"),
    ]
    for key, value in settings["preparation_config"].items():
        if value is not None:
            argv += ["--" + key.replace("_", "-")] + [
                str(x) for x in (value if isinstance(value, list) else [value])
            ]
    if render_rgbd(argv):
        raise ValueError("additional registered RGBD preparation failed")
    write(
        args.output / "preparation_status.json",
        dict(status="success", frames=describe_file(args.output / "rgbd/frames.json")),
    )


def segment(args):
    from farm_runtime.quality.discovery import main as discovery

    status = read(args.output / "registration_status.json")
    if status["status"] == "not_needed":
        write(
            args.output / "segmentation_status.json",
            dict(status="not_needed", reason=status["reason"]),
        )
        return
    plan = args.output / "segmentation_plan.json"
    count = len(read(plan)["sources"])
    argv = [
        "--primary-profile",
        "--plan",
        str(plan),
        "--output",
        str(args.output / "segmentation"),
        "--model-root",
        str(args.model_root),
        "--checkpoint",
        str(args.checkpoint),
        "--vocabulary",
        str(args.vocabulary),
        "--views",
        str(count),
        "--confidence",
        str(args.confidence),
        "--camera-policy",
        "legacy",
        "--world-up",
        *map(str, args.world_up),
    ]
    resolution = getattr(args, 'detector_resolution', 640)
    if resolution != 640:
        argv += ['--detector-resolution', str(resolution)]
    refiner = getattr(args, 'mask_refiner', 'none')
    if refiner != 'none':
        from farm_runtime.quality.sam2_mask_decoder import refiner_checkpoint
        checkpoint = refiner_checkpoint(refiner, getattr(args, 'sam2_checkpoint', None),
                                        getattr(args, 'sam3_checkpoint', None))
        argv += ['--mask-refiner', refiner, f'--{refiner}-checkpoint', str(checkpoint)]
    discovery(argv)
    write(
        args.output / "segmentation_status.json",
        dict(
            status="success",
            manifest=describe_file(args.output / "segmentation/manifest.json"),
        ),
    )


def lift_extended(args):
    from farm_runtime.quality.native_observations import main as lift_native

    matching = read(args.output / "matching.json")
    if not matching["accepted"]:
        native = read(args.native)
        write(args.output / "native/manifest.json", native)
        return
    native = read(args.native)
    lift_native(
        [
            "--input",
            str(args.output / "input/manifest.json"),
            "--ply",
            str(checked_file(native["source_ply"])),
            "--config",
            str(checked_file(native["config"])),
            "--mode",
            "exclusions_on",
            "--scope-alternative-budget",
            str(args.alternatives),
            *(['--reuse-evidence-from', str(args.native)]
              if getattr(args, 'incremental', False) else []),
            "--output",
            str(args.output / "native"),
        ]
    )


def finish(args):
    from farm_runtime.quality.surface_confirmation import confirm
    from farm_runtime.quality.confirmation_catalog import export

    catalog = read(args.catalog)
    current_bank = (
        checked_file(catalog["raw_native_mask_bank"])
        if catalog.get("raw_native_mask_bank")
        else None
    )
    confirm(
        args.native,
        args.output / "native/manifest.json",
        args.output / "candidates.json",
        args.output / "confirmation",
        current_bank=current_bank,
        candidate_pool=getattr(args, "candidate_pool", "weak"),
        **(dict(source_core=True) if getattr(args, "source_core", False) else {}),
    )
    export(
        args.catalog,
        args.output / "confirmation/manifest.json",
        args.output / "catalog",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "settings",
            "measure",
            "plan",
            "prepare",
            "register",
            "segment",
            "match",
            "lift",
            "finish",
        ],
    )
    for name in ["native", "catalog", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--view-budget", type=int, default=16)
    parser.add_argument("--candidate-pool", choices=("weak", "extended-native"), default="weak")
    parser.add_argument('--source-core', action='store_true',
                        help='Corroborate source footprints with frozen original guards.')
    parser.add_argument('--evidence-pool', choices=('weak', 'source-conflicts'), default='weak')
    parser.add_argument('--independent-reobservation', action='store_true',
                        help='Accept an independently matched source mask with >=6deg parallax, including negative weak-surface evidence')
    parser.add_argument("--alternatives", type=int, default=16)
    parser.add_argument('--incremental', action='store_true',
                        help='Reuse unchanged native capture evidence during lift')
    for name in ["model-root", "checkpoint", "vocabulary"]:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument('--detector-resolution', type=int, default=640)
    parser.add_argument('--mask-refiner', choices=('none', 'sam2', 'sam3'), default='none')
    parser.add_argument('--sam2-checkpoint', type=Path)
    parser.add_argument('--sam3-checkpoint', type=Path)
    parser.add_argument("--world-up", type=float, nargs=3)
    args = parser.parse_args(argv)
    if args.phase != "settings" and args.settings is None:
        parser.error("--settings is required for confirmation stages")
    if not 1 <= args.view_budget <= 16 or not 1 <= args.alternatives <= 16:
        parser.error("view and alternative budgets must be in 1..16")
    # Older immutable profiles name the proposed native result. A typed,
    # hash-checked rejection handoff selects the preserved original before any
    # phase runs or records describe_file(args.native), including lift/finish.
    from farm_runtime.quality.label_refinement_catalog import effective_native_path
    args.native = effective_native_path(args.native, args.catalog)
    actions = {
        "settings": prepare_settings,
        "measure": measure,
        "plan": plan_cameras,
        "prepare": prepare,
        "register": register,
        "segment": segment,
        "match": match,
        "lift": lift_extended,
        "finish": finish,
    }
    actions[args.phase](args)


if __name__ == "__main__":
    main()
