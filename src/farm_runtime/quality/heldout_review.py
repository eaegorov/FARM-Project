"""Frozen capture review. No access from proposal generation or model selection."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from farm_runtime.colmap_pose_reader import read_colmap_cameras_and_poses
from farm_runtime.quality.confirmation_views import infer_image_root
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file
from tools.farm_shaper_bridge.common import Frame


def review_cameras(native, image_root=None):
    """Read only the registered pinhole cameras of the predeclared capture split."""
    payload = json.loads(checked_file(native["source_prep_manifest"]).read_text())["fingerprint_payload"]
    config = payload["config"]
    excluded = set(native.get("capture_partition", {}).get("excluded_capture_ids", []))
    if not excluded:
        raise ValueError("explicit capture holdout required")
    pattern = re.compile(config["identity_regex"])
    for row in native["frames"]:
        match = pattern.fullmatch(row["name"])
        if not match or match[config["timestamp_group"]] in excluded:
            raise ValueError("ambiguous or leaked holdout in BUILD observations")
    root = Path(image_root).resolve(strict=True) if image_root else infer_image_root(native["frames"])
    paths = payload["inputs"]["colmap"]
    for entry in paths:
        stat = Path(entry["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError("registered COLMAP model changed")
    _, cameras, images, _ = read_colmap_cameras_and_poses(Path(paths[0]["path"]).parent)
    for image in images:
        match = pattern.fullmatch(image.name)
        if not match or match[config["timestamp_group"]] not in excluded:
            continue
        path = (root / image.name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("invalid held-out photo")
        camera = cameras[image.camera_id]
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            fx, cx, cy = camera.params
            fy = fx
        else:
            raise ValueError("registered pinhole required")
        scale = config["resolution"] / max(camera.height, camera.width)
        h, w = round(camera.height * scale), round(camera.width * scale)
        k = np.diag([w / camera.width, h / camera.height, 1]) @ np.array(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, :] = np.asarray(image.camera_from_world)[:3, :]
        pose[:3, 3] *= config["meters_per_scene_unit"]
        capture = match[config["timestamp_group"]]
        # Only frame_id is used for physical identity. No synthetic ordering.
        yield Frame(image.image_id, capture, 0, str(image.camera_id),
                    match[config["sensor_group"]], match[config["family_group"]],
                    image.name, (h, w), k, np.linalg.inv(pose), path, None)


def render_holdout(run, native, catalog, members, gaussians, threshold, output, image_root=None):
    from farm_runtime.quality.final_mask_audit import projected_box
    from tools.farm_shaper_bridge.gaussian_lift import reverse_render

    frames = list(review_cameras(native, image_root))
    if not frames:
        raise ValueError("no held-out cameras")
    jobs, records = {}, []
    boxes = {o["object_id"]: o["observed_obb"] for o in catalog["objects"] if o["native_gaussians"]}
    for oid, box in boxes.items():
        scores = []
        for i, frame in enumerate(frames):
            xyz = (np.array(box["center_m"]) - frame.T_world_cam[:3, 3]) @ frame.T_world_cam[:3, :3]
            if xyz[2] <= 0:
                continue
            u, v, _ = frame.K @ xyz / xyz[2]
            h, w = frame.depth_size
            if 0 <= u < w and 0 <= v < h:
                scores.append((np.linalg.norm(xyz) * (1 + np.hypot(u/w - .5, v/h - .5)), i))
        if not scores:
            records.append(dict(object_id=oid, reason="center_outside_all_heldout_views"))
            continue
        jobs.setdefault(min(scores)[1], []).append(oid)
    for index, ids in sorted(jobs.items()):
        frame = frames[index]
        with Image.open(frame.rgb_path) as source:
            rgb = np.asarray(source.convert("RGB").resize(frame.depth_size[::-1]))
        for offset in range(0, len(ids), 8):
            batch = ids[offset:offset+8]
            masses = reverse_render(gaussians, run, frame, batch, members)[0]
            for j, oid in enumerate(batch):
                predicted = masses[..., j] >= threshold
                overlay = rgb.copy()
                overlay[predicted] = 0.5 * rgb[predicted] + [120, 85, 17]
                panels = np.hstack((rgb, overlay, projected_box(rgb, frame, boxes[oid])))
                sheet = Image.fromarray(panels)
                sheet.thumbnail((1920, 720))
                ImageDraw.Draw(sheet).text((6, 6), f"HOLDOUT {frame.source_image} | {oid} | RGB / visible ownership / OBB",
                                          fill="white", stroke_width=2, stroke_fill="black")
                path = output / f"heldout_{oid:06d}.jpg"
                sheet.save(path, quality=92)
                records.append(dict(object_id=oid, capture=frame.frame_id, source=describe_file(frame.rgb_path),
                                    visible_pixels=int(predicted.sum()), image=describe_file(path)))
    return dict(selection="nearest in-frame center weighted by eccentricity, before rendering",
                independent_ground_truth=False, cameras=len(frames), records=records)
