"""Audit and render the exact final membership without changing scene ownership.

Saved model masks are BUILD observations, never ground truth. Rendering uses
the final bank, including post-assembly/cleanup membership, rather than an older
native report. No label, point, box or automatic quality decision is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import zipfile

import numpy as np

from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality_baseline import describe_file, write_json

SCHEMA = "farm.final-mask-audit.v1"
MAX_OBJECTS = 2048
MAX_BANK_BYTES = 512 * 1024**2
MAX_CATALOG_BYTES = 32 * 1024**2
ARRAYS = ("object_ids", "indptr", "indices", "confidence", "timestamp_support")


def checked_artifact(descriptor, catalog_path):
    path = resolve_catalog_file(descriptor, catalog_path)
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError("final audit artifacts must not use symlink paths")
    return path


def load_bank(path, source_count):
    """Bound declared NPZ expansion before NumPy allocates its arrays."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or sum(r.file_size for r in archive.infolist()) > MAX_BANK_BYTES:
            raise ValueError("final bank archive exceeds the bounded unique-member contract")
        if {k + ".npy" for k in ARRAYS} != set(names):
            raise ValueError("final bank must contain exactly the five admitted arrays")
    with np.load(path, allow_pickle=False) as data:
        bank = {key: data[key] for key in ARRAYS}
    if len(bank["object_ids"]) > MAX_OBJECTS:
        raise ValueError("too many final mask records")
    validate_instance_bank(bank, source_count=source_count)
    confidence, support = bank["confidence"], bank["timestamp_support"]
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("finite confidence in [0, 1] required")
    if not np.issubdtype(support.dtype, np.integer) or np.any(support < 1):
        raise ValueError("positive integer timestamp support required")
    for a, b in zip(bank["indptr"][:-1], bank["indptr"][1:]):
        ids = bank["indices"][int(a):int(b)]
        if np.any(ids[1:] <= ids[:-1]):
            raise ValueError("final memberships must retain sorted unique source rows")
    return bank


def audit_arrays(catalog, bank, table):
    """Fail on stale geometry/bindings; preserve uncertainty as diagnostics."""
    source_count = catalog.get("source_gaussian_count")
    if type(source_count) is not int or source_count != table.count:
        raise ValueError("final source count mismatch")
    rows = catalog.get("objects")
    if not isinstance(rows, list) or len(rows) > MAX_OBJECTS:
        raise ValueError("bounded final object list required")
    identities = [row["object_id"] for row in rows]
    if any(type(i) is not int for i in identities) or len(set(identities)) != len(identities):
        raise ValueError("unique integer final object identities required")
    scale = catalog.get("meters_per_scene_unit")
    if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("positive finite coordinate scale required")
    slots = {int(oid): i for i, oid in enumerate(bank["object_ids"])}
    members = {}
    for oid, i in slots.items():
        members[oid] = bank["indices"][int(bank["indptr"][i]):int(bank["indptr"][i + 1])]
        if len(members[oid]) and oid not in identities:
            raise ValueError("nonempty final bank row has no catalog identity")
    result = []
    for row in rows:
        oid = row["object_id"]
        ids = members.get(oid, np.array([], dtype=np.int64))
        if type(row.get("native_gaussians")) is not int or row["native_gaussians"] != len(ids):
            raise ValueError("final catalog and mask count mismatch")
        box = row.get("observed_obb")
        flags = set(row.get("quality", {}).get("flags", []))
        record = dict(object_id=oid, gaussian_count=len(ids), flags=sorted(flags),
                      membership_sha256=hashlib.sha256(np.asarray(ids, dtype="<u8").tobytes()).hexdigest(),
                      membership_hash_encoding="sorted source IDs as uint64 little endian",
                      structural_state="valid" if len(ids) else "empty",
                      semantic_status=row.get("semantic_status", "unavailable"),
                      quality_accepted=False, physical_size_validated=False,
                      mask_completeness_validated=False)
        if not len(ids):
            if box is not None:
                raise ValueError("empty final mask has a nonempty observed box")
            result.append(record)
            continue
        i = slots[oid]
        selected = slice(int(bank["indptr"][i]), int(bank["indptr"][i + 1]))
        points = np.column_stack([table.data[k][ids] for k in ("x", "y", "z")]).astype(np.float32) * scale
        opacity = 1 / (1 + np.exp(-np.clip(table.data["opacity"][ids].astype(np.float32), -30, 30)))
        if not np.isfinite(points).all() or not np.isfinite(opacity).all():
            raise ValueError("final mask has nonfinite geometry or opacity")
        support = bank["timestamp_support"][selected]
        record.update(single_timestamp_fraction=float(np.mean(support == 1)),
                      timestamp_support_max=int(support.max()),
                      confidence_min=float(bank["confidence"][selected].min()))
        if box is None:
            record["flags"] = sorted(flags | {"no_observed_obb"})
        else:
            expected = fit_native_obb(points, opacity * bank["confidence"][selected],
                                      box["rotation_world_from_box"], tail_fraction=box["tail_fraction"])
            if box.get("source_points") != len(ids) or any(
                    not np.allclose(box[key], expected[key], rtol=1e-6, atol=1e-7)
                    for key in ("center_m", "dimensions_m")):
                raise ValueError("observed box is stale relative to final memberships")
            record.update(observed_dimensions_scaled_source_units=expected["dimensions_m"],
                          box_matches_final_membership=True,
                          extent_relative_sensitivity=expected["extent_stability"]["relative_sensitivity"])
            if expected["extent_stability"]["sensitive_axes"]:
                flags.add("observed_extent_tail_sensitive")
        if all(key in table.data.dtype.names for key in ("scale_0", "scale_1", "scale_2")):
            logs = np.column_stack([table.data[k][ids] for k in ("scale_0", "scale_1", "scale_2")]).astype(np.float64)
            if not np.isfinite(logs).all():
                raise ValueError("final selected Gaussian scales are nonfinite")
            radii = np.exp(np.max(logs, axis=1)) * scale
            if not np.isfinite(radii).all():
                raise ValueError("final selected Gaussian scales overflow")
            record["gaussian_sigma_radius_scaled_source_units"] = dict(
                median=float(np.median(radii)), p99=float(np.quantile(radii, .99)), maximum=float(radii.max()))
        record["flags"] = sorted(flags | set(record["flags"]))
        result.append(record)
    return result, members


def family_members(row):
    values = row.get("object_family", {}).get("member_ids", [row["object_id"]])
    if (not isinstance(values, list) or not values or len(values) > MAX_OBJECTS
            or any(type(v) is not int for v in values) or len(set(values)) != len(values)):
        raise ValueError("bounded unique family member IDs required")
    return values


def select_render_jobs(catalog, run, members, views_per_object=2):
    """Union only provenance-linked family observations before choosing views."""
    from tools.farm_shaper_bridge.common import load_mask_pair, resolve_mask_path

    by_source = {o.object_id: o for o in run.objects}
    jobs, skipped = {}, []
    for row in catalog["objects"]:
        oid = row["object_id"]
        if not len(members.get(oid, [])):
            skipped.append(dict(object_id=oid, reason="empty_final_mask"))
            continue
        ids = family_members(row)
        if not set(ids) <= by_source.keys():
            raise ValueError("final object family has no saved source observations")
        merged = {}
        for member in ids:
            for obs in by_source[member].observations:
                frame = run.frame(obs.image_id)
                path = resolve_mask_path(run, obs)
                raw, _, sha = load_mask_pair(path, frame.depth_size)
                item = merged.setdefault(obs.image_id, dict(mask=np.zeros(frame.depth_size, bool), sources=[]))
                item["mask"] |= raw
                item["sources"].append(dict(object_id=member, path=str(path), sha256=sha))
        ranked = sorted(merged, key=lambda key: (-int(merged[key]["mask"].sum()), key))
        times = set()
        for image_id in ranked:
            stamp = run.frame(image_id).physical_timestamp
            if stamp in times:
                continue
            times.add(stamp)
            jobs.setdefault(image_id, []).append((oid, merged[image_id]))
            if len(times) == views_per_object:
                break
        if not times:
            skipped.append(dict(object_id=oid, reason="no_saved_source_observations"))
    return jobs, skipped


def native_bindings(catalog, catalog_path):
    """Prefer the latest confirmed observation input, never an earlier stale one."""
    descriptor = catalog.get("confirmed_native_output") or catalog.get("source_native_output")
    if descriptor:
        report_path = checked_artifact(descriptor, catalog_path)
        report = json.loads(report_path.read_text())
        if (report.get("schema") != "farm.native-observation-pilot.v1"
                or report.get("source_ply", {}).get("sha256") != catalog["source_ply"]["sha256"]
                or report.get("closed_test_opened") is not False):
            raise ValueError("confirmed native observation output binding is invalid")
        return (checked_artifact(report["input"], report_path),
                checked_artifact(report["config"], report_path), describe_file(report_path))
    return checked_artifact(catalog["source_native_input"], catalog_path), None, None


def projected_box(rgb, frame, box):
    """Project the measured OBB onto the original camera grid for review."""
    from itertools import product
    from PIL import Image, ImageDraw

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    local = np.asarray(list(product((-0.5, 0.5), repeat=3))) * box["dimensions_m"]
    world = local @ np.asarray(box["rotation_world_from_box"]).T + box["center_m"]
    camera = (world - frame.T_world_cam[:3, 3]) @ frame.T_world_cam[:3, :3]
    for i, point in enumerate(camera):
        for bit in (1, 2, 4):
            if i & bit:
                continue
            a, b = point.copy(), camera[i | bit].copy()
            if max(a[2], b[2]) <= 0.001:
                continue
            if a[2] > b[2]:
                a, b = b, a
            if a[2] < 0.001:
                a += (b - a) * ((0.001 - a[2]) / (b[2] - a[2]))
            uv = np.array([a, b]) @ frame.K.T
            draw.line((uv[:, :2] / uv[:, 2:] - 0.5).ravel().tolist(), fill="#28f29d", width=2)
    return np.asarray(image)


def render_final(catalog, catalog_path, bank, members, table, config_path, output, views_per_object, *, heldout=False, heldout_images=None):
    """Final-bank masks in scene context and isolated SH0 Gaussian appearance."""
    from PIL import Image, ImageDraw
    import torch
    from gsplat import rasterization
    from farm_runtime.angular_discovery import rotate_image
    from farm_runtime.quality.native_observations import load_prepared
    from tools.farm_shaper_bridge import gaussian_lift as lift

    input_path, expected_config, native_output = native_bindings(catalog, catalog_path)
    if expected_config is not None and describe_file(expected_config)["sha256"] != describe_file(config_path)["sha256"]:
        raise ValueError("final render config differs from its confirmed native observation config")
    run, _, native = load_prepared(input_path)
    if native["source_ply"]["sha256"] != catalog["source_ply"]["sha256"] or run.meters_per_scene_unit != catalog["meters_per_scene_unit"]:
        raise ValueError("final bank and saved observations bind different source geometry")
    config, _ = lift.load_config(config_path)
    threshold = config["heldout"]["alpha_threshold"]
    boxes = {o["object_id"]: o.get("observed_obb") for o in catalog["objects"]}
    jobs, skipped = select_render_jobs(catalog, run, members, views_per_object)
    evidence = []
    gaussians = lift.load_gaussians(table, run.meters_per_scene_unit)
    frames = {r["image_id"]: r for r in native["frames"]}
    for image_id, items in sorted(jobs.items()):
        frame = run.frame(image_id)
        with Image.open(checked_artifact(frames[image_id]["source"], input_path)) as photo:
            rgb = np.asarray(photo.convert("RGB").resize((frame.depth_size[1], frame.depth_size[0])))
        for start in range(0, len(items), 8):
            batch = items[start:start + 8]
            masses = lift.reverse_render(gaussians, run, frame, [oid for oid, _ in batch], members)[0]
            for column, (oid, observed) in enumerate(batch):
                raw = observed["mask"]
                predicted = masses[..., column] >= threshold
                selected = torch.as_tensor(members[oid], device="cuda", dtype=torch.long)
                subset = SimpleNamespace(**{key: getattr(gaussians, key)[selected] for key in ("means", "quats", "scales", "opacities")})
                colors = torch.from_numpy(np.column_stack([table.data[k][members[oid]] for k in ("f_dc_0", "f_dc_1", "f_dc_2")]).astype(np.float32)).cuda()
                colors = (0.28209479177387814 * colors + .5).clamp(0, 1)
                view, intrinsic, h, w = lift.camera_tensors(run, frame)
                with torch.inference_mode():
                    isolated, isolated_alpha, _ = rasterization(**lift.raster_kwargs(subset, run, view, intrinsic, h, w),
                                                   colors=colors, sh_degree=None, render_mode="RGB")
                isolated_rgb = (isolated[0].float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                isolated_mask = isolated_alpha[0, ..., 0].float().cpu().numpy() >= threshold
                area = raw | predicted | isolated_mask
                yy, xx = np.where(area)
                if len(xx):
                    padding = max(12, round(.1 * max(np.ptp(xx) + 1, np.ptp(yy) + 1)))
                    crop = [max(0, int(xx.min()) - padding), max(0, int(yy.min()) - padding),
                            min(w, int(xx.max()) + padding + 1), min(h, int(yy.max()) + padding + 1)]
                else:
                    crop = [0, 0, w, h]
                panels = []
                for mask, color in ((None, None), (raw, [30, 205, 255]), (predicted, [240, 170, 35])):
                    panel = rgb.copy()
                    if mask is not None:
                        panel[mask] = (panel[mask] * .5 + np.asarray(color) * .5).astype(np.uint8)
                    panels.append(panel)
                panels.extend((isolated_rgb, projected_box(rgb, frame, boxes[oid])))
                sheet = Image.new("RGB", (2500, 600), "#111827")
                draw = ImageDraw.Draw(sheet)
                draw.text((8, 8), f"Final object {oid} | BUILD consistency only | {frame.source_image}", fill="white")
                for number, (pixels, label) in enumerate(zip(panels, ("Source RGB", "Saved 2D proposal union", "Exact final bank: visible 3D mask", "Isolated final Gaussians (SH0)", "Observed OBB / full view"))):
                    x0, y0, x1, y1 = crop
                    region = pixels if number == 4 else pixels[y0:y1, x0:x1]
                    tile = Image.fromarray(rotate_image(region, frames[image_id]["applied_quarter_turns"]))
                    tile.thumbnail((500, 550))
                    draw.text((number * 500 + 8, 28), label, fill="white")
                    sheet.paste(tile, (number * 500, 48))
                path = output / f"object_{oid:06d}_view_{image_id:06d}.jpg"
                sheet.save(path, quality=92)
                intersection = int(np.count_nonzero(raw & predicted)); union = int(np.count_nonzero(raw | predicted))
                evidence.append(dict(object_id=oid, image_id=image_id, physical_timestamp=frame.physical_timestamp,
                    source_name=frame.source_image, source=frames[image_id]["source"], observed_masks=observed["sources"],
                    final_gaussians=len(members[oid]), crop_xyxy=crop, grid_shape_hw=[h, w],
                    source_pixels=int(raw.sum()), final_visible_pixels=int(predicted.sum()),
                    isolated_visible_pixels=int(isolated_mask.sum()),
                    build_iou=intersection / union if union else None,
                    build_source_coverage=intersection / int(raw.sum()) if raw.any() else None,
                    build_outside_source_fraction=float(np.count_nonzero(predicted & ~raw) / predicted.sum()) if predicted.any() else None,
                    image=describe_file(path)))
                del isolated, isolated_alpha, isolated_rgb, subset, colors, selected, view, intrinsic
    evidence.sort(key=lambda row: (row["object_id"], row["image_id"]))
    review = {}
    if heldout:
        from farm_runtime.quality.heldout_review import render_holdout
        review["capture_holdout"] = render_holdout(run, native, catalog, members, gaussians, threshold, output, heldout_images)
    return dict(**review, source_native_input=describe_file(input_path), source_native_output=native_output,
                config=describe_file(config_path),
                scope="BUILD consistency against saved model observations; not independent semantic/mask accuracy",
                alpha_threshold=threshold, isolated_color="SH0 display only; source covariance/opacity retained",
                selection="largest saved mask at distinct physical timestamps", views_per_object=views_per_object,
                renders=evidence, skipped=skipped, objects_rendered=len({r["object_id"] for r in evidence}),
                unique_cameras=len(jobs), heldout_evaluation=False)


def export(catalog_path, output, *, render=False, config_path=None, views_per_object=2, heldout=False, heldout_images=None):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    started = time.monotonic()
    catalog_path, output = Path(catalog_path).absolute(), Path(output).absolute()
    if any(p.is_symlink() for p in (catalog_path, *catalog_path.parents, output, *output.parents)):
        raise ValueError("final audit paths must not use symlinks")
    catalog_path, output = catalog_path.resolve(), output.resolve()
    if output.exists():
        raise ValueError("new final-mask audit output required")
    if type(views_per_object) is not int or not 1 <= views_per_object <= 2:
        raise ValueError("one or two physical timestamps per object required")
    if heldout_images and not heldout:
        raise ValueError("held-out images require --heldout")
    if heldout and not render:
        raise ValueError("held-out review requires rendering")
    if render and config_path is None:
        raise ValueError("rendering requires the registered native config")
    if catalog_path.stat().st_size > MAX_CATALOG_BYTES:
        raise ValueError("final catalog exceeds the admitted byte budget")
    catalog_ref = describe_file(catalog_path); catalog = json.loads(catalog_path.read_text())
    if (catalog.get("schema") not in ("farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1")
            or catalog.get("closed_test_opened") is not False or catalog.get("release_eligible") is not False):
        raise ValueError("explicit development final catalog required")
    bank_path = checked_artifact(catalog["native_mask_bank"], catalog_path)
    source_path = checked_artifact(catalog["source_ply"], catalog_path)
    before_source_stat = source_path.stat()
    source_identity = (before_source_stat.st_dev, before_source_stat.st_ino, before_source_stat.st_size,
                       before_source_stat.st_mtime_ns, before_source_stat.st_ctime_ns)
    table = open_graphdeco_ply(source_path)
    bank = load_bank(bank_path, table.count)
    records, members = audit_arrays(catalog, bank, table)
    source_ref = describe_file(source_path)
    if source_ref["sha256"] != catalog["source_ply"]["sha256"]:
        raise ValueError("final source PLY changed during audit")
    result = dict(schema=SCHEMA, passed=True, source_catalog=catalog_ref,
        source_ply=source_ref, native_mask_bank=describe_file(bank_path), source_gaussians=table.count,
        records=len(records), nonempty=sum(bool(row["gaussian_count"]) for row in records),
        memberships=len(bank["indices"]), ownership_exclusive=True, source_row_order_preserved=True,
        flags=dict(Counter(flag for row in records for flag in row["flags"])), objects=records,
        semantic_accuracy_validated=False, mask_completeness_validated=False,
        physical_size_validated=False, quality_accepted=False, release_eligible=False,
        closed_test_opened=False, source_or_memberships_changed=False,
        coordinate_interpretation="scaled reconstruction coordinates; physical metric scale is not asserted")
    output.mkdir(parents=True)
    try:
        if render:
            visuals = output / "visuals"; visuals.mkdir()
            options = dict(heldout=True, heldout_images=heldout_images) if heldout else {}
            result["final_render"] = render_final(catalog, catalog_path, bank, members, table,
                                                   Path(config_path).resolve(), visuals, views_per_object, **options)
            result['capture_holdout_opened'] = heldout
        if describe_file(catalog_path) != catalog_ref or describe_file(bank_path) != result["native_mask_bank"]:
            raise ValueError("final catalog or mask bank changed while auditing")
        after = source_path.stat()
        if source_identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("source PLY changed while auditing final masks")
        result["seconds"] = time.monotonic() - started
        write_json(output / "manifest.json", result)
    except BaseException:
        shutil.rmtree(output)
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heldout-images", type=Path, help="Pre-registered pinhole photos for excluded captures")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--views-per-object", type=int, default=2)
    args = parser.parse_args(argv)
    result = export(args.catalog, args.output, render=args.render, config_path=args.config,
                    views_per_object=args.views_per_object, heldout=args.heldout, heldout_images=args.heldout_images)
    print(json.dumps({key: result[key] for key in ("schema", "passed", "records", "nonempty", "memberships", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
