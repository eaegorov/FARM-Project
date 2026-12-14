"""Refit final observed OBB yaw while preserving every catalog membership."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from farm_runtime.instance_bank import validate_instance_bank
from farm_runtime.native_object_geometry import NATIVE_YAW_POLICY, propose_native_yaw
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file, write_json


def resolve_catalog_file(descriptor, catalog_path):
    """Resolve a hashed artifact through the catalog's explicit provenance chain.

    Older exporters retained relative alternative-bank paths without copying
    them. Only recorded ancestors and matching content hashes may supply them.
    A present but changed artifact fails immediately, rather than using a stale
    ancestor. No filesystem search or object-ID matching is used.
    """
    if not isinstance(descriptor, dict) or not descriptor.get("sha256"):
        raise ValueError("hashed catalog artifact required")
    artifact = Path(descriptor["path"])
    if artifact.is_absolute():
        return checked_file(descriptor)
    current, visited = Path(catalog_path).resolve(), set()
    while current not in visited:
        visited.add(current)
        candidate = current.parent / artifact
        if candidate.is_file():
            return checked_file(dict(descriptor, path=str(candidate)))
        document = json.loads(current.read_text())
        parent = document.get("source_catalog")
        if not parent:
            break
        parent = dict(parent)
        if not Path(parent["path"]).is_absolute():
            parent["path"] = str(current.parent / parent["path"])
        current = checked_file(parent).resolve()
    raise ValueError("catalog artifact missing from its verified provenance chain")


def export(catalog_path, output, world_up, *, separate_empty=False):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    catalog_path, output = Path(catalog_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("new final geometry output required")
    started = time.monotonic()
    source_descriptor = describe_file(catalog_path)
    catalog = json.loads(catalog_path.read_text())
    if (
        catalog.get("schema")
        not in ("farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1")
        or catalog.get("closed_test_opened") is not False
    ):
        raise ValueError("development scene catalog required")
    up = np.asarray(world_up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError("finite nonzero world-up vector required")
    scale = catalog["meters_per_scene_unit"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("positive finite reconstruction scale required")
    bank_path = resolve_catalog_file(catalog["native_mask_bank"], catalog_path)
    ply = open_graphdeco_ply(resolve_catalog_file(catalog["source_ply"], catalog_path))
    if ply.count != catalog["source_gaussian_count"]:
        raise ValueError("native source point count mismatch")
    result, audit = deepcopy(catalog), []
    with np.load(bank_path, allow_pickle=False) as raw:
        bank = {k: raw[k] for k in raw.files}
    # Validate ownership without normalizing or rewriting the actual bank.
    validate_instance_bank(bank, source_count=ply.count)
    positions = {int(g): i for i, g in enumerate(bank["object_ids"])}
    object_ids = [o["object_id"] for o in catalog["objects"]]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError("duplicate catalog identities")
    # Empty slots may survive a recorded assembly; empty catalog candidates may
    # also lack a bank slot. Preserve both representations byte for byte.
    for gid in set(positions) - set(object_ids):
        j = positions[gid]
        if bank["indptr"][j + 1] != bank["indptr"][j]:
            raise ValueError("owned bank points have no catalog identity")
    for row in result["objects"]:
        gid = row["object_id"]
        if gid not in positions:
            if row["native_gaussians"] != 0 or row.get("observed_obb") is not None:
                raise ValueError("nonempty catalog object missing from bank")
            audit.append(dict(object_id=gid, accepted=False, reason="no_observed_obb"))
            continue
        j = positions[gid]
        selection = slice(bank["indptr"][j], bank["indptr"][j + 1])
        ids = bank["indices"][selection]
        box = row.get("observed_obb")
        if row["native_gaussians"] != len(ids):
            raise ValueError("catalog native count mismatch")
        item = dict(object_id=gid, accepted=False, reason="no_observed_obb")
        if box is not None:
            points = (
                np.column_stack([ply.data[k][ids] for k in ("x", "y", "z")]).astype(
                    np.float32
                )
                * scale
            )
            opacity = 1 / (
                1
                + np.exp(
                    -np.clip(ply.data["opacity"][ids].astype(np.float32), -30.0, 30.0)
                )
            )
            item.update(
                propose_native_yaw(
                    points,
                    opacity * bank["confidence"][selection],
                    box["rotation_world_from_box"],
                    up,
                    tail_fraction=box["tail_fraction"],
                )
            )
            # A stale prior must be diagnosed separately, not silently replaced.
            if box["source_points"] != len(ids) or any(
                not np.allclose(box[k], item["baseline"][k], rtol=1e-6, atol=1e-7)
                for k in ("center_m", "dimensions_m")
            ):
                raise ValueError("stored OBB does not match final native support")
            if item["accepted"]:
                row["observed_obb"] = item["candidate"]
                flags = set(row.get("quality", {}).get("flags", []))
                flags.discard("observed_extent_tail_sensitive")
                if item["candidate"]["extent_stability"]["sensitive_axes"]:
                    flags.add("observed_extent_tail_sensitive")
                row.setdefault("quality", {}).update(flags=sorted(flags))
        audit.append(item)
    alternatives = []
    for row in result["objects"]:
        extra = row.get("alternative_scope")
        if extra:
            descriptor = extra["bank"]
            source = resolve_catalog_file(descriptor, catalog_path)
            relative = Path(descriptor["path"])
            if relative.is_absolute():
                continue  # An already absolute verified reference stays valid.
            if ".." in relative.parts or relative == Path("object_masks.npz"):
                raise ValueError("alternative bank must use a local catalog path")
            alternatives.append((source, relative))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".final-geometry-", dir=output.parent
    ) as scratch:
        staged = Path(scratch) / "result"
        staged.mkdir()
        shutil.copyfile(bank_path, staged / "object_masks.npz")
        if (
            describe_file(staged / "object_masks.npz")["sha256"]
            != catalog["native_mask_bank"]["sha256"]
        ):
            raise ValueError("native bank changed during final geometry export")
        for source, relative in alternatives:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        summary = dict(
            schema="farm.final-native-geometry.v1",
            source_catalog=source_descriptor,
            source_ply=catalog["source_ply"],
            source_native_mask_bank=describe_file(bank_path),
            world_up=up.tolist(),
            policy=dict(NATIVE_YAW_POLICY),
            records=len(audit),
            changed_boxes=sum(x["accepted"] for x in audit),
            decisions=dict(Counter(x["reason"] for x in audit)),
            objects=audit,
            native_bank_bytes_preserved=True,
            identity_and_text_preserved=True,
            physical_size_validated=False,
            scene_quality_gain_claimed=False,
            seconds=time.monotonic() - started,
        )
        write_json(staged / "geometry_review.json", summary)
        result.update(
            source_catalog=source_descriptor,
            native_mask_bank=dict(catalog["native_mask_bank"], path="object_masks.npz"),
            final_geometry=dict(
                describe_file(staged / "geometry_review.json"),
                path=str(output / "geometry_review.json"),
            ),
        )
        if separate_empty:
            result.setdefault("empty_candidates", []).extend(
                row for row in result["objects"] if row["native_gaussians"] == 0
            )
            result["objects"] = [row for row in result["objects"] if row["native_gaussians"]]
        write_json(staged / "catalog.json", result)
        if output.exists():
            raise ValueError("final geometry output appeared during export")
        os.rename(staged, output)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--world-up", type=float, nargs=3, required=True)
    p.add_argument("--separate-empty", action="store_true")
    args = p.parse_args(argv)
    result = export(args.catalog, args.output, args.world_up, separate_empty=args.separate_empty)
    print(
        json.dumps({k: result[k] for k in ("records", "changed_boxes", "seconds")}),
        flush=True,
    )
    return 0
