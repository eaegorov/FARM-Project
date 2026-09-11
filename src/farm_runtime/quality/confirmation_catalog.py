"""Export confirmed surface while retaining the catalog's reviewed identities."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scope_assembly import coalesce_owned_memberships
from farm_runtime.quality.surface_confirmation import load_bank, unstable_expansion
from farm_runtime.quality_baseline import describe_file, write_json


def bind_families(catalog, original, confirmed, catalog_bank):
    """Use only explicit existing assembly records, never proximity or labels."""
    families = {
        o["object_id"]: o["object_family"]["member_ids"]
        for o in catalog["objects"]
        if o.get("object_family")
    }
    merged_old = coalesce_owned_memberships(original, families)
    for key in ("object_ids", "indptr", "indices", "confidence", "timestamp_support"):
        if not np.array_equal(merged_old[key], catalog_bank[key]):
            raise ValueError(
                "catalog is not the original native bank with only recorded identity merges"
            )
    return coalesce_owned_memberships(confirmed, families)


def export(catalog_path, confirmation_path, output):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    if output.exists():
        raise ValueError("catalog output must be new")
    catalog = json.loads(catalog_path.read_text())
    confirmation = json.loads(confirmation_path.read_text())
    native_source = catalog.get(
        "source_native_output", catalog.get("native_output", {})
    )
    if (
        catalog.get("schema")
        not in ("farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1")
        or catalog.get("closed_test_opened") is not False
        or confirmation.get("schema") != "farm.surface-confirmation.v1"
        or confirmation.get("closed_test_opened") is not False
        or native_source.get("sha256")
        != confirmation["source_original_native"]["sha256"]
        or catalog["source_ply"]["sha256"] != confirmation["source_ply"]["sha256"]
    ):
        raise ValueError(
            "catalog and confirmation must share the verified native source"
        )
    native = json.loads(
        checked_file(confirmation["source_original_native"]).read_text()
    )
    reports = [json.loads(checked_file(p).read_text()) for p in native["reports"]]
    report = next(r for r in reports if r["mode"] == "exclusions_on")
    original = load_bank(
        checked_file(confirmation.get("source_original_bank", report["bank"]))
    )
    confirmed = load_bank(checked_file(confirmation["mask_bank"]))
    descriptor = dict(catalog["native_mask_bank"])
    descriptor["path"] = str(catalog_path.parent / descriptor["path"])
    old = load_bank(checked_file(descriptor))
    merged = bind_families(catalog, original, confirmed, old)
    positions = {int(g): i for i, g in enumerate(merged["object_ids"])}
    if not np.array_equal(old["object_ids"], merged["object_ids"]):
        raise ValueError("confirmation changed catalog identities")
    ply = open_graphdeco_ply(checked_file(catalog["source_ply"]))
    rows, changes = [], []
    for item in catalog["objects"]:
        row = deepcopy(item)
        gid = row["object_id"]
        j = positions.get(gid)
        if j is not None:
            before = slice(old["indptr"][j], old["indptr"][j + 1])
            after = slice(merged["indptr"][j], merged["indptr"][j + 1])
            indices = merged["indices"][after]
            matches = np.searchsorted(indices, old["indices"][before])
            for field in ("indices", "confidence", "timestamp_support"):
                if not np.array_equal(
                    old[field][before], merged[field][after][matches]
                ):
                    raise ValueError("original catalog ownership or evidence changed")
            if len(indices) != len(old["indices"][before]):
                points = (
                    np.column_stack(
                        [ply.data[k][indices] for k in ("x", "y", "z")]
                    ).astype(np.float32)
                    * catalog["meters_per_scene_unit"]
                )
                opacity = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            ply.data["opacity"][indices].astype(np.float32), -30.0, 30.0
                        )
                    )
                )
                obb = fit_native_obb(
                    points,
                    opacity * merged["confidence"][after],
                    row["observed_obb"]["rotation_world_from_box"],
                )
                if unstable_expansion(row["observed_obb"], obb):
                    raise ValueError(
                        "confirmed family envelope becomes unstable; defer this export"
                    )
                added = len(indices) - len(old["indices"][before])
                row.update(
                    native_gaussians=len(indices),
                    observed_obb=obb,
                    surface_confirmation=dict(
                        source=describe_file(confirmation_path),
                        added_gaussians=added,
                        original_membership_preserved=True,
                        semantic_scope_rechecked=False,
                    ),
                )
                row["quality"] = deepcopy(row.get("quality", {}))
                flags = set(row["quality"].get("flags", []))
                flags.discard("observed_extent_tail_sensitive")
                if obb["extent_stability"]["sensitive_axes"]:
                    flags.add("observed_extent_tail_sensitive")
                row["quality"].update(
                    flags=sorted(flags),
                    physical_size_validated=False,
                    mask_completeness_validated=False,
                )
                changes.append(dict(object_id=gid, added_gaussians=added))
        rows.append(row)
    output.mkdir(parents=True)
    bank_path = output / "object_masks.npz"
    np.savez_compressed(bank_path, **merged)
    result = deepcopy(catalog)
    result.update(
        objects=rows,
        native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
        source_catalog=describe_file(catalog_path),
        source_native_output=native_source,
        native_bank_source=describe_file(bank_path),
        raw_native_mask_bank=confirmation["mask_bank"],
        confirmed_native_output=confirmation["source_extended_native"],
        native_bank_stage="confirmed_surface_preserving_catalog_identities",
        status="DEVELOPMENT_CONFIRMED_SURFACE",
        surface_confirmation=describe_file(confirmation_path),
        scene_completeness_validated=False,
        automatic_semantic_accuracy_validated=False,
        release_eligible=False,
    )
    result.pop("native_output", None)
    write_json(output / "catalog.json", result)
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.confirmed-surface-catalog.v1",
            source_catalog=describe_file(catalog_path),
            source_confirmation=describe_file(confirmation_path),
            catalog=describe_file(output / "catalog.json"),
            mask_bank=describe_file(bank_path),
            changes=changes,
            object_count_preserved=True,
            labels_captions_and_identities_preserved=True,
            original_membership_evidence_preserved=True,
            closed_test_opened=False,
            release_eligible=False,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "confirmation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    export(args.catalog, args.confirmation, args.output)


if __name__ == "__main__":
    main()
