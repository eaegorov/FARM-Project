"""Export re-queried native scope without discarding earlier surface fixes."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.label_refinement import read, native_bank_path
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scope_assembly import coalesce_owned_memberships
from farm_runtime.quality.surface_confirmation import load_bank
from farm_runtime.quality_baseline import describe_file, write_json

FIELDS = ("indices", "confidence", "timestamp_support")
CONFIDENCE_ATOL = 2 * float(np.finfo(np.float32).eps)


def rows(bank):
    return {
        int(g): {
            k: bank[k][bank["indptr"][i] : bank["indptr"][i + 1]].copy() for k in FIELDS
        }
        for i, g in enumerate(bank["object_ids"])
    }


def rebase_banks(original, current, proposed, changed_ids):
    """Do not import unrelated GPU roundoff or overwrite accepted other owners."""
    before, accepted, after = rows(original), rows(current), rows(proposed)
    affected = set(changed_ids)
    if (
        len(affected) != len(changed_ids)
        or not affected <= before.keys()
        or not affected <= accepted.keys()
    ):
        raise ValueError("scope changes require unique existing native object IDs")
    empty = {k: np.empty(0, original[k].dtype) for k in FIELDS}

    def equivalent(a, b):
        return (
            np.array_equal(a["indices"], b["indices"])
            and np.array_equal(a["timestamp_support"], b["timestamp_support"])
            and np.allclose(
                a["confidence"], b["confidence"], rtol=0, atol=CONFIDENCE_ATOL
            )
        )

    for gid in before.keys() | after.keys():
        if gid not in affected and not equivalent(
            before.get(gid, empty), after.get(gid, empty)
        ):
            raise ValueError(
                "native replay changed an unrelated object; reject this refinement"
            )
    for gid in affected:
        if not equivalent(before[gid], accepted[gid]):
            raise ValueError(
                "affected object has separately accepted surface changes; explicit reconciliation required"
            )
    patched = {
        gid: (after.get(gid, empty) if gid in affected else row)
        for gid, row in accepted.items()
    }
    ids = sorted(patched)
    merged = dict(
        object_ids=np.asarray(ids, current["object_ids"].dtype),
        indptr=np.concatenate(
            ([0], np.cumsum([len(patched[g]["indices"]) for g in ids]))
        ).astype(current["indptr"].dtype),
    )
    merged.update(
        {
            k: np.concatenate([patched[g][k] for g in ids]).astype(current[k].dtype)
            for k in FIELDS
        }
    )
    if len(merged["indices"]) != len(np.unique(merged["indices"])):
        raise ValueError("refined scope would take another accepted owner's surface")
    return merged


def export(selection_path, native_path, output):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    if output.exists():
        raise ValueError("refined catalog output must be new")
    selection = read(selection_path)
    if (
        selection.get("schema") != "farm.label-refinement-selection.v1"
        or selection.get("closed_test_opened") is not False
    ):
        raise ValueError("development label-refinement selection required")
    source_native = read(checked_file(selection["source_native"]))
    revised_native = read(native_path)
    changed = selection["changed_object_ids"]
    expected_input = selection["output_input"] if changed else selection["input"]
    if (
        revised_native["input"]["sha256"] != expected_input["sha256"]
        or revised_native["config"]["sha256"] != selection["config"]["sha256"]
        or source_native["input"]["sha256"] != selection["input"]["sha256"]
        or revised_native["source_ply"]["sha256"]
        != source_native["source_ply"]["sha256"]
    ):
        raise ValueError(
            "native replay changed the selected input, geometry or parameters"
        )
    checked_file(expected_input)
    catalog_path = checked_file(selection["source_catalog"])
    catalog = read(catalog_path)
    original = load_bank(native_bank_path(source_native))
    current = load_bank(checked_file(selection["source_current_bank"]))
    proposed = load_bank(native_bank_path(revised_native))
    rebased = rebase_banks(original, current, proposed, changed)
    families = {
        o["object_id"]: o["object_family"]["member_ids"]
        for o in catalog["objects"]
        if o.get("object_family")
    }
    old = coalesce_owned_memberships(current, families)
    merged = coalesce_owned_memberships(rebased, families)
    old_descriptor = dict(catalog["native_mask_bank"])
    old_descriptor["path"] = str(catalog_path.parent / old_descriptor["path"])
    old_catalog_bank = load_bank(checked_file(old_descriptor))
    if any(not np.array_equal(old[k], old_catalog_bank[k]) for k in old):
        raise ValueError(
            "catalog no longer matches the supplied current bank and aliases"
        )
    if any(set(members) & set(changed) for members in families.values()):
        raise ValueError("reviewed whole-object families cannot be retargeted")
    old_rows, new_rows = rows(old), rows(merged)
    ply = open_graphdeco_ply(checked_file(catalog["source_ply"])) if changed else None
    active, deferred, changes = [], [], []
    for item in catalog["objects"]:
        gid = item["object_id"]
        if gid not in changed:
            active.append(deepcopy(item))
            continue
        members = new_rows.get(gid, {"indices": np.empty(0, np.int64)})["indices"]
        prior = len(old_rows[gid]["indices"])
        if not len(members):
            deferred.append(
                dict(
                    object=deepcopy(item),
                    reason="no_native_support_after_scope_refinement",
                    observations_preserved_in=selection["output_input"],
                    source_selection=describe_file(selection_path),
                )
            )
            changes.append(dict(object_id=gid, before=prior, after=0, active=False))
            continue
        row = deepcopy(item)
        points = (
            np.column_stack([ply.data[k][members] for k in ("x", "y", "z")]).astype(
                np.float32
            )
            * catalog["meters_per_scene_unit"]
        )
        opacity = 1 / (
            1
            + np.exp(-np.clip(ply.data["opacity"][members].astype(np.float32), -30, 30))
        )
        obb = fit_native_obb(
            points,
            opacity * new_rows[gid]["confidence"],
            row["observed_obb"]["rotation_world_from_box"],
        )
        row.update(
            native_gaussians=len(members),
            observed_obb=obb,
            label_refinement=dict(
                source=describe_file(selection_path),
                previous_gaussians=prior,
                scope_selected_by="same named-object query at independent physical times",
                semantic_correctness_externally_validated=False,
            ),
        )
        quality = deepcopy(row.get("quality", {}))
        flags = set(quality.get("flags", []))
        flags.discard("observed_extent_tail_sensitive")
        if obb["extent_stability"]["sensitive_axes"]:
            flags.add("observed_extent_tail_sensitive")
        quality.update(
            flags=sorted(flags),
            physical_size_validated=False,
            mask_completeness_validated=False,
        )
        row["quality"] = quality
        active.append(row)
        changes.append(
            dict(object_id=gid, before=prior, after=len(members), active=True)
        )
    output.mkdir(parents=True)
    bank_path = output / "object_masks.npz"
    np.savez_compressed(bank_path, **merged)
    raw_path = output / "raw_object_masks.npz"
    np.savez_compressed(raw_path, **rebased)
    result = deepcopy(catalog)
    result.update(
        objects=active,
        deferred_scope_records=catalog.get("deferred_scope_records", []) + deferred,
        native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
        source_catalog=describe_file(catalog_path),
        source_native_input=expected_input,
        source_native_output=describe_file(native_path),
        native_bank_source=describe_file(bank_path),
        raw_native_mask_bank=describe_file(raw_path),
        native_bank_stage="label_refinement_preserving_unmodified_owners",
        source_memberships_preserved_exactly=not bool(changed),
        status="DEVELOPMENT_LABEL_REFINEMENT",
        scene_completeness_validated=False,
        automatic_semantic_accuracy_validated=False,
        release_eligible=False,
        label_refinement=describe_file(selection_path),
    )
    # Only one authoritative native source may survive a refinement.
    result.pop("native_output", None)
    write_json(output / "catalog.json", result)
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.label-refinement-catalog.v1",
            source_selection=describe_file(selection_path),
            source_native=describe_file(native_path),
            source_current_bank=selection["source_current_bank"],
            mask_bank=describe_file(bank_path),
            raw_mask_bank=describe_file(raw_path),
            changes=changes,
            unchanged_records=len(active) - sum(r["active"] for r in changes),
            unmodified_memberships_and_confidence_exact=True,
            raw_confidence_atol=CONFIDENCE_ATOL,
            labels_and_captions_unchanged=True,
            closed_test_opened=False,
            release_eligible=False,
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["selection", "native", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv)
    export(a.selection, a.native, a.output)
