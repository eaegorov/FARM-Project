"""Export re-queried native scope without discarding earlier surface fixes."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import numpy as np

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.label_refinement import read, native_bank_path
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scope_assembly import coalesce_owned_memberships
from farm_runtime.quality.surface_confirmation import load_bank, preserve_current_evidence
from farm_runtime.quality_baseline import describe_file, write_json

FIELDS = ("indices", "confidence", "timestamp_support")
CONFIDENCE_ATOL = 2 * float(np.finfo(np.float32).eps)
REJECTION_CODES = frozenset(
    ("unrelated_native_change", "affected_current_change", "ownership_collision")
)


class RefinementRejected(ValueError):
    """A valid optional proposal conflicts with accepted ownership/evidence."""

    def __init__(self, code, message, object_ids):
        super().__init__(message)
        if code not in REJECTION_CODES:
            raise ValueError("unknown refinement rejection code")
        self.code = code
        self.object_ids = sorted(map(int, object_ids))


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
            raise RefinementRejected(
                "unrelated_native_change",
                "native replay changed an unrelated object; reject this refinement",
                [gid],
            )
    for gid in affected:
        if not equivalent(before[gid], accepted[gid]):
            raise RefinementRejected(
                "affected_current_change",
                "affected object has separately accepted surface changes; explicit reconciliation required",
                [gid],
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
        raise RefinementRejected(
            "ownership_collision",
            "refined scope would take another accepted owner's surface",
            changed_ids,
        )
    return merged


def _catalog_bank(catalog, catalog_path):
    descriptor = dict(catalog["native_mask_bank"])
    descriptor["path"] = str(catalog_path.parent / descriptor["path"])
    return checked_file(descriptor)


def _validate_source(catalog, source_native, source_ref):
    """Invalid source bindings are hard errors, never optional rejections."""
    actual = catalog.get("source_native_output", catalog.get("native_output", {}))
    source_input = read(checked_file(source_native["input"]))
    checked_file(source_input["source_geometry"])
    if (
        catalog.get("schema") not in ("farm.quality-scene-catalog.v1", "farm.quality-object-assembly.v1")
        or catalog.get("closed_test_opened") is not False
        or source_input.get("schema") != "farm.native-observation-input.v1"
        or source_input.get("closed_test_opened") is not False
        or actual.get("sha256") != source_ref["sha256"]
        or catalog.get("source_native_input", source_native["input"])["sha256"] != source_native["input"]["sha256"]
        or catalog["source_ply"]["sha256"] != source_native["source_ply"]["sha256"]
        or source_input["source_ply"]["sha256"] != source_native["source_ply"]["sha256"]
        or catalog["meters_per_scene_unit"] != source_input["meters_per_scene_unit"]
        or catalog["object_id_namespace"]["geometry"]["sha256"] != source_input["source_geometry"]["sha256"]
    ):
        raise ValueError("catalog and original native source bindings differ")


def _copy_native(native_path, output):
    native = read(native_path)
    # Copying the manifest must not change how any referenced file resolves.
    for ref in [native["input"], native["config"], native["source_ply"], *native["reports"]]:
        if not Path(ref["path"]).is_absolute():
            raise ValueError("effective native handoff requires absolute native references")
    path = output / "effective_native.json"
    shutil.copyfile(native_path, path)
    return describe_file(path)


def _reject(selection_path, native_path, output, selection, source_native_path,
            source_native, catalog_path, catalog, current_bank_path, catalog_bank_path, error):
    """Preserve the current result; do not relabel an unsafe proposal as accepted."""
    output.mkdir(parents=True)
    bank_path, raw_path = output / "object_masks.npz", output / "raw_object_masks.npz"
    shutil.copyfile(catalog_bank_path, bank_path)
    shutil.copyfile(current_bank_path, raw_path)
    effective = _copy_native(source_native_path, output)
    rejection = dict(code=error.code, message=str(error), conflicting_object_ids=error.object_ids,
                     requested_object_ids=selection["changed_object_ids"],
                     proposed_native=describe_file(native_path))
    manifest = dict(
        schema="farm.label-refinement-catalog.v1", refinement_outcome="rejected",
        refinement_rejection=rejection, source_selection=describe_file(selection_path),
        source_catalog=describe_file(catalog_path), source_original_native=describe_file(source_native_path),
        source_native=effective, effective_native=effective, source_current_bank=selection["source_current_bank"],
        mask_bank=describe_file(bank_path), raw_mask_bank=describe_file(raw_path), changes=[],
        unchanged_records=len(catalog["objects"]), unmodified_memberships_and_confidence_exact=True,
        raw_confidence_atol=CONFIDENCE_ATOL, labels_and_captions_unchanged=True,
        closed_test_opened=False, release_eligible=False,
    )
    write_json(output / "manifest.json", manifest)
    result = deepcopy(catalog)
    result.update(
        native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
        raw_native_mask_bank=describe_file(raw_path), native_bank_source=describe_file(bank_path),
        source_catalog=describe_file(catalog_path), source_native_input=source_native["input"],
        source_native_output=effective, source_memberships_preserved_exactly=True,
        label_refinement=describe_file(selection_path), label_refinement_outcome="rejected",
        label_refinement_rejection=rejection, label_refinement_result=describe_file(output / "manifest.json"),
    )
    result.pop("native_output", None)
    write_json(output / "catalog.json", result)


def effective_native_path(requested_path, catalog_path):
    """Resolve the typed rejection handoff for older sealed profile argv only."""
    catalog = read(catalog_path)
    if catalog.get("label_refinement_outcome") != "rejected":
        return requested_path
    manifest = read(checked_file(catalog["label_refinement_result"]))
    if (manifest.get("schema") != "farm.label-refinement-catalog.v1"
        or manifest.get("refinement_outcome") != "rejected"
        or manifest.get("closed_test_opened") is not False
        or manifest["refinement_rejection"] != catalog["label_refinement_rejection"]
        or manifest["refinement_rejection"]["code"] not in REJECTION_CODES):
        raise ValueError("invalid optional refinement rejection handoff")
    effective = checked_file(manifest["effective_native"])
    original = checked_file(manifest["source_original_native"])
    proposed = checked_file(manifest["refinement_rejection"]["proposed_native"])
    if (effective.resolve() != catalog_path.parent.resolve() / "effective_native.json"
        or describe_file(effective)["sha256"] != describe_file(original)["sha256"]
        or describe_file(requested_path)["sha256"] not in {describe_file(effective)["sha256"], describe_file(proposed)["sha256"]}
        or catalog["source_native_output"] != manifest["effective_native"]
        or catalog["label_refinement"] != manifest["source_selection"]
        or catalog["source_catalog"] != manifest["source_catalog"]):
        raise ValueError("optional refinement handoff native/selection/catalog mismatch")
    checked_file(manifest["source_selection"])
    source_catalog_path = checked_file(manifest["source_catalog"])
    source_catalog = read(source_catalog_path)
    original_native = read(original)
    _validate_source(source_catalog, original_native, manifest["source_original_native"])
    current_path = checked_file(manifest["source_current_bank"])
    current = load_bank(current_path)
    preserve_current_evidence(load_bank(native_bank_path(original_native)), current)
    raw = checked_file(catalog["raw_native_mask_bank"])
    bank = _catalog_bank(catalog, catalog_path)
    old_bank = _catalog_bank(source_catalog, source_catalog_path)
    if (catalog["source_native_input"] != original_native["input"]
        or catalog["objects"] != source_catalog["objects"]
        or catalog["raw_native_mask_bank"] != manifest["raw_mask_bank"]
        or describe_file(raw)["sha256"] != describe_file(current_path)["sha256"]
        or describe_file(bank)["sha256"] != manifest["mask_bank"]["sha256"]
        or describe_file(bank)["sha256"] != describe_file(old_bank)["sha256"]):
        raise ValueError("optional refinement handoff changed current catalog or bank")
    families = {o["object_id"]: o["object_family"]["member_ids"] for o in source_catalog["objects"] if o.get("object_family")}
    coalesced = coalesce_owned_memberships(current, families)
    old = load_bank(old_bank)
    if any(not np.array_equal(coalesced[k], old[k]) for k in coalesced):
        raise ValueError("optional refinement handoff family memberships differ")
    return effective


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
    source_native_path = checked_file(selection["source_native"])
    source_native = read(source_native_path)
    revised_native = read(native_path)
    verified_refs = set()

    def verify_ref(ref):
        path = Path(ref["path"])
        if not path.is_absolute():
            raise ValueError("effective native handoff requires absolute native references")
        key = (str(path.resolve()), ref["sha256"])
        if key not in verified_refs:
            checked_file(ref)
            verified_refs.add(key)

    for native in (source_native, revised_native):
        if (native.get("schema") != "farm.native-observation-pilot.v1"
            or native.get("closed_test_opened") is not False):
            raise ValueError("development native refinement required")
        for ref in [native["input"], native["config"], native["source_ply"], *native["reports"]]:
            verify_ref(ref)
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
    checked_file(source_native["config"])
    catalog_path = checked_file(selection["source_catalog"])
    catalog = read(catalog_path)
    verify_ref(catalog["source_ply"])
    _validate_source(catalog, source_native, selection["source_native"])
    original = load_bank(native_bank_path(source_native))
    current_bank_path = checked_file(selection["source_current_bank"])
    current = load_bank(current_bank_path)
    proposed = load_bank(native_bank_path(revised_native))
    families = {
        o["object_id"]: o["object_family"]["member_ids"]
        for o in catalog["objects"]
        if o.get("object_family")
    }
    old = coalesce_owned_memberships(current, families)
    catalog_bank_path = _catalog_bank(catalog, catalog_path)
    old_catalog_bank = load_bank(catalog_bank_path)
    if any(not np.array_equal(old[k], old_catalog_bank[k]) for k in old):
        raise ValueError(
            "catalog no longer matches the supplied current bank and aliases"
        )
    if any(set(members) & set(changed) for members in families.values()):
        raise ValueError("reviewed whole-object families cannot be retargeted")
    try:
        rebased = rebase_banks(original, current, proposed, changed)
    except RefinementRejected as error:
        # The current bank must still be a valid source for downstream native
        # confirmation. Earlier incompatible ownership changes cannot be hidden.
        preserve_current_evidence(original, current)
        _reject(selection_path, native_path, output, selection, source_native_path,
                source_native, catalog_path, catalog, current_bank_path, catalog_bank_path, error)
        return
    merged = coalesce_owned_memberships(rebased, families)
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
    effective = _copy_native(native_path, output)
    result = deepcopy(catalog)
    result.update(
        objects=active,
        deferred_scope_records=catalog.get("deferred_scope_records", []) + deferred,
        native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
        source_catalog=describe_file(catalog_path),
        source_native_input=expected_input,
        source_native_output=effective,
        native_bank_source=describe_file(bank_path),
        raw_native_mask_bank=describe_file(raw_path),
        native_bank_stage="label_refinement_preserving_unmodified_owners",
        source_memberships_preserved_exactly=not bool(changed),
        status="DEVELOPMENT_LABEL_REFINEMENT",
        scene_completeness_validated=False,
        automatic_semantic_accuracy_validated=False,
        release_eligible=False,
        label_refinement=describe_file(selection_path),
        label_refinement_outcome="applied" if changed else "unchanged",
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
            effective_native=effective,
            refinement_outcome="applied" if changed else "unchanged",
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
    result = read(a.output / "manifest.json")
    rejection = result.get("refinement_rejection", {})
    conflicts = rejection.get("conflicting_object_ids", [])
    print(json.dumps(dict(
        stage="label_catalog", refinement_outcome=result["refinement_outcome"],
        rejection_code=rejection.get("code"), conflicting_object_ids=conflicts[:32],
        conflicting_object_count=len(conflicts),
        effective_native_sha256=result["effective_native"]["sha256"],
    )), flush=True)
