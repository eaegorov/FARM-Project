"""Append independently confirmed surface, preserving every existing owner.

Optional development operation consuming two verified native runs. Registration,
view selection and segmentation precede it. Object identity and old mask errors
are not repaired here; observed boxes are not validated physical dimensions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file, write_json
from farm_runtime.surface_evidence import (
    aggregate_timestamps,
    point_observation,
    surface_components,
)


def load_bank(path):
    with np.load(path, allow_pickle=False) as ar:
        bank = {key: ar[key].copy() for key in ar.files}
    ids, ptr, indices = (bank[k] for k in ("object_ids", "indptr", "indices"))
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != len(ids)
        or ptr.dtype.kind not in "iu"
        or ptr.shape != (len(ids) + 1,)
        or ptr[0] != 0
        or ptr[-1] != len(indices)
        or np.any(ptr[1:] < ptr[:-1])
        or indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("exclusive, valid CSR native memberships required")
    for key in ("confidence", "timestamp_support"):
        if (
            bank[key].shape != indices.shape
            or not np.isfinite(bank[key]).all()
            or np.any(bank[key] < 0)
        ):
            raise ValueError("aligned finite nonnegative evidence required")
    for start, stop in zip(ptr[:-1], ptr[1:]):
        if stop > start and np.any(
            indices[start + 1 : stop] <= indices[start : stop - 1]
        ):
            raise ValueError("memberships must be sorted within each object")
    return bank


def verify_extension(original, extended):
    for key in ("meters_per_scene_unit", "object_id_namespace"):
        if original[key] != extended[key]:
            raise ValueError("native scale or object namespace changed")
    for key in ("source_ply", "source_geometry"):
        if original[key]["sha256"] != extended[key]["sha256"]:
            raise ValueError("native source geometry changed")
    if original["frames"] != extended["frames"][: len(original["frames"])]:
        raise ValueError("original cameras, depth, exclusions or sources changed")
    old_build = {str(x) for x in original["split"]["build_timestamps"]}
    new_build = {str(x) for x in extended["split"]["build_timestamps"]}
    if not old_build <= new_build:
        raise ValueError("original build times removed")
    old, new = original["objects"], extended["objects"]
    if len(old) != len(new):
        raise ValueError("confirmation cannot change object identities")
    for before, after in zip(old, new):
        if {k: v for k, v in before.items() if k != "masks"} != {
            k: v for k, v in after.items() if k != "masks"
        } or before["masks"] != after["masks"][: len(before["masks"])]:
            raise ValueError("original object geometry or masks changed")
        prior_times = {str(m["physical_timestamp_ns"]) for m in before["masks"]}
        extra = after["masks"][len(before["masks"]) :]
        added_times = {str(m["physical_timestamp_ns"]) for m in extra}
        if prior_times & added_times or len(added_times) > 2:
            raise ValueError("at most two new physical times per object required")
        if not (prior_times | added_times) <= new_build:
            raise ValueError("only build observations may confirm surface")
        if (prior_times | added_times) & {
            str(x) for x in extended["split"]["heldout_timestamps"]
        }:
            raise ValueError("held-out evidence cannot confirm surface")


CANDIDATE_POOLS = ("weak", "extended-native")


def eligible_additions(indices, support, weak, owned, *, candidate_pool="weak"):
    """Admit supported proposals; foreground validation still happens later."""
    if candidate_pool not in CANDIDATE_POOLS:
        raise ValueError("unknown surface candidate pool")
    supported = ~np.isin(indices, owned) & (support >= 2)
    if candidate_pool == "weak":
        supported &= np.isin(indices, weak)
    return supported


def connected_additions(points, radii, original, minimum_core_neighbors, *, certified=None):
    """Source growth needs old anchors; certified native layers retain their proof."""
    original = np.asarray(original, bool)
    if original.shape != (len(points),) or minimum_core_neighbors < 1:
        raise ValueError(
            "aligned membership flags and a positive anchor count required"
        )
    if not len(points):
        return original.copy()
    if certified is not None:
        certified = np.asarray(certified, bool)
        if certified.shape != original.shape:
            raise ValueError("aligned certified native-layer flags required")
        # Native layers already passed the frozen envelope and multiview peel
        # gates. They must not become extra anchors for ordinary source growth.
        selected = ~certified | original
        result = original | certified
        result[selected] |= connected_additions(
            points[selected], radii[selected], original[selected], minimum_core_neighbors)
        return result
    labels, _ = surface_components(
        points, np.full(len(points), "current"), radii, neighbors=16
    )
    counts = np.bincount(labels[original], minlength=int(labels.max()) + 1)
    return original | (counts[labels] >= minimum_core_neighbors)


def unstable_expansion(before, after):
    """Use the existing OBB sensitivity diagnostic, without class size limits.

    Defer new expanding axes that become tail-sensitive. Rejection means unknown,
    not that the proposed surface is background. Old uncertainty is not repaired.
    """
    axes = set(after["extent_stability"]["sensitive_axes"]) - set(
        before["extent_stability"]["sensitive_axes"]
    )
    return sorted(
        i for i in axes if after["dimensions_m"][i] > before["dimensions_m"][i]
    )


def _native(path):
    from farm_runtime.quality.native_observations import load_prepared

    doc = json.loads(path.read_text())
    if (
        doc.get("schema") != "farm.native-observation-pilot.v1"
        or doc.get("closed_test_opened") is not False
        or not doc.get("alignment")
        or not all(r["passed"] for r in doc["alignment"])
    ):
        raise ValueError("verified development native run required")
    run, _, manifest = load_prepared(checked_file(doc["input"]))
    reports = [json.loads(checked_file(p).read_text()) for p in doc["reports"]]
    reports = [r for r in reports if r["mode"] == "exclusions_on"]
    if len(reports) != 1 or not reports[0]["source_row_order_preserved"]:
        raise ValueError("one exclusive native bank with original row order required")
    return doc, run, manifest, reports[0], load_bank(checked_file(reports[0]["bank"]))


def preserve_current_evidence(native, current):
    """A prior exporter may have preserved float32 evidence across a rerender.

    Accept only the identical raw membership and timestamp support; never absorb
    additional points or an alternate ownership into this source binding.
    """

    def occupied(bank):
        return {
            int(g): slice(bank["indptr"][i], bank["indptr"][i + 1])
            for i, g in enumerate(bank["object_ids"])
            if bank["indptr"][i + 1] > bank["indptr"][i]
        }

    old_rows, new_rows = occupied(native), occupied(current)
    if old_rows.keys() != new_rows.keys():
        raise ValueError("accepted bank must reproduce native memberships and times")
    for gid, before in old_rows.items():
        after = new_rows[gid]
        for key in ("indices", "timestamp_support"):
            if not np.array_equal(native[key][before], current[key][after]):
                raise ValueError(
                    "accepted bank must reproduce native memberships and times"
                )
        if not np.allclose(
            native["confidence"][before],
            current["confidence"][after],
            rtol=0,
            atol=2 * np.finfo(np.float32).eps,
        ):
            raise ValueError("accepted bank confidence differs beyond float32 roundoff")
    return current


def confirm(
    original_path, extended_path, candidates_path, output, *, current_bank=None,
    candidate_pool="weak", source_core=False,
):
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    if candidate_pool not in CANDIDATE_POOLS:
        raise ValueError("unknown surface candidate pool")
    if type(source_core) is not bool or (source_core and candidate_pool != "extended-native"):
        raise ValueError("source-core corroboration requires the extended-native pool")
    if output.exists():
        raise ValueError("confirmation output must be new")
    started = time.monotonic()
    od, original_run, original, oreport, a = _native(original_path)
    original_bank = oreport["bank"]
    if current_bank is not None:
        a = preserve_current_evidence(a, load_bank(current_bank))
        if not set(map(int, a["object_ids"])) <= {
            o["object_id"] for o in original["objects"]
        }:
            raise ValueError(
                "accepted bank contains identities outside the native input"
            )
        original_bank = describe_file(current_bank)
    nd, run, current, nreport, b = _native(extended_path)
    verify_extension(original, current)
    if source_core:
        from farm_runtime.quality.source_core_confirmation import verify_source_reobservation
        verify_source_reobservation(od, original, current)
    if od["config"]["sha256"] != nd["config"]["sha256"]:
        raise ValueError("native configuration changed")
    config = json.loads(checked_file(od["config"]).read_text())
    candidates = json.loads(candidates_path.read_text())
    if (
        candidates.get("schema") != "farm.surface-confirmation-candidates.v1"
        or candidates["source_input"]["sha256"] != od["input"]["sha256"]
        or candidates["source_config"]["sha256"] != od["config"]["sha256"]
        or candidates["source_ply"]["sha256"] != original["source_ply"]["sha256"]
        or candidates.get("manual_controls_consumed") is not False
    ):
        raise ValueError("weak candidates must match the unchanged original run")
    with np.load(checked_file(candidates["point_clouds"]), allow_pickle=False) as ar:
        weak = {k: ar[k].copy() for k in ar.files if k.startswith("weak_indices_")}
    ply = open_graphdeco_ply(checked_file(current["source_ply"]))
    if (
        len(ply.data) != oreport["source_gaussian_count"]
        or len(ply.data) != nreport["source_gaussian_count"]
    ):
        raise ValueError("native Gaussian row count changed")
    for bank in (a, b):
        if len(bank["indices"]) and int(bank["indices"].max()) >= len(ply.data):
            raise ValueError("native index outside source PLY")
    scale = run.meters_per_scene_unit
    objects = {o["object_id"]: o for o in current["objects"]}
    records = {f["image_id"]: f for f in current["frames"]}
    old_names = {f["name"] for f in original["frames"]}
    lookup = {
        int(g): slice(b["indptr"][i], b["indptr"][i + 1])
        for i, g in enumerate(b["object_ids"])
    }
    cache, rows, audits = {}, [], {}
    native_layers, native_layer_proof = None, None
    fields = ("indices", "confidence", "timestamp_support")
    values, ptr = {k: [] for k in fields}, [0]

    def observe(item, points):
        iid = item["image_id"]
        f, record = run.frame(iid), records[iid]
        if iid not in cache:
            cache[iid] = dict(
                depth=np.load(checked_file(record["depth"])),
                excluded=np.load(checked_file(record["exclusion"])),
                K=f.K,
                T_world_cam=f.T_world_cam,
            )
        with np.load(checked_file(item["mask"]), allow_pickle=False) as ar:
            shape = tuple(ar["raw_shape"])
            mask = (
                np.unpackbits(ar["raw_bits"], bitorder="little")[
                    : np.prod(shape)
                ].reshape(shape)
                > 0
            )
        return str(f.frame_id), point_observation(points, mask, **cache[iid])

    for i, object_id in enumerate(a["object_ids"]):
        gid = int(object_id)
        old = slice(a["indptr"][i], a["indptr"][i + 1])
        new = lookup.get(gid, slice(0, 0))
        eligible = eligible_additions(
            b["indices"][new],
            b["timestamp_support"][new],
            weak.get(f"weak_indices_{gid}", np.empty(0, np.int64)),
            a["indices"],
            candidate_pool=candidate_pool,
        )
        extra = b["indices"][new][eligible]
        staged = {k: np.concatenate([a[k][old], b[k][new][eligible]]) for k in fields}
        order = np.argsort(staged["indices"])
        staged = {k: v[order] for k, v in staged.items()}
        prior = np.isin(staged["indices"], a["indices"][old])
        keep = prior.copy()
        row = dict(
            object_id=gid,
            before=int(prior.sum()),
            eligible=len(extra),
            depth_confirmed=0,
            connected=0,
            added=0,
            removed=0,
            deferred_unstable_axes=[],
        )
        if len(extra):
            indices = staged["indices"]
            points = (
                np.column_stack([ply.data[k][indices] for k in ("x", "y", "z")]).astype(
                    np.float32
                )
                * scale
            )
            observations, additional = [], []
            for item in objects[gid]["masks"]:
                ev = observe(item, points[~prior].astype(np.float32))
                observations.append(ev)
                if records[item["image_id"]]["name"] not in old_names:
                    additional.append(ev)
            counts = aggregate_timestamps(observations, len(extra))
            fresh = aggregate_timestamps(additional, len(extra))
            point_keep = counts["corroborated"] & (fresh["positive"] >= 1)
            layer_keep = np.zeros(len(extra), bool)
            if candidate_pool == "extended-native":
                from farm_runtime.quality.native_layer_confirmation import (
                    accept_native_layers, load_native_layers,
                )
                if native_layers is None:
                    native_layers, native_layer_proof = load_native_layers(
                        (od, original_run, original, oreport, a),
                        (nd, run, current, nreport, b), config,
                    )
                layer_keep = ~point_keep & accept_native_layers(
                    extra, native_layers.get(gid, np.empty(0, np.int64)), counts)
            keep[~prior] = point_keep | layer_keep
            row["depth_confirmed"] = int(point_keep.sum())
            row["native_layer_confirmed"] = int(layer_keep.sum())
            audits[f"{gid}_indices"] = indices[~prior]
            for key in ("positive", "negative", "conflicted"):
                audits[f"{gid}_{key}"] = counts[key]
            audits[f"{gid}_new_positive"] = fresh["positive"]
            audits[f"{gid}_native_layer"] = layer_keep
            if (point_keep | layer_keep).any() and prior.sum() >= 8:
                certified = np.zeros(len(staged["indices"]), bool)
                certified[~prior] = layer_keep
                selected = np.flatnonzero(keep)
                radii = (
                    np.exp(
                        np.column_stack(
                            [
                                ply.data[k][indices[keep]]
                                for k in ("scale_0", "scale_1", "scale_2")
                            ]
                        )
                    ).max(axis=1)
                    * scale
                )
                policy = config["refinement"]
                radii = np.clip(
                    radii * policy["connection_radius_multiplier"],
                    policy["minimum_connection_radius_m"],
                    policy["maximum_connection_radius_m"],
                )
                keep[selected] = connected_additions(
                    points[keep].astype(np.float32),
                    radii,
                    prior[keep],
                    int(policy["minimum_core_neighbors"]),
                    certified=certified[keep],
                )
                row["connected"] = int((keep & ~prior & ~certified).sum())
                rotation = objects[gid]["geometry"]["rotation_world_from_box"]
                opacity = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            ply.data["opacity"][indices].astype(np.float32), -30.0, 30.0
                        )
                    )
                )
                weights = opacity * staged["confidence"]
                before = fit_native_obb(points[prior], weights[prior], rotation)
                proposed = fit_native_obb(points[keep], weights[keep], rotation)
                row.update(before_obb=before, proposed_obb=proposed)
                row["deferred_unstable_axes"] = unstable_expansion(before, proposed)
                if row["deferred_unstable_axes"]:
                    keep = prior.copy()
                row["observed_obb"] = (
                    before if row["deferred_unstable_axes"] else proposed
                )
            else:
                keep = prior.copy()
            audits[f"{gid}_accepted"] = keep[~prior]
            row["native_layer_added"] = int((keep[~prior] & layer_keep).sum())
        row["added"] = int((keep & ~prior).sum())
        for key in fields:
            values[key].append(staged[key][keep])
        ptr.append(ptr[-1] + int(keep.sum()))
        rows.append(row)
    bank = {
        k: (
            np.concatenate(v).astype(a[k].dtype, copy=False)
            if v
            else np.empty(0, dtype=a[k].dtype)
        )
        for k, v in values.items()
    }
    bank.update(
        object_ids=a["object_ids"], indptr=np.asarray(ptr, dtype=a["indptr"].dtype)
    )
    if len(np.unique(bank["indices"])) != len(bank["indices"]):
        raise ValueError("confirmation produced conflicting owners")
    output.mkdir(parents=True)
    np.savez_compressed(output / "object_masks.npz", **bank)
    np.savez_compressed(output / "surface_support.npz", **audits)
    if native_layer_proof is not None:
        native_layer_proof["source_implementation"] = describe_file(
            Path(__file__).with_name("native_layer_confirmation.py"))
        write_json(output / "native_layer_evidence.json", native_layer_proof)
    bank_path = output / "object_masks.npz"
    source_core_evidence = None
    if source_core:
        from farm_runtime.quality import source_core_confirmation

        original_context = od, original_run, original, oreport, a
        extended_context = nd, run, current, nreport, b
        bank, source_core_rows = source_core_confirmation.extend_source_cores(
            original_context, extended_context, bank, audits, config, ply)
        additional = {r["object_id"]: r["added"] for r in source_core_rows}
        for row in rows:
            row["source_core_added"] = additional.get(row["object_id"], 0)
            row["added"] += row["source_core_added"]
        if any(additional.values()):
            bank_path = output / "source_core_object_masks.npz"
            np.savez_compressed(bank_path, **bank)
        write_json(output / "source_core_evidence.json", dict(
            schema="farm.source-core-corroboration.v1",
            source_implementation=describe_file(Path(source_core_confirmation.__file__)),
            source_original_native=describe_file(original_path),
            source_extended_native=describe_file(extended_path),
            source_original_evidence=oreport["evidence"],
            source_extended_evidence=nreport["evidence"],
            source_point_bank=describe_file(output / "object_masks.npz"),
            source_point_support=describe_file(output / "surface_support.npz"),
            mask_bank=describe_file(bank_path), objects=source_core_rows,
            source="source_render", original_source_N_preserved=True,
            virtual_evidence_is_veto_only=True, candidate_cut_used_for_selection=False,
            closed_test_opened=False, release_eligible=False))
        source_core_evidence = describe_file(output / "source_core_evidence.json")
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.surface-confirmation.v1",
            source_implementation=describe_file(Path(__file__)),
            source_original_native=describe_file(original_path),
            source_original_bank=original_bank,
            source_extended_native=describe_file(extended_path),
            source_candidates=describe_file(candidates_path),
            source_ply=current["source_ply"],
            mask_bank=describe_file(bank_path),
            **(dict(source_core_evidence=source_core_evidence) if source_core else {}),
            surface_support=describe_file(output / "surface_support.npz"),
            **(dict(native_layer_evidence=describe_file(output / "native_layer_evidence.json"))
               if native_layer_proof is not None else {}),
            objects=rows,
            policy=dict(
                candidate_pool=candidate_pool,
                original_ownership_and_evidence_preserved=True,
                minimum_positive_physical_times=2,
                minimum_new_positive_times=1,
                no_negative_or_conflicting_times=True,
                **(dict(native_layer_positive_origin="bounded_virtual_peeling",
                        native_layer_source_N_must_be_zero=True,
                        native_layer_point_negatives_remain_binding=True)
                   if native_layer_proof is not None else {}),
                component_policy=config["refinement"],
                new_tail_sensitive_expansion_deferred=True,
                identity_and_labels_changed=False,
                **(dict(source_core_corroboration=True,
                        source_core_positive_origin="source_render",
                        source_core_N_policy="unchanged source margin and purity",
                        virtual_evidence_is_veto_only=True) if source_core else {}),
            ),
            seconds=time.monotonic() - started,
            physical_size_validated=False,
            closed_test_opened=False,
            release_eligible=False,
        ),
    )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original-native", "extended-native", "candidates", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--current-bank", type=Path)
    parser.add_argument("--candidate-pool", choices=CANDIDATE_POOLS, default="weak")
    parser.add_argument("--source-core", action="store_true")
    args = parser.parse_args(argv)
    confirm(
        args.original_native,
        args.extended_native,
        args.candidates,
        args.output,
        current_bank=args.current_bank,
        candidate_pool=args.candidate_pool,
        source_core=args.source_core,
    )


if __name__ == "__main__":
    main()
