"""Carry verified native peeling proof through source-depth confirmation.

A newly exposed layer need not project onto the original front depth. Its
positive proof stays virtual; original source and point negatives still veto it.
"""

from itertools import combinations

import numpy as np


def layer_parallax_certificate(point, capture_centres, positive_count):
    """Every possible positive-capture subset must contain a six-degree pair.

    Native peeling selects at most four captures. Enumerating their subsets
    preserves the actual angular gate without inventing per-view positives.
    """
    groups = list(capture_centres.values())
    if not 2 <= positive_count <= len(groups) <= 4:
        return False
    independent = set()
    for i, j in combinations(range(len(groups)), 2):
        a = np.asarray(point) - np.asarray(groups[i])
        b = np.asarray(point) - np.asarray(groups[j])
        aa, bb = a[:, None, :], b[None, :, :]
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(aa, bb), axis=-1),
                                      np.sum(aa * bb, axis=-1)))
        if (np.linalg.norm(a, axis=1) > 0).all() and (np.linalg.norm(b, axis=1) > 0).all() and (angles >= 6).all():
            independent.add((i, j))
    return all(any(pair in independent for pair in combinations(subset, 2))
               for subset in combinations(range(len(groups)), positive_count))


def accept_native_layers(indices, verified_indices, counts):
    """Point unknown may retain a layer, while point N/conflict always veto it."""
    return (
        np.isin(indices, verified_indices)
        & (counts["negative"] == 0)
        & (counts["conflicted"] == 0)
    )


def verify_layer_rows(item, native_bank, source, backfill, report, minimum_support, *, envelope="observed_surface"):
    """Validate the same owned rows against full, unmodified source N evidence."""
    ids = item.indices
    if not len(ids):
        return []
    if (
        np.any(item.positive_timestamps < minimum_support)
        or np.any(item.negative_timestamps != 0)
        or report.get("merged_rows") != len(ids)
        or report.get("core_volume", {}).get("certified") is not True
        or envelope not in ("observed_surface", "strong_core")
        or report.get("envelope") != envelope
        or report.get("view_policy") != "angular_coverage"
        or report.get("heldout_opened") is not False
        or report.get("background_plane_guard", {}).get("minimum_independent_captures") != 2
        or report.get("source_negative_guard", {}).get("unknown_source_rows_accepted") != 0
    ):
        raise ValueError("native layer lacks the certified peeling proof")
    oid = item.obj.object_id
    matches = np.flatnonzero(native_bank["object_ids"] == oid)
    if len(matches) != 1:
        raise ValueError("native layer object is absent from the exclusive bank")
    j = int(matches[0])
    sl = slice(native_bank["indptr"][j], native_bank["indptr"][j + 1])
    bank_ids = native_bank["indices"][sl]
    pos = np.searchsorted(bank_ids, ids)
    if np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], ids):
        raise ValueError("native layer does not belong to its recorded owner")
    if not np.array_equal(
        native_bank["timestamp_support"][sl][pos], item.positive_timestamps
    ):
        raise ValueError("native layer support differs from its owned evidence")
    known, negative = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    for evidence in (source, backfill):
        if evidence is None:
            continue
        at = np.searchsorted(evidence.indices, ids)
        hit = at < len(evidence.indices)
        hit[hit] &= evidence.indices[at[hit]] == ids[hit]
        known |= hit
        negative[hit] |= evidence.negative_timestamps[at[hit]] > 0
    if not known.all() or negative.any():
        raise ValueError("native layer source N must be complete and zero")
    return ids.tolist()


def load_native_layers(original, extended, config):
    """Read typed archives and validate capture roles; never rerender the scene."""
    from farm_runtime.quality.native_observations import load_evidence

    od, old_run, om, oreport, _ = original
    nd, run, manifest, report, bank = extended
    if not report.get("peeling_evidence"):
        return {}, None
    policy = config.get("peeling", {})
    if not (
        policy.get("enabled")
        and policy.get("passes") in (1, 2)
        and policy.get("envelope_policy") in ("observed_surface", "strong_core")
        and policy.get("background_plane_guard") is True
        and policy.get("view_policy") == "angular_coverage"
    ):
        raise ValueError("native layer requires the original certified peeling policy")
    peeling, point_ids, points = load_evidence(
        report["peeling_evidence"], run, manifest, config,
        source_input=nd["input"], expected_origin="bounded_virtual_peeling",
    )
    if not any(len(item.indices) for item in peeling.values()):
        return {}, None
    source, _, _ = load_evidence(
        report["evidence"], run, manifest, config, source_input=nd["input"])
    old_source, _, _ = load_evidence(
        oreport["evidence"], old_run, om, config, source_input=od["input"])
    backfill = {}
    if report.get("peeling_source_evidence"):
        backfill, _, _ = load_evidence(
            report["peeling_source_evidence"], run, manifest, config,
            source_input=nd["input"], expected_origin="source_render",
        )
    reports = {r["object_id"]: r for r in report.get("peeling", {}).get("objects", [])}
    object_times = {
        r["object_id"]: set(r["build_timestamps"])
        for r in manifest["split"]["objects"]
    }
    verified, rows = {}, []
    for oid, item in peeling.items():
        if not len(item.indices):
            continue
        record = reports.get(oid, {})
        passes = record.get("passes", [])
        if not passes or len(passes) > policy["passes"] or any(
            p.get("pass_index") != i + 1 for i, p in enumerate(passes)
        ):
            raise ValueError("native layer has no bounded pass history")
        allowed = set(manifest["split"]["build_timestamps"]) & object_times[oid]
        heldout = set(manifest["split"]["heldout_timestamps"])
        selected = record.get("build_image_ids", [])
        frames = [run.frame(i) for i in selected]
        object_views = {v.image_id for v in item.obj.observations}
        if (
            len(selected) != len(set(selected))
            or not set(selected) <= object_views
            or len({f.physical_timestamp for f in frames}) < 2
            or any(f.physical_timestamp not in allowed or f.physical_timestamp in heldout for f in frames)
            or any(p.get("vjp_calls") != len(frames) for p in passes)
        ):
            raise ValueError("native layer needs independent BUILD capture proof")
        ids = verify_layer_rows(
            item, bank, source.get(oid), backfill.get(oid), record,
            int(config["build"]["minimum_gaussian_timestamps"]), envelope=policy["envelope_policy"],
        )
        prior = old_source.get(oid)
        if prior is not None:
            at = np.searchsorted(prior.indices, item.indices)
            hit = at < len(prior.indices)
            hit[hit] &= prior.indices[at[hit]] == item.indices[hit]
            if np.any(prior.negative_timestamps[at[hit]] > 0):
                raise ValueError("native layer lost original source negative history")
        centres = {}
        for frame in frames:
            centres.setdefault(frame.physical_timestamp, []).append(frame.T_world_cam[:3, 3])
        at = np.searchsorted(point_ids, item.indices)
        certified = np.asarray([
            layer_parallax_certificate(point, centres, int(support))
            for point, support in zip(points[at], item.positive_timestamps)
        ], bool)
        verified[oid] = item.indices[certified]
        rows.append(dict(object_id=oid, verified_native_rows=int(certified.sum()), source_N=0,
                         deferred_unproved_parallax=int((~certified).sum()),
                         source_domain_complete=True, build_image_ids=selected,
                         minimum_parallax_degrees=6,
                         positive_origin="bounded_virtual_peeling"))
    return verified, dict(
        schema="farm.native-layer-confirmation-proof.v1",
        source_virtual_evidence=report["peeling_evidence"],
        source_evidence=report["evidence"],
        source_original_evidence=oreport["evidence"],
        source_backfill=report.get("peeling_source_evidence"),
        objects=rows, positive_origin="bounded_virtual_peeling",
        virtual_positives_counted_as_source=False,
        original_source_N_preserved=True, point_negatives_remain_binding=True,
        closed_test_opened=False, release_eligible=False,
    )
