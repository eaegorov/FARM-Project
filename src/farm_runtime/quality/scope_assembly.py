"""Resolve confirmed whole-object scopes before exclusive Gaussian ownership.

Families reuse a single original evidence row per Gaussian. They never sum
physical timestamps, fill a bounding-box volume, or bypass native lift gates.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scene_catalog import geometry_status
from farm_runtime.quality_baseline import describe_file, write_json
from tools.farm_shaper_bridge import gaussian_lift as lift

FIELDS = ("indices", "radius_m", "positive_weight", "negative_weight",
          "visible_weight", "positive_timestamps", "negative_timestamps")


def conflict_residual_review(evidence, owner, config, relations):
    """Find competition remnants, never infer an integral physical relation.

    The contract requires strictly less than 20% retained, strictly more than
    80% of lost claims assigned to one other owner, and directed containment
    measured at two independent captures. Unknown rows do not count as a
    winning owner. All decisions use the same unmodified ownership snapshot.
    """
    owner = np.asarray(owner)
    if owner.ndim != 1 or owner.dtype.kind not in "iu":
        raise ValueError("original-row integer ownership required")
    nested = {}
    for relation in relations:
        if (relation.get("status") != "multiview_containment"
                or relation.get("relation") != "observed_mask_containment"):
            continue
        timestamps = sorted({str(r["timestamp"]) for r in relation["evidence"]})
        if len(timestamps) >= 2:
            nested[relation["inner_group"], relation["outer_group"]] = timestamps
    claims, _ = lift.build_sparse_claims(evidence, config)
    ids, counts = np.unique(owner, return_counts=True)
    retained_counts = dict(zip(ids.tolist(), counts.tolist()))
    requests = []
    for claim in claims:
        oid, indices = claim["object_id"], claim["indices"]
        if not len(indices):
            continue
        current = owner[indices]
        retained_claims = int(np.count_nonzero(current == oid))
        retained = retained_counts.get(oid, 0)
        lost = len(indices) - retained_claims
        if retained * 5 >= len(indices) or not lost:
            continue
        winners, counts = np.unique(current[(current >= 0) & (current != oid)], return_counts=True)
        if not len(winners):
            continue
        slot = int(np.argmax(counts))
        winner, assigned = int(winners[slot]), int(counts[slot])
        timestamps = nested.get((oid, winner))
        if assigned * 5 <= 4 * lost or timestamps is None:
            continue
        requests.append(dict(object_id=int(oid), competing_owner_id=winner,
            claims_before_conflicts=len(indices), retained_claims=retained_claims,
            retained_gaussians=retained,
            lost_claims=lost, claims_assigned_to_competing_owner=assigned,
            containment_timestamps=timestamps, action="defer_residual_for_scope_review",
            physical_relation="unresolved", ownership_transferred=False))
    # A deferred competitor is not an authoritative destination for another
    # residual. Do not silently compose a hierarchy from containment alone.
    deferred = {r["object_id"] for r in requests}
    return [r for r in requests if r["competing_owner_id"] not in deferred]


def defer_conflict_residuals(evidence, owner, confidence, support, config, relations):
    """Remove only queued fragments from the primary bank; preserve a review CSR."""
    from tools.farm_shaper_bridge.common import UNKNOWN_ID, build_verified_csr

    requests = conflict_residual_review(evidence, owner, config, relations)
    selected = np.isin(owner, [r["object_id"] for r in requests])
    review_owner = np.where(selected, owner, UNKNOWN_ID)
    review = build_verified_csr(review_owner, np.where(selected, confidence, 0),
                                np.where(selected, support, 0))
    owner, confidence, support = owner.copy(), confidence.copy(), support.copy()
    owner[selected], confidence[selected], support[selected] = UNKNOWN_ID, 0, 0
    return owner, confidence, support, review, requests


def select_families(review, known_ids):
    """Compose directed integral relations without joining competing roots.

    Multiple paths from the same root are compatible. Membership reachable from
    several maximal roots remains unresolved; an explicit separate-object veto
    anywhere on that root's hierarchy wins over an integral proposal.
    """
    if review.get("schema") != "farm.scope-family-review.v1":
        raise ValueError("bound scope-family review required")
    known = set(known_ids)
    proposed, separate, seen = {}, {}, set()
    for row in review["decisions"]:
        parent = row["parent_id"]
        if type(parent) is not int or parent not in known or parent in seen:
            raise ValueError("unique known parent IDs required")
        seen.add(parent)
        for key in ("integral_ids", "separate_ids"):
            values = row.get(key, [])
            if any(type(g) is not int for g in values) or len(values) != len(set(values)):
                raise ValueError("unique integer child IDs required")
            if parent in values or not set(values) <= known:
                raise ValueError("known distinct child IDs required")
        separate[parent] = set(row.get("separate_ids", []))
        if row.get("accepted") is True and row.get("parent_scope") == "single_whole_object":
            proposed[parent] = set(row.get("integral_ids", [])) - separate[parent]
    incoming = {}
    for parent, children in proposed.items():
        for child in children:
            incoming.setdefault(child, set()).add(parent)
    nodes = set(proposed) | set(incoming)
    roots = nodes - set(incoming)
    # Kahn's algorithm also defers all descendants of cyclic relations.
    indegree = {g: len(incoming.get(g, ())) for g in nodes}
    queue = sorted(roots)
    root_sets = {g: {g} for g in roots}
    visited = []
    while queue:
        parent = queue.pop(0)
        visited.append(parent)
        for child in sorted(proposed.get(parent, ())):
            root_sets.setdefault(child, set()).update(root_sets[parent])
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    cyclic = nodes - set(visited)
    ambiguous = {g for g, rs in root_sets.items() if len(rs) > 1} | cyclic
    candidates = {
        root: {g for g, rs in root_sets.items() if rs == {root} and g not in cyclic}
        for root in sorted(roots)
    }
    vetoed = set()
    families = {}
    for root, members in candidates.items():
        # Do not inherit descendants through a member removed by a veto.
        veto = set().union(*(separate.get(g, set()) for g in members))
        vetoed.update(members & veto)
        if root in veto:
            # An explicit descendant/ancestor contradiction cannot retain the
            # root merely because traversal is initialized with that root.
            continue
        reachable, pending = {root}, [root]
        while pending:
            parent = pending.pop()
            for child in proposed.get(parent, ()):
                if child in members and child not in veto and child not in reachable:
                    reachable.add(child)
                    pending.append(child)
        if len(reachable) > 1:
            families[root] = sorted(reachable)
    flat = [g for members in families.values() for g in members]
    if len(flat) != len(set(flat)):
        raise AssertionError("families must be disjoint")
    return families, dict(
        ambiguous_child_ids=sorted(ambiguous - cyclic),
        cyclic_or_downstream_ids_deferred=sorted(cyclic),
        separate_veto_ids=sorted(vetoed),
        nested_parent_ids_composed=sorted(set(proposed) & (set(flat) - set(families))),
        policy="unique_maximal_root_with_separate_veto")


def merge_reviewed_same_object_edges(prior_review, identity_review, known_ids, *, pair_plan):
    """Add reviewed aliases without asking a language model for size direction.

    Pure application step: callers must load/hash-check the original prior
    review and pair plan using their descriptors before passing these objects.
    The identity envelope adds source_catalog/source_prior_review from that
    verified plan; it must retain the immutable raw responses and image sheets.
    No catalog, Gaussian mask, file or original review is changed here.
    """
    from farm_runtime.quality.scope_identity import (
        GEOMETRY_POLICY, PROTOCOL, consensus, validate_pair_geometry,
    )

    if (prior_review.get("schema") != "farm.scope-family-review.v1"
            or identity_review.get("schema") != "farm.symmetric-identity-experiment.v1"
            or pair_plan.get("schema") != "farm.shared-root-pair-review.v1"
            or any(doc.get("closed_test_opened") is not False
                   for doc in (prior_review, identity_review, pair_plan))):
        raise ValueError("bound development family, identity and pair-plan inputs required")
    if pair_plan["policy"] != GEOMETRY_POLICY:
        raise ValueError("pair geometry policy changed")
    def digest(descriptor):
        value = descriptor["sha256"]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("SHA-256 source binding required")
        return value

    if len({digest(doc["source_catalog"]) for doc in (prior_review, identity_review, pair_plan)}) != 1:
        raise ValueError("source catalog namespace changed")
    if digest(identity_review["source_prior_review"]) != digest(pair_plan["source_prior_review"]):
        raise ValueError("source prior review changed")
    digest(identity_review["source_pair_plan"])  # caller verifies these exact plan bytes
    known = set(known_ids)
    select_families(prior_review, known)  # also validates every parent/child ID
    decisions = {row["parent_id"]: row for row in prior_review["decisions"]}
    integral = {p: set(r["integral_ids"]) - set(r.get("separate_ids", []))
                for p, r in decisions.items()
                if r.get("accepted") is True and r.get("parent_scope") == "single_whole_object"}
    def descendants(parent):
        seen, pending = set(), [parent]
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                pending.extend(integral.get(item, ()))
        return seen

    planned = {}
    for row in pair_plan["pairs"]:
        key = tuple(sorted(row["proof"]["scope_ids"]))
        if key in planned:
            raise ValueError("duplicate planned identity pair")
        planned[key] = row
    scheduled = {tuple(sorted(row["scope_ids"])) for row in pair_plan["scheduled_pairs"]}
    rows = identity_review["pairs"]
    if len(rows) > GEOMETRY_POLICY["maximum_pairs"]:
        raise ValueError("identity pair budget exceeded")
    candidates, deferred, seen = [], [], set()
    for index, row in enumerate(rows):
        proof = row["proof"]
        pair = tuple(sorted(proof["scope_ids"]))
        if (len(pair) != 2 or any(type(g) is not int for g in pair)
                or not set(pair) <= known or pair in seen or pair not in scheduled or pair not in planned):
            raise ValueError("unique known scheduled identity pair required")
        seen.add(pair)
        source = planned[pair]
        if proof != source["proof"]:
            raise ValueError("immutable source geometry proof changed")
        images = {tuple(r["scope_order"]): r["sheets"] for r in source["responses"]}
        for response in row["responses"]:
            if images.get(tuple(response["scope_order"])) != response.get("sheets"):
                raise ValueError("identity review changed grounded source sheets")
        reason = None
        if not validate_pair_geometry(proof):
            reason = "geometric_evidence_rejected"
        elif not consensus(row["responses"], pair):
            reason = "semantic_identity_consensus_failed"
        elif any(p not in integral for p in pair):
            reason = "parent_not_accepted_independent_whole"
        else:
            shared = integral[pair[0]] & integral[pair[1]]
            shared &= set(proof["shared_child_ids"])
            branches = descendants(pair[0]) | descendants(pair[1])
            if any(set(decisions.get(g, {}).get("separate_ids", [])) & branches for g in branches):
                reason = "explicit_separate_object_veto"
            elif pair[0] in descendants(pair[1]) or pair[1] in descendants(pair[0]):
                reason = "already_hierarchically_related"
            elif len(shared) < 2:
                reason = "insufficient_shared_reviewed_integral_parts"
        if reason:
            deferred.append(dict(scope_ids=list(pair), reason=reason, source_pair_index=index))
        else:
            candidates.append((index, proof))
    counts = {}
    for _, proof in candidates:
        for oid in proof["scope_ids"]:
            counts[oid] = counts.get(oid, 0) + 1
    ambiguous = {oid for oid, count in counts.items() if count > 1}
    updated, applied = deepcopy(prior_review), []
    targets = {row["parent_id"]: row for row in updated["decisions"]}
    for index, proof in candidates:
        if set(proof["scope_ids"]) & ambiguous:
            deferred.append(dict(scope_ids=proof["scope_ids"], reason="overlapping_accepted_pairs", source_pair_index=index))
            continue
        whole, partial = proof["geometric_whole_candidate"], proof["geometric_partial_candidate"]
        parent = targets[whole]
        parent["integral_ids"] = sorted(set(parent["integral_ids"]) | {partial})
        parent["same_object_partial_scope_ids"] = sorted(set(parent.get("same_object_partial_scope_ids", [])) | {partial})
        applied.append(dict(whole_scope_id=whole, partial_scope_id=partial,
                            relation="partial_scope_of_same_object", physical_part_of_asserted=False,
                            direction_source="source_geometric_proof", source_pair_index=index))
    audit = dict(protocol=PROTOCOL, source_catalog=deepcopy(pair_plan["source_catalog"]),
                 source_prior_review=deepcopy(pair_plan["source_prior_review"]),
                 source_pair_plan=deepcopy(identity_review["source_pair_plan"]),
                 applied_same_object_scope_edges=applied, deferred_pairs=deferred,
                 overlapping_pair_scope_ids=sorted(ambiguous),
                 semantic_consensus_recomputed=True, accepted_flag_used_as_evidence=False,
                 geometric_measurements_recomputed=False, closed_test_opened=False, release_eligible=False)
    updated["same_object_partial_scope_edges"] = deepcopy(applied)
    updated["same_object_identity_application"] = deepcopy(audit)
    updated["release_eligible"] = False
    return updated, audit


def load_reviewed_same_object_edges(family_path, identity_path, known_ids):
    """Load an immutable identity result bound to the exact family/catalog files."""
    family_record = describe_file(Path(family_path))
    identity_record = describe_file(Path(identity_path))
    prior = json.loads(checked_file(family_record).read_text())
    identity = json.loads(checked_file(identity_record).read_text())
    plan = json.loads(checked_file(identity["source_pair_plan"]).read_text())
    checked_file(plan["source_catalog"])
    checked_file(plan["source_prior_review"])
    if family_record["sha256"] != plan["source_prior_review"]["sha256"]:
        raise ValueError("identity plan belongs to a different --families review")
    checked_file(prior["source_catalog"])
    # Hydration is in memory only. Existing bindings may not be overwritten.
    envelope = deepcopy(identity)
    for key in ("source_catalog", "source_prior_review"):
        if key in identity and identity[key]["sha256"] != plan[key]["sha256"]:
            raise ValueError(f"identity result has a conflicting {key} binding")
        envelope[key] = deepcopy(plan[key])
    updated, audit = merge_reviewed_same_object_edges(
        prior, envelope, known_ids, pair_plan=plan)
    audit.update(identity_review=identity_record, family_review=family_record,
                 application_code=describe_file(Path(__file__)),
                 identity_protocol_code=describe_file(Path(__file__).with_name("scope_identity.py")))
    updated["same_object_identity_application"] = deepcopy(audit)
    return updated, audit


def remap_scope_relations(relations, canonical):
    """Deduplicate aliased endpoints without manufacturing independent support.

    These are original proposal-mask observations mapped onto object families,
    not newly measured containment of the assembled Gaussian masks.
    """
    grouped = {}
    for index, row in enumerate(relations):
        source_outer, source_inner = row["outer_group"], row["inner_group"]
        outer = canonical.get(source_outer, source_outer)
        inner = canonical.get(source_inner, source_inner)
        if outer == inner:
            continue
        group = grouped.setdefault((outer, inner), dict(sources=[], evidence={}, timestamps=set()))
        group["sources"].append(dict(source_relation_index=index,
                                     outer_group=source_outer, inner_group=source_inner,
                                     status=row["status"], relation=row.get("relation")))
        group["timestamps"].update(str(value) for value in row.get("timestamps", []))
        for original in row.get("evidence", []):
            evidence = dict(original, source_outer_group=source_outer,
                            source_inner_group=source_inner)
            key = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
            group["evidence"][key] = evidence
            if evidence.get("timestamp") is not None:
                group["timestamps"].add(str(evidence["timestamp"]))
    result = []
    for (outer, inner), group in sorted(grouped.items()):
        sources = group["sources"]
        timestamps = sorted(group["timestamps"])
        statuses = {row["status"] for row in sources}
        if (inner, outer) in grouped or "conflicting_directions" in statuses:
            status = "conflicting_directions"
        elif "multiview_containment" in statuses and len(timestamps) >= 2:
            status = "multiview_containment"
        elif len(timestamps) == 1:
            status = "single_timestamp"
        else:
            # Distinct partial hypotheses do not create a new confirmed relation.
            status = "unresolved_after_family_mapping"
        kinds = {row["relation"] for row in sources if row["relation"] is not None}
        result.append(dict(
            outer_group=outer, inner_group=inner,
            independent_timestamps=len(timestamps), timestamps=timestamps,
            status=status,
            relation=next(iter(kinds)) if len(kinds) == 1 else "mapped_source_relations",
            physical_relation="unresolved",
            evidence=[group["evidence"][key] for key in sorted(group["evidence"])],
            source_relations=sources,
            source_relation_namespace="source_catalog.scope_relations",
            relation_basis="original_proposal_masks_remapped_to_object_families",
            assembled_mask_containment_remeasured=False,
            timestamp_support_summed=False,
        ))
    return result


def refresh_object_quality(objects, relations):
    """Quality flags refer to current OBBs and surviving external relationships."""
    competing = {row["object_id"]: set() for row in objects}
    for relation in relations:
        if relation["status"] not in ("multiview_containment", "conflicting_directions"):
            continue
        outer, inner = relation["outer_group"], relation["inner_group"]
        if outer not in competing or inner not in competing:
            raise ValueError("remapped relation references an absent object")
        competing[outer].add(inner)
        competing[inner].add(outer)
    for row in objects:
        neighbors = sorted(competing[row["object_id"]])
        row["competing_scope_ids"] = neighbors
        row["quality"] = geometry_status(row["observed_obb"], competing_scopes=neighbors)
    return objects


def growth_evidence_eligible(item, config):
    """Existing refinement's evidence gates, before spatial/ownership checks."""
    p = config["refinement"]
    purity = item.positive_weight / np.maximum(
        item.positive_weight + item.negative_weight, item.positive_weight + 1e-8)
    visible = item.positive_weight / np.maximum(item.visible_weight, item.positive_weight + 1e-8)
    return (
        (item.positive_timestamps >= int(p["minimum_positive_timestamps"]))
        & (item.negative_timestamps <= int(p["maximum_negative_timestamps"]))
        & (item.positive_timestamps.astype(np.int32) >=
           item.negative_timestamps.astype(np.int32) + int(p["minimum_timestamp_margin"]))
        & (item.positive_weight >= float(p["minimum_positive_weight"]))
        & (purity >= float(p["minimum_global_purity"]))
        & (visible >= max(float(p["minimum_visible_share"]),
                          float(config["build"].get("minimum_visible_share", 0.0))))
    )


def collapse_family_evidence(evidence, families, config, timestamp_sets):
    """Choose an intact member row: strong > growth eligible > other, then score.

    Among strong claims this is exactly the maximum native score. Multiple
    observations/parts cannot artificially increase independent support.
    """
    flat = [g for members in families.values() for g in members]
    if len(flat) != len(set(flat)):
        raise ValueError("overlapping families forbidden")
    if not set(flat) <= evidence.keys() or any(p not in ids for p, ids in families.items()):
        raise ValueError("known parent-containing families required")
    claims, _ = lift.build_sparse_claims(evidence, config)
    strong = {r["object_id"]: np.asarray(r["indices"]) for r in claims}
    result = {g: item for g, item in evidence.items() if g not in flat}
    audit = []
    for parent, member_ids in sorted(families.items()):
        member_ids = sorted(member_ids)
        arrays = {f: np.concatenate([getattr(evidence[g], f) for g in member_ids]) for f in FIELDS}
        origins = np.concatenate([np.full(len(evidence[g].indices), g, np.int64) for g in member_ids])
        tiers = np.concatenate([
            np.where(np.isin(evidence[g].indices, strong[g]), 2,
                     growth_evidence_eligible(evidence[g], config).astype(np.int8))
            for g in member_ids])
        scores = arrays["positive_timestamps"].astype(np.float32) + float(
            config["build"]["score_log_weight"]) * np.log1p(arrays["positive_weight"])
        order = np.lexsort((origins, -scores, -tiers, arrays["indices"]))
        sorted_ids = arrays["indices"][order]
        selected = order[np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]] if len(order) else order
        timestamps = set().union(*(timestamp_sets[g] for g in member_ids))
        if not timestamps:
            raise ValueError("physical timestamp provenance required")
        chosen = {f: values[selected].copy() for f, values in arrays.items()}
        result[parent] = lift.ObjectEvidence(
            obj=evidence[parent].obj, build_timestamp_count=len(timestamps), **chosen)
        audit.append(dict(parent_id=parent, member_ids=member_ids,
                          candidate_gaussians=len(selected),
                          independent_build_timestamps=sorted(timestamps),
                          strong_source_rows=int(np.count_nonzero(tiers[selected] == 2)),
                          growth_source_rows=int(np.count_nonzero(tiers[selected] == 1)),
                          original_member_row_preserved=True,
                          timestamps_summed=False))
    return result, audit


def whole_object_run(run, families):
    """Group source observations without changing their mask paths or split.

    The native renderer unions raw/inlier pixels per object and image before
    computing evidence. Keep original observation IDs so immutable overrides
    still resolve to the original child masks. Unrelated objects remain in the
    run: their masks still participate in the existing background policy.
    """
    from dataclasses import replace

    objects = {obj.object_id: obj for obj in run.objects}
    children = [g for members in families.values() for g in members]
    if (len(children) != len(set(children)) or not set(children) <= objects.keys()
            or any(parent not in members for parent, members in families.items())):
        raise ValueError("disjoint known parent-containing families required")
    absorbed = set(children) - families.keys()
    merged = []
    for oid, obj in sorted(objects.items()):
        if oid in absorbed:
            continue
        observations = tuple(
            observation
            for member in sorted(families.get(oid, [oid]))
            for observation in objects[member].observations
        )
        merged.append(replace(obj, observations=observations))
    return replace(run, objects=tuple(merged))


def family_view_masks(run, frame, by_object, config, families):
    """An unobserved family member is unknown, not background for that member."""
    decoded, surface, masks, depth = lift._load_view_masks(run, frame, by_object, config)
    for parent, members in families.items():
        if parent not in decoded:
            continue
        observed = {obs.object_id for obs in by_object[parent]}
        missing = set(members) - observed
        if missing:
            decoded[parent]["negative_weight"] = np.zeros_like(decoded[parent]["negative_weight"])
        row = next(r for r in masks if r["object_id"] == parent)
        row["unobserved_family_member_ids"] = sorted(missing)
        row["negative_evidence_disabled_for_incomplete_family"] = bool(missing)
    return decoded, surface, masks, depth


def missing_member_exemption(source_evidence, assembled, families, config):
    """Exempt only previously supported points exclusive to absent members.

    A missing mask does not justify removing background votes for arbitrary
    neighboring Gaussians. Points also supported by a present family member
    keep the observed mask's negative evidence.
    """
    claims, _ = lift.build_sparse_claims(source_evidence, config)
    strong = {r["object_id"]: r["indices"] for r in claims}
    support = {}
    for parent, members in families.items():
        aligned = assembled[parent].indices
        support[parent] = {}
        for member in members:
            item = source_evidence[member]
            eligible = (np.isin(item.indices, strong[member]) |
                        growth_evidence_eligible(item, config))
            support[parent][member] = np.isin(aligned, item.indices[eligible])
    audit = []

    def exemption(frame, parent, indices, observations):
        if not np.array_equal(indices, assembled[parent].indices):
            raise ValueError("family candidate order changed")
        observed = {obs.object_id for obs in observations}
        missing = set(families[parent]) - observed
        absent_support = np.zeros(len(indices), bool)
        present_support = np.zeros(len(indices), bool)
        for member, mask in support[parent].items():
            if member in missing:
                absent_support |= mask
            else:
                present_support |= mask
        exempt = absent_support & ~present_support
        audit.append(dict(image_id=frame.image_id, parent_id=parent,
                          missing_member_ids=sorted(missing),
                          exempt_candidate_gaussians=int(exempt.sum()),
                          total_candidates=len(indices)))
        return exempt

    return exemption, audit


def remeasure_whole_object_evidence(
    run, split, assembled, families, gs, config, *, incomplete_views_unknown=False,
    missing_member_negatives=False, source_evidence=None
):
    """Rerender family mask unions once per capture; retain unrelated evidence.

    Unrelated objects still define mask context, but their measured evidence
    is preserved, including any prior compositing-depth recovery. Candidate
    indices and native acceptance thresholds remain fixed.
    """
    from dataclasses import replace

    if missing_member_negatives and (incomplete_views_unknown or source_evidence is None):
        raise ValueError("local exemption requires original member evidence and ordinary background")
    merged_run = whole_object_run(run, families)
    objects = {obj.object_id: obj for obj in merged_run.objects}
    if set(objects) != set(assembled):
        raise ValueError("assembled evidence does not match whole-object run")
    build = set(split["build_timestamps"])
    fresh = {}
    for oid in families:
        old, obj = assembled[oid], objects[oid]
        times = {run.frame(obs.image_id).physical_timestamp for obs in obj.observations} & build
        fresh[oid] = lift.ObjectEvidence(
            obj=obj, indices=old.indices.copy(), radius_m=old.radius_m.copy(),
            build_timestamp_count=len(times),
            **{field: np.zeros_like(getattr(old, field))
               for field in FIELDS if field not in ("indices", "radius_m")},
        )
    context = {}
    for obj in merged_run.objects:
        for obs in obj.observations:
            context.setdefault(obs.image_id, {}).setdefault(obj.object_id, []).append(obs)

    def load_family_masks(measure_run, frame, by_object, policy):
        all_observations = context[frame.image_id]
        if incomplete_views_unknown:
            decoded, surface, audit, depth = family_view_masks(
                merged_run, frame, all_observations, policy, families)
        else:
            decoded, surface, audit, depth = lift._load_view_masks(
                merged_run, frame, all_observations, policy)
        # Mask context stays complete; render channels are only measured families.
        return {oid: decoded[oid] for oid in by_object}, surface, audit, depth

    measure_run = replace(merged_run, objects=tuple(objects[oid] for oid in sorted(families)))
    extra, exemption_audit = {}, []
    if missing_member_negatives:
        callback, exemption_audit = missing_member_exemption(
            source_evidence, fresh, families, config)
        extra["negative_evidence_exemption"] = callback
    rows, timing = lift.accumulate_build_evidence(
        gs, measure_run, split, fresh, config, view_mask_loader=load_family_masks, **extra)
    result = dict(assembled)
    result.update(fresh)
    return result, dict(
        negative_policy=("missing_member_supported_points_only" if missing_member_negatives else
                         "incomplete_family_view_is_unknown" if incomplete_views_unknown else "observed_mask_union"),
        negative_exemptions=exemption_audit,
        policy="per_view_union_then_exact_timestamp_votes",
        candidate_indices_unchanged=True, cached_counts_summed=False,
        unrelated_evidence_preserved=True,
        other_objects_retained_for_background=True, build_timestamps_only=True,
        families={str(p): sorted(m) for p, m in families.items()},
        views=rows, timing=timing,
    )


def resolve(evidence, gs, config):
    from tools.farm_shaper_bridge.lift_refinement import refine_connected_claims, apply_provisional_geometry_gate
    from tools.farm_shaper_bridge.common import build_verified_csr
    owner, confidence, support, rows, conflicts, blocked = lift.make_claims(evidence, gs.count, config)
    owner, confidence, support, refinement = refine_connected_claims(
        gs.means_m, gs.radius_m, evidence, owner, confidence, support, blocked, config)
    owner, confidence, support, geometry = apply_provisional_geometry_gate(
        owner, confidence, support, rows, gs.count, config)
    return build_verified_csr(owner, confidence, support), rows, dict(
        conflicts=conflicts, refinement=refinement, geometry_gate=geometry)


def members_from_bank(bank):
    return {int(g): bank["indices"][bank["indptr"][i]:bank["indptr"][i+1]].copy()
            for i, g in enumerate(bank["object_ids"])}


def cache_evidence(path, evidence):
    arrays = {"object_ids": np.array(sorted(evidence), np.int32)}
    for g, item in evidence.items():
        arrays.update({f"{g}_{f}": getattr(item, f) for f in FIELDS})
        arrays[f"{g}_timestamps"] = np.array(item.build_timestamp_count, np.int32)
    np.savez_compressed(path, **arrays)


def load_evidence_cache(path, objects):
    with np.load(path, allow_pickle=False) as z:
        if set(map(int, z["object_ids"])) != set(objects):
            raise ValueError("cached object set changed")
        return {int(g): lift.ObjectEvidence(
            obj=objects[int(g)], build_timestamp_count=int(z[f"{g}_timestamps"]),
            **{f: z[f"{g}_{f}"].copy() for f in FIELDS}) for g in z["object_ids"]}


def coalesce_owned_memberships(bank, families):
    """Rename proven aliases while preserving every owned Gaussian row exactly.

    This operation changes identity, never point selection or timestamp counts.
    It is intentionally separate from evidence pooling and connected growth.
    """
    ids = [int(g) for g in bank["object_ids"]]
    if len(ids) != len(set(ids)) or len(np.unique(bank["indices"])) != len(
        bank["indices"]
    ):
        raise ValueError("exclusive unique source memberships required")
    member_ids = [g for members in families.values() for g in members]
    if len(member_ids) != len(set(member_ids)) or any(
        p not in members for p, members in families.items()
    ):
        raise ValueError("disjoint parent-containing families required")
    canonical = {g: p for p, members in families.items() for g in members}
    # Empty catalog objects need not have a bank row; they may still be aliases.
    positions = {}
    for j, g in enumerate(ids):
        positions.setdefault(canonical.get(g, g), []).extend(
            range(int(bank["indptr"][j]), int(bank["indptr"][j + 1]))
        )
    new_ids = sorted(positions)
    order = []
    indptr = [0]
    for g in new_ids:
        selected = np.asarray(positions[g], np.int64)
        selected = selected[np.argsort(bank["indices"][selected], kind="stable")]
        order.extend(selected.tolist())
        indptr.append(len(order))
    order = np.asarray(order, np.int64)
    return dict(
        object_ids=np.asarray(new_ids, bank["object_ids"].dtype),
        indptr=np.asarray(indptr, bank["indptr"].dtype),
        **{
            k: bank[k][order].copy()
            for k in ("indices", "confidence", "timestamp_support")
        },
    )


def preserve_catalog_memberships(
    args, catalog, review, run, native, families, selection_audit
):
    """Apply a reviewed identity correction without enabling geometric growth."""
    from farm_runtime.native_object_geometry import fit_native_obb
    from tools.farm_shaper_bridge.common import open_graphdeco_ply

    started = time.monotonic()
    descriptor = dict(catalog["native_mask_bank"])
    descriptor["path"] = str(args.catalog.parent / descriptor["path"])
    with np.load(checked_file(descriptor), allow_pickle=False) as data:
        original = {k: data[k].copy() for k in data.files}
    merged = coalesce_owned_memberships(original, families)
    old_rows = {int(g): i for i, g in enumerate(original["indices"])}
    order = np.asarray([old_rows[int(g)] for g in merged["indices"]], np.int64)
    for field in ("indices", "confidence", "timestamp_support"):
        if not np.array_equal(merged[field], original[field][order]):
            raise AssertionError(
                "identity-only assembly altered source membership evidence"
            )
    args.output.mkdir(parents=True)
    bank_path = args.output / "object_masks.npz"
    np.savez_compressed(bank_path, **merged)
    canonical = {g: p for p, members in families.items() for g in members}
    absorbed = set(canonical) - set(families)
    source_objects = {o.object_id: o for o in run.objects}
    members = members_from_bank(merged)
    gs = (
        lift.load_gaussians(
            open_graphdeco_ply(checked_file(catalog["source_ply"])),
            run.meters_per_scene_unit,
        )
        if families
        else None
    )
    positions = {int(g): i for i, g in enumerate(merged["object_ids"])}
    source_rows = {o["object_id"]: o for o in catalog["objects"]}
    geometry = json.loads(checked_file(catalog["object_id_namespace"]["geometry"]).read_text())
    geometry_groups = {g["id"]: g for g in geometry["groups"]}
    geometry_nodes = {n["id"]: n for n in geometry["nodes"]}
    objects = []
    for item in catalog["objects"]:
        oid = item["object_id"]
        if oid in absorbed:
            continue
        row = deepcopy(item)
        if oid in families:
            indices = members.get(oid, np.empty(0, np.int64))
            obb = None
            if len(indices):
                j = positions[oid]
                weights = merged["confidence"][
                    merged["indptr"][j] : merged["indptr"][j + 1]
                ]
                obb = fit_native_obb(
                    gs.means_m[indices],
                    gs.opacity_cpu[indices] * weights,
                    source_objects[oid].rotation,
                )
            row.update(
                native_gaussians=len(indices),
                observed_obb=obb,
                object_family=dict(
                    member_ids=families[oid],
                    policy="reviewed_identity_only_original_memberships",
                    family_review=describe_file(args.families),
                ),
            )
            row["candidate_labels"] = sorted({label for member in families[oid]
                                               for label in source_rows[member]["candidate_labels"]})
            row["independent_timestamps"] = len({geometry_nodes[n]["timestamp"]
                                                  for member in families[oid]
                                                  for n in geometry_groups[member]["members"]})
            row["native_independent_timestamps"] = len({run.frame(o.image_id).physical_timestamp
                                                         for member in families[oid]
                                                         for o in source_objects[member].observations})
            row["alternative_scope"] = None
        objects.append(row)
    result = deepcopy(catalog)
    result.update(
        schema="farm.quality-object-assembly.v1",
        objects=objects,
        native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
        source_catalog=describe_file(args.catalog),
        part_records_preserved_in=describe_file(args.catalog),
        source_native_input=native["input"],
        native_bank_stage="identity_only_scope_assembly",
        native_bank_source=describe_file(bank_path),
        source_native_output=result.pop("native_output"),
        status="DEVELOPMENT_IDENTITY_ONLY_ASSEMBLY",
        source_memberships_preserved_exactly=True,
        physical_ownership_assigned=False,
        release_eligible=False,
    )
    result["scope_relations"] = remap_scope_relations(
        catalog.get("scope_relations", []), canonical
    )
    # Preserve unrelated records verbatim, including their geometry and quality.
    changed = {r["object_id"] for r in objects if r["object_id"] in families}
    updated = refresh_object_quality(
        [deepcopy(r) for r in objects], result["scope_relations"]
    )
    updates = {r["object_id"]: r for r in updated}
    result["objects"] = [
        updates[r["object_id"]] if r["object_id"] in changed else r for r in objects
    ]
    write_json(args.output / "catalog.json", result)
    report = dict(
        schema="farm.scope-assembly-run.v1",
        mode="preserve_memberships",
        source_catalog=describe_file(args.catalog),
        family_review=describe_file(args.families),
        source_bank=descriptor,
        source_native_input=native["input"],
        assembly_code=describe_file(Path(__file__)),
        families=families,
        family_selection=selection_audit,
        bank=describe_file(bank_path),
        catalog=describe_file(args.output / "catalog.json"),
        source_gaussian_count=catalog["source_gaussian_count"],
        before_objects=len(catalog["objects"]),
        after_objects=len(objects),
        owned_gaussians_before=len(original["indices"]),
        owned_gaussians_after=len(merged["indices"]),
        source_memberships_preserved_exactly=True,
        confidence_preserved_exactly=True,
        timestamp_support_preserved_exactly=True,
        native_evidence_remeasured=False,
        connected_growth_rerun=False,
        unrelated_records_unchanged=True,
        total_seconds=time.monotonic() - started,
        closed_test_opened=False,
        release_eligible=False,
    )
    write_json(args.output / "manifest.json", report)
    print(
        json.dumps(
            dict(
                families=families,
                mode="preserve_memberships",
                before=report["before_objects"],
                after=report["after_objects"],
                seconds=report["total_seconds"],
            )
        ),
        flush=True,
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "families", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--preserve-memberships",
        action="store_true",
        help="Correct reviewed identity only; preserve every original owned Gaussian and confidence",
    )
    parser.add_argument("--evidence-cache", type=Path,
                        help="manifest from a prior source/config-bound assembly run")
    parser.add_argument("--identity-review", type=Path,
                        help="optional immutable same-object review bound to --families")
    parser.add_argument("--remeasure-whole-object", action="store_true",
                        help="Experiment: rerender per-view family mask unions with unchanged native gates")
    parser.add_argument("--incomplete-family-views-unknown", action="store_true",
                        help="With remeasurement: absent family masks cannot cast whole-object background votes")
    parser.add_argument("--missing-member-negative-exemption", action="store_true",
                        help="Experiment: retain background except points supported only by absent family members")
    args = parser.parse_args(argv)
    if args.preserve_memberships and (
        args.identity_review
        or args.evidence_cache
        or args.remeasure_whole_object
        or args.incomplete_family_views_unknown
        or args.missing_member_negative_exemption
    ):
        raise ValueError(
            "membership-preserving assembly cannot combine legacy identity review, remeasure, grow, or reuse evidence pooling"
        )
    if args.missing_member_negative_exemption and (not args.remeasure_whole_object or args.incomplete_family_views_unknown):
        raise ValueError("local negative policy requires remeasurement without whole-view suppression")
    if args.incomplete_family_views_unknown and not args.remeasure_whole_object:
        raise ValueError("incomplete-family policy requires whole-object remeasurement")
    if args.output.exists():
        raise ValueError("new output directory required")
    started = time.monotonic()
    stage_started = started
    stage_seconds = {}

    def finish_stage(name, **details):
        nonlocal stage_started
        now = time.monotonic()
        stage_seconds[name] = now - stage_started
        print(json.dumps(dict(stage=name, stage_seconds=stage_seconds[name],
                              elapsed_seconds=now - started, **details)), flush=True)
        stage_started = now

    print(json.dumps(dict(stage="scope_assembly_started", evidence_cache=bool(args.evidence_cache))), flush=True)
    catalog = json.loads(args.catalog.read_text())
    if catalog.get("schema") != "farm.quality-scene-catalog.v1":
        raise ValueError("unassembled native scene catalog required")
    review = json.loads(args.families.read_text())
    if review.get("review_protocol") == "farm.cross-view-scope-review.v1":
        from farm_runtime.quality.crossview_scope import validate_review

        validate_review(review)
    if review.get("closed_test_opened") is not False:
        raise ValueError("development-only family review required")
    if review["source_catalog"]["sha256"] != describe_file(args.catalog)["sha256"]:
        raise ValueError("family review belongs to a different catalog")
    checked_file(review["source_catalog"])
    native_path = checked_file(catalog["native_output"])
    native = json.loads(native_path.read_text())
    from farm_runtime.quality.native_observations import load_prepared
    from farm_runtime.quality.contributor_recovery import recover_contributor_candidates
    from tools.farm_shaper_bridge.common import open_graphdeco_ply
    from farm_runtime.native_object_geometry import fit_native_obb

    run, split, inputs = load_prepared(checked_file(native["input"]))
    config, _ = lift.load_config(checked_file(native["config"]))
    objects = {o.object_id: o for o in run.objects}
    identity_application = None
    if args.identity_review:
        review, identity_application = load_reviewed_same_object_edges(
            args.families, args.identity_review, objects)
    families, selection_audit = select_families(review, objects)
    finish_stage("prepare_inputs", objects=len(objects), families=len(families))
    if args.preserve_memberships:
        return preserve_catalog_memberships(
            args, catalog, review, run, native, families, selection_audit
        )
    source_ply = checked_file(catalog["source_ply"])
    gs = lift.load_gaussians(open_graphdeco_ply(source_ply), run.meters_per_scene_unit)
    finish_stage("load_gaussians", gaussian_count=gs.count)
    args.output.mkdir(parents=True)
    identity_provenance = {}
    if identity_application is not None:
        application_path = args.output / "identity_application.json"
        write_json(application_path, identity_application)
        identity_provenance = dict(
            identity_review=identity_application["identity_review"],
            identity_application=describe_file(application_path))
    source = dict(catalog=describe_file(args.catalog), native_input=native["input"],
                  native_config=native["config"], source_ply=catalog["source_ply"],
                  measurement_code={name: describe_file(Path(lift.__file__).parent / name)["sha256"]
                                    for name in ("gaussian_lift.py", "lift_candidates.py", "common.py")},
                  recovery_code=describe_file(Path(__file__).with_name("contributor_recovery.py"))["sha256"])
    if args.evidence_cache:
        cache = json.loads(args.evidence_cache.read_text())
        if cache["sources"] != source:
            raise ValueError("cached evidence source/config changed")
        evidence = load_evidence_cache(checked_file(cache["cache"]), objects)
    else:
        evidence, _ = lift.build_candidates(run, gs, split, config)
        lift.accumulate_build_evidence(gs, run, split, evidence, config)
        _, _, _, rows, _, _ = lift.make_claims(evidence, gs.count, config)
        if config["candidate"].get("rendered_recovery_budget", 0):
            recover_contributor_candidates(run, gs, split, evidence, config, rows)
    finish_stage("load_or_measure_evidence", cached=bool(args.evidence_cache))
    old, old_rows, old_audit = resolve(evidence, gs, config)
    source_bank = dict(catalog["native_mask_bank"])
    source_bank["path"] = str(args.catalog.parent / source_bank["path"])
    with np.load(checked_file(source_bank), allow_pickle=False) as z:
        saved = members_from_bank(z)
        saved_arrays = {key: z[key].copy() for key in z.files}
    before = members_from_bank(old)
    if set(saved) != set(before) or any(not np.array_equal(saved[g], before[g]) for g in saved):
        raise ValueError("native baseline replay differs; family experiment cannot proceed")
    for key in ("object_ids", "indptr", "indices", "timestamp_support"):
        if not np.array_equal(saved_arrays[key], old[key]):
            raise ValueError(f"native baseline replay differs for {key}")
    confidence_error = float(np.max(np.abs(saved_arrays["confidence"]-old["confidence"]), initial=0))
    if not np.allclose(saved_arrays["confidence"], old["confidence"], rtol=1e-5, atol=1e-7):
        raise ValueError("native baseline confidence replay differs")
    finish_stage("replay_baseline", masks=len(before), confidence_max_abs_error=confidence_error)
    cache_path = args.output / "evidence_cache.npz"
    if args.evidence_cache:
        cache_record = cache["cache"]
    else:
        cache_evidence(cache_path, evidence)
        cache_record = describe_file(cache_path)
    write_json(args.output / "evidence_cache.json", dict(sources=source, cache=cache_record))
    finish_stage("persist_evidence_cache")
    timestamp_sets = {g: {run.frame(o.image_id).physical_timestamp for o in obj.observations}
                      & set(split["build_timestamps"]) for g, obj in objects.items()}
    assembled, pool_audit = collapse_family_evidence(evidence, families, config, timestamp_sets)
    whole_measurement = None
    if args.remeasure_whole_object and families:
        assembled, whole_measurement = remeasure_whole_object_evidence(
            run, split, assembled, families, gs, config,
            incomplete_views_unknown=args.incomplete_family_views_unknown,
            missing_member_negatives=args.missing_member_negative_exemption, source_evidence=evidence)
        measurement_path = args.output / "whole_object_evidence.json"
        write_json(measurement_path, whole_measurement)
        whole_measurement = describe_file(measurement_path)
        finish_stage("remeasure_whole_object_votes", families=len(families))
    bank, rows, resolved_audit = resolve(assembled, gs, config)
    finish_stage("assemble_ownership", families=len(families), masks=len(bank["object_ids"]))
    bank_path = args.output / "object_masks.npz"
    np.savez_compressed(bank_path, **bank)
    after = members_from_bank(bank)
    by_id = {o["object_id"]: o for o in catalog["objects"]}
    decision_by_parent = {r["parent_id"]: r for r in review["decisions"]}
    selected_objects = []
    positions = {int(g): i for i, g in enumerate(bank["object_ids"])}
    for g in sorted(assembled):
        row = dict(by_id[g])
        indices = after.get(g, np.array([], np.int64))
        obb = None
        if len(indices):
            j = positions[g];weights = bank["confidence"][bank["indptr"][j]:bank["indptr"][j+1]]
            obb = fit_native_obb(gs.means_m[indices], gs.opacity_cpu[indices]*weights, objects[g].rotation)
        row.update(native_gaussians=len(indices), observed_obb=obb)
        if g in families:
            decision = decision_by_parent[g]
            row.update(object_family=dict(member_ids=families[g], policy="reviewed_whole_object_scopes",
                                          same_object_partial_scope_ids=decision.get("same_object_partial_scope_ids", []),
                                          family_review=describe_file(args.families)),
                       prior_label=row.get("label"), prior_caption=row.get("caption"),
                       label=decision.get("label") or row.get("label"),
                       caption=decision.get("caption") or row.get("caption"),
                       semantic_status="unverified_whole_object_proposal")
            if identity_application is not None:
                applied = [edge for edge in identity_application["applied_same_object_scope_edges"]
                           if {edge["whole_scope_id"], edge["partial_scope_id"]} <= set(families[g])]
                if applied:
                    row["object_family"].update(
                        **identity_provenance, applied_same_object_scope_edges=applied)
        # Previous alternative banks and their OBBs have different competitors.
        row["alternative_scope"] = None
        selected_objects.append(row)
    result = dict(catalog, schema="farm.quality-object-assembly.v1",
                  objects=selected_objects,
                  native_mask_bank=dict(describe_file(bank_path), path=bank_path.name),
                  source_catalog=describe_file(args.catalog),
                  family_review=describe_file(args.families),
                  object_families=[dict(parent_id=p,member_ids=m) for p,m in sorted(families.items())],
                  part_records_preserved_in=describe_file(args.catalog),
                  primary_bank_exclusive=True, physical_ownership_assigned=False,
                  closed_test_opened=False, release_eligible=False)
    result.update(identity_provenance)
    if whole_measurement is not None:
        result["whole_object_evidence"] = whole_measurement
    result["source_native_output"] = result.pop("native_output")
    result["native_bank_stage"] = "scope_assembly"
    result["native_bank_source"] = describe_file(bank_path)
    result["source_native_input"] = native["input"]
    canonical = {g: p for p, members in families.items() for g in members}
    result["scope_relations"] = remap_scope_relations(catalog.get("scope_relations", []), canonical)
    refresh_object_quality(selected_objects, result["scope_relations"])
    result["alternative_banks_may_overlap"] = False
    for key in ("deferred_native_group_ids", "unconfirmed_single_timestamp_group_ids",
                "deferred_appearance_group_ids", "deferred_scope_alternative_ids"):
        result.pop(key, None)
    result["status"] = "DEVELOPMENT_WHOLE_OBJECT_ASSEMBLY"
    member_flat = {g for members in families.values() for g in members}
    changes = []
    for g in sorted(assembled):
        baseline = np.unique(np.concatenate([before.get(m,np.array([],np.int64)) for m in families.get(g,[g])]))
        current = after.get(g,np.array([],np.int64))
        changes.append(dict(object_id=g,member_ids=families.get(g,[g]),
                            before_union_gaussians=len(baseline),after_gaussians=len(current),
                            added=int(len(np.setdiff1d(current,baseline))),
                            removed=int(len(np.setdiff1d(baseline,current)))))
    write_json(args.output / "catalog.json", result)
    finish_stage("export_catalog", objects=len(selected_objects))
    write_json(args.output / "manifest.json", dict(
        schema="farm.scope-assembly-run.v1", sources=source, family_review=describe_file(args.families),
        assembly_code=describe_file(Path(__file__)),
        **identity_provenance,
        catalog=describe_file(args.output / "catalog.json"), bank=describe_file(bank_path),
        families=families, family_selection=selection_audit, pooling=pool_audit,
        whole_object_evidence=whole_measurement,
        baseline_replay_exact=True, baseline_confidence_max_abs_error=confidence_error, baseline_object_rows=old_rows,
        baseline_audit=old_audit, object_rows=rows, assembled_audit=resolved_audit,
        changes=changes, stage_seconds=stage_seconds, original_candidates=len(catalog["objects"]),
        assembled_candidates=len(selected_objects),
        source_gaussian_count=gs.count,
        nonempty_before=len(before),nonempty_after=len(after),
        unchanged_unrelated=sum(c["added"]==0 and c["removed"]==0 for c in changes if c["object_id"] not in member_flat),
        unrelated_total=sum(c["object_id"] not in member_flat for c in changes),
        total_seconds=time.monotonic()-started, closed_test_opened=False, release_eligible=False))
    print(json.dumps(dict(families=families,candidates=len(selected_objects),nonempty=len(after),
                          seconds=time.monotonic()-started)),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
