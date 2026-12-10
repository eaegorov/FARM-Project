"""Strict multiview recovery proposals; never changes the native depth gate.

Version 5 requires complete observed-family candidate-domain coverage and applies the native strong-background veto across every raw member of
the same verified physical family and requires globally quarantined claims.
Policy fixed before evaluating cross-scene candidate quality. Caller supplies the unchanged
native candidate pool and the global union of raw-native/final owned rows.
Raw eligibility is scene-wide and precedes family conflicts, spatial anchors
and all per-object budgets; unpublished hypotheses remain competitors. Confidence is an evidence proxy, not a
calibrated probability or semantic approval.
"""

from dataclasses import asdict, dataclass
import re
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class StrictRecoveryPolicy:
    minimum_per_view_purity: float = 0.95
    minimum_per_view_visible_share: float = 0.95
    minimum_global_purity: float = 0.98
    minimum_distinct_timestamps: int = 2


POLICY = StrictRecoveryPolicy()


def _ids(values, name):
    raw = np.asarray(values)
    if (
        raw.ndim != 1
        or raw.dtype.kind not in "iu"
        or np.any(raw < 0)
        or np.any(raw > np.iinfo(np.int64).max)
    ):
        raise ValueError(f"{name} must be nonnegative integer source rows")
    result = raw.astype(np.int64, copy=False)
    if len(np.unique(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _float(values, shape, name, *, nonnegative=False):
    result = np.asarray(values, dtype=float)
    if (
        result.shape != shape
        or not np.isfinite(result).all()
        or (nonnegative and np.any(result < 0))
    ):
        raise ValueError(f"finite aligned {name} required")
    return result


def _boolean(values, shape, name):
    result = np.asarray(values)
    if result.shape != shape or result.dtype != np.bool_:
        raise ValueError(f"aligned boolean {name} required")
    return result


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def strict_raw_eligibility(
    trace, frames, config, protected_source_rows, *, policy=POLICY
):
    """Evaluate every native candidate without using anchors or any budget.

    Input requires source_rows/xyz_m/radius_m/opacity and raw per-view evidence.
    Baseline geometry is intentionally unnecessary, including unpublished cases.
    """
    ids = _ids(trace["source_rows"], "candidate rows")
    protected = _ids(protected_source_rows, "protected rows")
    n = len(ids)
    xyz = _float(trace["xyz_m"], (n, 3), "candidate positions")
    radius = _float(trace["radius_m"], (n,), "candidate radius", nonnegative=True)
    opacity = _float(trace["opacity"], (n,), "candidate opacity", nonnegative=True)
    if np.any(opacity > 1):
        raise ValueError("opacity must be at most one")
    if not isinstance(policy, StrictRecoveryPolicy):
        raise ValueError("explicit immutable recovery policy required")
    if (
        policy.minimum_distinct_timestamps < 2
        or not 0 < policy.minimum_per_view_purity <= 1
        or not 0 < policy.minimum_per_view_visible_share <= 1
        or not 0 < policy.minimum_global_purity <= 1
    ):
        raise ValueError("invalid strict recovery policy")
    cp, rp, bp, sp = (
        config["candidate"],
        config["refinement"],
        config["build"],
        config["split"],
    )
    maximum_radius = float(cp["maximum_radius_m"])
    minimum_opacity = float(cp["minimum_opacity"])
    minimum_positive = float(bp["minimum_positive_weight"])
    minimum_negative = float(bp["minimum_negative_weight"])
    background_purity = float(bp["minimum_per_timestamp_purity"])
    min_baseline = float(sp["build_minimum_baseline_m"])
    min_angle = float(sp["build_minimum_angular_span_degrees"])
    neighbors = int(rp["minimum_core_neighbors"])
    minimum_connection = float(rp["minimum_connection_radius_m"])
    maximum_connection = float(rp["maximum_connection_radius_m"])
    multiplier = float(rp["connection_radius_multiplier"])
    growth_ratio = float(rp["maximum_growth_ratio"])
    scalars = [
        maximum_radius,
        minimum_opacity,
        minimum_positive,
        minimum_negative,
        min_baseline,
        min_angle,
        minimum_connection,
        maximum_connection,
        multiplier,
        growth_ratio,
        background_purity,
    ]
    if (
        not np.isfinite(scalars).all()
        or maximum_radius <= 0
        or not 0 <= minimum_opacity <= 1
        or min(minimum_positive, minimum_negative) <= 0
        or min_baseline < 0
        or not 0 <= min_angle <= 180
        or neighbors < 2
        or minimum_connection <= 0
        or maximum_connection < minimum_connection
        or multiplier < 0
        or not 0 <= growth_ratio <= 1
        or not 0 < background_purity <= 1
    ):
        raise ValueError("invalid existing pipeline gates/budgets")
    if len({f["image_id"] for f in frames}) != len(frames):
        raise ValueError("unique frame image IDs required")
    frame_values = []
    frame_qualifying = []
    frame_bg = []
    frame_centers = []
    timestamps = []
    frame_audits = []
    for frame in frames:
        image = frame["image_id"]
        stamp = frame["timestamp"]
        if (
            type(image) is not int
            or image < 0
            or isinstance(stamp, bool)
            or not isinstance(stamp, (str, int))
            or not str(stamp)
        ):
            raise ValueError("explicit image ID and physical timestamp required")
        center = _float(frame["camera_center"], (3,), "camera center")
        v = _float(
            trace[f"view{image}_contributions"],
            (n, 3),
            "raw contributions",
            nonnegative=True,
        )
        inside = _boolean(
            trace[f"view{image}_mean_inside_raw"], (n,), "original mask inclusion"
        )
        gate = _boolean(trace[f"view{image}_depth_gate"], (n,), "original depth gate")
        p, negative, visible = v.T
        purity = _ratio(p, p + negative)
        share = _ratio(p, visible)
        strong = (
            (p >= minimum_positive)
            & (purity >= policy.minimum_per_view_purity)
            & (share >= policy.minimum_per_view_visible_share)
            & inside
        )
        strong_bg = (negative >= minimum_negative) & (
            _ratio(negative, p + negative) >= background_purity
        )
        frame_values.append(v)
        frame_qualifying.append(strong)
        frame_bg.append(strong_bg)
        frame_centers.append(center)
        timestamps.append(str(stamp))
        frame_audits.append(
            {
                "image_id": image,
                "physical_timestamp": str(stamp),
                "strong_positive_rows": int(strong.sum()),
                "strong_background_rows": int(strong_bg.sum()),
                "strong_positive_rows_rejected_by_old_depth_gate": int(
                    (strong & ~gate).sum()
                ),
            }
        )
    if frame_values:
        ts_values = []
        ts_support = []
        for stamp in sorted(set(timestamps)):
            positions = [i for i, s in enumerate(timestamps) if s == stamp]
            ts_values.append(np.maximum.reduce([frame_values[i] for i in positions]))
            ts_support.append(
                np.logical_or.reduce([frame_qualifying[i] for i in positions])
            )
        if len(ts_support) > np.iinfo(np.uint16).max:
            raise ValueError("timestamp support exceeds bank schema")
        aggregate = np.sum(ts_values, axis=0, dtype=float)
        support = np.sum(ts_support, axis=0, dtype=np.uint32)
        background = np.logical_or.reduce(frame_bg)
        global_purity = _ratio(aggregate[:, 0], aggregate[:, 0] + aggregate[:, 1])
    else:
        aggregate = np.zeros((n, 3))
        support = np.zeros(n, np.uint32)
        background = np.zeros(n, bool)
        global_purity = np.zeros(n)
    diverse = np.zeros(n, bool)
    for i in range(len(frames)):
        for j in range(i):
            if (
                timestamps[i] == timestamps[j]
                or np.linalg.norm(frame_centers[i] - frame_centers[j]) < min_baseline
            ):
                continue
            a = xyz - frame_centers[i]
            b = xyz - frame_centers[j]
            length = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            cosine = _ratio(np.sum(a * b, axis=1), length)
            angular = (length > 0) & (cosine <= np.cos(np.deg2rad(min_angle)))
            diverse |= frame_qualifying[i] & frame_qualifying[j] & angular
    checks = {
        "unknown_in_raw_native_and_final": ~np.isin(ids, protected),
        "minimum_opacity": opacity >= minimum_opacity,
        "actual_source_radius": radius <= maximum_radius,
        "strong_distinct_timestamps": support >= policy.minimum_distinct_timestamps,
        "no_strong_background_vote": ~background,
        "global_purity": global_purity >= policy.minimum_global_purity,
        "point_view_diversity": diverse,
    }
    eligible = np.ones(n, bool)
    sequential = []
    for name, gate in checks.items():
        before = int(eligible.sum())
        eligible &= gate
        sequential.append(
            {
                "gate": name,
                "before": before,
                "after": int(eligible.sum()),
                "rejected": before - int(eligible.sum()),
            }
        )
    positions = np.flatnonzero(eligible)
    positions = positions[np.argsort(ids[positions], kind="stable")]
    return {
        "eligible_source_rows": ids[positions].copy(),
        "strong_background_source_rows": np.sort(ids[background]).copy(),
        "xyz_m": xyz[positions].copy(),
        "radius_m": radius[positions].copy(),
        "confidence": global_purity[positions].astype(np.float32),
        "timestamp_support": support[positions].astype(np.uint16),
        "purity": global_purity[positions].copy(),
        "positive_weight": aggregate[positions, 0].copy(),
        "audit": {
            "schema": "farm.strict-recovery-raw-eligibility.v5",
            "policy": asdict(policy),
            "candidate_rows": n,
            "eligible_before_anchors_and_budgets": len(positions),
            "strong_background_rows": int(background.sum()),
            "frames": frame_audits,
            "gates": sequential,
            "strong_background_purity": background_purity,
            "minimum_positive_weight": minimum_positive,
            "minimum_negative_weight": minimum_negative,
            "minimum_camera_baseline": min_baseline,
            "minimum_point_view_angle_degrees": min_angle,
            "maximum_source_radius": maximum_radius,
        },
    }


PROOF_FIELDS = (
    "eligible_source_rows",
    "xyz_m",
    "radius_m",
    "confidence",
    "timestamp_support",
    "purity",
    "positive_weight",
    "raw_hypothesis",
)


def catalog_family_map(catalog):
    """Resolve native IDs only through explicit, matching geometry lineage."""
    namespace = catalog.get("object_id_namespace", {}).get("geometry", {}).get("sha256")
    if (
        not isinstance(namespace, str)
        or re.fullmatch("[a-f0-9]{64}", namespace) is None
    ):
        raise ValueError("SHA-bound geometry namespace required for family mapping")
    records, mapping = {}, {}
    for row in catalog["objects"]:
        owner = row["object_id"]
        if type(owner) is not int or owner < 0 or owner in records:
            raise ValueError("unique nonnegative catalog identities required")
        if type(row["native_gaussians"]) is not int or row["native_gaussians"] < 0:
            raise ValueError("nonnegative native count required")
        group = row.get("source_group", {})
        if not isinstance(group, dict):
            raise ValueError("explicit catalog source group required")
        primary = group.get("id")
        if (
            group.get("namespace_sha256") != namespace
            or type(primary) is not int
            or primary < 0
        ):
            raise ValueError(
                "catalog source group is not bound to this geometry namespace"
            )
        family = row.get("object_family")
        if family is not None and not isinstance(family, dict):
            raise ValueError("malformed object family lineage")
        members = family.get("member_ids") if isinstance(family, dict) else [primary]
        if (
            not isinstance(members, list)
            or not members
            or primary not in members
            or any(type(g) is not int or g < 0 for g in members)
            or len(set(members)) != len(members)
        ):
            raise ValueError(
                "explicit unique family members including source group required"
            )
        for raw_id in members:
            if raw_id in mapping and mapping[raw_id] != owner:
                raise ValueError(
                    "native hypothesis belongs to ambiguous catalog families"
                )
            mapping[raw_id] = owner
        records[owner] = row
    return mapping, records, namespace


def _merge_family_proofs(proofs):
    """Keep one strongest complete proof per source row; never pool weak views."""
    nonempty = [
        (raw_id, proof)
        for raw_id, proof in proofs
        if len(proof["eligible_source_rows"])
    ]
    if not nonempty:
        return {
            "eligible_source_rows": np.empty(0, np.int64),
            "xyz_m": np.empty((0, 3)),
            "radius_m": np.empty(0),
            "confidence": np.empty(0, np.float32),
            "timestamp_support": np.empty(0, np.uint16),
            "purity": np.empty(0),
            "positive_weight": np.empty(0),
            "raw_hypothesis": np.empty(0, np.int64),
        }
    data = {
        key: np.concatenate([proof[key] for _, proof in nonempty])
        for key in PROOF_FIELDS[:-1]
    }
    data["raw_hypothesis"] = np.concatenate(
        [
            np.full(len(proof["eligible_source_rows"]), raw_id, np.int64)
            for raw_id, proof in nonempty
        ]
    )
    rows = data["eligible_source_rows"]
    order = np.lexsort(
        (
            data["raw_hypothesis"],
            -data["positive_weight"],
            -data["purity"],
            -data["timestamp_support"].astype(np.int64),
            rows,
        )
    )
    ordered_rows = rows[order]
    repeated = ordered_rows[1:] == ordered_rows[:-1]
    for key in ("xyz_m", "radius_m"):
        values = data[key][order]
        if not np.array_equal(values[1:][repeated], values[:-1][repeated]):
            raise ValueError(
                "the same source row has inconsistent geometry across hypothesis traces"
            )
    keep = np.r_[True, ~repeated]
    chosen = order[keep]
    return {key: value[chosen].copy() for key, value in data.items()}


def _anchor_and_budget(proof, baseline, config, source_count, protected):
    rows = proof["eligible_source_rows"]
    base_rows = _ids(baseline["source_rows"], "canonical baseline source rows")
    count = len(base_rows)
    xyz = _float(baseline["xyz_m"], (count, 3), "canonical baseline positions")
    radius = _float(
        baseline["radius_m"], (count,), "canonical baseline radius", nonnegative=True
    )
    if not np.isin(base_rows, protected).all():
        raise ValueError("canonical baseline rows must remain globally protected")
    rp = config["refinement"]
    neighbors = int(rp["minimum_core_neighbors"])
    anchored = np.zeros(len(rows), bool)
    if len(rows) and count >= neighbors:
        distance, neighbor = cKDTree(xyz).query(
            proof["xyz_m"],
            k=neighbors,
            distance_upper_bound=float(rp["maximum_connection_radius_m"]),
            workers=1,
        )
        valid = neighbor < count
        safe = np.where(valid, neighbor, 0)
        limit = np.clip(
            float(rp["connection_radius_multiplier"])
            * (proof["radius_m"][:, None] + radius[safe]),
            float(rp["minimum_connection_radius_m"]),
            float(rp["maximum_connection_radius_m"]),
        )
        edges = valid & np.isfinite(distance) & (distance <= limit)
        anchored = np.count_nonzero(edges, axis=1) >= neighbors
    growth_capacity = int(np.floor(count * float(rp["maximum_growth_ratio"])))
    fraction = config["build"]["maximum_object_fraction"]
    if (
        type(source_count) is not int
        or source_count <= 0
        or not np.isfinite(fraction)
        or not 0 < fraction <= 1
    ):
        raise ValueError(
            "positive source count and valid existing maximum object fraction required"
        )
    total_limit = int(source_count * fraction)
    remaining = max(0, total_limit - count)
    capacity = min(growth_capacity, remaining)
    positions = np.flatnonzero(anchored)
    ranked = positions[
        np.lexsort(
            (
                rows[positions],
                -proof["positive_weight"][positions],
                -proof["purity"][positions],
                -proof["timestamp_support"][positions].astype(np.int64),
            )
        )
    ]
    chosen = ranked[:capacity]
    chosen = chosen[np.argsort(rows[chosen], kind="stable")]
    result = {key: value[chosen].copy() for key, value in proof.items()}
    result["source_rows"] = result.pop("eligible_source_rows")
    result["anchor_eligible_source_rows"] = rows[anchored].copy()
    result["audit"] = {
        "baseline_rows": count,
        "unconflicted_eligible_rows": len(rows),
        "anchor_eligible_rows": int(anchored.sum()),
        "growth_capacity": growth_capacity,
        "total_object_limit_rows": total_limit,
        "remaining_object_capacity": remaining,
        "baseline_already_over_object_limit": count > total_limit,
        "final_growth_capacity": capacity,
        "budget_rejected": max(0, len(positions) - capacity),
        "selected": len(chosen),
        "all_original_rows_and_attributes_preserved": True,
        "admission_route": "raw_multiview_contribution",
        "old_depth_gate_applied_to_additions": False,
        "baseline_depth_gate_unchanged": True,
        "confidence_semantics": "uncalibrated contribution purity proxy, not semantic approval",
    }
    return result


def select_scene_recovery(
    traces, frames, baselines, config, protected_source_rows, catalog
):
    """Scene-wide eligibility → physical-family conflicts → anchors/budgets.

    `traces` and `frames` contain ALL original native hypotheses, not just final
    targets. `baselines` is keyed by active canonical final object identity.
    The runner must independently verify complete hypothesis coverage against
    the original native-input manifest before calling this pure CPU function.
    """
    if set(traces) != set(frames):
        raise ValueError("trace and frame coverage must match for all hypotheses")
    if any(type(raw_id) is not int or raw_id < 0 for raw_id in traces):
        raise ValueError("explicit native hypothesis identities required")
    protected = _ids(protected_source_rows, "complete original quarantine")
    mapping, records, namespace = catalog_family_map(catalog)
    active = {oid for oid, row in records.items() if row["native_gaussians"] > 0}
    if set(baselines) != active:
        raise ValueError(
            "exact baseline geometry for every active canonical object required"
        )
    source_count = catalog["source_gaussian_count"]
    if type(source_count) is not int or source_count <= 0:
        raise ValueError("positive original Gaussian source count required")
    raw = {}
    by_family = {}
    family_candidate_domains = {}
    for raw_id in sorted(traces):
        trace = traces[raw_id]
        candidate_ids = _ids(trace["source_rows"], "native candidate source rows")
        if np.any(candidate_ids >= source_count):
            raise ValueError(
                "native candidate rows escape the catalog source namespace"
            )
        proof = strict_raw_eligibility(trace, frames[raw_id], config, protected)
        if np.any(proof["eligible_source_rows"] >= source_count):
            raise ValueError(
                "raw eligible source rows escape the catalog source namespace"
            )
        raw[raw_id] = proof
        family = (
            ("catalog", mapping[raw_id])
            if raw_id in mapping
            else ("unpublished", raw_id)
        )
        by_family.setdefault(family, []).append((raw_id, proof))
        if frames[raw_id]:
            family_candidate_domains.setdefault(family, []).append(candidate_ids.copy())
    families = {}
    family_background_rejected = {}
    family_coverage_rejected = {}
    for family, proofs in by_family.items():
        # One member's complete positive proof cannot override another member's
        # observed background. Apply the existing veto across the verified
        # physical family before different families compete or budgets run.
        background_rows = np.unique(
            np.concatenate(
                [proof["strong_background_source_rows"] for _, proof in proofs]
            )
        )
        merged = _merge_family_proofs(proofs)
        covered = np.ones(len(merged["eligible_source_rows"]), dtype=bool)
        for candidate_domain in family_candidate_domains.get(family, []):
            covered &= np.isin(merged["eligible_source_rows"], candidate_domain)
        family_coverage_rejected[family] = merged["eligible_source_rows"][~covered].copy()
        background_veto = covered & np.isin(merged["eligible_source_rows"], background_rows)
        family_background_rejected[family] = merged["eligible_source_rows"][background_veto].copy()
        keep = covered & ~background_veto
        families[family] = {key: value[keep].copy() for key, value in merged.items()}
    arrays = [proof["eligible_source_rows"] for proof in families.values()]
    all_rows = np.concatenate(arrays) if arrays else np.empty(0, np.int64)
    unique, counts = np.unique(all_rows, return_counts=True)
    conflicts = unique[counts > 1]
    inactive_arrays = [
        proof["eligible_source_rows"]
        for family, proof in families.items()
        if family[0] != "catalog" or family[1] not in active
    ]
    inactive_rows = (
        np.unique(np.concatenate(inactive_arrays))
        if inactive_arrays
        else np.empty(0, np.int64)
    )
    proposals = {}
    for owner in sorted(active):
        baseline = baselines[owner]
        if len(baseline["source_rows"]) != records[owner]["native_gaussians"]:
            raise ValueError("canonical baseline count differs from final catalog")
        before = families.get(("catalog", owner), _merge_family_proofs([]))
        keep = ~np.isin(before["eligible_source_rows"], conflicts)
        clean = {key: value[keep].copy() for key, value in before.items()}
        selected = _anchor_and_budget(clean, baseline, config, source_count, protected)
        selected["eligible_source_rows"] = before["eligible_source_rows"].copy()
        selected["unconflicted_source_rows"] = clean["eligible_source_rows"].copy()
        selected["audit"].update(
            {
                "raw_family_members": sorted(
                    g for g, f in mapping.items() if f == owner
                ),
                "raw_eligible_rows_before_global_conflicts": len(
                    before["eligible_source_rows"]
                ),
                "global_conflicts_rejected_before_budget": int((~keep).sum()),
                "one_best_complete_proof_per_source_row": True,
                "family_candidate_domain_coverage_rejected_source_rows": (
                    family_coverage_rejected.get(("catalog", owner), np.empty(0, np.int64)).tolist()
                ),
                "same_family_strong_background_vetoed_rows": len(
                    family_background_rejected.get(("catalog", owner), ())
                ),
                "same_family_strong_background_vetoed_source_rows": (
                    family_background_rejected.get(
                        ("catalog", owner), np.empty(0, np.int64)
                    ).tolist()
                ),
            }
        )
        proposals[owner] = selected
    selected_ids = (
        np.concatenate([p["source_rows"] for p in proposals.values()])
        if proposals
        else np.empty(0, np.int64)
    )
    if (
        len(np.unique(selected_ids)) != len(selected_ids)
        or np.isin(selected_ids, protected).any()
        or np.isin(selected_ids, conflicts).any()
    ):
        raise ValueError("new membership exclusivity/quarantine invariant failed")
    return {
        "proposals": proposals,
        "raw_eligibility": raw,
        "conflicting_source_rows": conflicts,
        "inactive_eligible_source_rows": inactive_rows,
        "audit": {
            "schema": "farm.strict-recovery-scene-selection.v5",
            "policy": asdict(POLICY),
            "geometry_namespace_sha256": namespace,
            "raw_hypotheses": len(traces),
            "active_canonical_objects": len(active),
            "eligible_physical_families": len(families),
            "all_eligible_before_budget": len(all_rows),
            "physical_family_conflicting_rows": len(conflicts),
            "family_candidate_domain_coverage_rejected_claims": sum(len(rows) for rows in family_coverage_rejected.values()),
            "same_family_strong_background_vetoed_claims": sum(
                len(rows) for rows in family_background_rejected.values()
            ),
            "negative_veto_scope": "all_captured_raw_members_of_verified_physical_family",
            "inactive_hypothesis_eligible_rows_quarantined": len(inactive_rows),
            "selected_rows": len(selected_ids),
            "all_original_owners_preserved": True,
            "weak_single_timestamp_views_pooled": False,
        },
    }
