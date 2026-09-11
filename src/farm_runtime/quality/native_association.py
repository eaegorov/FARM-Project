"""Experimental view consensus on immutable original Gaussian identities.

A common mask is evidence only when its own visible surface also agrees with
at least one source view. Missing and undersampled detections are unknown.
Existing instance components and every cannot-link remain authoritative.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scene_roles import SURFACE_LABELS
from farm_runtime.quality_baseline import describe_file, write_json


@dataclass(frozen=True)
class ConsensusPolicy:
    mask_agreement: float = 0.8
    minimum_visible_fraction: float = 0.15
    minimum_visible_gaussians: int = 20
    minimum_other_timestamps: int = 2
    minimum_consensus: float = 0.8
    minimum_anchor_timestamps: int = 2

    def __post_init__(self):
        for value in (
            self.mask_agreement,
            self.minimum_visible_fraction,
            self.minimum_consensus,
        ):
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError("consensus fractions must be finite and in (0,1]")
        for value in (
            self.minimum_visible_gaussians,
            self.minimum_other_timestamps,
            self.minimum_anchor_timestamps,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("positive integer evidence budgets required")


def witness_scope_consistency(
    nodes, shared, visible, counts, nodefi, frame_times, policy
):
    """Require positive cross-view evidence before a mask may witness a new union.

    Missing detections are unknown. A significant but incomplete match is a
    disagreement about scope. A physical capture time contributes at most one
    vote, and the mask's own capture time is never a confirmation. This gate
    never deletes an observation or splits an existing object.
    """
    context = np.array(
        [
            bool(node["labels"])
            and {label.strip().casefold() for label in node["labels"]} <= SURFACE_LABELS
            for node in nodes
        ]
    )
    usable = (counts >= policy.minimum_visible_gaussians) & ~context
    known = (visible >= policy.minimum_visible_gaussians) & (
        visible >= policy.minimum_visible_fraction * counts[:, None]
    )
    agrees = np.zeros_like(known)
    detected = np.zeros_like(known)
    for f in range(len(frame_times)):
        # A target mask can explain enough of this source even if its own
        # eroded core is small. Source evidence, not target core size, sets
        # the minimum here (important for thin and distant objects).
        targets = (nodefi == f) & ~context
        if not targets.any():
            continue
        maximum = shared[:, targets].max(axis=1)
        detected[:, f] = (
            known[:, f]
            & (maximum >= policy.minimum_visible_gaussians)
            & (maximum >= policy.minimum_visible_fraction * visible[:, f])
        )
        agrees[:, f] = detected[:, f] & (
            maximum >= policy.mask_agreement * visible[:, f]
        )
    times = sorted(set(frame_times))
    columns = {
        t: [f for f, value in enumerate(frame_times) if value == t] for t in times
    }
    reliable = np.zeros(len(nodes), dtype=bool)
    audit = []
    for i, node in enumerate(nodes):
        positive, disagree = [], []
        for t, cols in columns.items():
            if t == node["timestamp"]:
                continue
            if agrees[i, cols].any():
                positive.append(t)
            elif detected[i, cols].any():
                disagree.append(t)
        reliable[i] = (
            usable[i]
            and len(positive) >= policy.minimum_other_timestamps
            and len(positive) > len(disagree)
        )
        audit.append(
            dict(
                node=i,
                agreeing_timestamps=positive,
                disagreeing_timestamps=disagree,
                reliable=bool(reliable[i]),
            )
        )
    return reliable, audit


def associate(
    geometry,
    evidence,
    shared,
    visible,
    counts,
    frame_names,
    policy=ConsensusPolicy(),
    *,
    witness_audit=None,
):
    """Pure association; no catalog labels, annotations or final ownership used."""
    nodes, groups = geometry["nodes"], geometry["groups"]
    if [n["id"] for n in nodes] != list(range(len(nodes))):
        raise ValueError("contiguous observation IDs required")
    if [g["id"] for g in groups] != list(range(len(groups))):
        raise ValueError("contiguous source group IDs required")
    names = list(frame_names)
    if len(names) != len(set(names)) or set(names) != {n["frame"] for n in nodes}:
        raise ValueError("exact observation camera set required")
    n, nf = len(nodes), len(names)
    shared, visible, counts = map(np.asarray, (shared, visible, counts))
    if shared.shape != (n, n) or visible.shape != (n, nf) or counts.shape != (n,):
        raise ValueError("native anchor matrix dimensions differ")
    if any(
        not np.isfinite(a).all() or (a < 0).any() or not np.equal(a, np.floor(a)).all()
        for a in (shared, visible, counts)
    ):
        raise ValueError("finite nonnegative Gaussian counts required")
    fi = {name: i for i, name in enumerate(names)}
    nodefi = np.array([fi[row["frame"]] for row in nodes])
    if not np.array_equal(shared.diagonal(), counts) or not np.array_equal(
        visible[np.arange(n), nodefi], counts
    ):
        raise ValueError("observation self-identity is inconsistent")
    if (visible > counts[:, None]).any() or (shared > visible[:, nodefi]).any():
        raise ValueError("shared identities exceed visible source identities")
    owner = {i: g["id"] for g in groups for i in g["members"]}
    if (
        len(owner) != n
        or sum(len(g["members"]) for g in groups) != n
        or set(owner) != set(range(n))
    ):
        raise ValueError("source groups must partition all observations")
    node_times = [row["timestamp"] for row in nodes]
    for g in groups:
        if g["independent_timestamps"] != len({node_times[i] for i in g["members"]}):
            raise ValueError("physical timestamp count changed")
    time_for_frame = {}
    for node in nodes:
        if (
            node["frame"] in time_for_frame
            and time_for_frame[node["frame"]] != node["timestamp"]
        ):
            raise ValueError("one camera image cannot have two timestamps")
        time_for_frame[node["frame"]] = node["timestamp"]
    frame_times = [time_for_frame[name] for name in names]
    context_nodes = np.array(
        [
            bool(row["labels"])
            and {s.strip().casefold() for s in row["labels"]} <= SURFACE_LABELS
            for row in nodes
        ]
    )
    context_groups = {
        g["id"] for g in groups if all(context_nodes[i] for i in g["members"])
    }
    strong = {
        g["id"]
        for g in groups
        if g["independent_timestamps"] >= policy.minimum_anchor_timestamps
    }
    known = (visible >= policy.minimum_visible_gaussians) & (
        visible >= policy.minimum_visible_fraction * counts[:, None]
    )
    contained = known[:, nodefi] & (
        shared >= policy.mask_agreement * visible[:, nodefi]
    )
    scope_reliable, scope_audit = witness_scope_consistency(
        nodes, shared, visible, counts, nodefi, frame_times, policy
    )
    if witness_audit is not None:
        witness_audit.extend(scope_audit)
    observable = (counts >= policy.minimum_visible_gaussians) & ~context_nodes
    reliable = observable & scope_reliable
    # Rejecting a positive witness must not erase an observation from the
    # denominator and thereby turn an unsupported pair into an accepted one.
    observed = np.stack(
        [contained[:, (nodefi == f) & observable].any(axis=1) for f in range(nf)],
        axis=1,
    )
    blocked = defaultdict(set)
    for i, j in evidence["cannot_link_pairs"]:
        if i not in owner or j not in owner or owner[i] == owner[j]:
            raise ValueError("invalid or pre-existing violated cannot-link")
        blocked[owner[i]].add(owner[j])
        blocked[owner[j]].add(owner[i])
    choices = []
    for row in evidence["candidate_pairs"]:
        i, j = row["a"], row["b"]
        a, b = owner[i], owner[j]
        if (
            a == b
            or row["decision"] != "unknown"
            or b in blocked[a]
            or a in context_groups
            or b in context_groups
            or not ({a, b} & strong)
        ):
            continue
        if not (contained[i, j] and contained[j, i]):
            continue
        excluded = {node_times[i], node_times[j]}
        common = sorted(
            {
                frame_times[f]
                for f in np.flatnonzero(observed[i] & observed[j])
                if frame_times[f] not in excluded
            }
        )
        supported = (
            contained[i] & contained[j] & reliable & (contained[:, i] | contained[:, j])
        )
        witnesses = [
            int(k) for k in np.flatnonzero(supported) if node_times[k] not in excluded
        ]
        times = sorted({node_times[k] for k in witnesses})
        rate = len(times) / max(1, len(common))
        if not set(times) <= set(common):
            raise AssertionError("support cannot exceed observed physical times")
        if (
            len(times) < policy.minimum_other_timestamps
            or rate < policy.minimum_consensus
        ):
            continue
        directions = [
            float(shared[x, y] / visible[x, nodefi[y]]) for x, y in ((i, j), (j, i))
        ]
        choices.append(
            dict(
                a=i,
                b=j,
                old_groups=[a, b],
                witness_nodes=witnesses,
                support_timestamps=times,
                observer_timestamps=common,
                consensus=rate,
                direct_agreement=directions,
                score=min(directions) * rate,
            )
        )
    parent = list(range(len(groups)))
    members = {g["id"]: {g["id"]} for g in groups}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    decisions = []
    for choice in sorted(
        choices,
        key=lambda r: (-len(r["support_timestamps"]), -r["score"], r["a"], r["b"]),
    ):
        a, b = map(root, choice["old_groups"])
        if a == b:
            decisions.append(dict(**choice, decision="already_connected"))
            continue
        if any(blocked[x] & members[b] for x in members[a]):
            decisions.append(dict(**choice, decision="blocked_transitively"))
            continue
        a, b = min(a, b), max(a, b)
        parent[b] = a
        members[a] |= members.pop(b)
        decisions.append(dict(**choice, decision="merged"))
    partitions = {}
    for i in range(n):
        partitions.setdefault(root(owner[i]), []).append(i)
    revised, aliases, new_owner = [], {}, {}
    for idx, part in enumerate(partitions.values()):
        times = sorted({node_times[i] for i in part})
        revised.append(
            dict(
                id=idx,
                members=part,
                timestamps=times,
                independent_timestamps=len(times),
                candidate_labels=sorted(
                    {label for i in part for label in nodes[i]["labels"]}
                ),
                status=(
                    "multiview_candidate"
                    if len(times) >= 2
                    else "single_timestamp_unconfirmed"
                ),
            )
        )
        for i in part:
            aliases[owner[i]] = idx
            new_owner[i] = idx
    if any(new_owner[i] == new_owner[j] for i, j in evidence["cannot_link_pairs"]):
        raise AssertionError("cannot-link violated by composition")
    for g in groups:
        if len({new_owner[i] for i in g["members"]}) != 1:
            raise AssertionError("previous component split")
        if g["id"] in context_groups and set(
            revised[aliases[g["id"]]]["members"]
        ) != set(g["members"]):
            raise AssertionError("context component changed")
    return revised, aliases, decisions


def run_cached(geometry_path, anchor_path, output, policy=ConsensusPolicy()):
    """Replay a source-bound per-observation cache, including a strict camera subset."""
    if output.exists():
        raise ValueError("new output directory required")
    started = time.monotonic()
    read = lambda p: json.loads(Path(p).read_text())
    geometry = read(geometry_path)
    anchor = read(anchor_path)
    if (
        geometry.get("test_opened") is not False
        or geometry.get("release_eligible") is not False
    ):
        raise ValueError("development-only geometry required")
    source = read(checked_file(anchor["source_geometry"]))
    for key in ("proposals", "transients", "frames", "prep_summary"):
        left, right = source["inputs"].get(key), geometry["inputs"].get(key)
        if left != right:
            raise ValueError("cached observation/camera input changed")
        if left is not None:
            checked_file(left)
    projection_path = checked_file(anchor["projection_evidence"])
    lookup = {(n["frame"], tuple(n["detection_indices"])): n for n in source["nodes"]}
    if len(lookup) != len(source["nodes"]):
        raise ValueError("duplicate source observation identity")
    selected = []
    for n in geometry["nodes"]:
        old = lookup.get((n["frame"], tuple(n["detection_indices"])))
        if old is None or any(
            n[k] != old[k] for k in ("timestamp", "mask_pixels", "labels")
        ):
            raise ValueError("source observation pixels or identity differ")
        selected.append(old["id"])
    # No hidden control-view aggregate enters the replay: every array is
    # independently per observation/camera and is subset BEFORE association.
    with (
        np.load(checked_file(source["surface_artifact"]), allow_pickle=False) as a,
        np.load(checked_file(geometry["surface_artifact"]), allow_pickle=False) as b,
    ):
        if not all(
            np.array_equal(a[f"node_{j:04d}"], b[f"node_{i:04d}"])
            for i, j in enumerate(selected)
        ):
            raise ValueError("frozen observation surfaces changed")
    names = sorted({n["frame"] for n in geometry["nodes"]})
    with np.load(projection_path, allow_pickle=False) as arrays:
        fi = {name: i for i, name in enumerate(arrays["frame_names"].tolist())}
        if not set(names) <= set(fi):
            raise ValueError("unseen camera in cached anchors")
        columns = [fi[name] for name in names]
        shared = arrays["shared"][np.ix_(selected, selected)]
        visible = arrays["visible_counts"][np.ix_(selected, columns)]
        counts = arrays["source_counts"][selected]
    evidence = read(checked_file(geometry["evidence_artifact"]))
    witness_audit = []
    groups, aliases, edges = associate(
        geometry,
        evidence,
        shared,
        visible,
        counts,
        names,
        policy,
        witness_audit=witness_audit,
    )
    output.mkdir(parents=True)
    proof = dict(
        protocol="farm.native-view-consensus.v3",
        witness_scope_audit=witness_audit,
        policy=asdict(policy),
        source_anchors=describe_file(anchor_path),
        source_projection=describe_file(projection_path),
        control_cameras_removed_before_consensus=True,
        edges=edges,
    )
    updated = dict(evidence, native_view_consensus=proof)
    node_owner = {n: g["id"] for g in groups for n in g["members"]}
    for row in updated["mutual_edges"]:
        row["component_merge_allowed"] = node_owner[row["a"]] == node_owner[row["b"]]
    write_json(output / "evidence.json", updated)
    revised = dict(
        geometry,
        groups=groups,
        sheets=[],
        evidence_artifact=describe_file(output / "evidence.json"),
        replayed_from=describe_file(geometry_path),
        native_view_consensus={k: v for k, v in proof.items() if k != "edges"},
        counters=dict(
            geometry["counters"],
            components=len(groups),
            multiview_components=sum(g["independent_timestamps"] >= 2 for g in groups),
        ),
        timing=dict(
            geometry["timing"], native_consensus_seconds=time.monotonic() - started
        ),
    )
    write_json(output / "manifest.json", revised)
    write_json(
        output / "comparison.json",
        dict(
            old_to_new=aliases,
            merged_groups=[
                dict(
                    new_id=g["id"],
                    old_ids=sorted(
                        {
                            old["id"]
                            for old in geometry["groups"]
                            if aliases[old["id"]] == g["id"]
                        }
                    ),
                    members=g["members"],
                )
                for g in groups
                if sum(aliases[old["id"]] == g["id"] for old in geometry["groups"]) > 1
            ],
            existing_groups_preserved=True,
            all_cannot_links_preserved=True,
            continuous_surface_groups_unchanged=True,
        ),
    )
    return revised


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "anchors", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    run_cached(args.geometry, args.anchors, args.output)


if __name__ == "__main__":
    main()
