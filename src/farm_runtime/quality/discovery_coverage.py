"""Select a bounded additional view batch using observed geometric coverage."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.surface_evidence import SurfaceInputs, rank_views
from farm_runtime.quality_baseline import describe_file, write_json


def retained_views(source, frames, previous_path):
    """Read compatible prior observations without inferring object identity."""
    previous = json.loads(previous_path.read_text())
    if previous.get("test_opened") is not False:
        raise ValueError("development-only retained plan required")
    variants_before = [
        v for v in previous["variants"] if v["name"] == "balanced_upright"
    ]
    if len(variants_before) != 1:
        raise ValueError("one retained view sequence required")
    retained = variants_before[0]["views"]
    old_frames = previous.get("registered_frames")
    if old_frames is None:
        parent = json.loads(checked_file(previous["source_plan"]).read_text())
        old_frames = parent["frames"]
    old_frame_rows = json.loads(checked_file(old_frames).read_text())["frames"]
    previous_frames = {f["source_image"]: f for f in old_frame_rows}
    for name in retained:
        if (
            name not in frames
            or name not in previous_frames
            or previous_frames[name]["T_world_cam"] != frames[name]["T_world_cam"]
        ):
            raise ValueError("retained registered camera pose changed")
        if any(
            previous_frames[name].get(key) != frames[name].get(key)
            for key in ("K", "depth_size")
        ):
            raise ValueError("retained registered camera calibration changed")
        if name not in source["sources"] or name not in previous["sources"]:
            raise ValueError("retained view missing from source pool")
        before, after = previous["sources"][name], source["sources"][name]
        for field in ("timestamp", "camera", "shape_hw", "camera_from_world_rotation"):
            if before[field] != after[field]:
                raise ValueError("retained camera/source identity changed")
        if any(
            before["source_image"][k] != after["source_image"][k]
            for k in ("sha256", "bytes")
        ):
            raise ValueError("retained source pixels changed")
    return retained


def camera_weights(frames, world_up):
    """Gravity prior and pole tags, invariant to sensor naming and quarter turns."""
    if world_up is None:
        return {}, set()
    up = np.asarray(world_up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("finite nonzero world-up required")
    up = up / np.linalg.norm(up)
    weights, poles = {}, set()
    for name, frame in frames.items():
        right, down, forward = up @ np.asarray(frame["T_world_cam"])[:3, :3]
        elevation = abs(forward)
        if elevation > .55:
            poles.add(name)
        roll = np.degrees(np.arctan2(right, down))
        residual = abs((roll + 45) % 90 - 45)
        weights[name] = (1.0 if elevation <= .45 else .5 if elevation <= .55 else .25)
        if residual > 25:
            weights[name] *= .5
    return weights, poles


def choose_views(
    visibility,
    group_timestamps,
    frame_timestamps,
    budget,
    *,
    target_timestamps=None,
    allow_sibling_views=False,
    retained=(),
    camera_prior=None,
    singleton_scores=None,
):
    """Maximize marginal best visible fraction, favoring weakly observed groups.

    This schedules segmentation, not foreground votes. A group's existing
    timestamp adds no confirmation. With sibling views enabled, different cameras
    from one capture may cover different groups; each group still gets at most
    one best visibility opportunity per physical timestamp.
    An optional target allows several independent confirmations of a weak group,
    maximizing the sum of its best required visibility fractions. These are
    predicted opportunities only; detections must still confirm the association.
    """
    if type(budget) is not int or not 1 <= budget <= 24:
        raise ValueError("view budget must be an integer from 1 to 24")
    if target_timestamps is not None and (
        type(target_timestamps) is not int or not 2 <= target_timestamps <= 4
    ):
        raise ValueError("target timestamps must be an integer in 2..4 or None")
    if any(not timestamps for timestamps in group_timestamps.values()):
        raise ValueError("every group requires an observed timestamp")
    retained = list(retained)
    if (
        len(retained) != len(set(retained))
        or not set(retained) <= frame_timestamps.keys()
    ):
        raise ValueError("unique known retained frames required")
    if len(retained) > budget:
        raise ValueError("view budget cannot discard retained observations")
    visibility = dict(visibility)
    for name in retained:
        visibility.setdefault(name, {})
    view_weights, poles = camera_prior or ({}, set())
    scores = singleton_scores or {}
    weights = {g: (1 + scores.get(g, 0.) if len(ts) == 1 else 1 / len(ts))
               for g, ts in group_timestamps.items()}
    candidates = {}
    for name, groups in visibility.items():
        timestamp = frame_timestamps[name]
        candidates[name] = {}
        for gid, fraction in groups.items():
            if (
                gid not in weights
                or not math.isfinite(fraction)
                or not 0 <= fraction <= 1
            ):
                raise ValueError("known groups and finite visibility in [0,1] required")
            if timestamp not in group_timestamps[gid]:
                candidates[name][gid] = fraction
    covered = dict.fromkeys(weights, 0.0)
    required = {g: max(1, target_timestamps - len(ts)) if target_timestamps else 1
                for g, ts in group_timestamps.items()}
    best = {g: {} for g in weights}

    def marginal(gid, fraction, timestamp):
        before = sorted(best[gid].values(), reverse=True)[: required[gid]]
        after = dict(best[gid])
        after[timestamp] = max(after.get(timestamp, 0.0), fraction)
        return max(
            0.0,
            sum(sorted(after.values(), reverse=True)[: required[gid]]) - sum(before),
        )

    selected, used_timestamps, selected_names = [], set(), set()
    for step in range(budget):
        gains = {
            name: view_weights.get(name, 1.) * sum(
                weights[g] * marginal(g, v, frame_timestamps[name])
                for g, v in groups.items()
            )
            for name, groups in candidates.items()
            if name not in selected_names
            and (name not in poles or len(selected_names & poles) < (step + 1) // 5)
            and (allow_sibling_views or frame_timestamps[name] not in used_timestamps)
        }
        if step < len(retained):
            name = retained[step]
        else:
            if not gains or max(gains.values()) <= 0:
                break
            name = max(gains, key=lambda n: (gains[n], n))
        groups = candidates[name]
        timestamp = frame_timestamps[name]
        selected.append(
            dict(
                name=name,
                timestamp=timestamp,
                marginal_score=gains.get(name, 0.0),
                **(
                    dict(selection_reason="retained_prior_observation")
                    if step < len(retained)
                    else {}
                ),
                visible_groups=len(groups),
                improved_group_ids=sorted(
                    g for g, v in groups.items() if marginal(g, v, timestamp) > 0
                ),
                visibility=groups,
            )
        )
        used_timestamps.add(timestamp)
        selected_names.add(name)
        for gid, value in groups.items():
            covered[gid] = max(covered[gid], value)
            best[gid][timestamp] = max(best[gid].get(timestamp, 0.0), value)
    return selected, covered


def explore_views(frames, observed, targeted, budget, *, allow_sibling_views=False, world_up=None):
    """Use unspent segmentation budget for new camera directions/positions.

    This supplies no visibility or foreground evidence. A new direction at an
    already observed timestamp may reveal new objects, but downstream timestamp
    aggregation still counts that physical capture only once.
    """
    maximum = 48 if world_up is not None else 24
    if type(budget) is not int or not 1 <= budget <= maximum or len(targeted) > budget:
        raise ValueError("view budget must be in 1..24 and contain targeted views")
    selected_names = {r["name"] for r in targeted}
    if len(selected_names) != len(targeted) or not selected_names <= frames.keys():
        raise ValueError("unique known targeted frames required")
    all_frames = {**observed, **frames}
    poses = {n: np.asarray(f["T_world_cam"], float) for n, f in all_frames.items()}
    if any(t.shape != (4, 4) or not np.isfinite(t).all() for t in poses.values()):
        raise ValueError("finite 4x4 camera transforms required")
    if not observed:
        raise ValueError("observed camera poses required for exploration")
    # Normalize distances by the existing scene trajectory, not physical units.
    centers = np.array([t[:3, 3] for t in poses.values()])
    radii = np.linalg.norm(centers - centers.mean(axis=0), axis=-1)
    positive = radii[radii > 1e-9]
    scale = float(2 * np.median(positive)) if len(positive) else 1.0
    directions = {}
    for name, t in poses.items():
        direction = t[:3, 2]
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            raise ValueError("nonzero camera viewing direction required")
        directions[name] = direction / norm
    weights, poles = camera_weights(all_frames, world_up)
    reference = set(observed) | selected_names
    used_timestamps = {str(frames[n]["frame_id"]) for n in selected_names}
    # Update nearest pose distances once per new reference, not once per pair
    # per iteration. Keep insertion order and the explicit name tie break.
    names = list(poses)
    axes = np.array([directions[n] for n in names])
    distances = np.full(len(names), np.inf)

    def update(name):
        delta = np.linalg.norm(centers - poses[name][:3, 3], axis=1) / scale
        angle = np.arccos(np.clip(axes @ directions[name], -1, 1)) / np.pi
        np.minimum(distances, delta + angle, out=distances)

    for name in sorted(reference):
        update(name)
    index = {n: i for i, n in enumerate(names)}
    extra = []
    while len(targeted) + len(extra) < budget:
        scores = {}
        for name, frame in frames.items():
            if name in reference or (
                not allow_sibling_views and str(frame["frame_id"]) in used_timestamps
            ):
                continue
            if name in poles and len(reference & poles) >= (len(reference) + 1) // 5:
                continue
            scores[name] = distances[index[name]] * weights.get(name, 1.)
        if not scores or max(scores.values()) <= 1e-9:
            break
        name = max(scores, key=lambda n: (scores[n], n))
        ts = str(frames[name]["frame_id"])
        extra.append(
            dict(
                name=name,
                timestamp=ts,
                marginal_score=0.0,
                visible_groups=0,
                improved_group_ids=[],
                visibility={},
                pose_novelty=float(scores[name]),
                selection_reason="unspent_budget_camera_exploration",
            )
        )
        update(name)
        reference.add(name)
        used_timestamps.add(ts)
    return extra


def progressive_views(frames, budget, *, retained=(), world_up=None):
    """Extend a deterministic camera prefix, retaining explicitly supplied views.

    Pose diversity chooses observations, never object identity or confidence.
    Unlike uniform resampling, requesting more views does not replace the prefix.
    Colocated repeated captures fill remaining slots in source order only after
    all distinct camera positions/directions have been covered.
    """
    maximum = 48 if world_up is not None else 24
    if type(budget) is not int or not 1 <= budget <= maximum:
        raise ValueError(f"view budget must be an integer from 1 to {maximum}")
    retained = list(retained)
    if len(retained) != len(set(retained)) or not set(retained) <= frames.keys():
        raise ValueError("unique retained views from the current source pool required")
    if len(retained) > budget:
        raise ValueError("view budget cannot discard retained observations")
    weights, poles = camera_weights(frames, world_up)
    if len(set(retained) & poles) > budget // 5:
        raise ValueError("retained views exceed pole quota")
    preferred = sorted((n for n in frames if n not in poles), key=lambda n: -weights.get(n, 1.))
    selected = retained or preferred[:1]
    if not selected or len(selected) == budget:
        return selected
    remaining = {n: f for n, f in frames.items() if n not in selected}
    observed = {n: frames[n] for n in selected}
    extra = explore_views(
        remaining, observed, [], budget - len(selected), allow_sibling_views=True, world_up=world_up
    )
    selected += [r["name"] for r in extra]
    selected += [n for n in preferred if n not in selected][: budget - len(selected)]
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--world-up", nargs=3, type=float)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--explore-uncovered", action="store_true")
    parser.add_argument(
        "--retained-plan",
        type=Path,
        help="Preserve compatible previous adaptive observations",
    )
    parser.add_argument(
        "--allow-sibling-views",
        action="store_true",
        help="Select useful cameras per capture without duplicating per-object confirmations",
    )
    parser.add_argument("--target-timestamps", type=int, choices=(2, 3, 4),
                        help="Schedule independent confirmation opportunities within the same view budget")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("new output required")
    choose_views({}, {}, {}, args.views, target_timestamps=args.target_timestamps)
    plan = json.loads(args.plan.read_text())
    if plan.get("test_opened") is not False:
        raise ValueError("development-only source plan required")
    inputs = SurfaceInputs(args.geometry)
    old_names = {f["source"] for f in inputs.geometry["frames"]}
    previous_names = (
        retained_views(plan, inputs.frames, args.retained_plan)
        if args.retained_plan
        else []
    )
    retained = [name for name in previous_names if name not in old_names]
    observed_frames = {n: f for n, f in inputs.frames.items() if n in old_names}
    # Preserve the original preparation as the camera/timestamp authority.
    inputs.frames = {
        name: frame
        for name, frame in inputs.frames.items()
        if name not in old_names and name in plan["sources"]
    }
    for name, frame in inputs.frames.items():
        source = plan["sources"][name]
        if source["timestamp"] != str(frame["frame_id"]) or not np.allclose(
            source["camera_from_world_rotation"],
            np.asarray(frame["T_world_cam"])[:3, :3].T,
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError("plan differs from registered timestamp/camera")
        checked_file(source["source_image"])
    started = time.monotonic()
    rows, by_view, group_timestamps = [], {}, {}
    scores = {}
    for group in inputs.geometry["groups"]:
        members, points, timestamps, _ = inputs.support(group)
        source_timestamps = set(timestamps)
        if len(source_timestamps) != group["independent_timestamps"]:
            raise ValueError("geometry group timestamp count mismatch")
        group_timestamps[group["id"]] = source_timestamps
        if args.world_up and len(source_timestamps) == 1:
            scores[group["id"]] = max(n.get("score", 0.) for n in members)
        candidates, _ = rank_views(
            points, np.ones(len(points), bool), source_timestamps, inputs, 1
        )
        rows.append(
            dict(
                group_id=group["id"],
                existing_timestamps=len(source_timestamps),
                candidate_labels=group["candidate_labels"],
                candidates=candidates,
            )
        )
        for candidate in candidates:
            by_view.setdefault(candidate["name"], {})[group["id"]] = candidate[
                "core_visible_fraction"
            ]
    selected, covered = choose_views(
        by_view,
        group_timestamps,
        {name: str(frame["frame_id"]) for name, frame in inputs.frames.items()},
        args.views,
        target_timestamps=args.target_timestamps,
        allow_sibling_views=args.allow_sibling_views,
        retained=retained, camera_prior=camera_weights(inputs.frames, args.world_up),
        singleton_scores=scores,
    )
    targeted_count = len(selected)
    if args.explore_uncovered:
        selected += explore_views(
            inputs.frames,
            observed_frames,
            selected,
            args.views,
            allow_sibling_views=args.allow_sibling_views, world_up=args.world_up,
        )
    names = [row["name"] for row in selected]
    adaptive = dict(plan)
    adaptive.update(
        schema="farm.adaptive-discovery-plan.v1",
        sources={n: plan["sources"][n] for n in names},
        variants=[dict(name="balanced_upright", views=names)],
        timestamps=sorted({r["timestamp"] for r in selected}),
        parent_plan=describe_file(args.plan),
        source_geometry=describe_file(args.geometry),
        selection=selected,
        purpose="Geometric visibility schedules new observations; segmentation and association still required.",
        test_opened=False,
    )
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", adaptive)
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.discovery-coverage.v1",
            source_geometry=describe_file(args.geometry),
            source_plan=describe_file(args.plan),
            adaptive_plan=describe_file(args.output / "plan.json"),
            retained_plan=(
                describe_file(args.retained_plan) if args.retained_plan else None
            ),
            retained_observations_already_in_initial=[
                n for n in previous_names if n in old_names
            ],
            retained_adaptive_observations=retained,
            group_candidates=rows,
            selected=selected,
            targeted_views=targeted_count,
            exploratory_views=len(selected) - targeted_count,
            existing_groups=len(covered),
            groups_with_predicted_additional_coverage=sum(
                v > 0 for v in covered.values()
            ),
            total_seconds=time.monotonic() - started,
            policy=dict(
                maximum_new_views=args.views,
                explore_uncovered=args.explore_uncovered,
                allow_sibling_views=args.allow_sibling_views,
                confirmation_unit="best opportunity per object and physical timestamp",
                exploration_supplies_object_evidence=False,
                group_weight="1 / original independent timestamps",
                coverage_objective=(
                    "sum of best required independent visibility fractions per group"
                    if args.target_timestamps
                    else "sum of marginal best visible fraction per group"
                ),
                **(
                    dict(
                        target_independent_timestamps=args.target_timestamps,
                        predicted_visibility_is_confirmation=False,
                    )
                    if args.target_timestamps
                    else {}
                ),
                candidate_gates="Existing rank_views: >=20 points and >=0.25 visible fraction",
                transient_handling="New images require person segmentation before supplying evidence.",
            ),
            status=(
                "additional_views_selected"
                if selected
                else (
                    "no_remaining_novel_views"
                    if args.explore_uncovered
                    else "no_remaining_covisible_views"
                )
            ),
            closed_test_opened=False,
            release_eligible=False,
        ),
    )
    print(
        json.dumps(
            dict(
                selected_views=len(selected),
                predicted_groups=sum(v > 0 for v in covered.values()),
            )
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
