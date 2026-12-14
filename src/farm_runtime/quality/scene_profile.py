"""Compose the measured quality stages on registered metric RGBD input.

GPU work stays in the configured inference runtimes. The existing FARM run
orchestrator owns execution, snapshots, timing and failure reporting.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality.scene_roles import POLICY as CONTEXT_POLICY
from farm_runtime.quality_baseline import describe_file, write_json


def read(path):
    return json.loads(Path(path).read_text())


def bounded_groups(geometry, budget, timestamp_counts=None):
    if type(budget) is not int or not 1 <= budget <= 128:
        raise ValueError("group budget must be in 1..128")
    if geometry.get("test_opened") is not False:
        raise ValueError("development geometry required")
    counts = (
        {g["id"]: g["independent_timestamps"] for g in geometry["groups"]}
        if timestamp_counts is None
        else timestamp_counts
    )
    groups = [g for g in geometry["groups"] if counts.get(g["id"], 0) >= 2]
    ordered = sorted(groups, key=lambda g: (-counts[g["id"]], g["id"]))
    return [g["id"] for g in ordered[:budget]], [g["id"] for g in ordered[budget:]]


def capture_partition(index, exclude_capture_ids):
    """Resolve exclusions using physical identity only; never inspect eval RGB."""
    if not isinstance(exclude_capture_ids, (list, tuple)) or any(
        not isinstance(value, str) or not value or value != value.strip()
        for value in exclude_capture_ids
    ):
        raise ValueError("capture IDs must be nonempty strings with preserved leading zeros")
    excluded = set(exclude_capture_ids)
    if not excluded:
        return dict(excluded_capture_ids=[], heldout_timestamps=[])
    times = {str(f["timestamp_ns"]) for f in index["frames"]
             if str(f["frame_id"]) in excluded}
    # All aliases/lenses/virtual views of the same physical time stay together.
    excluded |= {str(f["frame_id"]) for f in index["frames"]
                 if str(f["timestamp_ns"]) in times}
    return dict(excluded_capture_ids=sorted(excluded),
                heldout_timestamps=sorted(times, key=int))


def prepare_inputs(rgbd, output, exclude_capture_ids=()):
    index, prep = read(rgbd / "frames.json"), read(rgbd / "prep_summary.json")
    if (
        prep.get("status") != "complete"
        or index.get("depth_units") != "metres"
        or index.get("pose_translation_units") != "metres"
    ):
        raise ValueError("completed metric registered RGBD required")
    trusted = {
        n
        for g in index["camera_registration"]["groups"]
        if g["trusted"]
        for n in g["source_images"]
    }
    partition = capture_partition(index, exclude_capture_ids)
    excluded = set(partition["excluded_capture_ids"])
    sources = {}
    for frame in index["frames"]:
        name = frame["source_image"]
        if name not in trusted or str(frame["frame_id"]) in excluded:
            continue
        if name in sources:
            raise ValueError("unique registered source images required")
        path = Path(prep["inputs"]["image_root"]) / name
        with Image.open(path) as image:
            shape = [image.height, image.width]
        sources[name] = dict(
            name=name,
            timestamp=str(frame["frame_id"]),
            camera=frame["camera"],
            shape_hw=shape,
            source_image=describe_file(path),
            camera_from_world_rotation=np.asarray(frame["T_world_cam"])[
                :3, :3
            ].T.tolist(),
        )
    if len({r["timestamp"] for r in sources.values()}) < 2:
        raise ValueError("two trusted independent timestamps required")
    output.mkdir(parents=True)
    # Same physical-timestamp order as registration, interleaving sibling views.
    write_json(
        output / "plan.json",
        dict(
            schema="farm.quality-source-plan.v1",
            scene_id=index["scene_id"],
            sources=sources,
            variants=[dict(name="balanced_upright", views=list(sources))],
            timestamps=sorted({r["timestamp"] for r in sources.values()}),
            frames=describe_file(rgbd / "frames.json"),
            prep_summary=describe_file(rgbd / "prep_summary.json"),
            **(dict(capture_partition=partition) if excluded else {}),
            test_opened=False,
        ),
    )


def union_vocabulary(scene, core, output, *, maximum_terms=80, ensure_person=False,
                     vocabulary_profile="legacy"):
    document = read(scene)
    if document.get("reserved_test_opened") is not False:
        raise ValueError("development scene vocabulary required")
    terms = list(
        dict.fromkeys(
            x.strip().lower() for x in core.read_text().splitlines() if x.strip()
        )
    )
    if vocabulary_profile not in ("legacy", "v2"):
        raise ValueError("unknown vocabulary profile")
    structures = {s.strip().casefold() for s in document["categories"].get("structures", {})}

    def object_term(term):
        if vocabulary_profile == "legacy":
            return True
        from farm_runtime.quality.region_semantics import context_kind, is_building_surface_name
        if term.casefold() in structures or context_kind(term):
            return False
        return term not in {
            "floor", "wall", "ceiling", "ground", "roof", "road", "pavement", "asphalt",
            "driveway", "facade", "building", "alley", "avenue", "window", "door",
            "sky", "cloud", "clouds", "grass", "conifer", "pine", "battleship", "army tank", "badlands", "chalet", "baozi", "amethyst",
        } and not any(is_building_surface_name(term, surface) for surface in ("floor", "wall", "ceiling"))
    terms = [term for term in terms if object_term(term)]
    if type(maximum_terms) is not int or not 1 <= maximum_terms <= 2048:
        raise ValueError("vocabulary budget must be in 1..2048")
    if ensure_person and "person" not in terms:
        terms.append("person")
    if "person" not in terms or len(terms) > maximum_terms:
        raise ValueError("bounded core vocabulary must include person")
    counts = document["categories"]["objects"]
    extras = sorted(
        (x for x in counts if x not in terms and object_term(x)), key=lambda x: (-counts[x], x)
    )
    omitted = extras[maximum_terms - len(terms) :]
    terms = sorted(terms + extras[: maximum_terms - len(terms)])
    output.mkdir(parents=True)
    path = output / "vocabulary.txt"
    path.write_text("\n".join(terms) + "\n")
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.quality-vocabulary.v1",
            scene=describe_file(scene),
            core=describe_file(core),
            vocabulary=describe_file(path),
            omitted_scene_terms=omitted,
            terms=len(terms),
            maximum_terms=maximum_terms,
            **(dict(vocabulary_profile=vocabulary_profile,
                    omitted_context_terms=sorted(x for x in counts if not object_term(x)))
               if vocabulary_profile != "legacy" else {}),
            query_roles={
                term: sorted(
                    role
                    for role, values in document["categories"].items()
                    if term in values
                )
                for term in terms
            },
            query_roles_are_scene_hypotheses=True,
            test_opened=False,
            interpretation="Core categories are queries, never assertions of presence.",
        ),
    )


def merge_proposals(paths, output):
    documents = [read(p) for p in paths]
    if not documents or any(d.get("test_opened") is not False for d in documents):
        raise ValueError("development proposal batches required")
    for field in ("vocabulary", "model_config", "model_weights"):
        if len({d[field]["sha256"] for d in documents}) != 1:
            raise ValueError("proposal model/vocabulary differs across batches")
    rows, names = [], set()
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    for path, doc in zip(paths, documents):
        for original in doc["observations"]:
            if original["name"] in names:
                raise ValueError("proposal batches must have disjoint source images")
            if not any(q["prompt"] == "person" for q in original["queries"]):
                raise ValueError("every view needs an explicit person query")
            names.add(original["name"])
            checked_file(original["source_image"])
            source = checked_file(original["mask_artifact"])
            target = output / "masks" / source.name
            if target.exists():
                raise ValueError("mask artifact filename collision")
            shutil.copyfile(source, target)
            rows.append(dict(original, mask_artifact=describe_file(target)))
    combined = dict(
        documents[0],
        observations=rows,
        source_manifests=[describe_file(p) for p in paths],
        source_image_encoder_calls=len(rows),
        total_seconds=sum(d["total_seconds"] for d in documents),
        timing_semantics="Sum of recorded segmentation batches; includes their model loads.",
    )
    write_json(output / "manifest.json", combined)
    transients = copy.deepcopy(combined)
    for row in transients["observations"]:
        row["detections"] = [d for d in row["detections"] if d["label"] == "person"]
        row["queries"] = [q for q in row["queries"] if q["prompt"] == "person"]
    transients["role"] = "person-only exclusions"
    write_json(output / "transients.json", transients)


def union_proposals(primary, supplements, output, *, maximum_primary_iou=None):
    """Combine complementary detectors on identical pixels, without score fusion.

    Primary near-duplicate masks keep priority. Supplementary detector scores
    are never interpreted as calibrated probabilities against the primary model.
    Material connected expansions are preserved outside the main detections
    for later scope review. Extra pixels can be cargo or a neighboring object;
    connected extent alone does not authorize admission. The primary person
    queries remain the exclusion authority.
    """
    from farm_runtime.quality.proposal_geometry import read_masks, read_observations

    if maximum_primary_iou is not None and not 0 < maximum_primary_iou <= 1:
        raise ValueError("maximum primary IoU must be in (0,1]")
    from farm_runtime.proposal_geometry import mask_overlap
    from scipy.ndimage import label as connected_components

    expansion_policy = dict(
        minimum_primary_coverage=0.80,
        minimum_connected_new_fraction=0.15,
        minimum_supplement_to_primary_area_ratio=1.10,
        maximum_unanchored_component_fraction=0.05,
        component_connectivity=8,
        physical_identity_verified=False,
        admitted_to_main_detections=False,
    )

    paths = [primary, *supplements]
    if not supplements or len(set(paths)) != len(paths) or output.exists():
        raise ValueError(
            "distinct primary/supplement manifests and new output required"
        )
    documents, sources = [], []
    for path in paths:
        doc, rows = read_observations(path)
        documents.append(doc)
        sources.append({r["name"]: r for r in rows})
    base = sources[0]
    if any(set(rows) - set(base) for rows in sources[1:]):
        raise ValueError("supplement views must belong to primary observations")
    fields = ("timestamp", "source_image", "grid_shape_hw", "applied_quarter_turns")
    filenames = [Path(name).stem + ".npz" for name in base]
    if len(set(filenames)) != len(filenames):
        raise ValueError("ambiguous mask artifact basenames")
    for name, first in base.items():
        if not any(q["prompt"] == "person" for q in first["queries"]):
            raise ValueError("primary view needs an explicit person query")
        checked_file(first["source_image"])
        for source in sources:
            if name in source and any(source[name][k] != first[k] for k in fields):
                raise ValueError("proposal source identity/grid differs")
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    combined_rows, transient_rows, suppressed, admitted = [], [], [], []
    deferred = []
    for name, first in base.items():
        arrays, detections, people, frame_deferred = {}, [], [], []
        primary_masks = read_masks(first, primary.parent)
        for priority, (path, source) in enumerate(zip(paths, sources)):
            if name not in source:
                continue
            row = source[name]
            masks = read_masks(row, path.parent)  # Validate finite tiles/grids.
            with np.load(
                checked_file(row["mask_artifact"]), allow_pickle=False
            ) as archive:
                for index, detection in enumerate(row["detections"]):
                    if priority:
                        overlaps = [
                            (*mask_overlap(mask, masks[index]), i)
                            for i, mask in enumerate(primary_masks)
                            if first["detections"][i]["label"] != "person"
                        ]
                        best, primary_coverage, supplement_coverage, primary_index = max(
                            overlaps, key=lambda item: (item[0], item[3]),
                            default=(0.0, 0.0, 0.0, None),
                        )
                        primary_area = (
                            int(primary_masks[primary_index].sum())
                            if primary_index is not None else 0
                        )
                        supplement_area = int(masks[index].sum())
                        evidence = dict(
                            name=name,
                            source_priority=priority,
                            source_detection_index=index,
                            primary_detection_index=primary_index,
                            primary_iou=best,
                            primary_pixels=primary_area,
                            supplement_pixels=supplement_area,
                            primary_coverage=primary_coverage,
                            supplement_coverage=supplement_coverage,
                            supplement_new_fraction=1.0 - supplement_coverage,
                            supplement_to_primary_area_ratio=(
                                supplement_area / max(1, primary_area)
                                if primary_index is not None else None
                            ),
                            connected_new_fraction=None,
                            unanchored_component_fraction=None,
                            physical_identity_verified=False,
                        )
                        overlaps_primary = (
                            maximum_primary_iou is not None
                            and best >= maximum_primary_iou
                        )
                        connected_expansion = False
                        if overlaps_primary:
                            candidate = masks[index]
                            reference = primary_masks[primary_index]
                            components, _ = connected_components(
                                candidate, structure=np.ones((3, 3), dtype=bool)
                            )
                            anchored_ids = np.unique(components[candidate & reference])
                            anchored_ids = anchored_ids[anchored_ids != 0]
                            anchored = np.isin(components, anchored_ids) & candidate
                            area = max(1, supplement_area)
                            connected_new = int((anchored & ~reference).sum()) / area
                            unanchored = int((candidate & ~anchored).sum()) / area
                            evidence.update(
                                connected_new_fraction=connected_new,
                                unanchored_component_fraction=unanchored,
                            )
                            connected_expansion = (
                                primary_coverage
                                >= expansion_policy["minimum_primary_coverage"]
                                and connected_new
                                >= expansion_policy["minimum_connected_new_fraction"]
                                and evidence["supplement_to_primary_area_ratio"]
                                >= expansion_policy[
                                    "minimum_supplement_to_primary_area_ratio"
                                ]
                                and unanchored
                                <= expansion_policy[
                                    "maximum_unanchored_component_fraction"
                                ]
                            )
                        if overlaps_primary:
                            if connected_expansion:
                                key = f"deferred_source_{priority:03d}_mask_{index:04d}"
                                arrays[key] = archive[detection["logit_key"]].copy()
                                pending_detection = dict(
                                    detection,
                                    index=0,
                                    logit_key=key,
                                    source_priority=priority,
                                    source_detection_index=index,
                                    source_logit_semantics=row.get("logit_semantics"),
                                )
                                frame_deferred.append(
                                    dict(
                                        evidence,
                                        status="pending_scope_review",
                                        reason="material_connected_scope_expansion",
                                        source_manifest=describe_file(path),
                                        source_mask_artifact=row["mask_artifact"],
                                        admitted_to_main_detections=False,
                                        mask_pixels_modified=False,
                                        observation=dict(
                                            name=name,
                                            timestamp=first["timestamp"],
                                            source_image=first["source_image"],
                                            grid_shape_hw=first["grid_shape_hw"],
                                            applied_quarter_turns=first["applied_quarter_turns"],
                                            detections=[pending_detection],
                                        ),
                                    )
                                )
                            suppressed.append(
                                dict(
                                    evidence,
                                    reason="overlapping_primary_proposal",
                                    deferred_scope_expansion=connected_expansion,
                                )
                            )
                            continue
                        admitted.append(
                            dict(
                                evidence,
                                reason=(
                                    "overlap_filter_disabled"
                                    if maximum_primary_iou is None
                                    else "below_primary_overlap_threshold"
                                ),
                            )
                        )
                    key = f"source_{priority:03d}_mask_{index:04d}"
                    arrays[key] = archive[detection["logit_key"]].copy()
                    entry = dict(
                        detection,
                        index=len(detections),
                        logit_key=key,
                        source_priority=priority,
                        source_detection_index=index,
                        source_logit_semantics=row.get("logit_semantics"),
                    )
                    detections.append(entry)
                    if priority == 0 and detection["label"] == "person":
                        people.append(entry)
        target = output / "masks" / (Path(name).stem + ".npz")
        np.savez_compressed(target, **arrays)
        for pending in frame_deferred:
            pending["observation"]["mask_artifact"] = describe_file(target)
            deferred.append(pending)
        row = dict(
            first,
            detections=detections,
            mask_artifact=describe_file(target),
            logit_semantics="Uncalibrated per-source logits; >0 foreground; see source manifests.",
        )
        combined_rows.append(row)
        transient_rows.append(
            dict(
                row,
                detections=people,
                queries=[q for q in first["queries"] if q["prompt"] == "person"],
            )
        )
    common = dict(
        schema="farm.complementary-proposals.v1",
        source_manifests=[describe_file(p) for p in paths],
        policy="Primary source first; confidence ranks only within a source; duplicate geometry masks preserve primary priority.",
        observations=combined_rows,
        test_opened=False,
        release_eligible=False,
        source_image_encoder_calls=0,
        source_observation_count=sum(len(rows) for rows in sources),
        maximum_primary_iou=maximum_primary_iou,
        suppressed_proposals=suppressed,
        admitted_supplementary_proposals=admitted,
        deferred_scope_expansions=deferred,
        connected_expansion_policy=expansion_policy,
        model_scores_calibrated_across_sources=False,
        primary_transients_preserved=True,
    )
    write_json(output / "manifest.json", common)
    write_json(
        output / "transients.json",
        dict(
            common, observations=transient_rows, role="primary person-only exclusions"
        ),
    )


def validated_cohort(validation_path, group_id, output):
    """Reuse accepted observations in a later recovery iteration, without inference.

    Original logits and person exclusions are copied with exact source bindings.
    The cohort does not assert a new association or promote model labels.
    """
    from farm_runtime.quality.proposal_geometry import read_masks, read_observations
    from farm_runtime.quality.surface_evidence import SurfaceInputs
    from farm_runtime.quality.registered_frames import extension_kwargs

    validation = read(validation_path)
    if (
        output.exists()
        or validation.get("closed_test_opened") is not False
        or validation.get("release_eligible") is not False
    ):
        raise ValueError("new output and development validation required")
    audit = read(checked_file(validation["source_audit"]))
    inputs = SurfaceInputs(
        checked_file(audit["source_geometry"]), **extension_kwargs(audit)
    )
    groups = {g["id"]: g for g in inputs.geometry["groups"]}
    rows = {g["group_id"]: g for g in validation["groups"]}
    if group_id not in groups or group_id not in rows:
        raise ValueError("group absent from validation/geometry")
    fields = ("timestamp", "source_image", "grid_shape_hw", "applied_quarter_turns")
    extras = {}
    for descriptor in [
        validation["source_proposals"],
        *validation.get("supplements", []),
    ]:
        path = checked_file(descriptor)
        _, observations = read_observations(path)
        for obs in observations:
            name = obs["name"]
            if name in extras and any(obs[k] != extras[name][0][1][k] for k in fields):
                raise ValueError("cohort supplement identity/grid mismatch")
            extras.setdefault(name, []).append((path, obs))
    selected = {}
    for node_id in groups[group_id]["members"]:
        node = inputs.nodes[node_id]
        name = node["frame"]
        obs = inputs.observations[name]
        transient = inputs.transients[name]
        people = [
            (inputs.transients_path, transient, i)
            for i, d in enumerate(transient["detections"])
            if d["label"] == "person"
        ]
        if name in selected:
            raise ValueError("duplicate source group/frame")
        selected[name] = (
            obs,
            [(inputs.proposals_path, obs, node["representative_detection"]), *people],
        )
    for match in rows[group_id]["extra_matches"]:
        index = match["selected_detection"]
        if index is None:
            continue
        eligible = {c["detection_index"] for c in match["candidates"] if c["eligible"]}
        if match["decision"] != "matched_static_surface" or index not in eligible:
            raise ValueError("cohort requires geometrically accepted observations")
        name = match["name"]
        if name in selected or name not in extras:
            raise ValueError("duplicate or absent additional group/frame")
        bindings = [
            (path, obs, i)
            for path, obs in extras[name]
            for i in range(len(obs["detections"]))
        ]
        if (
            not 0 <= index < len(bindings)
            or bindings[index][1]["detections"][bindings[index][2]]["label"] == "person"
        ):
            raise ValueError("invalid additional object mask index")
        people = [b for b in bindings if b[1]["detections"][b[2]]["label"] == "person"]
        selected[name] = (extras[name][0][1], [bindings[index], *people])
    if len({obs["timestamp"] for obs, _ in selected.values()}) < 2:
        raise ValueError("cohort requires at least two independent timestamps")
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    observations, transients = [], []
    for number, (name, (base, bindings)) in enumerate(selected.items()):
        if not any(q["prompt"] == "person" for q in base["queries"]):
            raise ValueError("explicit person exclusion query required")
        checked_file(base["source_image"])
        arrays, detections = {}, []
        for j, (path, obs, index) in enumerate(bindings):
            if any(obs[k] != base[k] for k in fields):
                raise ValueError("cohort mask source identity/grid mismatch")
            read_masks(obs, path.parent)
            detection = obs["detections"][index]
            key = f"mask_{j:04d}"
            with np.load(
                checked_file(obs["mask_artifact"]), allow_pickle=False
            ) as archive:
                arrays[key] = archive[detection["logit_key"]].copy()
            detections.append(
                dict(
                    detection,
                    index=j,
                    logit_key=key,
                    cohort_source=dict(
                        manifest=describe_file(path),
                        detection_index=index,
                        source_logit_semantics=obs.get("logit_semantics"),
                    ),
                )
            )
        target = output / "masks" / f"view_{number:04d}.npz"
        np.savez_compressed(target, **arrays)
        row = dict(
            base,
            detections=detections,
            mask_artifact=describe_file(target),
            logit_semantics="Original uncalibrated source logits copied unchanged; >0 foreground; see cohort_source.",
        )
        observations.append(row)
        transients.append(
            dict(
                row,
                detections=detections[1:],
                queries=[q for q in base["queries"] if q["prompt"] == "person"],
            )
        )
    common = dict(
        schema="farm.validated-observation-cohort.v1",
        source_validation=describe_file(validation_path),
        source_geometry=describe_file(inputs.geometry_path),
        original_group_id=group_id,
        observations=observations,
        inference_calls=0,
        test_opened=False,
        closed_test_opened=False,
        release_eligible=False,
    )
    write_json(output / "manifest.json", common)
    write_json(
        output / "transients.json",
        dict(
            common,
            observations=transients,
            role="unchanged validation person exclusions",
        ),
    )


def segment(args):
    from farm_runtime.quality import concept_discovery

    plan = read(args.plan)
    names = next(
        v["views"] for v in plan["variants"] if v["name"] == "balanced_upright"
    )
    if names:
        return concept_discovery.main(
            [
                "--plan",
                str(args.plan),
                "--vocabulary",
                str(args.vocabulary),
                "--model",
                str(args.model),
                "--views",
                str(args.views),
                "--world-up",
                *map(str, args.world_up),
                "--output",
                str(args.output),
            ]
        )
    # An exhausted coverage schedule must not load a GPU model or repeat old views.
    if plan.get("test_opened") is not False:
        raise ValueError("development-only source plan required")
    args.output.mkdir(parents=True)
    (args.output / "masks").mkdir()
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.concept-discovery.v1",
            observations=[],
            plan=describe_file(args.plan),
            vocabulary=describe_file(args.vocabulary),
            model_config=describe_file(args.model / "config.json"),
            model_weights=describe_file(args.model / "model.safetensors"),
            model_path=str(args.model),
            source_image_encoder_calls=0,
            text_encoder_calls=0,
            total_seconds=0,
            no_inference_reason="no_additional_views",
            test_opened=False,
            release_eligible=False,
        ),
    )


def native(args):
    from farm_runtime.quality import native_observations

    prefetch_settings = getattr(args, 'prefetch_confirmation_settings', None)
    if prefetch_settings:
        import os
        if os.environ.get('FARM_PROCESS_MODEL_CACHE') != '1':
            raise ValueError('confirmation prefetch requires an opted-in persistent process')
    geometry = read(args.geometry)
    context = []
    if getattr(args, "separate_scene_surfaces", False):
        from farm_runtime.quality.scene_roles import surface_context
        context = surface_context(geometry)
    recovery_validation = getattr(args, "recovery_validation", None)
    supplements = getattr(args, "recovery_supplement", [])
    if supplements and not recovery_validation:
        raise ValueError("recovery supplements require a primary validation")
    recovered = (
        native_observations.confirmed_recovery_groups(
            args.geometry,
            recovery_validation,
            **({"supplements": supplements} if supplements else {}),
        )
        if recovery_validation
        else []
    )
    # Recovered observations can change category evidence. Keep these groups
    # object-eligible until the extra observations receive a role assessment.
    context = [r for r in context if r["object_id"] not in recovered]
    context_ids = {r["object_id"] for r in context}
    counts = {g["id"]: (0 if g["id"] in context_ids else g["independent_timestamps"])
              for g in geometry["groups"]}
    chosen, deferred = bounded_groups(geometry, args.groups, counts)
    added = sorted(set(recovered) - set(chosen))
    chosen += added
    deferred = [g for g in deferred if g not in chosen]
    if not chosen:
        raise ValueError(
            "no multi-timestamp groups; native quality output is unavailable"
        )
    native_observations.main(
        [
            "--geometry",
            str(args.geometry),
            "--ply",
            str(args.ply),
            "--config",
            str(args.config),
            "--world-up",
            *map(str, args.world_up),
            "--scope-alternative-budget",
            str(args.alternatives),
            "--mode",
            "exclusions_on",
            "--output",
            str(args.output),
            *[x for g in chosen for x in ("--group-id", str(g))],
            *(['--prepared-input', str(args.prepared_input)]
              if getattr(args, 'prepared_input', None) else []),
            *[x for p in supplements for x in ("--recovery-supplement", str(p))],
            *(["--exclude-capture-ids", *args.exclude_capture_ids]
              if getattr(args, "exclude_capture_ids", []) else []),
            *(
                ["--recovery-validation", str(recovery_validation)]
                if recovery_validation
                else []
            ),
        ]
    )
    write_json(
        args.output / "selection.json",
        dict(
            selected_group_ids=chosen,
            deferred_group_ids=deferred,
            **(dict(context_groups=context, context_policy=CONTEXT_POLICY)
               if getattr(args, "separate_scene_surfaces", False) else {}),
            source_geometry=describe_file(args.geometry),
            policy="Independent timestamps descending, stable group ID tie break",
            candidate_budget=args.groups,
            recovery_added_group_ids=added,
            recovery_additional_budget_limit=16,
            **(
                {"source_recovery_supplements": [describe_file(p) for p in supplements]}
                if supplements
                else {}
            ),
            source_recovery_validation=(
                describe_file(recovery_validation) if recovery_validation else None
            ),
            scene_completeness_claimed=False,
        ),
    )
    if prefetch_settings:
        from types import SimpleNamespace
        from farm_runtime.quality.confirmation_views import settings_for
        from farm_runtime.quality.confirmation_prefetch import start
        native_manifest = read(args.output / 'input/manifest.json')
        settings = settings_for(SimpleNamespace(settings=prefetch_settings,
                                               view_budget=16), native_manifest)
        result = start(settings['colmap_model'],
                       settings['preparation_config']['meters_per_scene_unit'])
        write_json(args.output / 'confirmation_prefetch.json',
                   dict(settings=describe_file(prefetch_settings), **result,
                        cpu_only=True, rgb_decoded=0, ownership_changed=False))


def apply_refinement(args):
    """Rebuild only after accepted replacements or an observation quarantine."""
    from farm_runtime.quality import native_observations

    native = read(args.native)
    selection = read(args.selection)
    if (
        native.get("closed_test_opened") is not False
        or selection.get("closed_test_opened") is not False
    ):
        raise ValueError("development native refinement required")
    for key in ("input", "config"):
        checked_file(native[key])
        checked_file(selection[key])
        if native[key]["sha256"] != selection[key]["sha256"]:
            raise ValueError("refinement does not belong to this native build")
    changed = sum(bool(r["selected"]) for r in selection["observations"])
    quarantined = len(selection["quarantined_observations"])
    if changed or quarantined:
        native_observations.main(
            [
                "--input",
                str(checked_file(selection["output_input"])),
                *(["--replacement-source", str(args.native)] if getattr(args, "reuse_unchanged", False) else []),
                "--ply",
                str(checked_file(native["source_ply"])),
                "--config",
                str(checked_file(native["config"])),
                "--mode",
                "exclusions_on",
                "--scope-alternative-budget",
                str(args.alternatives),
                "--output",
                str(args.output),
            ]
        )
        result = read(args.output / "manifest.json")
    else:
        args.output.mkdir(parents=True)
        result = dict(native)
    result["refinement_application"] = dict(
        original_native=describe_file(args.native),
        selection=describe_file(args.selection),
        replaced_observations=changed,
        quarantined_observations=quarantined,
        native_rebuilt=bool(changed or quarantined),
    )
    write_json(args.output / "manifest.json", result)


def semantics(args):
    from farm_runtime.quality import scope_evidence, refinement

    geometry = read(args.geometry)
    native_input = checked_file(read(args.native)["input"]) if args.native else None
    counts = None
    if native_input:
        from farm_runtime.quality.native_observations import retained_timestamp_counts

        counts = retained_timestamp_counts(native_input, args.geometry)
    # Recovery has its own bounded reserve below. Added views must not consume
    # base slots or boost old groups above unchanged original candidates.
    base_counts = (
        {
            group["id"]: min(
                group["independent_timestamps"], counts.get(group["id"], 0)
            )
            for group in geometry["groups"]
        }
        if counts is not None
        else None
    )
    chosen, deferred = bounded_groups(geometry, args.groups, base_counts)
    recovered = (
        sorted(
            obj["object_id"]
            for obj in read(native_input)["objects"]
            if counts.get(obj["object_id"], 0) >= 2
            and any(
                row.get("source_kind") == "validated_additional_view"
                for row in obj["masks"]
            )
        )
        if native_input
        else []
    )
    if len(recovered) > 16:
        raise ValueError("semantic recovery cohort must contain at most 16 groups")
    added = sorted(set(recovered) - set(chosen))
    chosen += added
    deferred = [g for g in deferred if g not in chosen]
    if not chosen:
        raise ValueError("no multi-timestamp appearance candidates")
    deferred = sorted(
        set(deferred)
        | {
            g["id"]
            for g in read(args.geometry)["groups"]
            if g["independent_timestamps"] >= 2 and g["id"] not in chosen
        }
    )
    args.output.mkdir(parents=True)
    scope_evidence.main(
        [
            "--groups",
            str(args.geometry),
            "--views",
            "2",
            "--output",
            str(args.output / "evidence"),
            *[x for g in chosen for x in ("--group-id", str(g))],
            *(["--native-input", str(native_input)] if native_input else []),
        ]
    )
    previous_stage = getattr(args, "retain_stage", None)
    if previous_stage and getattr(args, "mask_appearance", False):
        raise ValueError("masked appearance requires a fresh review rather than retained annotations")
    if previous_stage:
        from farm_runtime.quality.semantic_refresh import refresh_appearance

        refresh_appearance(
            previous_stage,
            args.output / "evidence/manifest.json",
            args.model,
            args.output / "appearance",
        )
    else:
        refinement.main(
            [
                "vlm",
                "--proposals",
                str(args.output / "evidence/manifest.json"),
                "--model",
                str(args.model),
                "--compact-semantics",
                *(["--mask-appearance"] if getattr(args, "mask_appearance", False) else []),
                *(['--compact-panels'] if getattr(args, 'compact_panels', False) else []),
                *(['--vlm-batch-size', str(getattr(args, 'vlm_batch_size', 1))]
                  if getattr(args, 'vlm_batch_size', 1) != 1 else []),
                "--views",
                "2",
                "--output",
                str(args.output / "appearance"),
            ]
        )
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.quality-appearance-stage.v1",
            appearance=describe_file(args.output / "appearance/manifest.json"),
            source_geometry=describe_file(args.geometry),
            source_native_input=describe_file(native_input) if native_input else None,
            selected_group_ids=chosen,
            deferred_group_ids=deferred,
            candidate_budget=args.groups,
            base_ranking="original_timestamps_capped_by_retained_evidence",
            recovery_added_group_ids=added,
            recovery_additional_budget_limit=16,
            labels_are_model_proposals=True,
            physical_scope_assessed=False,
        ),
    )


def _worker_settings(args):
    cache = args.yoloe_model_root.parent
    detector = args.detector_path or cache / "runtimes/ultralytics-8.4.144"
    paths = [args.rgbd, args.ply, args.yoloe_model_root, args.vlm_model, detector,
             args.dinov3, args.yoloe_checkpoint, args.sam3_checkpoint, *args.worker_read_root]
    if args.confirmation_settings:
        settings = read(args.confirmation_settings)
        paths.append(args.confirmation_settings)
        paths.extend(settings.get(k) for k in ("colmap_model", "image_root", "historical_split_packet"))
    if args.vlm_model.parent.name == "snapshots":
        paths.append(args.vlm_model.parent.parent)  # Hugging Face blob symlinks
    roots = []
    for path in sorted({Path(p).absolute() for p in paths if p}, key=lambda p: len(p.parts)):
        if not any(path.is_relative_to(parent) for parent in roots):
            roots.append(path)
    preload = {}
    if args.reuse_run_caches and args.yoloe_checkpoint and args.sam3_checkpoint:
        preload = dict(detector=[str(args.yoloe_checkpoint), str(args.sam3_checkpoint / 'model.safetensors')],
                       geometry=[str(args.ply)])
    renderer_sh_degree = None
    if preload and args.confirmation_settings:
        renderer_sh_degree = settings.get("preparation_config", {}).get("sh_degree", 3)
    return dict(main_image=args.main_image, geometry_image=args.geometry_image, preload=preload,
                renderer_sh_degree=renderer_sh_degree,
                detector_path=str(detector), read_roots=sorted(map(str, roots)),
                jit_cache=str((args.worker_jit_cache or cache / "farm-jit").resolve()))


def compile_plan(args):
    """Return a normal FARM DAG; no additional execution framework."""
    separate_surfaces = getattr(args, "separate_scene_surfaces", True)
    if type(separate_surfaces) is not bool:
        raise ValueError("scene surface routing must be boolean")
    whole_objects = getattr(args, "whole_objects", False)
    if type(whole_objects) is not bool:
        raise ValueError("whole_objects must be boolean")
    crossview_identities = getattr(args, "crossview_identities", False)
    if type(crossview_identities) is not bool or (crossview_identities and whole_objects):
        raise ValueError("choose one scope mode: whole_objects or crossview_identities")
    complementary_root = getattr(args, "complementary_model_root", None)
    complementary_vocabulary = getattr(args, "complementary_vocabulary", None)
    partial_view = getattr(args, "partial_view_association", False)
    depth_consistent = getattr(args, "depth_consistent_association", False)
    detector = getattr(args, "detector", "sam3")
    camera_policy = getattr(args, "camera_policy", "legacy")
    dinov3 = getattr(args, "dinov3", None)
    foreground_mode = getattr(args, "foreground_depth_mode", False)
    retained_primary = getattr(args, "retained_primary_plan", None)
    retained_adaptive = getattr(args, "retained_adaptive_plan", None)
    if camera_policy not in {"legacy", "progressive", "horizon"}:
        raise ValueError("unknown camera policy")
    if camera_policy != "legacy" and detector != "yoloe":
        raise ValueError(
            "progressive camera selection currently requires the YOLOE profile"
        )
    if (retained_primary or retained_adaptive) and camera_policy == "legacy":
        raise ValueError("retained plans require progressive camera selection")
    model_root = getattr(args, "yoloe_model_root", None)
    checkpoint = getattr(args, "yoloe_checkpoint", None)
    vocabulary = getattr(args, "yoloe_vocabulary", None)
    label_refinement = getattr(args, "label_refinement", False)
    if type(label_refinement) is not bool:
        raise ValueError("label refinement flag must be boolean")
    if label_refinement and (detector != "yoloe" or checkpoint is None or whole_objects):
        raise ValueError("label refinement requires an explicit text YOLOE checkpoint and preserved scope identities")
    confirmation_settings = getattr(args, "confirmation_settings", None)
    confirm_surface = getattr(args, "surface_confirmation", False)
    if type(confirm_surface) is not bool:
        raise ValueError("surface confirmation flag must be boolean")
    confirm_surface = confirm_surface or confirmation_settings is not None
    prefetch_confirmation = getattr(args, 'prefetch_confirmation', False)
    if type(prefetch_confirmation) is not bool or (
            prefetch_confirmation and confirmation_settings is None):
        raise ValueError('confirmation prefetch requires explicit confirmation settings')
    incremental_confirmation = getattr(args, 'incremental_confirmation', False)
    if type(incremental_confirmation) is not bool or (incremental_confirmation and not confirm_surface):
        raise ValueError('incremental confirmation requires surface confirmation')
    confirmation_views = getattr(args, "confirmation_views", 16)
    surface_candidate_pool = getattr(args, "surface_candidate_pool", "weak")
    surface_evidence_pool = getattr(args, 'surface_evidence_pool', 'weak')
    if surface_evidence_pool not in ('weak', 'source-conflicts') or (
            surface_evidence_pool != 'weak' and not confirm_surface):
        raise ValueError('source-conflict evidence pool requires surface confirmation')
    independent_reobservation = getattr(args, 'surface_reobservation', False)
    if type(independent_reobservation) is not bool or (independent_reobservation and not confirm_surface):
        raise ValueError('independent source reobservation requires surface confirmation')
    if surface_candidate_pool not in {"weak", "extended-native"}:
        raise ValueError("unknown surface candidate pool")
    if surface_candidate_pool != "weak" and not confirm_surface:
        raise ValueError("extended native candidates require surface confirmation")
    source_core_confirmation = getattr(args, 'source_core_confirmation', False)
    if type(source_core_confirmation) is not bool or (source_core_confirmation and (
            not confirm_surface or surface_candidate_pool != 'extended-native'
            or not independent_reobservation)):
        raise ValueError('source-core confirmation requires independent source reobservation and extended-native candidates')
    gpu_descriptor_matching = getattr(args, 'gpu_descriptor_matching', False)
    if type(gpu_descriptor_matching) is not bool or (gpu_descriptor_matching and not confirm_surface):
        raise ValueError('GPU descriptor matching requires surface confirmation')
    if confirm_surface:
        if detector != "yoloe" or checkpoint is None or whole_objects:
            raise ValueError("surface confirmation requires explicit text YOLOE and preserved identities")
        if type(confirmation_views) is not int or not 1 <= confirmation_views <= 16:
            raise ValueError("confirmation view budget must be in 1..16")
    confidence = getattr(args, "detector_confidence", 0.4)
    if detector not in {"sam3", "yoloe"}:
        raise ValueError("detector must be sam3 or yoloe")
    if detector == "yoloe" and (not model_root or complementary_root):
        raise ValueError(
            "primary YOLOE requires its model root and no complementary detector"
        )
    if detector == "sam3" and any(
        x is not None for x in (model_root, checkpoint, vocabulary)
    ):
        raise ValueError("YOLOE options require --detector yoloe")
    if not 0 < confidence < 1:
        raise ValueError("detector confidence must be in (0,1)")
    if complementary_vocabulary and not complementary_root:
        raise ValueError("complementary vocabulary requires a model root")
    target_timestamps = getattr(args, "target_timestamps", None)
    if target_timestamps is not None and (
        type(target_timestamps) is not int or not 2 <= target_timestamps <= 4
    ):
        raise ValueError("target timestamps must be in 2..4")
    recovery_budget = getattr(args, "recovery_groups", 0)
    if type(recovery_budget) is not int or not 0 <= recovery_budget <= 16:
        raise ValueError("recovery group budget must be in 0..16")
    coverage_budget = getattr(args, "coverage_groups", 0)
    if type(coverage_budget) is not int or not 0 <= coverage_budget <= 16:
        raise ValueError("coverage group budget must be in 0..16")
    total_recovery = recovery_budget + coverage_budget
    native_consensus = getattr(args, "native_view_consensus", False)
    catalog_identities = getattr(args, "catalog_identities", False)
    if type(catalog_identities) is not bool:
        raise ValueError("catalog identities must be boolean")
    catalog_observations = getattr(args, "catalog_observations", False)
    if type(catalog_observations) is not bool or (catalog_observations and not catalog_identities):
        raise ValueError("catalog observations require final catalog identities")
    if catalog_identities and native_consensus:
        raise ValueError("select one identity stage: early association or final catalog")
    if catalog_identities and total_recovery:
        raise ValueError("catalog identities require unchanged source observation namespace")
    if type(native_consensus) is not bool:
        raise ValueError("native view consensus must be boolean")
    if native_consensus and total_recovery:
        raise ValueError("native view consensus cannot remap an existing recovery-group namespace")
    if total_recovery > 16:
        raise ValueError("combined recovery/coverage group budget must be at most16")
    recovery_views = min(24, 12 + 2 * coverage_budget)
    crop_budget = getattr(args, "refinement_crops", 0)
    if catalog_identities and crop_budget:
        raise ValueError("catalog identities require original masks; crop refinement invalidates source scope")
    if type(crop_budget) is not int or not 0 <= crop_budget <= 32:
        raise ValueError("refinement crop budget must be in 0..32")
    if (detector == "sam3" or total_recovery or crop_budget) and not getattr(
        args, "sam_model", None
    ):
        raise ValueError(
            "SAM model required for SAM discovery or bounded refinement/recovery"
        )
    budgets = dict(
        recovery_groups=recovery_budget,
        coverage_groups=coverage_budget,
        refinement_crops=crop_budget,
        initial=args.initial_views,
        adaptive=args.adaptive_views,
        vocabulary=args.vocabulary_views,
        native=args.native_groups,
        semantics=args.semantic_groups,
        alternatives=args.alternatives,
    )
    for key, maximum in dict(
        initial=48 if camera_policy == "horizon" else 24,
        adaptive=24,
        vocabulary=24,
        native=128,
        semantics=128,
        alternatives=16,
    ).items():
        if type(budgets[key]) is not int or not 1 <= budgets[key] <= maximum:
            raise ValueError(f"invalid {key} budget")
    if budgets["vocabulary"] < 2:
        raise ValueError("vocabulary needs at least two views")
    up = np.asarray(args.world_up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("finite nonzero world-up required")
    preset = getattr(args, "preset", None)
    persistent = getattr(args, "worker_mode", None) == "persistent"
    if persistent and args.runtimes:
        raise ValueError("persistent workers own their Docker prefixes")
    if preset and not confirmation_settings:
        raise ValueError("farm-v2 requires --confirmation-settings")
    runtimes = (
        read(args.runtimes)
        if args.runtimes
        else {"main": ["${python_executable}"], "geometry": ["${python_executable}"]}
    )
    if persistent:
        runtimes = {name: ["${python_executable}", "-m", "farm_runtime.worker_pool"]
                    for name in ("main", "geometry", "detector")}
    if (
        not {"main", "geometry"} <= set(runtimes)
        or set(runtimes) - {"main", "geometry", "detector"}
        or any(
            not isinstance(v, list)
            or not v
            or any(not isinstance(x, str) or not x for x in v)
            for v in runtimes.values()
        )
    ):
        raise ValueError(
            "main and geometry Python prefixes required; optional detector prefix allowed"
        )
    detector_runtime = "detector" if "detector" in runtimes else "main"
    if checkpoint is not None and "detector" not in runtimes:
        raise ValueError("modern YOLOE requires an explicit isolated detector runtime")
    root = "${execution_project_root}"
    native_config = getattr(args, "native_config", None) or f"{root}/configs/quality/native_rendered_v1.json"
    if preset and not getattr(args, "native_config", None):
        native_config = f"{root}/configs/quality/native_rendered_v3_direct.json"
    vocabulary_profile = getattr(args, "vocabulary_profile", "legacy")
    resolution = getattr(args, "detector_resolution", 640)
    mask_refiner = getattr(args, "mask_refiner", "none")
    vlm_batch_size = getattr(args, 'vlm_batch_size', 1)
    vlm_backend = getattr(args, 'vlm_backend', 'hf')
    if vlm_backend not in ('hf', 'vllm'):
        raise ValueError('VLM backend must be hf or vllm')
    grouped_query_decode = getattr(args, 'grouped_query_decode', False)
    if type(grouped_query_decode) is not bool or (grouped_query_decode and vlm_backend != 'hf'):
        raise ValueError('grouped query decode requires the HF backend')
    compact_panels = getattr(args, 'compact_panels', False)
    if type(vlm_batch_size) is not int or not 1 <= vlm_batch_size <= 8:
        raise ValueError('VLM batch size must be an integer in 1..8')
    if compact_panels and not getattr(args, 'mask_appearance', False):
        raise ValueError('compact panels require masked appearance')
    sam2_checkpoint = getattr(args, "sam2_checkpoint", None)
    sam3_checkpoint = getattr(args, "sam3_checkpoint", None)
    if vocabulary_profile not in ("legacy", "v2"):
        raise ValueError("unknown vocabulary profile")
    if type(resolution) is not int or not 32 <= resolution <= 2048 or resolution % 32:
        raise ValueError("detector resolution must be a multiple of 32 in 32..2048")
    from farm_runtime.quality.sam2_mask_decoder import refiner_checkpoint
    local_refiner = refiner_checkpoint(mask_refiner, sam2_checkpoint, sam3_checkpoint)
    if detector != "yoloe" and (vocabulary_profile != "legacy" or resolution != 640 or mask_refiner != "none"):
        raise ValueError("detector resolution/refiner/v2 vocabulary require YOLOE")
    if vocabulary_profile == "v2" and vocabulary is None:
        vocabulary = f"{root}/configs/quality/yoloe_object_vocabulary_v2.txt"
    detector_args = [*(["--detector-resolution", resolution] if resolution != 640 else []),
                     *(["--mask-refiner", mask_refiner, f"--{mask_refiner}-checkpoint", local_refiner]
                       if mask_refiner != "none" else [])]
    q = "${run_dir}/quality"
    reuse_run_caches = getattr(args, 'reuse_run_caches', False)
    if type(reuse_run_caches) is not bool:
        raise ValueError('reuse_run_caches must be boolean')
    runtime_env = dict(FARM_RUN_FINGERPRINT_CACHE=f'{q}/cache/fingerprints',
                       FARM_TEXT_PE_CACHE=f'{q}/cache/text_pe') if reuse_run_caches else {}
    runtime_env['FARM_VLM_BACKEND'] = vlm_backend
    if persistent:
        runtime_env.update(FARM_PROCESS_MODEL_CACHE="1", FARM_PROCESS_GAUSSIAN_CACHE="1")
    if preset:
        runtime_env.update(FARM_EMIT_DEBUG_VISUALS=str(int(args.emit_debug_visuals)),
                           FARM_DETECTOR_BATCH=str(args.detector_batch),
                           FARM_VLM_BATCH_SIZE=str(vlm_batch_size))
    if gpu_descriptor_matching:
        runtime_env['FARM_GPU_DESCRIPTOR_MATCH'] = '1'
    if grouped_query_decode:
        runtime_env['FARM_HF_GROUPED_QUERY_DECODE'] = '1'
    stages = []
    up_args = ["--world-up", *map(str, args.world_up)]
    excluded_captures = getattr(args, "exclude_capture_ids", [])
    # Validate the type without opening source images or evaluation data.
    capture_partition(dict(frames=[]), excluded_captures)
    exclude_args = (["--exclude-capture-ids", *sorted(set(excluded_captures))]
                    if excluded_captures else [])
    if excluded_captures and (
        retained_primary or retained_adaptive or getattr(args, "refinement_reuse", [])
    ):
        raise ValueError("capture holdout requires fresh discovery, not retained/reused observations")

    def add(name, action, arguments, output, inputs, runtime="main"):
        previous = stages[-1]["id"] if stages else None
        runtime_command = list(runtimes[runtime])
        # A Docker runtime prefix terminates with the image, followed below by
        # Python's -m command. Forward the same run-local settings explicitly;
        # Docker does not inherit the host process environment automatically.
        if (runtime_env and len(runtime_command) >= 3
                and Path(runtime_command[0]).name == 'docker' and runtime_command[1] == 'run'):
            runtime_command[-1:-1] = [v for k, value in runtime_env.items()
                                      for v in ('--env', f'{k}={value}')]
        stages.append(
            dict(
                id=name,
                needs=[previous] if previous else [],
                command=[
                    *runtime_command,
                    "-m",
                    "farm_runtime.cli",
                    "quality",
                    action,
                    *map(str, arguments),
                ],
                cwd="${project_root}",
                env={
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": f"{root}/src:{root}",
                    **runtime_env,
                    **(dict(FARM_WORKER_ROLE=runtime) if persistent else {}),
                },
                inputs=list(map(str, inputs)),
                outputs=[output],
                fingerprint_inputs=[
                    *map(str, inputs),
                    "${project_root}/src/farm_runtime/quality",
                    "${project_root}/src/farm_runtime/robust_obb.py",
                    "${project_root}/src/farm_runtime/worker_pool.py",
                    "${project_root}/configs/quality",
                    "${project_root}/src/farm_runtime/quality_baseline.py",
                    "${project_root}/src/farm_runtime/file_fingerprints.py",
                    "${project_root}/src/farm_runtime/binary_morphology.py",
                    "${project_root}/src/farm_runtime/semantic_refinement.py",
                    "${project_root}/src/farm_runtime/grouped_query_attention.py",
                    "${project_root}/src/farm_runtime/vllm_reviewer.py",
                    "${project_root}/tools/farm_shaper_bridge",
                    *(["${project_root}/src/farm_runtime/camera_alignment.py",
                       "${project_root}/src/farm_runtime/input_registration.py"]
                      if name == 'confirmation_prepare' else []),
                    *([str(native_config)] if name in ("native", "native_evidence")
                      and getattr(args, "native_config", None) else []),
                ],
                fingerprint_mode="content",
                timeout_seconds=900,
            )
        )

    add(
        "quality_inputs",
        "scene-profile",
        ["inputs", "--rgbd", args.rgbd, *exclude_args, "--output", f"{q}/input"],
        f"{q}/input/plan.json",
        [args.rgbd / "frames.json", args.rgbd / "prep_summary.json"],
    )
    add(
        "scene_vocabulary",
        "scene-vocabulary",
        [
            "--plan",
            f"{q}/input/plan.json",
            "--model",
            args.vlm_model,
            "--views",
            args.vocabulary_views,
            *up_args,
            "--output",
            f"{q}/scene_vocabulary",
        ],
        f"{q}/scene_vocabulary/manifest.json",
        [f"{q}/input/plan.json"],
    )
    add(
        "union_vocabulary",
        "scene-profile",
        [
            "vocabulary",
            "--scene",
            f"{q}/scene_vocabulary/manifest.json",
            "--core",
            (
                (vocabulary or f"{root}/configs/yoloe_vocabulary.txt")
                if detector == "yoloe"
                else f"{root}/configs/quality/core_vocabulary.txt"
            ),
            *(
                ["--max-terms", "256" if vocabulary_profile == "v2" else "2048", "--ensure-person",
                 *(["--vocabulary-profile", vocabulary_profile] if vocabulary_profile != "legacy" else [])]
                if detector == "yoloe"
                else []
            ),
            "--output",
            f"{q}/vocabulary",
        ],
        f"{q}/vocabulary/manifest.json",
        [
            f"{q}/scene_vocabulary/manifest.json",
            (
                (vocabulary or f"{root}/configs/yoloe_vocabulary.txt")
                if detector == "yoloe"
                else f"{root}/configs/quality/core_vocabulary.txt"
            ),
        ],
    )

    def sam(name, plan, views):
        add(
            name,
            "scene-profile",
            [
                "segment",
                "--plan",
                plan,
                "--vocabulary",
                f"{q}/vocabulary/vocabulary.txt",
                "--model",
                args.sam_model,
                "--views",
                views,
                *up_args,
                "--output",
                f"{q}/{name}",
            ],
            f"{q}/{name}/manifest.json",
            [plan, f"{q}/vocabulary/vocabulary.txt"],
        )

    def segment_primary(name, plan, views):
        if detector == "sam3":
            return sam(name, plan, views)
        weights = checkpoint or model_root / "yoloe/yoloe-v8l-seg-pf.pt"
        components = (
            [model_root / "yoloe/mobileclip2_b.ts"]
            if checkpoint
            else [
                model_root / "yoloe/yoloe-v8l-seg.pt",
                model_root / "mobileclip/mobileclip_blt.pt",
            ]
        )
        add(
            name,
            "yoloe-discovery",
            [
                "--primary-profile",
                *(
                    ["--camera-policy", camera_policy]
                    if name == "initial_segmentation"
                    else []
                ),
                *(
                    ["--retained-plan", retained_primary]
                    if name == "initial_segmentation" and retained_primary
                    else []
                ),
                "--plan",
                plan,
                "--views",
                views,
                "--model-root",
                model_root,
                "--vocabulary",
                f"{q}/vocabulary/vocabulary.txt",
                *(["--checkpoint", checkpoint] if checkpoint else []),
                "--confidence",
                confidence,
                *detector_args,
                *up_args,
                "--output",
                f"{q}/{name}",
            ],
            f"{q}/{name}/manifest.json",
            [
                plan,
                f"{q}/vocabulary/vocabulary.txt",
                weights,
                *components,
                *([local_refiner / "model.safetensors", local_refiner / "config.json", local_refiner / "processor_config.json"]
                  if mask_refiner == "sam3" else [local_refiner] if local_refiner else []),
                *(
                    [retained_primary]
                    if name == "initial_segmentation" and retained_primary
                    else []
                ),
            ],
            detector_runtime,
        )

    def merge(name, sources):
        add(
            name,
            "scene-profile",
            [
                "merge",
                *[v for s in sources for v in ("--source", s)],
                "--output",
                f"{q}/{name}",
            ],
            f"{q}/{name}/manifest.json",
            sources,
        )

    def geometry(name, proposals):
        add(
            name,
            "proposal-geometry",
            [
                "--proposals",
                f"{q}/{proposals}/manifest.json",
                "--rgbd",
                args.rgbd,
                "--transients",
                f"{q}/{proposals}/transients.json",
                *(["--partial-view-association"] if partial_view else []),
                *(["--depth-consistent-association"] if depth_consistent else []),
                *(["--foreground-depth-mode"] if foreground_mode else []),
                *(["--dinov3", dinov3] if dinov3 else []),
                "--output",
                f"{q}/{name}",
            ],
            f"{q}/{name}/manifest.json",
            [f"{q}/{proposals}/manifest.json", f"{q}/{proposals}/transients.json",
             *([Path(dinov3) / n for n in ("config.json", "model.safetensors", "preprocessor_config.json")]
               if dinov3 else [])],
        )

    segment_primary("initial_segmentation", f"{q}/input/plan.json", args.initial_views)
    merge("initial_proposals", [f"{q}/initial_segmentation/manifest.json"])
    geometry("initial_geometry", "initial_proposals")
    add(
        "coverage",
        "discovery-coverage",
        [
            "--geometry",
            f"{q}/initial_geometry/manifest.json",
            "--plan",
            f"{q}/input/plan.json",
            "--views",
            args.adaptive_views,
            *(up_args if camera_policy == "horizon" else []),
            *(
                ["--explore-uncovered"]
                if getattr(args, "explore_uncovered", False)
                else []
            ),
            *(["--target-timestamps", target_timestamps] if target_timestamps else []),
            *(["--allow-sibling-views"] if camera_policy != "legacy" else []),
            *(["--retained-plan", retained_adaptive] if retained_adaptive else []),
            "--output",
            f"{q}/coverage",
        ],
        f"{q}/coverage/plan.json",
        [
            f"{q}/initial_geometry/manifest.json",
            f"{q}/input/plan.json",
            *([retained_adaptive] if retained_adaptive else []),
        ],
    )
    segment_primary(
        "adaptive_segmentation", f"{q}/coverage/plan.json", args.adaptive_views
    )
    merge(
        "combined_proposals",
        [
            f"{q}/initial_segmentation/manifest.json",
            f"{q}/adaptive_segmentation/manifest.json",
        ],
    )
    final_proposals = "combined_proposals"
    if complementary_root:
        vocabulary = complementary_vocabulary or f"{root}/configs/yoloe_vocabulary.txt"
        primary = f"{q}/combined_proposals/manifest.json"
        supplement = f"{q}/complementary_segmentation/yoloe/manifest.json"
        add(
            "complementary_segmentation",
            "complementary-discovery",
            [
                "--primary",
                primary,
                "--model-root",
                complementary_root,
                "--vocabulary",
                vocabulary,
                *up_args,
                "--output",
                f"{q}/complementary_segmentation",
            ],
            supplement,
            [
                primary,
                vocabulary,
                complementary_root / "yoloe/yoloe-v8l-seg-pf.pt",
                complementary_root / "yoloe/yoloe-v8l-seg.pt",
                complementary_root / "mobileclip/mobileclip_blt.pt",
            ],
        )
        final_proposals = "complementary_proposals"
        add(
            final_proposals,
            "scene-profile",
            [
                "union",
                "--primary",
                primary,
                "--supplement",
                supplement,
                "--max-primary-iou",
                0.5,
                "--output",
                f"{q}/{final_proposals}",
            ],
            f"{q}/{final_proposals}/manifest.json",
            [primary, supplement],
        )
    geometry("geometry", final_proposals)
    recovery_validation = None
    if total_recovery:
        recovery = f"{q}/recovery"
        audit = f"{recovery}/views/manifest.json"
        proposals = f"{recovery}/segmentation/manifest.json"
        tracker = f"{recovery}/tracker/manifest.json"
        first_validation = f"{recovery}/validation/manifest.json"
        tracked_validation = f"{recovery}/tracker_validation/manifest.json"
        completion = f"{recovery}/completion/manifest.json"
        recovery_validation = f"{recovery}/completed_validation/manifest.json"
        add(
            "recovery_views",
            "surface-evidence",
            [
                "--geometry",
                f"{q}/geometry/manifest.json",
                "--plan",
                f"{q}/input/plan.json",
                "--auto-groups",
                recovery_budget,
                *(["--coverage-groups", coverage_budget] if coverage_budget else []),
                "--candidate-budget",
                64,
                "--view-budget",
                recovery_views,
                "--extra-views",
                2,
                "--output",
                f"{recovery}/views",
            ],
            audit,
            [f"{q}/geometry/manifest.json", f"{q}/input/plan.json"],
        )
        add(
            "recovery_segmentation",
            "scene-profile",
            [
                "segment",
                "--plan",
                f"{recovery}/views/plan.json",
                "--vocabulary",
                f"{recovery}/views/concepts.txt",
                "--model",
                args.sam_model,
                "--views",
                recovery_views,
                *up_args,
                "--output",
                f"{recovery}/segmentation",
            ],
            proposals,
            [audit, f"{recovery}/views/plan.json", f"{recovery}/views/concepts.txt"],
        )

        def recovery_check(name, directory, supplements=(), completed=False):
            add(
                name,
                "surface-validation",
                [
                    "--audit",
                    audit,
                    "--proposals",
                    proposals,
                    *[x for p in supplements for x in ("--supplement", p)],
                    *(["--scope-completion", completion] if completed else []),
                    *(["--partial-view-association"] if partial_view else []),
                    *up_args,
                    "--output",
                    f"{recovery}/{directory}",
                ],
                f"{recovery}/{directory}/manifest.json",
                [audit, proposals, *supplements, *([completion] if completed else [])],
            )

        recovery_check("recovery_validation", "validation")
        add(
            "recovery_tracker",
            "surface-tracker",
            [
                "--audit",
                audit,
                "--proposals",
                proposals,
                "--validation",
                first_validation,
                "--model",
                args.sam_model,
                "--crop-budget",
                2 * total_recovery,
                "--output",
                f"{recovery}/tracker",
            ],
            tracker,
            [audit, proposals, first_validation],
        )
        recovery_check("recovery_tracker_validation", "tracker_validation", [tracker])
        add(
            "recovery_completion",
            "scope-completion",
            [
                "--tracker",
                tracker,
                "--validation",
                tracked_validation,
                "--model",
                args.vlm_model,
                "--sam-model",
                args.sam_model,
                "--crop-budget",
                min(8, 2 * total_recovery),
                "--crops-per-object",
                2,
                "--output",
                f"{recovery}/completion",
            ],
            completion,
            [tracker, tracked_validation],
        )
        recovery_check(
            "recovery_completed_validation",
            "completed_validation",
            [tracker],
            completed=True,
        )
    effective_geometry = f"{q}/geometry/manifest.json"
    if native_consensus or catalog_identities:
        anchors = f"{q}/native_evidence/manifest.json"
        add(
            "native_evidence", "native-evidence",
            ["--geometry", effective_geometry, "--ply", args.ply,
             "--config", native_config,
             *exclude_args,
             *up_args, "--output", f"{q}/native_evidence"],
            anchors, [effective_geometry, args.ply], "geometry",
        )
        stages[-1]['outputs'].append(f'{q}/native_evidence/input/manifest.json')
    if native_consensus:
        add(
            "native_association", "native-association",
            ["--geometry", effective_geometry, "--anchors", anchors,
             "--output", f"{q}/native_association"],
            f"{q}/native_association/manifest.json",
            [effective_geometry, anchors], "geometry",
        )
        effective_geometry = f"{q}/native_association/manifest.json"
    prepared_native = (f'{q}/native_evidence/input/manifest.json'
                       if catalog_identities and not native_consensus and not recovery_validation
                       else None)
    add(
        "native",
        "scene-profile",
        [
            "native",
            "--geometry",
            effective_geometry,
            *(['--prepared-input', prepared_native] if prepared_native else []),
            *(['--prefetch-confirmation-settings', str(confirmation_settings)]
              if prefetch_confirmation else []),
            *(
                ["--recovery-validation", recovery_validation]
                if recovery_validation
                else []
            ),
            "--ply",
            args.ply,
            "--config",
            native_config,
            "--groups",
            args.native_groups,
            *exclude_args,
            *(["--separate-scene-surfaces"] if separate_surfaces else []),
            "--alternatives",
            args.alternatives,
            *up_args,
            "--output",
            f"{q}/native",
        ],
        f"{q}/native/manifest.json",
        [
            effective_geometry,
            args.ply,
            *([prepared_native] if prepared_native else []),
            *([confirmation_settings] if prefetch_confirmation else []),
            *([recovery_validation] if recovery_validation else []),
        ],
        "geometry",
    )
    final_native = f"{q}/native/manifest.json"
    if crop_budget:
        schedule = f"{q}/refinement_schedule"
        selection = f"{q}/refinement_selection"
        add(
            "refinement_schedule",
            "refinement-schedule",
            [
                "--native",
                final_native,
                "--crop-budget",
                crop_budget,
                *(
                    ["--balance-error-modes"]
                    if getattr(args, "balance_refinement_errors", False)
                    else []
                ),
                *up_args,
                "--output",
                schedule,
            ],
            f"{schedule}/manifest.json",
            [final_native],
            "geometry",
        )
        for backend in ("tracker", "concept"):
            name = f"refinement_{backend}"
            add(
                name,
                "refinement",
                [
                    "sam",
                    "--evidence",
                    f"{schedule}/manifest.json",
                    "--model",
                    args.sam_model,
                    "--backend",
                    backend,
                    *[
                        x
                        for p in (getattr(args, "refinement_reuse", []) or [])
                        for x in ("--reuse-proposals", p)
                    ],
                    *(
                        ["--prompts", f"{schedule}/concepts.json"]
                        if backend == "concept"
                        else []
                    ),
                    "--output",
                    f"{q}/{name}",
                ],
                f"{q}/{name}/manifest.json",
                [
                    f"{schedule}/manifest.json",
                    *(getattr(args, "refinement_reuse", []) or []),
                ],
            )
        proposal_paths = [
            f"{q}/refinement_{b}/manifest.json" for b in ("tracker", "concept")
        ]
        add(
            "refinement_selection",
            "native-refinement",
            [
                "--input",
                f"{q}/native/input/manifest.json",
                "--config",
                f"{q}/native/config.json",
                "--ply",
                args.ply,
                *[x for p in proposal_paths for x in ("--proposals", p)],
                "--output",
                selection,
            ],
            f"{selection}/report.json",
            [final_native, *proposal_paths],
            "geometry",
        )
        add(
            "refined_native",
            "scene-profile",
            [
                "apply-refinement",
                "--native",
                final_native,
                "--selection",
                f"{selection}/report.json",
                "--alternatives",
                args.alternatives,
                "--output",
                f"{q}/refined_native",
            ],
            f"{q}/refined_native/manifest.json",
            [final_native, f"{selection}/report.json"],
            "geometry",
        )
        final_native = f"{q}/refined_native/manifest.json"
    add(
        "appearance",
        "scene-profile",
        [
            "semantics",
            "--native",
            final_native,
            "--geometry",
            effective_geometry,
            "--model",
            args.vlm_model,
            "--groups",
            args.semantic_groups,
            *(["--mask-appearance"] if getattr(args, "mask_appearance", False) else []),
            "--output",
            f"{q}/semantics",
        ],
        f"{q}/semantics/manifest.json",
        [effective_geometry, final_native],
    )
    add(
        "catalog",
        "scene-catalog",
        [
            "--native",
            final_native,
            "--semantics",
            f"{q}/semantics/manifest.json",
            *(["--native-selection", f"{q}/native/selection.json"]
              if separate_surfaces else []),
            "--output",
            f"{q}/catalog",
        ],
        f"{q}/catalog/catalog.json",
        [final_native, f"{q}/semantics/manifest.json",
         *([f"{q}/native/selection.json"] if separate_surfaces else [])],
    )
    artifacts = dict(
        catalog=f"{q}/catalog/catalog.json",
        native_masks=f"{q}/catalog/object_masks.npz",
    )
    if whole_objects or crossview_identities:
        source_catalog = artifacts["catalog"]
        source_masks = artifacts["native_masks"]
        families = f"{q}/scope_families/manifest.json"
        add(
            "scope_families",
            "crossview-scopes" if crossview_identities else "scope-families",
            [
                "--catalog", source_catalog,
                "--model", args.vlm_model,
                "--output", f"{q}/scope_families",
            ],
            families,
            [source_catalog, source_masks, final_native, args.vlm_model],
        )
        add(
            "object_assembly",
            "assemble-objects",
            [
                "--catalog", source_catalog,
                "--families", families,
                *(["--preserve-memberships"] if crossview_identities else []),
                "--output", f"{q}/object_assembly",
            ],
            f"{q}/object_assembly/catalog.json",
            [source_catalog, source_masks, final_native, families, args.ply],
            "geometry",
        )
        stages[-1]["outputs"].extend([
            f"{q}/object_assembly/manifest.json",
            f"{q}/object_assembly/object_masks.npz",
        ])
        artifacts.update(
            source_catalog=source_catalog,
            source_native_masks=source_masks,
            scope_families=families,
            object_assembly_report=f"{q}/object_assembly/manifest.json",
            catalog=f"{q}/object_assembly/catalog.json",
            native_masks=f"{q}/object_assembly/object_masks.npz",
        )
    if label_refinement:
        source_catalog = artifacts["catalog"]
        source_masks = artifacts["native_masks"]
        prefix = f"{q}/label_refinement"
        queries = f"{prefix}/queries/manifest.json"
        proposals = f"{prefix}/proposals/manifest.json"
        selection = f"{prefix}/selection/manifest.json"
        revised_native = f"{prefix}/native/manifest.json"
        add("label_queries", "label-refinement", [
            "prepare", "--native", final_native, "--catalog", source_catalog,
            "--output", f"{prefix}/queries"], queries, [final_native, source_catalog, source_masks])
        stages[-1]["outputs"].append(f"{prefix}/queries/vocabulary.txt")
        add("label_proposals", "label-refinement", [
            "infer", "--input", queries, "--checkpoint", checkpoint,
            "--model-root", model_root, "--output", f"{prefix}/proposals"],
            proposals, [queries, checkpoint], detector_runtime)
        stages[-1]["outputs"].append(f"{prefix}/proposals/proposals.npz")
        add("label_selection", "label-refinement", [
            "select", "--input", queries, "--proposals", proposals,
            "--output", f"{prefix}/selection"], selection,
            [queries, proposals, f"{prefix}/proposals/proposals.npz"])
        stages[-1]["outputs"].append(f"{prefix}/selection/input.json")
        add("label_native", "scene-profile", [
            "apply-refinement", "--native", final_native, "--selection", selection,
            *(["--reuse-unchanged"] if preset and not getattr(args, "native_config", None) else []),
            "--alternatives", args.alternatives, "--output", f"{prefix}/native"],
            revised_native, [final_native, selection], "geometry")
        add("label_catalog", "label-refinement-catalog", [
            "--selection", selection, "--native", revised_native,
            "--output", f"{prefix}/catalog"], f"{prefix}/catalog/catalog.json",
            [selection, revised_native, source_catalog, source_masks], "geometry")
        stages[-1]["outputs"].extend([
            f"{prefix}/catalog/manifest.json", f"{prefix}/catalog/object_masks.npz",
            f"{prefix}/catalog/raw_object_masks.npz", f"{prefix}/catalog/effective_native.json"])
        artifacts.update(
            source_label_catalog=source_catalog, label_refinement=selection,
            catalog=f"{prefix}/catalog/catalog.json", native_masks=f"{prefix}/catalog/object_masks.npz")
        final_native = f"{prefix}/catalog/effective_native.json"
    if confirm_surface:
        prefix = f"{q}/surface_confirmation"
        source_catalog = artifacts["catalog"]
        source_masks = artifacts["native_masks"]
        if confirmation_settings is None:
            confirmation_settings = f"{q}/surface_confirmation_settings/scene.json"
            add("confirmation_settings", "confirmation-views",
                ["settings", "--native", final_native, "--catalog", source_catalog,
                 "--output", f"{q}/surface_confirmation_settings"], confirmation_settings,
                [final_native, source_catalog, source_masks])
        common = ["--native", final_native, "--catalog", source_catalog,
                  "--settings", confirmation_settings, "--view-budget", confirmation_views,
                  "--alternatives", args.alternatives, "--output", prefix,
                  *(['--independent-reobservation'] if independent_reobservation else [])]
        base_inputs = [final_native, source_catalog, source_masks, confirmation_settings]
        phases = [
            ("measure", "candidates.json", "geometry",
             ['--evidence-pool', surface_evidence_pool] if surface_evidence_pool != 'weak' else []),
            ("plan", "camera_plan.json", "geometry", []),
            ("prepare", "preparation_status.json", "geometry", []),
            ("register", "registration_status.json", "geometry", []),
            ("segment", "segmentation_status.json", detector_runtime,
             ["--model-root", model_root, "--checkpoint", checkpoint,
              "--vocabulary", f"{q}/vocabulary/vocabulary.txt", "--confidence", confidence,
              *detector_args, *up_args]),
            ("match", "matching.json", "geometry", []),
            ("lift", "native/manifest.json", "geometry",
             ['--incremental'] if incremental_confirmation else []),
            ("finish", "catalog/catalog.json", "geometry",
             (["--candidate-pool", surface_candidate_pool] if surface_candidate_pool != "weak" else [])
             + (['--source-core'] if source_core_confirmation else [])),
        ]
        prior_output = None
        for phase, artifact, runtime, extras in phases:
            stage_inputs = [*base_inputs, *([prior_output] if prior_output else [])]
            if phase == "segment":
                stage_inputs += [checkpoint, f"{q}/vocabulary/vocabulary.txt",
                    *([local_refiner / 'model.safetensors', local_refiner / 'config.json',
                       local_refiner / 'processor_config.json'] if mask_refiner == 'sam3'
                      else [local_refiner] if local_refiner else [])]
            add(f"confirmation_{phase}", "confirmation-views", [phase, *common, *extras],
                f"{prefix}/{artifact}", stage_inputs, runtime)
            prior_output = f"{prefix}/{artifact}"
        artifacts.update(source_confirmation_catalog=source_catalog,
            surface_confirmation=f"{prefix}/confirmation/manifest.json",
            catalog=f"{prefix}/catalog/catalog.json", native_masks=f"{prefix}/catalog/object_masks.npz")
    if catalog_identities:
        source_catalog, source_masks = artifacts["catalog"], artifacts["native_masks"]
        prefix = f"{q}/catalog_identities"
        add("catalog_identities", "catalog-identities", [
            "--catalog", source_catalog, "--anchors", anchors,
            *up_args, "--output", prefix], f"{prefix}/catalog.json",
            [source_catalog, source_masks, anchors, args.ply], "geometry")
        stages[-1]["outputs"].extend([
            f"{prefix}/object_masks.npz", f"{prefix}/identity_review.json"])
        artifacts.update(source_identity_catalog=source_catalog,
                         catalog_identity_review=f"{prefix}/identity_review.json",
                         catalog=f"{prefix}/catalog.json", native_masks=f"{prefix}/object_masks.npz")
    if catalog_observations:
        source_catalog, source_masks = artifacts["catalog"], artifacts["native_masks"]
        prefix = f"{q}/catalog_observations"
        add("catalog_observations", "catalog-observations", [
            "--catalog", source_catalog, *up_args, "--output", prefix],
            f"{prefix}/catalog.json", [source_catalog, source_masks, args.ply], "geometry")
        stages[-1]["outputs"].extend([f"{prefix}/object_masks.npz", f"{prefix}/identity_review.json"])
        artifacts.update(source_observation_catalog=source_catalog,
                         catalog_observation_review=f"{prefix}/identity_review.json",
                         catalog=f"{prefix}/catalog.json", native_masks=f"{prefix}/object_masks.npz")
    region_semantics = getattr(args, "region_semantics", False)
    if type(region_semantics) is not bool:
        raise ValueError("region_semantics must be boolean")
    if region_semantics:
        prefix = f"{q}/region_semantics"
        source_catalog, source_masks = artifacts["catalog"], artifacts["native_masks"]
        add("region_semantics", "audit-region-semantics", ["--catalog", source_catalog,
            "--model", str(args.vlm_model), "--output", prefix], f"{prefix}/catalog.json",
            [source_catalog, source_masks, str(args.vlm_model)], "main")
        stages[-1]["outputs"].extend([
            f"{prefix}/object_masks.npz", f"{prefix}/context_masks.npz", f"{prefix}/region_review.json"])
        artifacts.update(source_region_catalog=source_catalog,
            region_review=f"{prefix}/region_review.json", catalog=f"{prefix}/catalog.json",
            native_masks=f"{prefix}/object_masks.npz")
    final_geometry = getattr(args, "final_geometry", False)
    if type(final_geometry) is not bool:
        raise ValueError("final_geometry must be boolean")
    clean_remote_support = getattr(args, "clean_remote_support", False)
    if type(clean_remote_support) is not bool or (clean_remote_support and not final_geometry):
        raise ValueError("clean remote support requires final geometry")
    evidence_cleanup = getattr(args, "evidence_protected_cleanup", False)
    if type(evidence_cleanup) is not bool or (evidence_cleanup and not clean_remote_support):
        raise ValueError("evidence protected cleanup requires clean remote support")
    if clean_remote_support:
        source_catalog, source_masks = artifacts["catalog"], artifacts["native_masks"]
        prefix = f"{q}/support_cleanup"
        add("support_cleanup", "clean-native-support", ["--catalog", source_catalog,
            *(["--protect-evidence"] if evidence_cleanup else []),
            "--output", prefix], f"{prefix}/catalog.json",
            [source_catalog, source_masks, args.ply], "geometry")
        stages[-1]["outputs"].extend([f"{prefix}/object_masks.npz",
            f"{prefix}/removed_masks.npz", f"{prefix}/support_review.json"])
        artifacts.update(source_support_catalog=source_catalog,
            support_cleanup=f"{prefix}/support_review.json",
            catalog=f"{prefix}/catalog.json", native_masks=f"{prefix}/object_masks.npz")
    if final_geometry:
        prefix = f"{q}/final_geometry"
        source_catalog, source_masks = artifacts["catalog"], artifacts["native_masks"]
        add("final_geometry", "final-geometry", ["--catalog", source_catalog,
            *(["--separate-empty"] if preset else []),
            *up_args, "--output", prefix], f"{prefix}/catalog.json",
            [source_catalog, source_masks, args.ply], "geometry")
        stages[-1]["outputs"].extend([
            f"{prefix}/object_masks.npz", f"{prefix}/geometry_review.json"])
        artifacts.update(source_final_geometry_catalog=source_catalog,
                         catalog=f"{prefix}/catalog.json", native_masks=f"{prefix}/object_masks.npz")
    if preset:
        prefix = f"{q}/scene_graph"
        add("scene_graph", "scene-graph", ["--catalog", artifacts["catalog"], *up_args,
            "--output", prefix], f"{prefix}/scene_graph.json",
            [artifacts["catalog"], artifacts["native_masks"]], "geometry")
        artifacts["scene_graph"] = f"{prefix}/scene_graph.json"
    for stage in stages:
        if stage['id'] in ('scene_vocabulary', 'appearance'):
            if vlm_batch_size != 1:
                stage['command'].extend(['--vlm-batch-size', str(vlm_batch_size)])
            if stage['id'] == 'appearance' and compact_panels:
                stage['command'].append('--compact-panels')
            dependency = f'{root}/src/farm_runtime/semantic_refinement.py'
            if dependency not in stage['fingerprint_inputs']:
                stage['fingerprint_inputs'].append(dependency)
    return dict(
        schema_version=1,
        project_root=str(args.project_root),
        scene=dict(id=args.scene_id),
        output=dict(root=str(args.output_root)),
        pipeline=dict(stages=stages),
        artifacts=artifacts,
        quality_profile=dict(
            schema="farm.bounded-quality-profile.v1",
            **(dict(preset=preset, detector_batch=args.detector_batch,
                    emit_debug_visuals=args.emit_debug_visuals) if preset else {}),
            **(dict(workers=_worker_settings(args)) if persistent else {}),
            run_caches=dict(enabled=reuse_run_caches, full_sha256='first lookup and final export',
                            reuse_guard='device/inode/size/mtime/ctime plus fresh sampled SHA256'),
            vlm=dict(backend=vlm_backend, batch_size=vlm_batch_size, compact_panels=compact_panels,
                     **(dict(grouped_query_decode=True) if grouped_query_decode else {})),
            budgets=budgets,
            detector=dict(
                backend=detector,
                checkpoint=str(checkpoint) if checkpoint else None,
                labels_are_hypotheses=True,
                association=("geometry_and_native_view_consensus" if native_consensus else
                             "geometry_and_dinov3" if dinov3 else "geometry"),
                visual_features_used=bool(dinov3),
                **(dict(resolution=resolution) if resolution != 640 else {}),
                **(dict(mask_refiner=mask_refiner, **{f"{mask_refiner}_checkpoint": str(local_refiner)},
                        refiner_scope=('initial_adaptive_and_confirmation' if confirm_surface
                                       else 'initial_and_adaptive_discovery')) if mask_refiner != "none" else {}),
                **(dict(vocabulary_profile=vocabulary_profile) if vocabulary_profile != "legacy" else {}),
            ),
            catalog_identities=dict(enabled=catalog_identities, original_memberships_preserved=True),
            catalog_observations=dict(enabled=catalog_observations, original_memberships_preserved=True),
            label_refinement=label_refinement,
            final_geometry=dict(enabled=final_geometry, membership_preserved=True),
            support_cleanup=dict(enabled=clean_remote_support, removed_rows_saved=True,
                **(dict(evidence_protected=True) if evidence_cleanup else {})),
            region_semantics=dict(enabled=region_semantics, context_masks_preserved=True),
            surface_confirmation=dict(enabled=confirm_surface, candidate_pool=surface_candidate_pool,
                incremental=incremental_confirmation,
                **(dict(evidence_pool=surface_evidence_pool) if surface_evidence_pool != 'weak' else {}),
                **(dict(independent_reobservation=True) if independent_reobservation else {}),
                **(dict(source_core_corroboration=True) if source_core_confirmation else {}),
                **(dict(gpu_descriptor_matching=True) if gpu_descriptor_matching else {}),
                **(dict(cpu_prefetch=True) if prefetch_confirmation else {}),
                views=confirmation_views if confirm_surface else 0,
                settings=str(confirmation_settings) if confirmation_settings else None),
            camera_policy=camera_policy,
            retained_primary_plan=str(retained_primary) if retained_primary else None,
            retained_adaptive_plan=(
                str(retained_adaptive) if retained_adaptive else None
            ),
            separate_scene_surfaces=separate_surfaces,
            depth_consistent_association=depth_consistent,
            explore_uncovered=getattr(args, "explore_uncovered", False),
            **(
                dict(target_independent_timestamps=target_timestamps)
                if target_timestamps
                else {}
            ),
            start="completed registered metric RGBD from existing FARM ingress",
            **(dict(excluded_capture_ids=sorted(set(excluded_captures)))
               if excluded_captures else {}),
            refinement=(
                "bounded other-timestamp crop refinement"
                if crop_budget
                else "disabled by crop budget 0"
            ),
            recovery=(
                dict(
                    candidate_budget=64,
                    unique_rgb_budget=12,
                    timestamps_per_object=2,
                    tracker_crops=2 * recovery_budget,
                    scope_crops=min(8, 2 * recovery_budget),
                    scope="unconfirmed single-timestamp groups",
                )
                if recovery_budget
                else None
            ),
            scope_resolution=(
                "opt-in cross-view identity review; original Gaussian membership and support preserved"
                if crossview_identities else
                "opt-in reviewed whole-object families; separate objects and unclear relations remain separate"
                if whole_objects
                else "preserve nested alternatives; no automatic physical merging"
            ),
            whole_objects=dict(
                enabled=whole_objects or crossview_identities,
                parent_budget=24 if whole_objects else 0,
                crossview_pair_budget=8 if crossview_identities else 0,
                preserve_memberships=crossview_identities,
                catalog_schema=(
                    "farm.quality-object-assembly.v1"
                    if whole_objects or crossview_identities
                    else "farm.quality-scene-catalog.v1"
                ),
                physical_completeness_claimed=False,
            ),
            release_eligible=False,
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)

    def command(name, paths=()):
        q = sub.add_parser(name)
        for field in paths:
            q.add_argument("--" + field, type=Path, required=True)
        q.add_argument("--output", type=Path, required=True)
        return q

    q = command("inputs", ["rgbd"])
    q.add_argument("--exclude-capture-ids", nargs="*", default=[])
    q = command("vocabulary", ["scene", "core"])
    q.add_argument("--max-terms", type=int, default=80)
    q.add_argument("--ensure-person", action="store_true")
    q.add_argument("--vocabulary-profile", choices=("legacy", "v2"), default="legacy")
    q = command("merge")
    q.add_argument("--source", type=Path, action="append", required=True)
    q = command("union", ["primary"])
    q.add_argument("--supplement", type=Path, action="append", required=True)
    q.add_argument("--max-primary-iou", type=float, default=None)
    q = command("cohort", ["validation"])
    q.add_argument("--group-id", type=int, required=True)
    q = command("segment", ["plan", "vocabulary", "model"])
    q.add_argument("--views", type=int, required=True)
    q.add_argument("--world-up", type=float, nargs=3, required=True)
    q = command("native", ["geometry", "ply", "config"])
    q.add_argument('--prepared-input', type=Path)
    q.add_argument('--prefetch-confirmation-settings', type=Path)
    q.add_argument("--exclude-capture-ids", nargs="*", default=[])
    q.add_argument("--separate-scene-surfaces", action="store_true")
    q.add_argument("--recovery-validation", type=Path)
    q.add_argument("--recovery-supplement", type=Path, action="append", default=[])
    q.add_argument("--groups", type=int, default=128)
    q.add_argument("--alternatives", type=int, default=16)
    q.add_argument("--world-up", type=float, nargs=3, required=True)
    q = command("apply-refinement", ["native", "selection"])
    q.add_argument("--reuse-unchanged", action="store_true")
    q.add_argument("--alternatives", type=int, default=16)
    q = command("semantics", ["geometry", "model"])
    q.add_argument("--mask-appearance", action="store_true")
    q.add_argument('--vlm-batch-size', type=int, default=1)
    q.add_argument('--compact-panels', action='store_true')
    q.add_argument(
        "--retain-stage",
        type=Path,
        help="Preserve previous annotations on identical evidence; review changed objects only",
    )
    q.add_argument("--native", type=Path)
    q.add_argument("--groups", type=int, default=64)
    q = command("plan", ["rgbd", "ply", "vlm-model", "project-root", "output-root"])
    q.add_argument("--preset", choices=("farm-v2",))
    q.add_argument("--worker-mode", choices=("persistent", "process"), default="process")
    q.add_argument("--worker-read-root", type=Path, action="append", default=[])
    q.add_argument("--worker-jit-cache", type=Path)
    q.add_argument("--main-image", default="scene_graph:farm-v11-universal-final")
    q.add_argument("--geometry-image", default="farm-prep:portability-v2")
    q.add_argument("--detector-path", type=Path)
    q.add_argument("--emit-debug-visuals", action="store_true")
    q.add_argument("--detector-batch", type=int, choices=range(1, 9), default=1)
    q.add_argument("--exclude-capture-ids", nargs="*", default=[],
                   help="Exclude complete physical captures before vocabulary/discovery and confirmation")
    q.add_argument("--native-config", type=Path,
                   help="Explicit native lifting profile for a new immutable run; default remains v1")
    q.add_argument("--detector-resolution", type=int, default=640)
    q.add_argument("--mask-refiner", choices=("none", "sam2", "sam3"), default="none")
    q.add_argument("--sam2-checkpoint", type=Path)
    q.add_argument("--sam3-checkpoint", type=Path)
    q.add_argument("--vocabulary-profile", choices=("legacy", "v2"), default="legacy")
    q.add_argument("--mask-appearance", action="store_true")
    q.add_argument("--sam-model", type=Path)
    q.add_argument('--vlm-backend', choices=('hf', 'vllm'), default='hf')
    q.add_argument('--grouped-query-decode', action='store_true',
                   help='Use the equivalent efficient-kernel GQA decode layout (HF only)')
    q.add_argument('--vlm-batch-size', type=int, default=1)
    q.add_argument('--compact-panels', action='store_true')
    q.add_argument('--reuse-run-caches', action='store_true',
                   help='Reuse full large-file hashes and exact text PE within this run')
    q.add_argument('--incremental-confirmation', action='store_true')
    q.add_argument("--dinov3", type=Path)
    q.add_argument("--foreground-depth-mode", action="store_true")
    q.add_argument("--detector", choices=("sam3", "yoloe"), default="sam3")
    q.add_argument(
        "--camera-policy", choices=("legacy", "progressive", "horizon"), default="legacy"
    )
    q.add_argument(
        "--retained-primary-plan",
        type=Path,
        help="Preserve compatible initial observations when increasing the view budget",
    )
    q.add_argument(
        "--retained-adaptive-plan",
        type=Path,
        help="Preserve compatible additional observations from a previous run",
    )
    q.add_argument("--include-scene-surfaces", action="store_false",
                   dest="separate_scene_surfaces",
                   help="Keep continuous building-surface candidates in object lifting")
    q.add_argument("--yoloe-model-root", type=Path)
    q.add_argument("--yoloe-checkpoint", type=Path)
    q.add_argument("--yoloe-vocabulary", type=Path)
    q.add_argument("--detector-confidence", type=float, default=0.4)
    q.add_argument("--depth-consistent-association", action="store_true")
    q.add_argument("--catalog-identities", action="store_true",
                   help="Confirm final object aliases through native view consensus; preserve all selected Gaussian rows")
    q.add_argument("--catalog-observations", action="store_true",
                   help="Verify whole-object aliases from visible projections of confirmed masks after catalog identities")
    q.add_argument("--native-view-consensus", action="store_true",
                   help="Experimentally confirm observation identity through original Gaussian contributors in other views")
    q.add_argument("--explore-uncovered", action="store_true", help="Use spare adaptive budget for unseen camera directions and positions")
    q.add_argument("--target-timestamps", type=int, choices=(2, 3, 4),
                   help="Seek independent object confirmations within the adaptive view budget")
    q.add_argument("--region-semantics", action="store_true",
        help="Review broad source regions; preserve confirmed floor selections as context")
    q.add_argument("--clean-remote-support", action="store_true",
                   help="Remove small remote native islands before final geometry; save rejected rows separately")
    q.add_argument("--evidence-protected-cleanup", action="store_true",
                   help="Protect complete multiview-supported components during optional remote cleanup")
    q.add_argument("--final-geometry", action="store_true",
                   help="Refit final observed box yaw after all membership decisions; preserve masks and labels")
    q.add_argument("--surface-confirmation", action="store_true",
                   help="Confirm missing native surface using bounded extra COLMAP views")
    q.add_argument("--confirmation-settings", type=Path,
                   help="Opt in to bounded surface confirmation using the original scene preparation settings")
    q.add_argument('--prefetch-confirmation', action='store_true',
                   help='Prefetch COLMAP after native in an opted-in persistent process')
    q.add_argument("--confirmation-views", type=int, default=16)
    q.add_argument("--surface-candidate-pool", choices=("weak", "extended-native"), default="weak",
                   help="Choose proposals admitted to unchanged surface confirmation gates")
    q.add_argument('--surface-evidence-pool', choices=('weak', 'source-conflicts'), default='weak',
                   help='Optionally schedule extra source views for contradictory source evidence')
    q.add_argument('--surface-reobservation', action='store_true',
                   help='Collect independent source masks with >=6deg parallax, including negative evidence')
    q.add_argument('--source-core-confirmation', action='store_true',
                   help='Corroborate source footprints using frozen geometry and background vetoes')
    q.add_argument('--gpu-descriptor-matching', action='store_true',
                   help='Use exact bounded integer SIFT distances on CUDA during registration')
    q.add_argument("--runtimes", type=Path)
    q.add_argument("--scene-id", required=True)
    q.add_argument(
        "--whole-objects",
        action="store_true",
        help="Opt in to automatic whole/part family review and a separate object assembly catalog",
    )
    q.add_argument(
        "--crossview-identities",
        action="store_true",
        help="Review whole/incomplete scopes across registered views; preserve all original Gaussian memberships",
    )
    q.add_argument(
        "--partial-view-association",
        action="store_true",
        help="Use co-visible surface agreement for observations clipped by the image boundary",
    )
    q.add_argument(
        "--complementary-model-root",
        type=Path,
        help="Opt in to YOLOE supplements on the same selected RGB; runtime model root must match",
    )
    q.add_argument(
        "--complementary-vocabulary",
        type=Path,
        help="YOLOE vocabulary; defaults to the repository YOLOE vocabulary",
    )

    q.add_argument("--world-up", type=float, nargs=3, required=True)
    for field, value in dict(
        recovery_groups=0,
        coverage_groups=0,
        refinement_crops=0,
        initial_views=12,
        adaptive_views=8,
        vocabulary_views=8,
        native_groups=128,
        semantic_groups=64,
        alternatives=16,
    ).items():
        q.add_argument("--" + field.replace("_", "-"), type=int, default=value)
    q.add_argument(
        "--balance-refinement-errors",
        action="store_true",
        help="Opt in to foreground/background error diversity within the existing crop budget",
    )
    q.add_argument(
        "--refinement-reuse",
        type=Path,
        action="append",
        default=[],
        help="Compatible proposal manifests reused by refinement before new inference",
    )
    q.add_argument(
        "--label-refinement", action="store_true",
        help="Opt in to repeated low-score queries of existing named objects after catalog assembly",
    )
    # Resolve preset defaults before the final parse so explicit CLI budgets win.
    options = p.parse_args(argv)
    if getattr(options, "preset", None) == "farm-v2":
        models = options.yoloe_model_root or options.project_root.resolve().parents[1] / ".cache/models"
        q.set_defaults(worker_mode="persistent", detector="yoloe", detector_resolution=1024,
            detector_confidence=.25, detector_batch=4, mask_refiner="sam3", vocabulary_profile="v2",
            yoloe_model_root=models, yoloe_checkpoint=models / "yoloe/yoloe-26x-seg.pt",
            sam3_checkpoint=models / "sam3-tracker", dinov3=options.project_root / "models/dinov3-vits16",
            initial_views=36, adaptive_views=24, semantic_groups=128, camera_policy="horizon",
            foreground_depth_mode=True, depth_consistent_association=True, explore_uncovered=True,
            vlm_backend="vllm", vlm_batch_size=8, compact_panels=True, mask_appearance=True,
            reuse_run_caches=True, incremental_confirmation=True, prefetch_confirmation=True,
            surface_candidate_pool="extended-native", surface_evidence_pool="source-conflicts",
            surface_reobservation=True, source_core_confirmation=True, gpu_descriptor_matching=True,
            catalog_identities=True, catalog_observations=True, crossview_identities=True,
            label_refinement=True, region_semantics=True, clean_remote_support=True,
            evidence_protected_cleanup=True, final_geometry=True)
        options = p.parse_args(argv)
    args = options
    if args.output.exists():
        raise ValueError("new output required")
    if args.phase == "inputs":
        prepare_inputs(args.rgbd, args.output, args.exclude_capture_ids)
    elif args.phase == "vocabulary":
        union_vocabulary(
            args.scene,
            args.core,
            args.output,
            maximum_terms=args.max_terms,
            ensure_person=args.ensure_person,
            vocabulary_profile=args.vocabulary_profile,
        )
    elif args.phase == "merge":
        merge_proposals(args.source, args.output)
    elif args.phase == "union":
        union_proposals(
            args.primary,
            args.supplement,
            args.output,
            maximum_primary_iou=args.max_primary_iou,
        )
    elif args.phase == "cohort":
        validated_cohort(args.validation, args.group_id, args.output)
    elif args.phase == "segment":
        segment(args)
    elif args.phase == "native":
        native(args)
    elif args.phase == "semantics":
        semantics(args)
    elif args.phase == "apply-refinement":
        apply_refinement(args)
    elif args.phase == "plan":
        write_json(args.output, compile_plan(args))
    return 0
