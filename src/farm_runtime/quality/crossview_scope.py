"""Review nested object scopes that never co-occur in one photograph.

Directed surface containment only schedules a visual review. It does not prove
physical ownership: an attached independent device must remain separate.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file, write_json

PROTOCOL = "farm.cross-view-scope-review.v1"
PROMPT = """Review the physical relationship between selected scopes A and B. Sheets 0 and 1 each show ONE real photograph in four columns: full scene context, ORIGINAL COLOR crop, binary selection A, binary selection B. The last three columns are ALIGNED crops of the SAME photograph. Binary diagrams show WHITE selected and BLACK unselected/unknown; white and black are NOT object materials. One diagram is an actual 2D mask. The other contains registered, depth-visible 3D surface sample markers transferred from independent photographs. Headers say which is which. The markers are sparse evidence, NOT a full silhouette; empty regions around them are unknown. Registration supplies location, not object identity. Sheet 2 shows two original photographs and raw masks of the transferred scope. Binary diagram colors are artificial, not object materials. Judge material ONLY in the original color crop.
Describe the physical surfaces actually selected in the aligned columns, then verify them using the independent raw references. Decide whether they are the same single object with different missing surfaces, an integral part of one object, or separate objects. A cabinet and its built-in door or an HVAC front panel can belong to one object. A free-standing box carried on a cart, a poster, a fire extinguisher, an independent attached device, external wires and neighboring machines remain separate. Shared location or similar color alone is insufficient. Do not infer identity from different camera viewpoints or backgrounds: use the registered aligned columns to locate both selections in the same photograph. Do not include unselected neighboring items in your description.
Return ONLY JSON with exactly: observation_a, observation_b, scope_a, scope_b, relation, confidence, reason.
scope_a and scope_b: one_object, integral_part, multiple_objects, structure, unclear.
relation: same_object_different_coverage, integral_a_of_b, integral_b_of_a, separate_objects, unclear.
Use same_object_different_coverage only when both selections represent the SAME single physical object with some surfaces missing. Use integral_a_of_b or integral_b_of_a only when the part is visibly built into that one whole object. A separate independent device mounted on an object is NOT an integral part. Use unclear if the selected surfaces or their attachment cannot be established. confidence: high, medium, low. Observations and reason must be nonempty descriptions grounded in the selected pixels and markers."""


@dataclass(frozen=True)
class ScopePolicy:
    minimum_partial_containment: float = 0.90
    minimum_partial_proximity: float = 0.50
    minimum_whole_coverage: float = 0.15
    maximum_whole_coverage: float = 0.85
    minimum_visible_fraction: float = 0.15
    minimum_visible_points: int = 20
    minimum_independent_timestamps: int = 2


def find_candidates(geometry, evidence, known_ids=None, policy=ScopePolicy()):
    """Require directed containment at two physical times on each side.

    Same-view pairs belong to the existing paired scope workflow. Opposite
    directions are ambiguous, and no label or final owned mask enters selection.
    """
    nodes = {n["id"]: n for n in geometry["nodes"]}
    groups = {
        g["id"]: g
        for g in geometry["groups"]
        if g["independent_timestamps"] >= policy.minimum_independent_timestamps
        and (known_ids is None or g["id"] in known_ids)
    }
    lookup = {n: gid for gid, group in groups.items() for n in group["members"]}
    pool = defaultdict(list)

    def enough(direction):
        return (
            direction["surface_visible"] >= policy.minimum_visible_points
            and direction["visible_fraction"] >= policy.minimum_visible_fraction
        )

    for row in evidence["candidate_pairs"]:
        a, b = row["a"], row["b"]
        ga, gb = lookup.get(a), lookup.get(b)
        if (
            ga is None
            or gb is None
            or ga == gb
            or "directions" not in row
            or nodes[a]["timestamp"] == nodes[b]["timestamp"]
        ):
            continue
        for k, (partial, whole) in enumerate(((a, b), (b, a))):
            forward, reverse = row["directions"][k], row["directions"][1 - k]
            near = row["surface_agreement"][k]
            if (
                enough(forward)
                and enough(reverse)
                and forward["mask_agreement"] >= policy.minimum_partial_containment
                and near >= policy.minimum_partial_proximity
                and policy.minimum_whole_coverage
                <= reverse["mask_agreement"]
                < policy.maximum_whole_coverage
            ):
                pool[lookup[whole], lookup[partial]].append(
                    dict(
                        whole_node=whole,
                        partial_node=partial,
                        whole_timestamp=nodes[whole]["timestamp"],
                        partial_timestamp=nodes[partial]["timestamp"],
                        partial_in_whole=forward["mask_agreement"],
                        whole_in_partial=reverse["mask_agreement"],
                        partial_near_whole=near,
                    )
                )
    result = []
    for (whole, partial), proof in pool.items():
        wt = {p["whole_timestamp"] for p in proof}
        pt = {p["partial_timestamp"] for p in proof}
        if min(len(wt), len(pt)) < policy.minimum_independent_timestamps:
            continue
        wf = {nodes[n]["frame"] for n in groups[whole]["members"]}
        pf = {nodes[n]["frame"] for n in groups[partial]["members"]}
        if wf & pf:
            continue
        result.append(
            dict(
                whole_id=whole,
                partial_id=partial,
                whole_timestamps=sorted(wt),
                partial_timestamps=sorted(pt),
                supporting_pairs=proof,
                score=len(wt) + len(pt),
            )
        )
    reverse_pairs = {(r["partial_id"], r["whole_id"]) for r in result}
    return sorted(
        (r for r in result if (r["whole_id"], r["partial_id"]) not in reverse_pairs),
        key=lambda r: (-r["score"], r["whole_id"], r["partial_id"]),
    )


def validate_response(raw, image_ids=None):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate response field")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique_fields)
    fields = {
        "observation_a",
        "observation_b",
        "scope_a",
        "scope_b",
        "relation",
        "confidence",
        "reason",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("exact cross-view scope response fields required")
    for key in ("observation_a", "observation_b", "reason"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError("visible descriptions required")
    scopes = {"one_object", "integral_part", "multiple_objects", "structure", "unclear"}
    relations = {
        "same_object_different_coverage",
        "integral_a_of_b",
        "integral_b_of_a",
        "separate_objects",
        "unclear",
    }
    if (
        any(value[key] not in scopes for key in ("scope_a", "scope_b"))
        or value["relation"] not in relations
    ):
        raise ValueError("invalid scope/relation")
    if value["confidence"] not in {"high", "medium", "low"}:
        raise ValueError("invalid confidence")
    expected = {
        "same_object_different_coverage": ("one_object", "one_object"),
        "integral_a_of_b": ("integral_part", "one_object"),
        "integral_b_of_a": ("one_object", "integral_part"),
    }
    if (
        value["relation"] in expected
        and (value["scope_a"], value["scope_b"]) != expected[value["relation"]]
    ):
        raise ValueError("positive relation contradicts physical scope")
    return value


def pair_accepted(responses, whole, partial):
    if len(responses) != 2:
        return False
    seen, meanings = set(), set()
    for row in responses:
        order = row["scope_order"]
        if len(order) != 2 or set(order) != {whole, partial}:
            raise ValueError("response order changed candidate identity")
        seen.add(tuple(order))
        if row.get("validation_error") is not None or row.get("parsed") is None:
            return False
        parsed = validate_response(row["raw"])
        if parsed != row["parsed"]:
            raise ValueError("parsed response differs from raw output")
        if parsed["confidence"] != "high":
            return False
        whole_letter = "a" if order[0] == whole else "b"
        relation = parsed["relation"]
        if parsed["scope_" + whole_letter] != "one_object":
            return False
        if relation == "same_object_different_coverage":
            meanings.add("alias")
        elif relation == (
            "integral_b_of_a" if whole_letter == "a" else "integral_a_of_b"
        ):
            meanings.add("integral")
        else:
            return False
    return seen == {(whole, partial), (partial, whole)} and len(meanings) == 1


def reference_nodes(candidate, inputs, side):
    ids = {row[side + "_node"] for row in candidate["supporting_pairs"]}
    chosen, times = [], set()
    for nid in sorted(ids, key=lambda n: (-inputs.nodes[n]["mask_pixels"], n)):
        timestamp = inputs.nodes[nid]["timestamp"]
        if timestamp not in times:
            chosen.append(nid)
            times.add(timestamp)
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise ValueError("two independent reference views required")
    return chosen


def make_sheet(inputs, node_ids, letter):
    from farm_runtime.angular_discovery import rotate_image

    sheet = Image.new("RGB", (1440, 820), "#111827")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    draw.text(
        (12, 10),
        f"Scope {letter}: context / original crop / binary selection",
        fill="white",
        font=font,
    )
    sources = []
    for row_id, nid in enumerate(node_ids):
        node = inputs.nodes[nid]
        observation = inputs.observations[node["frame"]]
        source = observation["source_image"]
        turns = observation["applied_quarter_turns"]
        photo = np.asarray(Image.open(checked_file(source)).convert("RGB"))
        photo = Image.fromarray(rotate_image(photo, turns))
        mask = rotate_image(inputs.mask(node), turns)
        h, w = mask.shape
        yy, xx = np.where(mask)
        pad = max(8, round(0.18 * max(np.ptp(xx), np.ptp(yy))))
        box = [
            max(0, int(xx.min()) - pad),
            max(0, int(yy.min()) - pad),
            min(w, int(xx.max()) + pad + 1),
            min(h, int(yy.max()) + pad + 1),
        ]
        crop_box = tuple(
            round(v * (photo.width / w if i % 2 == 0 else photo.height / h))
            for i, v in enumerate(box)
        )
        context = photo.copy()
        ImageDraw.Draw(context).rectangle(
            crop_box, outline="#ffae30", width=max(2, round(photo.width / 400))
        )
        crop = photo.crop(crop_box)
        tile_mask = np.asarray(
            Image.fromarray(mask[box[1] : box[3], box[0] : box[2]]).resize(
                crop.size, Image.Resampling.NEAREST
            )
        )
        shaded = np.repeat((tile_mask.astype(np.uint8) * 255)[..., None], 3, axis=2)
        for col, tile in enumerate((context, crop, Image.fromarray(shaded))):
            scale = min(466 / tile.width, 340 / tile.height)
            tile = tile.resize(
                (max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
                Image.Resampling.LANCZOS,
            )
            sheet.paste(
                tile,
                (
                    col * 480 + (480 - tile.width) // 2,
                    row_id * 390 + 70 + (340 - tile.height) // 2,
                ),
            )
        draw.text(
            (12, row_id * 390 + 43),
            f"{letter}, independent view {row_id + 1}",
            fill="white",
            font=font,
        )
        sources.append(
            dict(
                node_id=nid,
                timestamp=node["timestamp"],
                frame=node["frame"],
                source_image=source,
                raw_masks=observation["mask_artifact"],
            )
        )
    return sheet, sources


def make_aligned_sheet(inputs, whole_node, partial_nodes, order, whole, partial):
    """Display only depth-visible transferred samples; never fill their hull."""
    from farm_runtime.angular_discovery import rotate_image
    from farm_runtime.proposal_geometry import project_evidence

    node = inputs.nodes[whole_node]
    obs = inputs.observations[node["frame"]]
    raw = inputs.mask(node)
    frame = inputs.frame(node["frame"])
    points = np.concatenate([inputs.clouds[f"node_{n:04d}"] for n in partial_nodes])
    projection = project_evidence(points, raw, **frame, include_point_indices=True)
    xy = projection["surface_pixels_xy"]
    transferred = np.zeros(raw.shape, bool)
    transferred[xy[:, 1], xy[:, 0]] = True
    turns = obs["applied_quarter_turns"]
    masks = {whole: rotate_image(raw, turns), partial: rotate_image(transferred, turns)}
    photo = Image.fromarray(
        rotate_image(
            np.asarray(Image.open(checked_file(obs["source_image"])).convert("RGB")),
            turns,
        )
    )
    h, w = masks[whole].shape
    yy, xx = np.where(masks[whole] | masks[partial])
    pad = max(8, round(0.18 * max(np.ptp(xx), np.ptp(yy))))
    box = [
        max(0, int(xx.min()) - pad),
        max(0, int(yy.min()) - pad),
        min(w, int(xx.max()) + pad + 1),
        min(h, int(yy.max()) + pad + 1),
    ]
    original_box = tuple(
        round(v * (photo.width / w if i % 2 == 0 else photo.height / h))
        for i, v in enumerate(box)
    )
    crop = photo.crop(original_box)
    context = photo.copy()
    ImageDraw.Draw(context).rectangle(
        original_box, outline="#ffae30", width=max(2, round(photo.width / 400))
    )
    sheet = Image.new("RGB", (1600, 550), "#111827")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    tiles = [context, crop]
    labels = ["Full real photograph", "Original color crop"]
    for letter, oid in zip(("A", "B"), order):
        mask = masks[oid][box[1] : box[3], box[0] : box[2]]
        selection = np.asarray(
            Image.fromarray(mask).resize(crop.size, Image.Resampling.NEAREST)
        )
        arr = np.repeat((selection.astype(np.uint8) * 255)[..., None], 3, axis=2)
        tiles.append(Image.fromarray(arr))
        labels.append(
            letter
            + (
                ": raw 2D selection"
                if oid == whole
                else ": registered 3D sample markers"
            )
        )
    draw.text(
        (12, 10),
        "Aligned columns: both scopes located in this same photograph",
        font=font,
        fill="white",
    )
    for col, (tile, label) in enumerate(zip(tiles, labels)):
        scale = min(386 / tile.width, 450 / tile.height)
        tile = tile.resize(
            (max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
            Image.Resampling.LANCZOS,
        )
        sheet.paste(
            tile, (col * 400 + (400 - tile.width) // 2, 85 + (450 - tile.height) // 2)
        )
        draw.text((col * 400 + 8, 48), label, font=font, fill="white")
    sources = []
    for nid in [whole_node, *partial_nodes]:
        n = inputs.nodes[nid]
        o = inputs.observations[n["frame"]]
        sources.append(
            dict(
                node_id=nid,
                timestamp=n["timestamp"],
                frame=n["frame"],
                source_image=o["source_image"],
                raw_masks=o["mask_artifact"],
            )
        )
    return (
        sheet,
        sources,
        dict(
            target_node=whole_node,
            transferred_nodes=partial_nodes,
            visible_samples=len(xy),
            visible_pixels=int(transferred.sum()),
            projection_mask_created_by_hull=False,
            depth=inputs.depth_artifacts[node["frame"]],
        ),
    )


def review_decisions(pair_reviews):
    parents = {}
    for pair in pair_reviews:
        whole, partial = pair["candidate"]["whole_id"], pair["candidate"]["partial_id"]
        row = parents.setdefault(
            whole,
            dict(
                parent_id=whole,
                parent_scope="unclear",
                accepted=False,
                integral_ids=[],
                separate_ids=[],
                label=None,
                caption=None,
            ),
        )
        if pair_accepted(pair["responses"], whole, partial):
            row["accepted"] = True
            row["parent_scope"] = "single_whole_object"
            row["integral_ids"].append(partial)
        elif any(
            r.get("parsed", {}).get("relation") == "separate_objects"
            for r in pair["responses"]
            if r.get("parsed")
        ):
            row["separate_ids"].append(partial)
    return list(parents.values())


def validate_review(review):
    """Bind automatic assembly to the original evidence and both raw responses."""
    if review.get("review_protocol") != PROTOCOL or review.get("prepare_only"):
        raise ValueError("completed cross-view review required")
    if review.get("evidence_presentation") != "registered-binary-view-v1":
        raise ValueError("aligned binary evidence required for automatic application")
    if checked_file(review["prompt"]).read_text() != PROMPT:
        raise ValueError("review prompt differs from the supported protocol")
    if review.get("model_config"):
        checked_file(review["model_config"])
    geometry = json.loads(checked_file(review["source_geometry"]).read_text())
    evidence = json.loads(checked_file(geometry["evidence_artifact"]).read_text())
    catalog = json.loads(checked_file(review["source_catalog"]).read_text())
    if review["source_geometry"] != catalog["object_id_namespace"]["geometry"]:
        raise ValueError("review geometry belongs to another catalog")
    candidates = find_candidates(
        geometry, evidence, {o["object_id"] for o in catalog["objects"]}
    )
    if review["policy"] != asdict(ScopePolicy()) or review["candidates"] != candidates:
        raise ValueError("cross-view candidate evidence changed")
    for pair in review["pair_reviews"]:
        if pair["candidate"] not in candidates:
            raise ValueError("unknown reviewed pair")
        for response in pair["responses"]:
            for sheet in response["sheets"]:
                checked_file(sheet["image"])
                for source in sheet["sources"]:
                    checked_file(source["source_image"])
                    checked_file(source["raw_masks"])
    if review["decisions"] != review_decisions(review["pair_reviews"]):
        raise ValueError("assembly decisions differ from raw consensus")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("catalog", "model", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--pair-budget", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() or not 1 <= args.pair_budget <= 32:
        raise ValueError("new output and pair budget in 1..32 required")
    start = time.monotonic()
    from farm_runtime.quality.surface_evidence import SurfaceInputs

    catalog = json.loads(args.catalog.read_text())
    if (
        catalog.get("schema") != "farm.quality-scene-catalog.v1"
        or catalog.get("closed_test_opened") is not False
    ):
        raise ValueError("development scene catalog required")
    source_geometry = catalog["object_id_namespace"]["geometry"]
    inputs = SurfaceInputs(checked_file(source_geometry))
    evidence = json.loads(
        checked_file(inputs.geometry["evidence_artifact"]).read_text()
    )
    candidates = find_candidates(
        inputs.geometry, evidence, {o["object_id"] for o in catalog["objects"]}
    )
    args.output.mkdir(parents=True)
    (args.output / "images").mkdir()
    (args.output / "prompt.txt").write_text(PROMPT)
    reviewer, pairs = None, []
    batch = int(os.environ.get('FARM_VLM_BATCH_SIZE', '1'))
    if not 1 <= batch <= 8:
        raise ValueError('scope review batch must be in 1..8')
    requests, pending = [], []

    def flush():
        if requests:
            answers = reviewer.ask_many(requests, validate_response, max_new_tokens=650)
            for record, answer in zip(pending, answers, strict=True):
                record.update(answer)
            requests.clear()
            pending.clear()

    for candidate in candidates[: args.pair_budget]:
        whole, partial = candidate["whole_id"], candidate["partial_id"]
        references = {
            whole: reference_nodes(candidate, inputs, "whole"),
            partial: reference_nodes(candidate, inputs, "partial"),
        }
        responses = []
        for order_id, order in enumerate(((whole, partial), (partial, whole))):
            sheets, descriptors = [], []
            whole_refs = (
                references[whole]
                if order_id == 0
                else list(reversed(references[whole]))
            )
            partial_refs = (
                references[partial]
                if order_id == 0
                else list(reversed(references[partial]))
            )
            prepared = []
            for nid in whole_refs:
                sheet, sources, projection = make_aligned_sheet(
                    inputs, nid, partial_refs, order, whole, partial
                )
                prepared.append((sheet, sources, projection))
            letter = "A" if order[0] == partial else "B"
            sheet, sources = make_sheet(inputs, partial_refs, letter)
            prepared.append((sheet, sources, None))
            for image_index, (sheet, sources, projection) in enumerate(prepared):
                path = (
                    args.output
                    / "images"
                    / f"pair_{whole:06d}_{partial:06d}_order_{order_id}_sheet_{image_index}.jpg"
                )
                sheet.save(path, quality=91)
                sheets.append(sheet)
                descriptors.append(
                    dict(
                        image=describe_file(path),
                        sources=sources,
                        projection=projection,
                    )
                )
            if args.prepare_only:
                response = dict(raw=None, parsed=None, validation_error="prepare_only")
            else:
                if reviewer is None:
                    from farm_runtime.semantic_refinement import LocalObjectReviewer

                    reviewer = LocalObjectReviewer(args.model)
                if batch > 1:
                    requests.append(dict(prompt=PROMPT, images=sheets, image_ids=[0, 1, 2]))
                    response = {}
                else:
                    response = reviewer.ask(
                        PROMPT, sheets, [0, 1, 2], validate_response, max_new_tokens=650
                    )
            responses.append(
                dict(scope_order=list(order), sheets=descriptors, **response)
            )
            if requests:
                pending.append(responses[-1])
                if len(requests) == batch:
                    flush()
        pairs.append(dict(candidate=candidate, responses=responses))
    flush()
    for pair in pairs:
        candidate, responses = pair["candidate"], pair["responses"]
        whole, partial = candidate["whole_id"], candidate["partial_id"]
        print(
            json.dumps(
                dict(
                    whole=whole,
                    partial=partial,
                    accepted=pair_accepted(responses, whole, partial),
                )
            ),
            flush=True,
        )
    result = dict(
        schema="farm.scope-family-review.v1",
        review_protocol=PROTOCOL,
        evidence_presentation="registered-binary-view-v1",
        source_catalog=describe_file(args.catalog),
        source_geometry=source_geometry,
        prompt=describe_file(args.output / "prompt.txt"),
        model_path=str(args.model),
        model_config=describe_file(args.model / "config.json") if reviewer else None,
        policy=asdict(ScopePolicy()),
        candidates=candidates,
        pair_reviews=pairs,
        decisions=review_decisions(pairs),
        deferred=candidates[args.pair_budget :],
        source_world_up=None,
        prepare_only=args.prepare_only,
        total_seconds=time.monotonic() - start,
        detector_labels_used_as_truth=False,
        physical_family_auto_applied=False,
        closed_test_opened=False,
        release_eligible=False,
    )
    if not args.prepare_only:
        validate_review(result)
    write_json(args.output / "manifest.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
