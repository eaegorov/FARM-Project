"""Re-query an already localized object after naming; never discover new IDs.

Low detector scores produce candidates, not calibrated semantic confidence.
Two independent times must agree on a material scope change. Existing reviewed
families remain intact. Native replay and guarded catalog export are separate.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from farm_runtime.quality.mask_refinement import checked_file
from farm_runtime.quality_baseline import describe_file, write_json

POLICY = dict(
    resolution=640,
    confidence=0.05,
    nms_iou=0.5,
    proposal_containment=0.70,
    minimum_old_fraction=0.10,
    minimum_physical_times=2,
    minimum_containment=0.90,
    maximum_retained_fraction=0.90,
)


def read(path):
    return json.loads(Path(path).read_text())


def native_bank_path(native):
    reports = [read(checked_file(p)) for p in native["reports"]]
    return checked_file(
        next(r for r in reports if r["mode"] == "exclusions_on")["bank"]
    )


def raw_mask(source):
    result = None
    for item in source["source_masks"]:
        with np.load(checked_file(item["mask"]), allow_pickle=False) as a:
            shape = tuple(int(x) for x in a["raw_shape"])
            mask = (
                np.unpackbits(a["raw_bits"], bitorder="little")[
                    : np.prod(shape)
                ].reshape(shape)
                > 0
            )
        if result is not None and mask.shape != result.shape:
            raise ValueError("inconsistent source mask grids")
        result = mask if result is None else result | mask
    if result is None:
        raise ValueError("empty source observation")
    exclusion = np.load(checked_file(source["exclusion"]), allow_pickle=False)
    if exclusion.shape != result.shape:
        raise ValueError("exclusion grid changed")
    return result & ~exclusion


def prepare(native_path, catalog_path, bank_path, output):
    from farm_runtime.quality.native_observations import load_prepared
    from farm_runtime.quality.scope_assembly import coalesce_owned_memberships
    from farm_runtime.quality.surface_confirmation import load_bank

    if output.exists():
        raise ValueError("query output must be new")
    native, catalog = read(native_path), read(catalog_path)
    run, _, source = load_prepared(checked_file(native["input"]))
    if (
        catalog.get("closed_test_opened") is not False
        or source.get("closed_test_opened") is not False
        or catalog["source_ply"]["sha256"] != source["source_ply"]["sha256"]
        or catalog["meters_per_scene_unit"] != run.meters_per_scene_unit
        or catalog["object_id_namespace"]["geometry"]["sha256"]
        != source["source_geometry"]["sha256"]
    ):
        raise ValueError(
            "catalog and native observations do not share their source namespace"
        )
    bank_path = bank_path or native_bank_path(native)
    bank = load_bank(bank_path)
    families = {
        o["object_id"]: o["object_family"]["member_ids"]
        for o in catalog["objects"]
        if o.get("object_family")
    }
    merged = coalesce_owned_memberships(bank, families)
    descriptor = dict(catalog["native_mask_bank"])
    descriptor["path"] = str(catalog_path.parent / descriptor["path"])
    catalog_bank = load_bank(checked_file(descriptor))
    if any(not np.array_equal(merged[k], catalog_bank[k]) for k in merged):
        raise ValueError(
            "current raw bank must reproduce the catalog after its recorded aliases"
        )
    counts = {
        int(g): int(bank["indptr"][i + 1] - bank["indptr"][i])
        for i, g in enumerate(bank["object_ids"])
    }
    objects = {o["object_id"]: o for o in source["objects"]}
    frames = {f["image_id"]: f for f in source["frames"]}
    rows, deferred = [], []
    for obj in catalog["objects"]:
        gid = obj["object_id"]
        members = obj.get("object_family", {}).get("member_ids", [gid])
        label = obj.get("label") or ""
        reason = None
        if not isinstance(label, str) or not label.strip():
            reason = "no_current_name"
        elif not sum(counts.get(g, 0) for g in members):
            reason = "no_current_native_surface"
        by_frame = defaultdict(list)
        for member in members:
            for item in objects.get(member, {}).get("masks", []):
                by_frame[item["image_id"]].append(item)
        sources = []
        for fid, items in sorted(by_frame.items()):
            f = frames[fid]
            item = dict(
                frame_id=fid,
                source_name=f["name"],
                physical_timestamp=run.frame(fid).physical_timestamp,
                source=f["source"],
                source_masks=items,
                exclusion=f["exclusion"],
                turns=f["applied_quarter_turns"],
            )
            if raw_mask(item).any():
                sources.append(item)
        if (
            len({s["physical_timestamp"] for s in sources})
            < POLICY["minimum_physical_times"]
        ):
            reason = reason or "fewer_than_two_physical_times"
        if reason:
            deferred.append(dict(object_id=gid, reason=reason))
        else:
            rows.append(
                dict(
                    object_id=gid,
                    members=members,
                    current_label=label.strip(),
                    sources=sources,
                )
            )
    output.mkdir(parents=True)
    vocabulary = output / "vocabulary.txt"
    vocabulary.write_text("\n".join(sorted({r["current_label"] for r in rows})) + "\n")
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.label-refinement-input.v1",
            source_native=describe_file(native_path),
            source_input=native["input"],
            source_catalog=describe_file(catalog_path),
            source_current_bank=describe_file(bank_path),
            vocabulary=describe_file(vocabulary),
            policy=POLICY,
            rows=rows,
            deferred=deferred,
            closed_test_opened=False,
            release_eligible=False,
            scope="all retained observations of existing named objects; no new cameras or object IDs",
        ),
    )


def mask_metrics(old, proposed):
    if old.dtype != bool or proposed.dtype != bool or old.shape != proposed.shape:
        raise ValueError("aligned binary masks required")
    intersection = int((old & proposed).sum())
    area, previous = int(proposed.sum()), int(old.sum())
    return dict(
        intersection=intersection,
        area=area,
        old_area=previous,
        containment=intersection / max(1, area),
        old_fraction=intersection / max(1, previous),
        iou=intersection / max(1, int((old | proposed).sum())),
    )


def decode_proposal(record, archive, shape):
    h, w = record["shape_hw"]
    x0, y0, x1, y1 = record["grid_window_xyxy"]
    if (
        any(type(v) is not int for v in [h, w, x0, y0, x1, y1])
        or not 0 <= x0 < x1 <= w
        or not 0 <= y0 < y1 <= h
        or max(h, w) > POLICY["resolution"]
    ):
        raise ValueError("invalid source-aligned detector grid")
    tile = archive[record["logit_key"]]
    if tile.shape != (y1 - y0, x1 - x0) or not np.isfinite(tile).all():
        raise ValueError("invalid mask logits")
    result = np.zeros((h, w), bool)
    result[y0:y1, x0:x1] = tile > 0
    return (
        np.asarray(
            Image.fromarray(result.astype("uint8")).resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST
            )
        )
        > 0
    )


def infer(input_path, checkpoint, model_root, output):
    import torch
    from ultralytics.engine.model import Model
    from farm_runtime.quality.yoloe_modern import load_text_model, soft_mask_predictor

    if output.exists():
        raise ValueError("proposal output must be new")
    packet = read(input_path)
    if (
        packet.get("schema") != "farm.label-refinement-input.v1"
        or packet["policy"] != POLICY
    ):
        raise ValueError("unsupported immutable query input")
    vocabulary = checked_file(packet["vocabulary"])
    output.mkdir(parents=True)
    start = time.monotonic()
    groups = defaultdict(list)
    for row in packet["rows"]:
        groups[row["current_label"]].append(row)
    rows, arrays, provenance = [], {}, None
    if groups:
        model, provenance = load_text_model(checkpoint, vocabulary, model_root)
        embeddings = model.model.pe.detach().clone()
        names = vocabulary.read_text().splitlines()
        predictor = soft_mask_predictor()
        cache = {}
        for label, objects in sorted(groups.items()):
            position = names.index(label)
            model.set_classes([label], embeddings[:, position : position + 1])
            predictions = {}
            for obj in objects:
                row = dict(object_id=obj["object_id"], label=label, sources=[])
                for source in obj["sources"]:
                    key = (source["source"]["path"], source["turns"])
                    if key not in cache:
                        with Image.open(checked_file(source["source"])) as im:
                            rgb = np.rot90(
                                np.asarray(im.convert("RGB")), source["turns"]
                            )
                        h, w = rgb.shape[:2]
                        scale = min(1.0, POLICY["resolution"] / max(h, w))
                        cache[key] = Image.fromarray(rgb).resize(
                            (round(w * scale), round(h * scale)),
                            Image.Resampling.BILINEAR,
                        )
                    if key not in predictions:
                        pred = Model.predict(
                            model,
                            source=cache[key],
                            imgsz=POLICY["resolution"],
                            conf=POLICY["confidence"],
                            iou=POLICY["nms_iou"],
                            agnostic_nms=True,
                            max_det=200,
                            device=0,
                            retina_masks=True,
                            verbose=False,
                            save=False,
                            predictor=predictor,
                            nms=None,
                        )[0]
                        predictions[key] = [
                            (
                                np.rot90(
                                    logit.detach().float().cpu().numpy(),
                                    -source["turns"],
                                ),
                                float(box.conf.item()),
                            )
                            for logit, box in zip(
                                (
                                    pred.farm_mask_logits
                                    if pred.farm_mask_logits is not None
                                    else []
                                ),
                                pred.boxes,
                            )
                        ]
                    old = raw_mask(source)
                    exclusion = np.load(
                        checked_file(source["exclusion"]), allow_pickle=False
                    )
                    proposals = []
                    for j, (logits, score) in enumerate(predictions[key]):
                        logits = logits.astype(np.float16)
                        binary = (
                            np.asarray(
                                Image.fromarray((logits > 0).astype("uint8")).resize(
                                    (old.shape[1], old.shape[0]),
                                    Image.Resampling.NEAREST,
                                )
                            )
                            > 0
                        )
                        binary &= ~exclusion
                        metrics = mask_metrics(old, binary)
                        if not metrics["intersection"]:
                            continue
                        y, x = np.where(logits > 0)
                        x0, x1 = max(0, int(x.min()) - 2), min(
                            logits.shape[1], int(x.max()) + 3
                        )
                        y0, y1 = max(0, int(y.min()) - 2), min(
                            logits.shape[0], int(y.max()) + 3
                        )
                        array_key = f'object_{obj["object_id"]}_frame_{source["frame_id"]}_proposal_{j}'
                        arrays[array_key] = logits[y0:y1, x0:x1].astype(np.float16)
                        proposals.append(
                            dict(
                                index=j,
                                score=score,
                                shape_hw=list(logits.shape),
                                grid_window_xyxy=[x0, y0, x1, y1],
                                logit_key=array_key,
                                **metrics,
                                eligible=metrics["containment"]
                                >= POLICY["proposal_containment"]
                                and metrics["old_fraction"]
                                >= POLICY["minimum_old_fraction"],
                            )
                        )
                    eligible = [p for p in proposals if p["eligible"]]
                    chosen = (
                        max(eligible, key=lambda p: p["score"])["index"]
                        if eligible
                        else None
                    )
                    row["sources"].append(
                        dict(
                            frame_id=source["frame_id"],
                            proposals=proposals,
                            selected_index=chosen,
                        )
                    )
                rows.append(row)
                print(
                    json.dumps(
                        dict(
                            object_id=obj["object_id"],
                            query=label,
                            observations=len(row["sources"]),
                        )
                    ),
                    flush=True,
                )
        torch.cuda.synchronize()
    archive = output / "proposals.npz"
    np.savez_compressed(archive, **arrays)
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.label-refinement-proposals.v1",
            source_input=describe_file(input_path),
            masks=describe_file(archive),
            model=provenance,
            policy=POLICY,
            rows=rows,
            complete=True,
            seconds=time.monotonic() - start,
            closed_test_opened=False,
            release_eligible=False,
        ),
    )


def scope_decision(members, observations):
    """Repeated camera crops at one timestamp cannot authorize scope changes."""
    if len(members) != 1:
        return dict(
            candidate=False,
            reason="preserve_reviewed_family",
            supporting_times=[],
            usable_frames=[],
        )
    usable = [
        r
        for r in observations
        if r["metrics"] is not None
        and r["metrics"]["containment"] >= POLICY["minimum_containment"]
    ]
    times = sorted(
        {
            r["physical_timestamp"]
            for r in usable
            if r["metrics"]["old_fraction"] < POLICY["maximum_retained_fraction"]
        }
    )
    candidate = len(times) >= POLICY["minimum_physical_times"]
    return dict(
        candidate=candidate,
        reason=(
            "multi_view_scope_candidate"
            if candidate
            else "no_repeated_material_scope_change"
        ),
        supporting_times=times,
        usable_frames=[r["frame_id"] for r in usable],
    )


def select(input_path, proposal_path, output):
    from farm_runtime.quality.native_observations import (
        load_prepared,
        write_native_mask,
    )

    if output.exists():
        raise ValueError("selection output must be new")
    packet, proposals = read(input_path), read(proposal_path)
    if (
        packet.get("schema") != "farm.label-refinement-input.v1"
        or proposals.get("schema") != "farm.label-refinement-proposals.v1"
        or proposals["source_input"]["sha256"] != describe_file(input_path)["sha256"]
        or packet["policy"] != POLICY
        or proposals["policy"] != POLICY
        or proposals.get("complete") is not True
    ):
        raise ValueError("query/proposal provenance mismatch")
    original_native = read(checked_file(packet["source_native"]))
    if original_native["input"] != packet["source_input"]:
        raise ValueError("query native input changed")
    _, _, source = load_prepared(checked_file(packet["source_input"]))
    native = deepcopy(source)
    objects = {o["object_id"]: o for o in native["objects"]}
    config = read(checked_file(original_native["config"]))
    by_id = {r["object_id"]: r for r in proposals["rows"]}
    if len(by_id) != len(proposals["rows"]) or set(by_id) != {
        r["object_id"] for r in packet["rows"]
    }:
        raise ValueError("missing or duplicated query objects")
    output.mkdir(parents=True)
    masks = output / "masks"
    masks.mkdir()
    decisions, observations, quarantined, changed = [], [], [], []
    with np.load(checked_file(proposals["masks"]), allow_pickle=False) as archive:
        for row in packet["rows"]:
            pred = by_id[row["object_id"]]
            if pred["label"] != row["current_label"]:
                raise ValueError("query name changed")
            frames = {s["frame_id"]: s for s in row["sources"]}
            if len({p["frame_id"] for p in pred["sources"]}) != len(
                pred["sources"]
            ) or {p["frame_id"] for p in pred["sources"]} != set(frames):
                raise ValueError("query observations changed")
            evidence, decoded = [], {}
            for p in pred["sources"]:
                f = frames[p["frame_id"]]
                candidate = next(
                    (v for v in p["proposals"] if v["index"] == p["selected_index"]),
                    None,
                )
                metrics = None
                if candidate is not None:
                    eligible = [v for v in p["proposals"] if v["eligible"]]
                    if (
                        not eligible
                        or max(eligible, key=lambda v: v["score"])["index"]
                        != p["selected_index"]
                    ):
                        raise ValueError("proposal ranking changed")
                    mask = decode_proposal(candidate, archive, raw_mask(f).shape)
                    mask &= ~np.load(checked_file(f["exclusion"]), allow_pickle=False)
                    metrics = mask_metrics(raw_mask(f), mask)
                    if (
                        not POLICY["confidence"] <= candidate["score"] <= 1
                        or any(
                            not np.isclose(metrics[k], candidate[k], atol=1e-8, rtol=0)
                            for k in metrics
                        )
                        or metrics["containment"] < POLICY["proposal_containment"]
                        or metrics["old_fraction"] < POLICY["minimum_old_fraction"]
                    ):
                        raise ValueError(
                            "candidate pixels, score or spatial evidence changed"
                        )
                    decoded[p["frame_id"]] = mask
                elif p["selected_index"] is not None:
                    raise ValueError("selected proposal absent")
                evidence.append(
                    dict(
                        frame_id=p["frame_id"],
                        physical_timestamp=f["physical_timestamp"],
                        metrics=metrics,
                    )
                )
            decision = scope_decision(row["members"], evidence)
            decisions.append(
                dict(object_id=row["object_id"], label=row["current_label"], **decision)
            )
            if not decision["candidate"]:
                continue
            gid = row["object_id"]
            old = objects[gid]["masks"]
            new = []
            for fid in decision["usable_frames"]:
                matching = [m for m in old if m["image_id"] == fid]
                if len(matching) != 1:
                    raise ValueError("native object/frame source is not unique")
                record = deepcopy(matching[0])
                shape = decoded[fid].shape
                record["mask"] = write_native_mask(
                    masks / f"{gid:06d}_{fid:06d}.npz",
                    decoded[fid],
                    shape,
                    config["mask"]["erosion_pixels"],
                )
                record["source_kind"] = "existing_label_query_refinement"
                record["query_provenance"] = dict(
                    source=describe_file(proposal_path), frame_id=fid
                )
                new.append(record)
                observations.append(
                    dict(
                        object_id=gid,
                        image_id=fid,
                        selected=True,
                        original=matching[0]["mask"],
                        mask=record["mask"],
                    )
                )
            if (
                len({m["physical_timestamp_ns"] for m in new})
                < POLICY["minimum_physical_times"]
            ):
                raise ValueError("scope candidate lost independent confirmation")
            omitted = [m for m in old if m["image_id"] not in decision["usable_frames"]]
            quarantined.extend(
                dict(
                    object_id=gid,
                    observation=m,
                    reason="query_unconfirmed_after_repeated_scope_change",
                )
                for m in omitted
            )
            changed.append(gid)
            objects[gid]["masks"] = new
    if native["frames"] != source["frames"] or native["split"] != source["split"]:
        raise ValueError("label refinement cannot change cameras or split")
    native["label_refinement"] = dict(
        source_input=packet["source_input"],
        source_proposals=describe_file(proposal_path),
        policy=POLICY,
        changed_object_ids=changed,
        quarantined_observations=quarantined,
        labels_are_hypotheses=True,
        semantic_correctness_proven=False,
    )
    new_input = output / "input.json"
    write_json(new_input, native)
    load_prepared(new_input)
    write_json(
        output / "manifest.json",
        dict(
            schema="farm.label-refinement-selection.v1",
            input=packet["source_input"],
            config=original_native["config"],
            source_native=packet["source_native"],
            source_catalog=packet["source_catalog"],
            source_current_bank=packet["source_current_bank"],
            output_input=describe_file(new_input),
            source_proposals=describe_file(proposal_path),
            policy=POLICY,
            decisions=decisions,
            changed_object_ids=changed,
            observations=observations,
            quarantined_observations=quarantined,
            closed_test_opened=False,
            release_eligible=False,
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    q = commands.add_parser("prepare")
    for name in ["native", "catalog", "output"]:
        q.add_argument("--" + name, type=Path, required=True)
    q.add_argument("--bank", type=Path)
    q = commands.add_parser("infer")
    for name in ["input", "checkpoint", "model-root", "output"]:
        q.add_argument("--" + name, type=Path, required=True)
    q = commands.add_parser("select")
    for name in ["input", "proposals", "output"]:
        q.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "prepare":
        prepare(a.native, a.catalog, a.bank, a.output)
    elif a.action == "infer":
        infer(a.input, a.checkpoint, a.model_root, a.output)
    else:
        select(a.input, a.proposals, a.output)
