"""Prepare registered evidence and compare cached SAM refinement proposals."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from farm_runtime.angular_discovery import rotate_image, upright_quarter_turns
from farm_runtime.quality_baseline import describe_file, write_json


def prepare(args):
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.common import load_run, open_graphdeco_ply
    from farm_runtime.quality.camera_refinement import apply_camera_refinement
    from farm_runtime.quality.lift_review import read_bank

    run = apply_camera_refinement(load_run(args.run, allow_legacy=True), args.cameras)
    split = json.loads(args.split.read_text())
    packet = json.loads(args.packet.read_text())
    config, _ = lift.load_config(args.config)
    bank = read_bank(args.bank)
    source = open_graphdeco_ply(args.ply)
    if describe_file(args.ply)["sha256"] != packet["source_ply"]["sha256"]:
        raise ValueError("wrong source PLY")
    gs = lift.load_gaussians(source, run.meters_per_scene_unit)
    args.output.mkdir(parents=True)
    (args.output / "crops").mkdir()
    (args.output / "seeds").mkdir()
    started = time.monotonic()
    rows = []
    for obj in run.objects:
        if obj.object_id not in bank:
            continue
        observations = defaultdict(list)
        for obs in obj.observations:
            frame = run.frame(obs.image_id)
            if frame.physical_timestamp in split["build_timestamps"]:
                if packet["split_by_timestamp"].get(frame.frame_id) not in (
                    "train",
                    "dev",
                ):
                    raise ValueError("reserved timestamp requested")
                observations[obs.image_id].append(obs)
        for image_id, obs in sorted(observations.items()):
            frame = run.frame(image_id)
            decoded, _, _, _ = lift._load_view_masks(
                run, frame, {obj.object_id: obs}, config
            )
            raw = decoded[obj.object_id]["raw"]
            probability = lift.reverse_render(
                gs, run, frame, [obj.object_id], {obj.object_id: bank[obj.object_id]}
            )[0][..., 0]
            yy, xx = np.where(probability >= 0.1)
            if len(xx) < 8:
                continue
            h, w = raw.shape
            margin = max(20, int(0.25 * max(xx.max() - xx.min(), yy.max() - yy.min())))
            x0, x1 = max(0, int(xx.min()) - margin), min(w, int(xx.max()) + margin + 1)
            y0, y1 = max(0, int(yy.min()) - margin), min(h, int(yy.max()) + margin + 1)
            path = args.images / frame.source_image
            with Image.open(path) as im:
                im = im.convert("RGB")
                source_box = [
                    round(x0 * im.width / w),
                    round(y0 * im.height / h),
                    round(x1 * im.width / w),
                    round(y1 * im.height / h),
                ]
                crop = im.crop(source_box)
            turns = upright_quarter_turns(
                frame.T_world_cam[:3, :3].T,
                args.world_up,
                image_point=[float(np.median(xx)), float(np.median(yy))],
                intrinsics=frame.K,
            )["applied_quarter_turns_ccw"]
            prob_crop = np.asarray(
                Image.fromarray(probability[y0:y1, x0:x1]).resize(
                    crop.size, Image.Resampling.BILINEAR
                )
            )
            raw_crop = np.asarray(
                Image.fromarray(raw[y0:y1, x0:x1]).resize(
                    crop.size, Image.Resampling.NEAREST
                )
            )
            rgb = rotate_image(np.asarray(crop), turns)
            prob_crop, raw_crop = rotate_image(prob_crop, turns), rotate_image(
                raw_crop, turns
            )
            name = f"{obj.object_id:06d}_{image_id:06d}"
            rgb_path = args.output / "crops" / (name + ".jpg")
            seed_path = args.output / "seeds" / (name + ".npz")
            Image.fromarray(rgb).save(rgb_path, quality=95)
            np.savez_compressed(
                seed_path, probability=prob_crop.astype(np.float16), legacy=raw_crop
            )
            rows.append(
                dict(
                    object_id=obj.object_id,
                    image_id=image_id,
                    timestamp=frame.frame_id,
                    physical_timestamp_ns=int(frame.physical_timestamp),
                    source_image=describe_file(path),
                    crop_grid_xyxy=[x0, y0, x1, y1],
                    crop_source_xyxy=source_box,
                    grid_shape_hw=[h, w],
                    turns=turns,
                    crop=describe_file(rgb_path),
                    seeds=describe_file(seed_path),
                    foreground_pixels=len(xx),
                    clipped=bool(
                        xx.min() == 0
                        or yy.min() == 0
                        or xx.max() == w - 1
                        or yy.max() == h - 1
                    ),
                )
            )
        print(
            json.dumps(
                dict(
                    object_id=obj.object_id,
                    prepared=sum(r["object_id"] == obj.object_id for r in rows),
                )
            ),
            flush=True,
        )
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.object-refinement-evidence.v1",
            observations=rows,
            run=str(args.run),
            bank=describe_file(args.bank),
            split=describe_file(args.split),
            cameras=describe_file(args.cameras),
            source_ply=describe_file(args.ply),
            source_commit=args.source_commit,
            seconds=time.monotonic() - started,
            legacy_heldout_used=False,
            reserved_test_opened=False,
        ),
    )


def sam_inference_contract(model, backend, *, model_config=None, model_weights=None):
    """Bind cached proposals to model bytes, preprocessing code and libraries."""
    from importlib.metadata import version

    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "segmentation_refinement.py",
        root / "concept_segmentation.py",
        root / "angular_discovery.py",
    ]
    return dict(
        version=1,
        backend=backend,
        model_config=(model_config or describe_file(model / "config.json"))["sha256"],
        model_weights=(model_weights or describe_file(model / "model.safetensors"))[
            "sha256"
        ],
        auxiliary_model_files={
            p.name: describe_file(p)["sha256"]
            for p in sorted(model.iterdir())
            if p.is_file() and p.name not in ("config.json", "model.safetensors")
        },
        implementation={p.name: describe_file(p)["sha256"] for p in files},
        libraries={
            name: version(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "numpy",
                "Pillow",
                "scipy",
                "tokenizers",
                "safetensors",
            )
        },
    )


def sam_request_key(row, concepts):
    import hashlib

    request = {
        key: row[key]
        for key in (
            "timestamp",
            "physical_timestamp_ns",
            "crop_grid_xyxy",
            "crop_source_xyxy",
            "grid_shape_hw",
            "turns",
        )
    }
    request.update(
        {key: row[key]["sha256"] for key in ("crop", "seeds", "source_image")}
    )
    request["concepts"] = concepts
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sam_reuse_index(paths, contract):
    from farm_runtime.quality.mask_refinement import checked_file

    index, sources = {}, []
    for path in paths:
        doc = json.loads(path.read_text())
        if (
            doc.get("schema") != "farm.sam-refinement-proposals.v1"
            or doc.get("release_eligible") is not False
        ):
            raise ValueError("development SAM proposal cache required")
        descriptor = describe_file(path)
        compatible = doc.get("inference_contract") == contract
        sources.append(dict(manifest=descriptor, compatible=compatible))
        if not compatible:
            # Old outputs lack the preprocessing/runtime fingerprint. They
            # remain valid evidence but are not automatically trusted as cache.
            continue
        evidence = json.loads(checked_file(doc["evidence"]).read_text())
        if (
            evidence.get("reserved_test_opened") is not False
            or evidence.get("legacy_heldout_used") is not False
        ):
            raise ValueError("build-only proposal cache required")
        evidence_rows = {
            (r["object_id"], r["image_id"]): r for r in evidence["observations"]
        }
        concepts = (
            json.loads(checked_file(doc["prompts"]).read_text())
            if contract["backend"] == "concept"
            else None
        )
        for row in doc["observations"]:
            source = evidence_rows[row["object_id"], row["image_id"]]
            query = concepts[str(row["object_id"])] if concepts is not None else None
            key = sam_request_key(source, query)
            if sam_request_key(row, query) != key or row.get("inference_key") != key:
                raise ValueError("cached SAM request differs from its frozen evidence")
            index.setdefault(key, (row, descriptor))
    return index, sources


def reuse_sam_row(row, cached, descriptor, output, probability):
    """Copy/link arrays, retaining current evidence and explicit old provenance."""
    import errno
    import os
    import shutil
    from farm_runtime.quality.mask_refinement import checked_file

    archive = checked_file(cached["masks"])
    with np.load(archive, allow_pickle=False) as data:
        if not np.array_equal(data["baseline"], probability >= 0.1):
            raise ValueError("cached baseline differs from current seed")
        for candidate in cached["candidates"]:
            mask, logits = data[candidate["key"]], data[candidate["soft_logit_key"]]
            if (
                mask.dtype != np.bool_
                or mask.shape != probability.shape
                or logits.shape != mask.shape
                or not np.isfinite(logits).all()
            ):
                raise ValueError("invalid cached SAM mask/logit arrays")
    name = Path(row["crop"]["path"]).stem
    destinations = {}
    for field, folder, suffix in (
        ("masks", "masks", ".npz"),
        ("visual", "visuals", ".jpg"),
    ):
        source = archive if field == "masks" else checked_file(cached[field])
        destination = output / folder / (name + suffix)
        try:
            os.link(source, destination)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EROFS):
                raise
            shutil.copyfile(source, destination)
        destinations[field] = describe_file(destination)
    return dict(
        row,
        candidates=cached["candidates"],
        display_candidates=cached["display_candidates"],
        **destinations,
        inference_key=cached["inference_key"],
        reused_from=dict(
            manifest=descriptor,
            object_id=cached["object_id"],
            image_id=cached["image_id"],
        ),
        seconds=0.0,
        peak_allocated_mib=0.0,
        encoder_calls=0,
    )


def sam(args):
    from farm_runtime.segmentation_refinement import (
        CachedSAMRefiner,
        prompt_variants,
        candidate_score,
    )
    from farm_runtime.quality.mask_refinement import checked_file

    evidence = json.loads(args.evidence.read_text())
    if (
        evidence.get("reserved_test_opened") is not False
        or evidence.get("legacy_heldout_used") is not False
    ):
        raise ValueError("build-only development evidence required")
    args.output.mkdir(parents=True)
    (args.output / "masks").mkdir()
    (args.output / "visuals").mkdir()
    started = time.monotonic()
    concepts = None
    if args.backend == "concept":
        from farm_runtime.concept_segmentation import CachedSAMConceptRefiner

        if args.prompts is None:
            raise ValueError("concept refinement requires an explicit prompt manifest")
        concepts = json.loads(args.prompts.read_text())
        if any(
            not isinstance(v, list)
            or not 1 <= len(v) <= 3
            or any(not isinstance(t, str) or not t.strip() for t in v)
            for v in concepts.values()
        ):
            raise ValueError("one to three nonempty text concepts per object required")
        if any(str(r["object_id"]) not in concepts for r in evidence["observations"]):
            raise ValueError("every crop object needs concept prompts")
    model_config = describe_file(args.model / "config.json")
    model_weights = describe_file(args.model / "model.safetensors")
    contract = sam_inference_contract(
        args.model, args.backend, model_config=model_config, model_weights=model_weights
    )
    reuse, reuse_sources = sam_reuse_index(
        getattr(args, "reuse_proposals", []) or [], contract
    )
    model, load_seconds = None, 0.0
    rows, skipped = [], []
    chosen = evidence["observations"]
    if args.limit:
        chosen = sorted(chosen, key=lambda r: (-r["foreground_pixels"], r["image_id"]))[
            : args.limit
        ]
    for index, row in enumerate(chosen):
        image = Image.open(checked_file(row["crop"])).convert("RGB")
        with np.load(checked_file(row["seeds"]), allow_pickle=False) as seeds:
            probability = seeds["probability"].astype(np.float32)
        variants = prompt_variants(probability)
        if not variants:
            skipped.append(
                dict(
                    object_id=row["object_id"],
                    image_id=row["image_id"],
                    reason="insufficient_foreground_support",
                )
            )
            continue
        if concepts is not None:
            variants = [
                dict(name=f"concept_{i}", text=text)
                for i, text in enumerate(concepts[str(row["object_id"])])
            ]
        inference_key = sam_request_key(
            row, concepts[str(row["object_id"])] if concepts is not None else None
        )
        if inference_key in reuse:
            cached, descriptor = reuse[inference_key]
            rows.append(
                reuse_sam_row(row, cached, descriptor, args.output, probability)
            )
            continue
        if model is None:
            import torch

            load_started = time.monotonic()
            model = (
                CachedSAMConceptRefiner(args.model)
                if concepts is not None
                else CachedSAMRefiner(args.model)
            )
            torch.cuda.synchronize()
            load_seconds = time.monotonic() - load_started
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        candidates = model.predict(image, variants)
        torch.cuda.synchronize()
        name = Path(row["crop"]["path"]).stem
        arrays = {"baseline": probability >= 0.1}
        proposals = []
        core = probability >= max(0.2, 0.65 * float(probability.max()))
        for rank, candidate in enumerate(candidates):
            logits = candidate.pop("logits")
            mask = logits > 0
            coverage = float((mask & core).sum() / max(1, core.sum()))
            ratio = float(mask.sum() / max(1, arrays["baseline"].sum()))
            candidate.update(
                key=f"candidate_{rank}",
                core_coverage=coverage,
                area_ratio=ratio,
                geometry_eligible=bool(
                    coverage >= 0.9
                    and 0.3 <= ratio <= 3.0
                    and candidate.get("prompt_consistent", True)
                ),
            )
            candidate["soft_logit_key"] = candidate["key"] + "_logits"
            arrays[candidate["soft_logit_key"]] = logits.astype(np.float16)
            arrays[candidate["key"]] = mask
            proposals.append(candidate)
        path = args.output / "masks" / (name + ".npz")
        np.savez_compressed(path, **arrays)
        shown = [dict(key="baseline", variant="baseline", predicted_iou=0.0)]
        for variant in variants:
            candidates_v = [p for p in proposals if p["variant"] == variant["name"]]
            shown.append(
                max(
                    candidates_v,
                    key=lambda c: (c["geometry_eligible"], candidate_score(c)),
                )
            )
        canvas = Image.new("RGB", (400 * len(shown), 500), "#111827")
        draw = ImageDraw.Draw(canvas)
        for col, candidate in enumerate(shown):
            mask = arrays[candidate["key"]]
            rgb = np.asarray(image).copy()
            rgb[mask] = (rgb[mask] * 0.6 + np.array([40, 210, 255]) * 0.4).astype(
                np.uint8
            )
            tile = Image.fromarray(rgb)
            tile.thumbnail((390, 440))
            canvas.paste(
                tile,
                (col * 400 + (390 - tile.width) // 2, 40 + (440 - tile.height) // 2),
            )
            draw.text(
                (col * 400 + 8, 12), f"{col}: {candidate['variant']}", fill="white"
            )
        visual = args.output / "visuals" / (name + ".jpg")
        canvas.save(visual, quality=92)
        rows.append(
            dict(
                **row,
                candidates=proposals,
                display_candidates=shown,
                masks=describe_file(path),
                visual=describe_file(visual),
                inference_key=inference_key,
                seconds=time.monotonic() - tick,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                encoder_calls=1,
            )
        )
        if (index + 1) % 10 == 0:
            print(json.dumps(dict(done=index + 1, total=len(chosen))), flush=True)
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.sam-refinement-proposals.v1",
            observations=rows,
            skipped=skipped,
            evidence=describe_file(args.evidence),
            model_config=model_config,
            backend=args.backend,
            prompts=describe_file(args.prompts) if args.prompts else None,
            model_weights=model_weights,
            model_load_seconds=load_seconds,
            inference_contract=contract,
            reuse_sources=reuse_sources,
            reused_observations=sum("reused_from" in row for row in rows),
            source_image_encoder_calls=sum(row["encoder_calls"] for row in rows),
            no_inference_reason=(
                "empty_crop_schedule"
                if not chosen
                else (
                    "all_requests_reused"
                    if rows and all("reused_from" in row for row in rows)
                    else "insufficient_foreground_support" if model is None else None
                )
            ),
            total_seconds=time.monotonic() - started,
            release_eligible=False,
        ),
    )


def materialize(args):
    from tools.farm_shaper_bridge.common import (
        load_run,
        resolve_mask_path,
        load_mask_pair,
    )
    from farm_runtime.quality.camera_refinement import apply_camera_refinement
    from farm_runtime.quality.mask_refinement import checked_file
    from farm_runtime.segmentation_refinement import (
        select_mask_proposal,
        restore_crop_mask,
    )

    proposals = json.loads(args.proposals.read_text())
    evidence = json.loads(checked_file(proposals["evidence"]).read_text())
    split = json.loads(checked_file(evidence["split"]).read_text())
    run = apply_camera_refinement(
        load_run(Path(evidence["run"]), allow_legacy=True),
        checked_file(evidence["cameras"]),
    )
    review = json.loads(args.review.read_text()) if args.review else {"objects": []}
    if args.review and review.get("schema") != "farm.local-object-review.v1":
        raise ValueError(
            "mask choices require a mask-review manifest, not semantic roles"
        )
    if (
        args.review
        and review["proposals"]["sha256"] != describe_file(args.proposals)["sha256"]
    ):
        raise ValueError("review belongs to different proposals")
    decisions = {}
    for obj in review["objects"]:
        if obj["parsed"] is not None:
            for row in obj["parsed"]["views"]:
                decisions[(obj["object_id"], row["image_id"])] = row["choice"]
    observations = defaultdict(list)
    for obj in run.objects:
        for observation in obj.observations:
            observations[(obj.object_id, observation.image_id)].append(observation)
    args.output.mkdir(parents=True)
    (args.output / "masks").mkdir()
    masks, audit = [], []
    for row in proposals["observations"]:
        key = (row["object_id"], row["image_id"])
        frame = run.frame(row["image_id"])
        if (
            frame.physical_timestamp not in split["build_timestamps"]
            or frame.physical_timestamp in split["heldout_timestamps"]
        ):
            raise ValueError("only build observations may be refined")
        with np.load(checked_file(row["masks"]), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        selected, reason = select_mask_proposal(
            row, arrays, decisions.get(key), key in decisions
        )
        audit.append(
            dict(object_id=key[0], image_id=key[1], selected=selected, reason=reason)
        )
        if selected is None:
            continue
        raw, inlier = np.zeros(frame.depth_size, bool), np.zeros(frame.depth_size, bool)
        sources = []
        for obs in observations[key]:
            source_path = resolve_mask_path(run, obs)
            child_raw, child_inlier, _ = load_mask_pair(source_path, frame.depth_size)
            raw |= child_raw
            inlier |= child_inlier
            sources.append(describe_file(source_path))
        box, local = restore_crop_mask(arrays[selected], row)
        x0, y0, x1, y1 = box
        raw[y0:y1, x0:x1] = local
        inlier &= raw
        h, w = raw.shape
        path = args.output / "masks" / f"{key[0]:06d}_{key[1]:06d}.npz"
        np.savez_compressed(
            path,
            image_shape=np.array([h, w]),
            raw_bits=np.packbits(raw, bitorder="little"),
            raw_shape=np.array([h, w]),
            raw_bbox_xyxy=np.array([0, 0, w, h]),
            inlier_bits=np.packbits(inlier, bitorder="little"),
            inlier_shape=np.array([h, w]),
            inlier_bbox_xyxy=np.array([0, 0, w, h]),
        )
        masks.append(
            dict(
                object_id=key[0],
                image_id=key[1],
                physical_timestamp_ns=frame.timestamp_ns,
                mask=describe_file(path),
                original_masks=sources,
                selected=selected,
                reason=reason,
            )
        )
    write_json(
        args.output / "manifest.json",
        dict(
            schema="farm.build-mask-refinement.v1",
            run_success_sha256=run.success_sha256,
            meters_per_scene_unit=run.meters_per_scene_unit,
            masks=masks,
            audit=audit,
            split=evidence["split"],
            cameras=evidence["cameras"],
            proposals=describe_file(args.proposals),
            review=describe_file(args.review) if args.review else None,
            heldout_masks_unchanged=True,
            reserved_test_opened=False,
            release_eligible=False,
        ),
    )
    print(json.dumps(dict(selected=len(masks), total=len(audit))))


def orient(args):
    """Reorient cached build evidence without rerendering the scene."""
    from tools.farm_shaper_bridge.common import load_run
    from farm_runtime.quality.camera_refinement import apply_camera_refinement

    source = json.loads(args.evidence.read_text())
    run = apply_camera_refinement(
        load_run(Path(source["run"]), allow_legacy=True),
        Path(source["cameras"]["path"]),
    )
    if (
        describe_file(Path(source["cameras"]["path"]))["sha256"]
        != source["cameras"]["sha256"]
    ):
        raise ValueError("source cameras changed")
    args.output.mkdir(parents=True)
    (args.output / "crops").mkdir()
    (args.output / "seeds").mkdir()
    rows = []
    for row in source["observations"]:
        for field in ("crop", "seeds", "source_image"):
            if (
                describe_file(Path(row[field]["path"]))["sha256"]
                != row[field]["sha256"]
            ):
                raise ValueError("evidence changed")
        frame = run.frame(row["image_id"])
        with np.load(row["seeds"]["path"], allow_pickle=False) as seed:
            probability = rotate_image(seed["probability"], -row["turns"])
            legacy = rotate_image(seed["legacy"], -row["turns"])
        y, x = np.where(probability >= 0.1)
        x0, y0, x1, y1 = row["crop_grid_xyxy"]
        pixel = [
            x0 + float(np.median(x)) * (x1 - x0) / probability.shape[1],
            y0 + float(np.median(y)) * (y1 - y0) / probability.shape[0],
        ]
        orientation = upright_quarter_turns(
            frame.T_world_cam[:3, :3].T,
            args.world_up,
            image_point=pixel,
            intrinsics=frame.K,
        )
        turns = orientation["applied_quarter_turns_ccw"]
        with Image.open(row["source_image"]["path"]) as im:
            rgb = np.asarray(im.convert("RGB").crop(row["crop_source_xyxy"]))
        crop = args.output / "crops" / Path(row["crop"]["path"]).name
        seeds = args.output / "seeds" / Path(row["seeds"]["path"]).name
        Image.fromarray(rotate_image(rgb, turns)).save(crop, quality=95)
        np.savez_compressed(
            seeds,
            probability=rotate_image(probability, turns),
            legacy=rotate_image(legacy, turns),
        )
        rows.append(
            dict(
                row,
                turns=turns,
                orientation=orientation,
                crop=describe_file(crop),
                seeds=describe_file(seeds),
            )
        )
    write_json(
        args.output / "manifest.json",
        dict(
            source,
            observations=rows,
            reoriented_from=describe_file(args.evidence),
            world_up=args.world_up,
        ),
    )


def scope_context_image(row, *, context_scale=None, mark_target=True):
    """Locate the target on real source RGB, optionally bounding nearby context."""
    from farm_runtime.quality.mask_refinement import checked_file

    if context_scale is not None and (
        type(context_scale) not in (int, float)
        or not np.isfinite(context_scale)
        or not 1 <= context_scale <= 8
    ):
        raise ValueError("context scale must be finite and between 1 and 8")
    with Image.open(checked_file(row["source_image"])) as source:
        context = source.convert("RGB")
    box = row["crop_source_xyxy"]
    if (
        len(box) != 4
        or any(type(v) is not int for v in box)
        or not 0 <= box[0] < box[2] <= context.width
        or not 0 <= box[1] < box[3] <= context.height
        or type(row["turns"]) is not int
        or row["turns"] not in range(4)
    ):
        raise ValueError("valid source crop and quarter turns required")
    if mark_target:
        ImageDraw.Draw(context).rectangle(
            (box[0], box[1], box[2] - 1, box[3] - 1),
            outline="#ffd84d",
            width=max(1, round(max(context.size) / 350)),
        )
    if context_scale is not None:
        # Bound context in original coordinates before the common upright rotation.
        # Clipping at image boundaries adds no padding or fabricated pixels.
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        rx = (box[2] - box[0]) * context_scale / 2
        ry = (box[3] - box[1]) * context_scale / 2
        context = context.crop(
            (
                max(0, int(np.floor(cx - rx))),
                max(0, int(np.floor(cy - ry))),
                min(context.width, int(np.ceil(cx + rx))),
                min(context.height, int(np.ceil(cy + ry))),
            )
        )
    return Image.fromarray(rotate_image(np.asarray(context), row["turns"]))


def review_image(
    image, row, *, semantic_only=False, scope=False, context=None, mask_appearance=False,
    compact_panels=False,
):
    """Build the requested visual evidence without fabricated mask candidates."""
    from farm_runtime.quality.mask_refinement import checked_file

    if compact_panels and not (scope and mask_appearance and context is not None):
        raise ValueError('compact panels require source context and masked RGB scope')

    with np.load(checked_file(row["masks"]), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if semantic_only or scope:
        mask = arrays["baseline"]
        if mask.dtype != np.bool_ or mask.shape != (image.height, image.width):
            raise ValueError("baseline mask must match the RGB crop")
        photo = image.copy()
        yy, xx = np.where(mask)
        if len(xx) and not scope:
            ImageDraw.Draw(photo).rectangle(
                (int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())),
                outline="#ffd84d",
                width=max(1, round(max(image.size) / 350)),
            )
        if not scope:
            return photo
        # Keep synthetic annotation colors out of appearance evidence.
        silhouette = Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")
        if mask_appearance:
            # Preserve actual target RGB; hide only outside-mask pixels on a
            # neutral background. Do not tint target colors or complete its shape.
            masked_rgb = np.full((image.height, image.width, 3), 128, np.uint8)
            masked_rgb[mask] = np.asarray(image)[mask]
            target_panel = Image.fromarray(masked_rgb)
            target_title = "MASKED PHOTO: TARGET RGB, GRAY = HIDDEN"
        else:
            target_panel = silhouette
            target_title = "MASK DIAGRAM: WHITE = TARGET"
        panels = [(photo, "PHOTO: APPEARANCE"), (target_panel, target_title)]
        if compact_panels:
            if not mask_appearance or context is None:
                raise ValueError('compact panels require source context and masked RGB')
            panels = [(context, 'PHOTO CONTEXT'), (target_panel, 'MASKED PHOTO')]
            canvas = Image.new('RGB', (768, 410), '#111827')
            draw = ImageDraw.Draw(canvas)
            for col, (tile, title) in enumerate(panels):
                tile = ImageOps.contain(tile, (372, 372), method=Image.Resampling.LANCZOS)
                canvas.paste(tile, (col * 384 + (384 - tile.width) // 2,
                                   32 + (372 - tile.height) // 2))
                draw.text((col * 384 + 8, 8), title, fill='white')
            return canvas
        if context is not None:
            panels.insert(0, (context, "SCENE CONTEXT: TARGET LOCATION"))
        canvas = Image.new("RGB", (520 * len(panels), 550), "#111827")
        draw = ImageDraw.Draw(canvas)
        for col, (tile, title) in enumerate(panels):
            if context is not None:
                # Fill the available visual tokens; enlargement adds no detail.
                tile = ImageOps.contain(
                    tile,
                    (508, 508),
                    method=(
                        Image.Resampling.NEAREST
                        if tile is silhouette
                        else Image.Resampling.LANCZOS
                    ),
                )
            else:
                tile.thumbnail((508, 508))
            canvas.paste(
                tile,
                (col * 520 + (508 - tile.width) // 2, 32 + (508 - tile.height) // 2),
            )
            draw.text(
                (col * 520 + 8, 8),
                title,
                fill="white",
            )
        return canvas
    canvas = Image.new("RGB", (1750, 400), "#111827")
    draw = ImageDraw.Draw(canvas)
    for col in range(5):
        rgb = np.asarray(image).copy()
        if col:
            mask = arrays[row["display_candidates"][col - 1]["key"]]
            if mask.dtype != np.bool_ or mask.shape != rgb.shape[:2]:
                raise ValueError("candidate mask must match the RGB crop")
            rgb[mask] = (rgb[mask] * 0.6 + np.array([40, 210, 255]) * 0.4).astype(
                np.uint8
            )
        tile = Image.fromarray(rgb)
        tile.thumbnail((342, 360))
        canvas.paste(
            tile, (col * 350 + (342 - tile.width) // 2, 30 + (360 - tile.height) // 2)
        )
        draw.text(
            (col * 350 + 8, 8), "PHOTO" if not col else str(col - 1), fill="white"
        )
    return canvas


def vlm(args):
    import torch
    from farm_runtime.quality.mask_refinement import checked_file
    from farm_runtime.semantic_refinement import (
        LocalObjectReviewer,
        retry_invalid_answer,
        select_review_views,
        REVIEW_PROMPT,
        SEMANTIC_PROMPT,
        SCOPE_PROMPT,
        validate_scope,
        APPEARANCE_PROMPT,
        MASKED_APPEARANCE_PROMPT,
        COMPACT_MASKED_APPEARANCE_PROMPT,
        appearance_prompt,
        validate_appearance,
        validate_semantics,
        validate_review,
    )

    proposals = json.loads(args.proposals.read_text())
    scope = getattr(args, "scope", False)
    appearance = getattr(args, "compact_semantics", False)
    mask_appearance = getattr(args, "mask_appearance", False)
    compact_panels = getattr(args, 'compact_panels', False)
    batch_size = getattr(args, 'vlm_batch_size', 1)
    if type(batch_size) is not int or not 1 <= batch_size <= 8:
        raise ValueError('VLM batch size must be an integer in 1..8')
    if compact_panels and not (appearance and mask_appearance):
        raise ValueError('compact panels require masked compact semantics')
    if mask_appearance and not appearance:
        raise ValueError("masked appearance requires --compact-semantics")
    scope_input = scope or appearance
    context_scale = getattr(args, "context_scale", None)
    contextual = (
        getattr(args, "scope_context", False) or appearance or context_scale is not None
    )
    if contextual and not scope_input:
        raise ValueError("scene context requires --scope or --compact-semantics")
    if scope_input and (
        proposals.get("schema") != "farm.object-scope-evidence.v1"
        or proposals.get("reserved_test_opened") is not False
    ):
        raise ValueError(
            "scope/appearance review requires development-only spatial-group evidence"
        )
    prompt = (
        (COMPACT_MASKED_APPEARANCE_PROMPT if compact_panels else
         MASKED_APPEARANCE_PROMPT if mask_appearance else APPEARANCE_PROMPT)
        if appearance
        else (
            SCOPE_PROMPT
            if scope
            else SEMANTIC_PROMPT if args.semantic_only else REVIEW_PROMPT
        )
    )
    if contextual and not appearance:
        prompt = prompt.replace("Each sheet has two panels:", "Each sheet includes:")
        prompt = (
            "SCENE CONTEXT is original source RGB with a yellow rectangle locating "
            "the PHOTO crop. Use it to understand nearby structure and possible parents. "
            "PHOTO is enlarged for inspection; this adds no visual detail. "
            "Describe the physical target, never the sheet, annotation or camera views. "
            + prompt
        )
    args.output.mkdir(parents=True)
    (args.output / "visuals").mkdir()
    (args.output / "prompt.txt").write_text(prompt)
    started = time.monotonic()
    groups = defaultdict(list)
    for row in proposals["observations"]:
        groups[row["object_id"]].append(row)
    prompts = {}
    if compact_panels and proposals.get("source_native_input"):
        native = json.loads(checked_file(proposals["source_native_input"]).read_text())
        prompts = {row["object_id"]: appearance_prompt(prompt, row.get("geometry"),
                   scale_verified=native.get("scale_verified") is True) for row in native["objects"]}
    # Verify and prepare every selected image before loading the large VLM.
    prepared = []
    for object_id, observations in sorted(groups.items()):
        if scope_input:
            chosen = observations[: args.views]  # Already selected by scope-evidence.
            if len({r["timestamp"] for r in chosen}) != len(chosen):
                raise ValueError("scope review views must have distinct timestamps")
        else:
            chosen = select_review_views(observations, args.views)
        images, sheets = [], []
        for row in chosen:
            with Image.open(checked_file(row["crop"])) as source:
                image = source.convert("RGB")
            canvas = review_image(
                image,
                row,
                semantic_only=args.semantic_only,
                scope=scope_input,
                mask_appearance=mask_appearance,
                compact_panels=compact_panels,
                context=(
                    scope_context_image(row, context_scale=context_scale, mark_target=not mask_appearance)
                    if contextual
                    else None
                ),
            )
            path = (
                args.output / "visuals" / f"{object_id:06d}_{row['image_id']:06d}.jpg"
            )
            canvas.save(path, quality=94)
            images.append(canvas)
            sheets.append(describe_file(path))
        prepared.append((object_id, chosen, images, sheets))
    before_load = time.monotonic()
    model = LocalObjectReviewer(args.model)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - before_load
    results = []
    validator = (validate_appearance if appearance else validate_scope) if scope_input else (
        validate_semantics if args.semantic_only else validate_review)
    max_tokens = (180 if appearance else 768) if scope_input else 500
    for offset in range(0, len(prepared), batch_size):
        chunk = prepared[offset:offset + batch_size]
        torch.cuda.reset_peak_memory_stats()
        requests = [
            dict(prompt=prompts.get(oid, prompt), images=images, image_ids=[r['image_id'] for r in chosen])
            for oid, chosen, images, _ in chunk]
        if batch_size == 1:
            request = requests[0]
            responses = [model.ask(request['prompt'], request['images'], request['image_ids'], validator,
                                   max_new_tokens=max_tokens) if scope_input else
                         model.review(request['images'], request['image_ids'],
                                      semantic_only=args.semantic_only)]
        else:
            responses = model.ask_many(requests, validator, max_new_tokens=max_tokens)
        for request, (object_id, chosen, images, sheets), response in zip(requests, chunk, responses, strict=True):
            response = retry_invalid_answer(model, request, response, validator, max_new_tokens=max_tokens)
            result = dict(
                object_id=object_id, **response, sheets=sheets, prompt=request['prompt'],
                evidence_timestamps=[r["timestamp"] for r in chosen],
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            results.append(result)
            write_json(args.output / f"object_{object_id:06d}.json", result)
            print(json.dumps(dict(object_id=object_id, response=response)), flush=True)
    write_json(
        args.output / "manifest.json",
        dict(
            schema=(
                "farm.local-object-appearance.v1"
                if appearance
                else (
                    "farm.local-object-scope.v1"
                    if scope
                    else (
                        "farm.local-object-semantics.v1"
                        if args.semantic_only
                        else "farm.local-object-review.v1"
                    )
                )
            ),
            objects=results,
            proposals=describe_file(args.proposals),
            model_config=describe_file(args.model / "config.json"),
            prompt=describe_file(args.output / "prompt.txt"),
            model_load_seconds=load_seconds,
            model_reused=bool(getattr(model, 'cache_hit', False)),
            backend=getattr(model, 'backend', 'hf'),
            runtime_options=getattr(model, 'runtime_options', {}),
            scene_context_included=contextual,
            context_scale=context_scale,
            masked_target_rgb=mask_appearance,
            vlm_batch_size=batch_size,
            compact_panels=compact_panels,
            physical_scope_assessed=False if appearance else None,
            total_seconds=time.monotonic() - started,
            human_labels_in_prompt=False,
            detector_labels_in_prompt=False,
            reserved_test_opened=False,
            release_eligible=False,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("prepare")
    for name in (
        "run",
        "cameras",
        "split",
        "packet",
        "bank",
        "config",
        "images",
        "ply",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--world-up", type=float, nargs=3, required=True)
    p.add_argument("--source-commit", required=True)
    p.set_defaults(func=prepare)
    p = sub.add_parser("sam")
    for name in ("evidence", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--backend", choices=("tracker", "concept"), default="tracker")
    p.add_argument("--prompts", type=Path)
    p.add_argument(
        "--reuse-proposals",
        type=Path,
        action="append",
        default=[],
        help="Reuse compatible fingerprinted crop proposals; current native scoring remains separate",
    )
    p.set_defaults(func=sam)
    p = sub.add_parser("materialize")
    for name in ("proposals", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--review", type=Path)
    p.set_defaults(func=materialize)
    p = sub.add_parser("orient")
    for name in ("evidence", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--world-up", type=float, nargs=3, required=True)
    p.set_defaults(func=orient)
    p = sub.add_parser("vlm")
    for name in ("proposals", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--views", type=int, choices=(1, 2, 3), default=2)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--semantic-only", action="store_true")
    mode.add_argument(
        "--compact-semantics",
        action="store_true",
        help="Request only a grounded category, caption and uncertainty",
    )
    mode.add_argument(
        "--scope",
        action="store_true",
        help="Review actual proposal scope with clean RGB and its mask",
    )
    p.add_argument(
        "--scope-context",
        "--scene-context",
        action="store_true",
        help="Add registered source RGB context and enlarge actual scope crops",
    )
    p.add_argument(
        "--context-scale",
        type=float,
        help="Restrict source context to 1–8 times the target crop extent; default full RGB",
    )
    p.add_argument(
        "--mask-appearance",
        action="store_true",
        help="Show actual target RGB on neutral gray instead of the binary diagram (compact mode)",
    )
    p.add_argument('--vlm-batch-size', type=int, default=1)
    p.add_argument('--compact-panels', action='store_true')
    p.set_defaults(func=vlm)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("output must be new")
    return args.func(args)


if __name__ == "__main__":
    main()
