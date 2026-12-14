"""Bounded, local visual review of object identity and mask alternatives."""

from __future__ import annotations

import json
import math
import re
import os
from pathlib import Path
import time

REVIEW_PROMPT = """Review one physical object seen in multiple photographs. In each sheet, the left tile is the unmodified photo; numbered tiles 0..3 show alternative cyan masks. Tile 0 is an approximate target cue, not ground truth. All sheets refer to the same object.
Identify the WHOLE target object at the most specific level directly supported by visible evidence. Do not guess its hidden function or exact subtype. Panels, ventilation slots, and cables alone do not establish device function. Prefer a broad physical category when different functions remain possible, and state this in uncertainty. Mention only parts actually visible; do not add a lid, gauge, mounting hardware, or nozzle merely because that class often has one. Separate attached functional parts from neighboring objects, unrelated pipes, cables, supports and background. A container is the whole container, not just its contents. A sign is the entire sign, not individual symbols. Occluded parts need not be invented. A partial object at the image edge remains a valid visible instance.
For each sheet choose the best numbered mask covering the visible target, including its body and integral parts, while excluding unrelated objects. Choose -1 if none is acceptable. Do not trust a mask solely because it resembles tile 0. External wiring and building pipes are separate infrastructure even when connected to the object. Integral handles and short built-in fittings belong to the object. Thin attachments may be optional when their ownership is unclear. Verify whether the mask actually follows the visible outer boundary; do not invent an exclusion that the mask does not show.
Return only JSON with this schema:
{"label": "conservative English category", "caption": "one factual English sentence about visible appearance", "include": ["visible integral parts"], "exclude": ["visible neighboring items"], "uncertainty": "what cannot be determined, or empty string", "views": [{"image_id": 123, "choice": 0, "reason": "brief visual reason"}]}.
No dimensions, brand guesses, or text not legible in the photo. Image IDs below are identifiers, not category hints.
"""


SEMANTIC_PROMPT = """Describe the SAME physical target in these photographs. A thin yellow rectangle is only an approximate location cue. Inspect the original RGB appearance; no segmentation candidates are shown. The target is the main coherent object inside the cue, not every item touched by the rectangle.
Return a conservative observable category and one factual appearance sentence. Do not infer hidden function, exact subtype, brand or mounting merely from common associations. Put a functional label only when distinct visible structure or clearly legible text establishes it; otherwise use null and state the uncertainty. A cabinet-shaped object with cables may have several possible functions.
Describe ownership explicitly. Parts fixed inside the main enclosure, handles, doors and integral fittings belong to integral_parts. External building pipes and installation wiring belong to external_connections even when connected. A surface, shelf or pallet beneath the object is a supporting_object, not an integral part. A separate object inside a container belongs to contained_objects; the container remains the whole container. Do not list one item in two ownership groups. Only mention visible parts. Do not invent hidden or absent details. If grouping is uncertain, say so rather than forcing a merge.
Return only this JSON schema:
{"label": "observable English object category", "caption": "one factual English sentence", "functional_identity": {"label": null, "direct_visual_evidence": ""}, "integral_parts": ["part"], "external_connections": ["connection"], "supporting_objects": ["support"], "contained_objects": ["content"], "uncertainty": ["what is unresolved"], "observed_image_ids": [123, 456]}.
Image IDs are identifiers, not category hints.
"""


SCOPE_PROMPT = """Inspect one spatially associated target candidate across views. Each sheet has two panels: PHOTO shows the original RGB with an approximate yellow location rectangle; MASK DIAGRAM is a separate black-and-white segmentation diagram, where white marks the candidate pixels. The diagram is not a photograph: its colors and solid shape never establish material, wrapping, paint or physical completeness. Describe appearance only from PHOTO. A mask is a hypothesis, not truth. No detector category is provided. Check both RGB appearance and what the mask covers. The visible candidate may be a whole object, an integral part, a collection of separate objects, a covering, or a patch of a larger surface. Do not upgrade a door, handle, panel, wrapping sheet or covered contents into the full parent machine. A partial view at the image border is still valid evidence; do not invent unseen extent. If the views appear to refer to different objects, state that explicitly.
Return a conservative observable label for the ACTUAL candidate scope and one factual appearance sentence. Hidden device function, brand and dimensions must not be guessed. Distinguish integral parts, external connections, supporting objects and contained objects. Report only visible components; no component may occur in two ownership lists. Wrapped objects can be distinct from their removable wrapping. Geometry containment alone does not establish ownership.
Return only JSON:
{"label":"observable English candidate category","caption":"one factual English sentence","functional_identity":{"label":null,"direct_visual_evidence":""},"integral_parts":[],"external_connections":[],"supporting_objects":[],"contained_objects":[],"uncertainty":[],"observed_image_ids":[123,456],"same_physical_target":true,"scope":{"kind":"whole_object|integral_part|object_collection|covering|surface_region|unclear","parent_description":null,"mask_coverage_issues":[]}}.
Choose exactly one scope kind. same_physical_target is true, false, or null if identity is uncertain. parent_description is a visible possible larger parent or null; it does not authorize merging. mask_coverage_issues lists visible omissions or unrelated inclusions, or is empty. A valid JSON response is not proof of mask accuracy.
"""


APPEARANCE_PROMPT = "Name the target candidate and describe its visible appearance. Each sheet shows SCENE CONTEXT locating a PHOTO crop, the actual PHOTO, and a separate binary MASK DIAGRAM whose white area is the candidate. The diagram supplies location and extent, never appearance or material. Describe the candidate indicated by the mask, not an imagined complete parent. Use the context to recognize surrounding structure. Prefer a conservative physical category when its function/material is not visually established. Do not invent details, brand, dimensions, invisible surfaces or component ownership. State a concrete uncertainty if identity or mask extent is unclear. A short factual caption is sufficient; do not discuss annotations, sheets or camera angles.\nReturn ONLY a JSON object with exactly four fields: label (short English string), caption (one short factual English sentence), uncertainty (a string; empty if none), observed_image_ids (the exact provided list of integers). All three text fields must be strings, never null, boolean or arrays."


MASKED_APPEARANCE_PROMPT = APPEARANCE_PROMPT.replace(
    "a separate binary MASK DIAGRAM whose white area is the candidate. The diagram supplies location and extent, never appearance or material.",
    "a MASKED PHOTO preserving only the candidate's actual RGB pixels on a neutral gray background. Gray outside the mask hides irrelevant pixels; it is not a material, surface or object part.",
)

COMPACT_MASKED_APPEARANCE_PROMPT = (
    'Name the target candidate and describe its visible appearance. Each sheet has two panels: '
    'PHOTO CONTEXT is the original scene. Identify the target by its pixels in the right panel. '
    'MASKED PHOTO preserves the target crop\'s actual RGB on neutral gray. Gray hides irrelevant '
    'pixels and never establishes material, a surface or an object part. '
    'Omit text, logos and annotations. Avoid the words box, mask and sheet in captions. '
    + APPEARANCE_PROMPT[APPEARANCE_PROMPT.index('Describe the candidate'):]
)


def appearance_prompt(prompt, geometry, *, scale_verified=False):
    """Use observed aspect and scale as soft evidence. Never imply metric calibration."""
    if not geometry:
        return prompt
    dims = geometry["dimensions_m"]
    if len(dims) != 3 or not all(math.isfinite(x) and x >= 0 for x in dims) or max(dims) <= 0:
        raise ValueError("invalid observed dimensions")
    unit = "metres" if scale_verified else "scene units (scale unverified, not metres)"
    size = " x ".join(f"{d:.2g}" for d in dims)
    ratio = " : ".join(f"{d/max(dims):.2f}" for d in dims)
    return (f"Observed 3D extent {size} {unit}, aspect ratio {ratio}. "
            "Extent can be partial or include outliers. Check plausibility, avoid scale or "
            "function claims and do not quote dimensions. Describe only visible physical features. "
            + prompt)


def validate_appearance(text, image_ids):
    """Validate a narrow description, without inventing an ownership assessment."""
    value = json.loads(text)
    expected = {"label", "caption", "uncertainty", "observed_image_ids"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("exact appearance schema required")
    if any(not isinstance(value[k], str) for k in ("label", "caption", "uncertainty")):
        raise ValueError("appearance text fields must be strings")
    if not value["label"].strip() or not value["caption"].strip():
        raise ValueError("nonempty label/caption required")
    if re.search(r"\b(?:yellow rectangle|bounding box|highlight(?:ed|ing)?|mask(?:ed|ing)?|sheet|annotation|outline[ds]? in yellow)\b",
                 value["caption"], re.IGNORECASE):
        raise ValueError("caption describes a review annotation")
    ids = value["observed_image_ids"]
    if (
        not isinstance(ids, list)
        or any(type(i) is not int for i in ids)
        or len(ids) != len(set(ids))
        or set(ids) != set(image_ids)
    ):
        raise ValueError("exact observed image IDs required")
    # This is one joint description, without per-view fields. Reordered evidence
    # is equivalent; preserve the raw model answer in the caller and canonicalize
    # only after validating unique, complete source membership.
    value["observed_image_ids"] = list(image_ids)
    return value


def validate_scope(text, image_ids):
    result = validate_semantics(text, image_ids)
    if result["label"].strip() in {
        "whole_object",
        "integral_part",
        "object_collection",
        "surface_region",
        "unclear",
    }:
        raise ValueError("scope enum is not an observable object label")
    if "same_physical_target" not in result or (
        result["same_physical_target"] is not None
        and type(result["same_physical_target"]) is not bool
    ):
        raise ValueError("explicit target identity verdict required")
    scope = result.get("scope")
    if not isinstance(scope, dict) or scope.get("kind") not in {
        "whole_object",
        "integral_part",
        "object_collection",
        "covering",
        "surface_region",
        "unclear",
    }:
        raise ValueError("invalid physical scope kind")
    if "parent_description" not in scope or (
        scope["parent_description"] is not None
        and not isinstance(scope["parent_description"], str)
    ):
        raise ValueError("parent description must be a string or null")
    issues = scope.get("mask_coverage_issues")
    if not isinstance(issues, list) or not all(isinstance(x, str) for x in issues):
        raise ValueError("mask coverage issues must be strings")
    return result


def validate_semantics(text, image_ids):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    for field in ("label", "caption"):
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError("nonempty label/caption required")
        if " ".join(result[field].lower().split()) in {
            "observable english candidate category",
            "observable english object category",
            "one factual english sentence",
        }:
            raise ValueError("schema placeholder is not semantic evidence")
    groups = (
        "integral_parts",
        "external_connections",
        "supporting_objects",
        "contained_objects",
        "uncertainty",
    )
    ownership = set()
    for group in groups:
        if not isinstance(result.get(group), list) or not all(
            isinstance(x, str) for x in result[group]
        ):
            raise ValueError(f"invalid semantic group {group}")
        if group != "uncertainty":
            normalized = {" ".join(x.lower().split()) for x in result[group]}
            if ownership & normalized:
                raise ValueError("component assigned to conflicting ownership groups")
            ownership |= normalized
    ids = result.get("observed_image_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != len(image_ids)
        or set(ids) != set(image_ids)
    ):
        raise ValueError("wrong semantic evidence image IDs")
    function = result.get("functional_identity")
    if not isinstance(function, dict) or not isinstance(
        function.get("direct_visual_evidence"), str
    ):
        raise ValueError("functional evidence required")
    if function.get("label") is not None and (
        not isinstance(function["label"], str)
        or not function["direct_visual_evidence"].strip()
    ):
        raise ValueError("functional identity must cite direct visual evidence")
    return result


def select_review_views(rows, budget=2):
    """Select visible, distinct timestamps; never duplicate one timestamp's views."""
    if type(budget) is not int or not 1 <= budget <= 3:
        raise ValueError("view budget must be an integer from 1 to 3")
    candidates = [r for r in rows if r["foreground_pixels"] > 0]
    if not candidates:
        return []
    if any(not r["clipped"] for r in candidates):
        candidates = [r for r in candidates if not r["clipped"]]
    fractions = ["foreground_fraction" in r for r in candidates]
    if any(fractions) and not all(fractions):
        raise ValueError("review views must use consistent visibility units")

    def visibility(row):
        return (
            row["foreground_fraction"] if all(fractions) else row["foreground_pixels"]
        )

    if any(not math.isfinite(visibility(r)) or visibility(r) <= 0 for r in candidates):
        raise ValueError("positive finite visibility required")
    candidates.sort(key=lambda r: (-visibility(r), r["image_id"]))
    chosen = [candidates.pop(0)]
    while candidates and len(chosen) < budget:
        candidates = [
            r
            for r in candidates
            if r["timestamp"] not in {x["timestamp"] for x in chosen}
        ]
        if not candidates:
            break
        # Prefer a different physical sensor at comparable visibility. The
        # timestamp separation prevents counting virtual views as new evidence.
        sensors = {
            x["source_image"]["path"].split("/")[-1].split("_")[0] for x in chosen
        }
        maximum = max(visibility(r) for r in candidates)

        def score(r):
            sensor = r["source_image"]["path"].split("/")[-1].split("_")[0]
            return math.sqrt(visibility(r) / maximum) + 0.15 * (sensor not in sensors)

        candidate = max(candidates, key=score)
        chosen.append(candidate)
        candidates.remove(candidate)
    return chosen


def validate_review(text, image_ids):
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(value)
    for key in ("label", "caption", "uncertainty"):
        if not isinstance(result.get(key), str):
            raise ValueError(f"invalid {key}")
    if not result["label"].strip() or not result["caption"].strip():
        raise ValueError("empty object description")
    for key in ("include", "exclude"):
        if not isinstance(result.get(key), list) or not all(
            isinstance(x, str) for x in result[key]
        ):
            raise ValueError(f"invalid {key}")
    views = result.get("views")
    if not isinstance(views, list) or len(views) != len(image_ids):
        raise ValueError("all and only requested views must be reviewed")
    if {r.get("image_id") for r in views} != set(image_ids):
        raise ValueError("wrong or duplicate image IDs")
    for row in views:
        if type(row.get("choice")) is not int or row["choice"] not in (-1, 0, 1, 2, 3):
            raise ValueError("invalid candidate choice")
        if not isinstance(row.get("reason"), str):
            raise ValueError("missing visual reason")
    return result


def retry_invalid_answer(reviewer, request, response, validator, *, max_new_tokens):
    """One schema-only retry on the same RGB/IDs; retain the rejected answer.

    Never truncate lists, invent fields, relax the validator or retry a valid
    semantic judgement. The original response and added cost stay auditable.
    """
    if response['parsed'] is not None:
        return response
    suffix = ('\nThe previous response was rejected by the schema validator. '
              'Inspect the same images again. Return only the requested JSON, '
              'obey every list-length limit, and use all and only the supplied image IDs.')
    retry = reviewer.ask(request['prompt'] + suffix, request['images'],
        request['image_ids'], validator, max_new_tokens=max_new_tokens)
    return dict(retry,
        seconds=float(response['seconds']) + float(retry['seconds']),
        total_input_tokens=response.get('input_tokens', 0) + retry.get('input_tokens', 0),
        total_output_tokens=response.get('output_tokens', 0) + retry.get('output_tokens', 0),
        timing_scope='initial_amortized_cost_plus_single_retry',
        schema_retry=dict(maximum_attempts=2, original_response=response,
                          prompt_suffix=suffix, recovered=retry['parsed'] is not None))


_PROCESS_REVIEWER = None
_PROCESS_VLM_BACKEND = None


def _reviewer_identity(model_path):
    """Detect changes to local assets before reusing an already loaded model.

    These process-local stamps are not model-provenance content hashes. Source
    verification/fingerprints remain independent of this in-memory cache.
    """
    from farm_runtime.file_fingerprints import local_model_state
    from farm_runtime.quality_baseline import json_digest
    return json_digest(local_model_state(model_path))


def _load_reviewer_components(model_path, torch):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.bfloat16,
        device_map='cuda', attn_implementation='sdpa').eval()
    return processor, model


class LocalObjectReviewer:
    def __init__(self, model_path):
        global _PROCESS_REVIEWER, _PROCESS_VLM_BACKEND
        self.backend = os.environ.get('FARM_VLM_BACKEND', 'hf')
        if self.backend not in ('hf', 'vllm'):
            raise ValueError('FARM_VLM_BACKEND must be hf or vllm')
        grouped = os.environ.get('FARM_HF_GROUPED_QUERY_DECODE', '0')
        if grouped not in ('0', '1') or (grouped == '1' and self.backend != 'hf'):
            raise ValueError('FARM_HF_GROUPED_QUERY_DECODE must be 0/1 and requires HF')
        self.hf_grouped_query = grouped == '1'
        if _PROCESS_VLM_BACKEND not in (None, self.backend):
            raise ValueError('changing VLM backend requires a fresh process')
        self.model_path = Path(model_path).resolve()
        if self.backend == 'vllm':
            from farm_runtime.vllm_reviewer import VllmObjectReviewer
            self._delegate = VllmObjectReviewer(self.model_path)
            self.processor, self.model = self._delegate.processor, self._delegate.model
            self.torch, self.cache_hit = self._delegate.torch, self._delegate.cache_hit
            self.runtime_options = self._delegate.runtime_options
            _PROCESS_VLM_BACKEND = self.backend
            return
        import torch
        self.torch = torch
        reuse = os.environ.get('FARM_PROCESS_MODEL_CACHE') == '1'
        key = _reviewer_identity(self.model_path) if reuse else None
        self.cache_hit = bool(reuse and _PROCESS_REVIEWER is not None
                              and _PROCESS_REVIEWER[0] == key)
        if self.cache_hit:
            self.processor, self.model = _PROCESS_REVIEWER[1:]
        else:
            # At most one model is retained, and only in an explicitly opted-in
            # run-local worker. No weights or derived disk caches are copied.
            _PROCESS_REVIEWER = None
            self.processor, self.model = _load_reviewer_components(self.model_path, torch)
            if reuse:
                if key != _reviewer_identity(self.model_path):
                    raise ValueError('reviewer assets changed while loading')
                _PROCESS_REVIEWER = key, self.processor, self.model
        _PROCESS_VLM_BACKEND = self.backend
        self.runtime_options = dict(grouped_query_decode=self.hf_grouped_query)

    def _generate(self, batch, max_new_tokens):
        if not getattr(self, 'hf_grouped_query', False):
            return self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        from farm_runtime.grouped_query_attention import grouped_query_decode
        with grouped_query_decode(self.model) as audit:
            output = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        self.last_attention_audit = audit
        return output

    def review(self, images, image_ids, *, semantic_only=False):
        return self.ask(
            SEMANTIC_PROMPT if semantic_only else REVIEW_PROMPT,
            images,
            image_ids,
            validate_semantics if semantic_only else validate_review,
        )

    def ask(self, prompt, images, image_ids, validator, *, max_new_tokens=500):
        if getattr(self, '_delegate', None) is not None:
            return self._delegate.ask(prompt, images, image_ids, validator,
                                      max_new_tokens=max_new_tokens)
        if not 1 <= len(images) <= 3 or len(images) != len(image_ids):
            raise ValueError("one to three aligned image/ID pairs required")
        torch = self.torch
        content = [
            {
                "type": "text",
                "text": prompt,
            }
        ]
        for image, image_id in zip(images, image_ids):
            content += [
                {"type": "text", "text": f"Sheet image_id={image_id}"},
                {"type": "image", "image": image},
            ]
        messages = [{"role": "user", "content": content}]
        batch = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to("cuda")
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            output = self._generate(batch, max_new_tokens)
        torch.cuda.synchronize()
        raw = self.processor.decode(
            output[0, batch.input_ids.shape[1] :], skip_special_tokens=True
        )
        try:
            parsed, error = validator(raw, image_ids), None
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            parsed, error = None, str(exc)
        return dict(
            raw=raw,
            parsed=parsed,
            validation_error=error,
            seconds=time.monotonic() - started,
            input_tokens=batch.input_ids.shape[1],
            output_tokens=output.shape[1] - batch.input_ids.shape[1],
            **(dict(attention=dict(self.last_attention_audit))
               if getattr(self, 'hf_grouped_query', False) else {}),
        )

    def ask_many(self, requests, validator, *, max_new_tokens=500):
        """Generate independent answers in one padded batch, preserving order.

        Each request owns its prompt, images and IDs. Validation is per answer;
        an invalid response never shifts another request's identity. `seconds`
        is an amortized batch cost, while `batch_seconds` is the actual latency.
        A singleton uses the original path, including its generation settings.
        """
        if getattr(self, '_delegate', None) is not None:
            return self._delegate.ask_many(requests, validator, max_new_tokens=max_new_tokens)
        if not requests:
            return []
        if len(requests) == 1:
            row = requests[0]
            return [self.ask(row['prompt'], row['images'], row['image_ids'], validator,
                             max_new_tokens=max_new_tokens)]
        conversations = []
        for row in requests:
            images, ids = row['images'], row['image_ids']
            if not 1 <= len(images) <= 3 or len(images) != len(ids):
                raise ValueError('one to three aligned image/ID pairs required')
            content = [dict(type='text', text=row['prompt'])]
            for image, image_id in zip(images, ids):
                content.extend([dict(type='text', text=f'Sheet image_id={image_id}'),
                                dict(type='image', image=image)])
            conversations.append([dict(role='user', content=content)])
        tokenizer = self.processor.tokenizer
        padding_side = tokenizer.padding_side
        try:
            # Decoder-only generation must pad on the left. Restore the shared
            # tokenizer afterwards so singleton/review behaviour stays intact.
            tokenizer.padding_side = 'left'
            batch = self.processor.apply_chat_template(
                conversations, tokenize=True, padding=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', enable_thinking=False).to('cuda')
        finally:
            tokenizer.padding_side = padding_side
        torch = self.torch
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            output = self._generate(batch, max_new_tokens)
        torch.cuda.synchronize()
        width = batch.input_ids.shape[1]
        generated = output[:, width:].cpu().tolist()
        actual_input = batch.attention_mask.sum(dim=1).cpu().tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        results = []
        for index, (tokens, request) in enumerate(zip(generated, requests, strict=True)):
            length = next((i + 1 for i, t in enumerate(tokens) if t in eos), len(tokens))
            raw = self.processor.decode(tokens[:length], skip_special_tokens=True)
            try:
                parsed, error = validator(raw, request['image_ids']), None
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                parsed, error = None, str(exc)
            results.append(dict(raw=raw, parsed=parsed, validation_error=error,
                input_tokens=int(actual_input[index]), output_tokens=length,
                padded_input_tokens=width, batch_size=len(requests), batch_index=index,
                timing_scope='amortized_batch'))
        seconds = time.monotonic() - started
        for result in results:
            result.update(seconds=seconds / len(results), batch_seconds=seconds)
            if getattr(self, 'hf_grouped_query', False):
                result['attention'] = dict(self.last_attention_audit)
        return results
