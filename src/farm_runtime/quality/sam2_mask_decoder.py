"""Opt-in box-prompted SAM2 masks, retaining YOLOE identities and soft logits.

One full-image encoder call supplies every box in a frame. The explicit local
checkpoint is loaded strictly through the pinned Ultralytics SAM2 backend; no
Hydra environment or automatic model download is needed. SAM2 and SAM2.1 weights
remain distinct producers. Rejected mask proposals retain the YOLOE logits.
"""

from __future__ import annotations

from pathlib import Path
import os
import time

import numpy as np


_PROCESS_SAM3 = None


def _load_sam3_components(checkpoint):
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    processor = Sam3TrackerProcessor.from_pretrained(checkpoint, local_files_only=True)
    model, info = Sam3TrackerModel.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs', 'conversion_errors')):
        raise ValueError('SAM3 tracker checkpoint did not load completely')
    return processor, model.eval().to('cuda'), info


def _sam3_components(checkpoint):
    """Retain at most one explicitly enabled, unchanged local SAM3 model."""
    global _PROCESS_SAM3
    if os.environ.get('FARM_PROCESS_MODEL_CACHE') != '1':
        return _load_sam3_components(checkpoint), False
    from farm_runtime.file_fingerprints import local_model_state

    key = local_model_state(checkpoint)
    if _PROCESS_SAM3 is not None and _PROCESS_SAM3[0] == key:
        return _PROCESS_SAM3[1], True
    _PROCESS_SAM3 = None
    components = _load_sam3_components(checkpoint)
    if local_model_state(checkpoint) != key:
        raise ValueError('SAM3 inference assets changed while loading')
    _PROCESS_SAM3 = key, components
    return components, False


def select_masks(original, proposed, boxes, scores, *, minimum_iou=.25,
                 minimum_box_containment=.95, minimum_score=.5, producer='sam2'):
    if producer not in ('sam2', 'sam3'):
        raise ValueError('known mask producer required')
    original, proposed = np.asarray(original), np.asarray(proposed)
    boxes, scores = np.asarray(boxes), np.asarray(scores)
    if (original.ndim != 3 or proposed.shape != original.shape
            or boxes.shape != (len(original), 4) or scores.shape != (len(original),)
            or not np.isfinite(original).all() or not np.isfinite(boxes).all()):
        raise ValueError('aligned finite source-grid logits and XYXY boxes required')
    h, w = original.shape[1:]
    result, audit = original.copy(), []
    for i, box in enumerate(boxes):
        if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError('box must lie inside the source image')
        x0, y0 = np.floor(box[:2]).astype(int)
        x1, y1 = np.ceil(box[2:]).astype(int)
        mask, reference = proposed[i] > 0, original[i] > 0
        finite = bool(np.isfinite(proposed[i]).all() and np.isfinite(scores[i]))
        size = int(mask.sum())
        intersection = int((mask & reference).sum())
        iou = intersection / max(1, int((mask | reference).sum()))
        containment = int(mask[y0:y1, x0:x1].sum()) / max(1, size)
        accepted = bool(finite and size and scores[i] >= minimum_score
                        and iou >= minimum_iou and containment >= minimum_box_containment)
        if accepted:
            result[i] = proposed[i]
        audit.append(dict(accepted=accepted, iou=iou, box_containment=containment,
                          quality_score=float(scores[i]) if finite else None,
                          reason=f'{producer}_accepted' if accepted else 'retain_yoloe_mask'))
    return result, audit


def refiner_checkpoint(kind, sam2_checkpoint=None, sam3_checkpoint=None):
    """Resolve explicit local producers without silently ignoring a checkpoint."""
    if kind not in ('none', 'sam2', 'sam3') or (
        (sam2_checkpoint is not None) != (kind == 'sam2')
        or (sam3_checkpoint is not None) != (kind == 'sam3')
    ):
        raise ValueError('refiner requires one explicit local checkpoint matching its family')
    return sam2_checkpoint if kind == 'sam2' else sam3_checkpoint


class Sam2MaskDecoder:
    def __init__(self, checkpoint):
        import torch
        import ultralytics
        from ultralytics.models.sam import build, predict
        from farm_runtime.quality_baseline import describe_file

        checkpoint = Path(checkpoint).resolve(strict=True)
        # Strict state-dict loading rejects an incompatible architecture. The
        # backend explicitly distinguishes 2.1 checkpoint names from SAM2.
        model = build.build_sam2_l(str(checkpoint))
        self.predictor = predict.SAM2Predictor(overrides=dict(
            imgsz=1024, device=0, verbose=False, save=False))
        self.predictor.setup_model(model=model, verbose=False)
        self.descriptor = dict(checkpoint=describe_file(checkpoint),
            adapter=describe_file(Path(__file__)),
            family='sam2.1_hiera_large' if 'sam2.1' in checkpoint.name else 'sam2_hiera_large',
            ultralytics_version=ultralytics.__version__,
            backend=describe_file(Path(predict.__file__)), builder=describe_file(Path(build.__file__)),
            precision='bf16 autocast', preprocessing='RGB, ImageNet normalization, stretch to 1024x1024',
            minimum_iou=.25, minimum_box_containment=.95, minimum_score=.5,
            box_batch=32)
        if not torch.cuda.is_available():
            raise RuntimeError('SAM2 mask decoder requires CUDA')

    def refine(self, rgb, boxes, original):
        import torch
        from torch.nn import functional as F

        rgb, boxes, original = np.asarray(rgb), np.asarray(boxes), np.asarray(original)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or original.shape != (len(boxes), *rgb.shape[:2])):
            raise ValueError('uint8 RGB and source-aligned detector logits required')
        if not len(boxes):
            return original.copy(), dict(image_encoder_calls=0, objects=[])
        h, w = rgb.shape[:2]
        predictor = self.predictor
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            # SAM2 uses an anisotropic image resize. Transform boxes along each
            # axis independently and return full-resolution logits without padding.
            image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).cuda().float()[None]
            image = F.interpolate(image, (1024, 1024), mode='bilinear', align_corners=False)
            image = (image - predictor.mean) / predictor.std
            features = predictor.get_im_features(image)
            torch.cuda.synchronize()
            encoder_seconds = time.monotonic() - started
            masks, qualities = [], []
            for start in range(0, len(boxes), 32):
                coordinates = torch.as_tensor(boxes[start:start+32], device='cuda', dtype=torch.float32)
                coordinates = coordinates * coordinates.new_tensor([1024/w, 1024/h, 1024/w, 1024/h])
                points = coordinates.reshape(-1, 2, 2)
                labels = torch.tensor([2, 3], device='cuda', dtype=torch.int32).expand(len(points), -1)
                logits, scores = predictor._inference_features(features, points=points, labels=labels,
                                                                multimask_output=False)
                logits = F.interpolate(logits[:, None].float(), (h, w), mode='bilinear', align_corners=False)[:, 0]
                masks.append(logits.cpu().numpy())
                qualities.append(scores.float().cpu().numpy())
            proposed, scores = np.concatenate(masks), np.concatenate(qualities)
        refined, objects = select_masks(original, proposed, boxes, scores)
        torch.cuda.synchronize()
        return refined, dict(image_encoder_calls=1, image_encoder_seconds=encoder_seconds,
                             total_seconds=time.monotonic()-started, objects=objects)


class Sam3MaskDecoder:
    """Reuse the local SAM3 tracker image encoder for batched YOLOE boxes.

    A full SAM3 video checkpoint also contains unused detection/video weights.
    Transformers performs that documented submodel conversion; any missing or
    mismatched tracker parameter is fatal, so random layers cannot enter a run.
    The processor owns RGB normalization, anisotropic resize and inverse mapping.
    """

    def __init__(self, checkpoint):
        import torch
        import transformers
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        from farm_runtime.quality_baseline import describe_file
        import inspect

        if not torch.cuda.is_available():
            raise RuntimeError('SAM3 mask decoder requires CUDA')
        checkpoint = Path(checkpoint).resolve(strict=True)
        (self.processor, self.model, info), self.cache_hit = _sam3_components(checkpoint)
        self.descriptor = dict(
            checkpoint=describe_file(checkpoint / 'model.safetensors'),
            config=describe_file(checkpoint / 'config.json'),
            processor=describe_file(checkpoint / 'processor_config.json'),
            adapter=describe_file(Path(__file__)), family='sam3_tracker',
            transformers_version=transformers.__version__,
            backend=describe_file(Path(inspect.getfile(Sam3TrackerModel))),
            processor_backend=describe_file(Path(inspect.getfile(Sam3TrackerProcessor))),
            missing_parameters=0, unused_parameter_count=len(info.get('unexpected_keys', [])),
            process_model_reused=self.cache_hit,
            precision='bf16', preprocessing='local Sam3TrackerProcessor RGB image contract',
            minimum_iou=.25, minimum_box_containment=.95, minimum_score=.5, box_batch=32)

    def refine(self, rgb, boxes, original):
        import torch

        rgb, boxes, original = np.asarray(rgb), np.asarray(boxes), np.asarray(original)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or original.shape != (len(boxes), *rgb.shape[:2])):
            raise ValueError('uint8 RGB and source-aligned detector logits required')
        if not len(boxes):
            return original.copy(), dict(image_encoder_calls=0, objects=[])
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors='pt').to('cuda')
            embeddings = self.model.get_image_embeddings(inputs.pixel_values.to(torch.bfloat16))
            torch.cuda.synchronize()
            encoder_seconds = time.monotonic() - started
            masks, qualities = [], []
            for start in range(0, len(boxes), 32):
                prompts = self.processor(original_sizes=inputs.original_sizes,
                    input_boxes=[boxes[start:start + 32].tolist()], return_tensors='pt').to('cuda')
                outputs = self.model(image_embeddings=embeddings, multimask_output=False, **prompts)
                logits = self.processor.post_process_masks(
                    outputs.pred_masks.float(), inputs.original_sizes, binarize=False)[0][:, 0]
                masks.append(logits.cpu().numpy())
                qualities.append(outputs.iou_scores[0, :, 0].float().cpu().numpy())
            proposed, scores = np.concatenate(masks), np.concatenate(qualities)
        refined, objects = select_masks(original, proposed, boxes, scores, producer='sam3')
        torch.cuda.synchronize()
        return refined, dict(image_encoder_calls=1, image_encoder_seconds=encoder_seconds,
                             total_seconds=time.monotonic()-started, objects=objects)
