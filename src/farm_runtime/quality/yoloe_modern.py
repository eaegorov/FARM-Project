"""Explicit modern YOLOE text runtime for the existing proposal geometry stages.

The legacy feature/association backend remains separate. This adapter retains
native NMS and extracts mask logits without replacing them with binary scores.
"""

from __future__ import annotations

from pathlib import Path
import os
import json
import tempfile
import hashlib


_MODELS = {}


def _cached(name, descriptor, factory):
    if os.environ.get("FARM_PROCESS_MODEL_CACHE") != "1":
        return factory()
    if name not in _MODELS or _MODELS[name][0] != descriptor:
        _MODELS[name] = (descriptor, factory())
    return _MODELS[name][1]


def _text_embeddings(model, names, text_path, provenance, cache_dir):
    import numpy as np
    import torch
    from ultralytics.nn.text_model import MobileCLIPTS
    from farm_runtime.quality_baseline import json_digest

    key = json_digest(dict(schema='farm.yoloe-text-pe.v1', names=names, **provenance))
    path = Path(cache_dir) / (key + '.npz') if cache_dir else None
    dtypes = {'torch.float16': torch.float16, 'torch.bfloat16': torch.bfloat16,
              'torch.float32': torch.float32}
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as record:
                values = record['embeddings']
                dtype = str(record['dtype'].item())
                if (str(record['key'].item()) == key and dtype in dtypes
                        and values.ndim == 3 and values.shape[:2] == (1, len(names))
                        and values.shape[2] == model.model.model[-1].embed
                        and values.dtype == np.float32 and np.isfinite(values).all()
                        and str(record['embeddings_sha256'].item()) == hashlib.sha256(values.tobytes()).hexdigest()):
                    return torch.from_numpy(values).to(device='cuda:0', dtype=dtypes[dtype]), dict(
                        key=key, hit=True, path=str(path))
        except (OSError, ValueError, KeyError):
            pass
    model.model.clip_model = _cached("text", (str(text_path), provenance),
                                     lambda: MobileCLIPTS(torch.device("cuda:0"), str(text_path)))
    embeddings = model.model.get_text_pe(names, cache_clip_model=True)
    del model.model.clip_model
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.text-pe-', suffix='.npz', delete=False) as stream:
                temporary = Path(stream.name)
                values = embeddings.float().cpu().numpy()
                np.savez(stream, key=key, dtype=str(embeddings.dtype), embeddings=values,
                         embeddings_sha256=hashlib.sha256(values.tobytes()).hexdigest())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return embeddings, dict(key=key, hit=False, path=str(path) if path is not None else None)


def soft_mask_predictor():
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.utils import ops
    from farm_runtime.quality.discovery import decode_soft_masks

    class ModernSoftMaskPredictor(SegmentationPredictor):
        def construct_result(self, pred, img, original, path, proto):
            if not self.args.retina_masks:
                raise ValueError("source-aligned retina masks required")
            logits = None
            if len(pred):
                pred[:, :4] = ops.scale_boxes(
                    img.shape[2:], pred[:, :4], original.shape
                )
                logits = decode_soft_masks(
                    proto, pred[:, 6:], pred[:, :4], original.shape[:2]
                )
                # Match native removal of detections whose decoded mask is empty.
                keep = (logits > 0).flatten(1).any(1)
                pred, logits = pred[keep], logits[keep]
            result = Results(
                original,
                path=path,
                names=self.model.names,
                boxes=pred[:, :6],
                masks=None if logits is None else logits > 0,
            )
            result.farm_mask_logits = logits
            return result

    return ModernSoftMaskPredictor


def detector_template(checkpoint):
    from ultralytics import YOLOE
    from farm_runtime.quality_baseline import describe_file
    return _cached("detector", describe_file(checkpoint), lambda: YOLOE(str(checkpoint)))


def load_text_model(checkpoint, vocabulary, model_root):
    """Resolve both image and text weights explicitly; never download implicitly."""
    import gc
    import torch
    import ultralytics
    from packaging.version import Version
    from farm_runtime.quality_baseline import describe_file

    if Version(ultralytics.__version__) < Version("8.4.0"):
        raise ValueError("modern YOLOE requires a separate Ultralytics >=8.4 runtime")
    from ultralytics.nn import text_model as text_backend, tasks as model_backend

    checkpoint = Path(checkpoint).resolve(strict=True)
    names = [s.strip() for s in Path(vocabulary).read_text().splitlines() if s.strip()]
    if not names:
        raise ValueError("nonempty YOLOE vocabulary required")
    # set_classes and the predictor both mutate YOLOE. Share only a pristine
    # CPU template, never a fused predictor or the previous stage's vocabulary.
    import copy
    template = detector_template(checkpoint)
    model = (copy.deepcopy(template) if os.environ.get("FARM_PROCESS_MODEL_CACHE") == "1"
             else template).to("cuda:0")
    if model.task != "segment":
        raise ValueError("YOLOE segmentation checkpoint required")
    text_variant = getattr(model.model, "text_model", "mobileclip:blt")
    encoders = {
        "mobileclip2:b": "mobileclip2_b.ts",
        "mobileclip:blt": "mobileclip_blt.ts",
    }
    if text_variant not in encoders:
        raise ValueError(f"unsupported explicit text encoder: {text_variant}")
    text_path = (Path(model_root) / "yoloe" / encoders[text_variant]).resolve(
        strict=True
    )
    provenance = dict(
        detector_checkpoint=describe_file(checkpoint),
        text_encoder_checkpoint=describe_file(text_path),
        text_variant=text_variant,
        ultralytics_version=ultralytics.__version__,
        text_backend_source=describe_file(Path(text_backend.__file__)),
        model_backend_source=describe_file(Path(model_backend.__file__)),
        adapter_source=describe_file(Path(__file__)),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        device_capability=list(torch.cuda.get_device_capability()),
    )
    with torch.inference_mode():
        embeddings, cache = _text_embeddings(model, names, text_path, provenance,
                                             os.environ.get('FARM_TEXT_PE_CACHE'))
        model.set_classes(names, embeddings)
    gc.collect()
    model.eval()
    return model, dict(**provenance, text_pe_cache=cache)
