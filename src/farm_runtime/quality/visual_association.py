"""Local DINOv3 ViT patch features, pooled on the observed foreground grid."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from farm_runtime.quality_baseline import describe_file


def pool_masks(patches, masks, turns):
    """Fractional patch coverage preserves narrow, sub-patch objects."""
    side = patches.shape[0]
    weights = []
    for mask in masks:
        upright = np.rot90(mask, turns)
        coverage = Image.fromarray(upright.astype(np.float32)).resize(
            (side, side), Image.Resampling.BOX
        )
        weights.append(np.asarray(coverage).reshape(-1))
    w = np.asarray(weights)
    values = w @ patches.reshape(side * side, -1)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


_PROCESS_ENCODER = None


def patch_encoder(path):
    global _PROCESS_ENCODER
    if os.environ.get("FARM_PROCESS_MODEL_CACHE") != "1":
        return PatchEncoder(path)
    from farm_runtime.file_fingerprints import local_model_state

    state = local_model_state(path)
    if _PROCESS_ENCODER is None or _PROCESS_ENCODER[0] != state:
        _PROCESS_ENCODER = state, PatchEncoder(path)
    return _PROCESS_ENCODER[1]


class PatchEncoder:
    """Reuse the upright patch grid by RGB hash and rotation within one run."""

    def __init__(self, path):
        import torch
        from transformers import AutoModel

        path = Path(path)
        self.assets = [describe_file(path / name) for name in
                       ("config.json", "model.safetensors", "preprocessor_config.json")]
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval().to("cuda")
        self.grid = 512 // self.model.config.patch_size
        cfg = json.loads((path / "preprocessor_config.json").read_text())
        self.mean = torch.tensor(cfg["image_mean"], device="cuda")
        self.std = torch.tensor(cfg["image_std"], device="cuda")
        self.cache = {}

    def encode(self, obs, masks):
        import torch

        turns = int(obs["applied_quarter_turns"])
        key = (obs["source_image"]["sha256"], turns)
        if key not in self.cache:
            with Image.open(obs["source_image"]["path"]) as photo:
                small = photo.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
            rgb = np.rot90(np.asarray(small), turns).copy()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pixels = (torch.as_tensor(rgb, device="cuda") / 255. - self.mean) / self.std
                hidden = self.model(pixel_values=pixels.permute(2, 0, 1)[None]).last_hidden_state
                tokens = hidden[0, 1 + self.model.config.num_register_tokens:]
                if tokens.shape[0] != self.grid ** 2:
                    raise ValueError("unexpected DINOv3 patch layout")
                self.cache[key] = tokens.float().cpu().numpy().reshape(self.grid, self.grid, -1)
        return pool_masks(self.cache[key], masks, turns)
