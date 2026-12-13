"""Equivalent decode layout for serial, run-local HF model workers.

With one query token and a mask shared by heads, GQA head groups can be
independent query rows of the existing efficient-attention kernel. K/V stay
unexpanded; the original mask, scale and per-head calculation are preserved.
Prefill and unsupported contracts retain the installed SDPA implementation.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading


_LOCK = threading.RLock()


@contextmanager
def grouped_query_decode(model):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    owned = {id(module) for module in model.modules()
             if module.__class__.__name__ == 'Qwen3VLTextAttention'}
    audit = dict(optimized_calls=0, prefill_baseline_calls=0,
                 unsupported_decode_calls=0,
                 implementation='efficient_attention_grouped_query_rows')
    with _LOCK:
        original = ALL_ATTENTION_FUNCTIONS['sdpa']

        def attention(module, query, key, value, attention_mask=None,
                      dropout=0.0, scaling=None, **kwargs):
            if id(module) in owned:
                batch, heads, length, dimension = query.shape
                kv_heads = key.shape[1]
                if length > 1:
                    audit['prefill_baseline_calls'] += 1
                elif (
                    length == 1 and query.is_cuda and not module.training
                    and dropout == 0 and heads > kv_heads and heads % kv_heads == 0
                    and key.shape[:2] == value.shape[:2]
                    and key.shape[0] == batch and value.shape[-1] == dimension
                    and attention_mask is not None and attention_mask.ndim == 4
                    and attention_mask.shape[1:3] == (1, 1)
                    and kwargs.get('position_bias') is None
                    and query.dtype in (torch.float16, torch.bfloat16)
                ):
                    grouped = query.reshape(batch, kv_heads, heads // kv_heads, dimension)
                    # These rows are head groups, not successive time steps.
                    # Causality/padding remain encoded by the unchanged mask.
                    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                        output = torch.nn.functional.scaled_dot_product_attention(
                            grouped, key, value, attn_mask=attention_mask,
                            dropout_p=0.0, scale=scaling, is_causal=False)
                    audit['optimized_calls'] += 1
                    return output.reshape(batch, heads, 1, dimension).transpose(1, 2).contiguous(), None
                else:
                    audit['unsupported_decode_calls'] += 1
            return original(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling, **kwargs)

        ALL_ATTENTION_FUNCTIONS.register('sdpa', attention)
        try:
            yield audit
        finally:
            ALL_ATTENTION_FUNCTIONS.register('sdpa', original)
