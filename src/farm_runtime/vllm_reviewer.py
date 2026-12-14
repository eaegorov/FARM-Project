"""Opt-in single-device, process-local BF16 reviewer with unchanged validators."""
from __future__ import annotations

import atexit
import copy
import os
from pathlib import Path
import time

_ENGINE = None
ENGINE_OPTIONS = dict(dtype='bfloat16', max_model_len=8192,
    kv_cache_memory_bytes=2**31, enforce_eager=True, enable_prefix_caching=True,
    limit_mm_per_prompt={'image': 3}, max_num_seqs=8,
    max_num_batched_tokens=4096, seed=0)


def _shutdown_engine():
    global _ENGINE
    entry, _ENGINE = _ENGINE, None
    if entry is None:
        return
    _, (_, model, _, torch) = entry
    model.llm_engine.engine_core.shutdown()
    from vllm.distributed import destroy_model_parallel
    destroy_model_parallel()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _load_components(path):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('vLLM reviewer requires CUDA')
    if torch.distributed.is_initialized():
        raise ValueError('vLLM reviewer requires its own process distributed context')
    if os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING', '0') != '0':
        raise ValueError('vLLM reviewer requires in-process execution')
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    for key, value in dict(VLLM_HOST_IP='127.0.0.1', GLOO_SOCKET_IFNAME='lo',
            NCCL_SOCKET_IFNAME='lo', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1').items():
        os.environ.setdefault(key, value)
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = LLM(model=str(path), gpu_memory_utilization=.8, **ENGINE_OPTIONS)
    atexit.register(_shutdown_engine)
    return processor, model, SamplingParams, torch


def _components(path):
    global _ENGINE
    from farm_runtime.file_fingerprints import local_model_state
    key = dict(assets=local_model_state(path), options=copy.deepcopy(ENGINE_OPTIONS))
    if _ENGINE is not None:
        if _ENGINE[0] != key:
            raise ValueError('vLLM inference assets changed; start a fresh process')
        return _ENGINE[1], True
    components = _load_components(path)
    _ENGINE = key, components
    if dict(assets=local_model_state(path), options=ENGINE_OPTIONS) != key:
        _shutdown_engine()
        raise ValueError('vLLM inference assets changed while loading')
    return components, False


class VllmObjectReviewer:
    """One engine per local process; no context truncation or schema repair."""
    backend = 'vllm'

    def __init__(self, path):
        self.model_path = Path(path).resolve(strict=True)
        (self.processor, self.model, self.sampling_params, self.torch), self.cache_hit = _components(
            self.model_path)
        self.runtime_options = copy.deepcopy(ENGINE_OPTIONS)

    def ask(self, prompt, images, image_ids, validator, *, max_new_tokens=500):
        return self.ask_many([dict(prompt=prompt, images=images, image_ids=image_ids)],
                             validator, max_new_tokens=max_new_tokens)[0]

    def ask_many(self, requests, validator, *, max_new_tokens=500):
        if not requests:
            return []
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('positive output token budget required')
        started = time.monotonic()
        inputs, expected_tokens = [], []
        for row in requests:
            images, ids = row['images'], row['image_ids']
            if not 1 <= len(images) <= 3 or len(images) != len(ids):
                raise ValueError('one to three aligned image/ID pairs required')
            content = [dict(type='text', text=row['prompt'])]
            for image, image_id in zip(images, ids, strict=True):
                content.extend([dict(type='text', text=f'Sheet image_id={image_id}'),
                                dict(type='image', image=image)])
            messages = [dict(role='user', content=content)]
            prompt = self.processor.apply_chat_template(messages,
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            encoded = self.processor.apply_chat_template(messages, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors='pt',
                enable_thinking=False)
            tokens = encoded['input_ids'][0]
            tokens = tokens.tolist() if hasattr(tokens, 'tolist') else list(tokens)
            if len(tokens) + max_new_tokens > self.runtime_options['max_model_len']:
                raise ValueError('VLM prompt and full output budget exceed engine context; no truncation')
            expected_tokens.append(tokens)
            del encoded
            inputs.append(dict(prompt=prompt, multi_modal_data=dict(image=images)))
        answers = self.model.generate(inputs,
            self.sampling_params(temperature=0, max_tokens=max_new_tokens), use_tqdm=False)
        if len(answers) != len(requests):
            raise RuntimeError('vLLM response count differs from independent requests')
        seconds = time.monotonic() - started
        results = []
        for index, (row, answer) in enumerate(zip(requests, answers, strict=True)):
            if answer.prompt_token_ids != expected_tokens[index]:
                raise RuntimeError('vLLM prompt tokens differ from verified source preprocessing')
            if len(answer.outputs) != 1:
                raise RuntimeError('one greedy response per request required')
            output = answer.outputs[0]
            try:
                parsed, error = validator(output.text, row['image_ids']), None
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                parsed, error = None, str(exc)
            results.append(dict(raw=output.text, parsed=parsed, validation_error=error,
                seconds=seconds / len(requests), batch_seconds=seconds,
                input_tokens=len(answer.prompt_token_ids), output_tokens=len(output.token_ids),
                batch_index=index, batch_size=len(requests), backend=self.backend,
                timing_scope='amortized_vllm_generate_including_multimodal_preprocessing'))
        return results
