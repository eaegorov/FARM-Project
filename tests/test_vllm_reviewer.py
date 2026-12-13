"""The optional engine preserves budgets, independent identities and strict failures."""
import json
import os
from types import SimpleNamespace

import pytest

from farm_runtime import vllm_reviewer as runtime
from farm_runtime import semantic_refinement as semantic


class Processor:
    def __init__(self):
        self.calls = []
        self.tokens = [1, 2, 3]

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {'input_ids': [self.tokens]} if kwargs['tokenize'] else json.dumps(
            [r.get('text') for r in messages[0]['content'] if r['type'] == 'text'])


@pytest.fixture
def reviewer(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, '_ENGINE', None)
    weight = tmp_path / 'model.safetensors'
    weight.write_bytes(b'local weights')
    processor = Processor()
    calls = []

    def generate(inputs, params, **kwargs):
        calls.append((inputs, params, kwargs))
        return [SimpleNamespace(prompt_token_ids=processor.tokens.copy(), outputs=[SimpleNamespace(
            text='invalid' if i == 1 else json.dumps(dict(answer=i)), token_ids=[8, 9])])
            for i in range(len(inputs))]

    model = SimpleNamespace(generate=generate)
    monkeypatch.setattr(runtime, '_load_components', lambda path: (
        processor, model, lambda **kwargs: SimpleNamespace(**kwargs), object()))
    return runtime.VllmObjectReviewer(tmp_path), processor, calls, weight


def test_batch_keeps_images_ids_and_invalid_answer_in_their_original_positions(reviewer):
    model, processor, calls, _ = reviewer
    images = [object(), object(), object()]
    requests = [dict(prompt='question', images=[image], image_ids=[oid])
                for image, oid in zip(images, [17, 81, 24])]
    validated = []

    def validator(raw, ids):
        validated.append(ids)
        return json.loads(raw)

    results = model.ask_many(requests, validator, max_new_tokens=180)
    assert validated == [[17], [81], [24]]
    assert [r['parsed'] for r in results] == [dict(answer=0), None, dict(answer=2)]
    assert results[1]['raw'] == 'invalid' and results[1]['validation_error']
    assert [r['batch_index'] for r in results] == [0, 1, 2]
    assert all(r['input_tokens'] == 3 and r['output_tokens'] == 2 for r in results)
    inputs, params, options = calls[0]
    assert params.temperature == 0 and params.max_tokens == 180
    assert options == dict(use_tqdm=False)
    assert [r['multi_modal_data']['image'][0] for r in inputs] == images
    assert [json.loads(r['prompt'])[-1] for r in inputs] == [
        'Sheet image_id=17', 'Sheet image_id=81', 'Sheet image_id=24']
    assert all(not kw['enable_thinking'] for _, kw in processor.calls)


def test_full_output_budget_cannot_be_silently_truncated(reviewer):
    model, processor, calls, _ = reviewer
    processor.tokens = [1] * (model.runtime_options['max_model_len'] - 179)
    with pytest.raises(ValueError, match='no truncation'):
        model.ask('question', [object()], [5], json.loads, max_new_tokens=180)
    assert not calls


def test_preprocessing_token_drift_is_an_error(reviewer):
    model, _, _, _ = reviewer
    model.model.generate = lambda *a, **k: [SimpleNamespace(prompt_token_ids=[99], outputs=[])]
    with pytest.raises(RuntimeError, match='prompt tokens differ'):
        model.ask('question', [object()], [5], json.loads, max_new_tokens=180)


def test_cache_is_bounded_and_rejects_restored_mtime_mutation(reviewer):
    first, _, _, weight = reviewer
    second = runtime.VllmObjectReviewer(weight.parent)
    assert second.cache_hit and not first.cache_hit and second.model is first.model
    before = weight.stat()
    weight.write_bytes(b'other weights')
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match='fresh process'):
        runtime.VllmObjectReviewer(weight.parent)


def test_invalid_image_alignment_does_not_call_engine(reviewer):
    model, _, calls, _ = reviewer
    assert model.ask_many([], None, max_new_tokens=180) == []
    with pytest.raises(ValueError, match='aligned image'):
        model.ask('question', [object()], [], json.loads)
    assert not calls


def test_local_reviewer_routes_only_explicit_backend_and_forbids_switching(reviewer, monkeypatch):
    model, _, _, weight = reviewer
    monkeypatch.setattr(semantic, '_PROCESS_VLM_BACKEND', None)
    monkeypatch.setenv('FARM_VLM_BACKEND', 'vllm')
    local = semantic.LocalObjectReviewer(weight.parent)
    assert local.backend == 'vllm' and local.model is model.model
    monkeypatch.setenv('FARM_VLM_BACKEND', 'hf')
    with pytest.raises(ValueError, match='fresh process'):
        semantic.LocalObjectReviewer(weight.parent)
    monkeypatch.setenv('FARM_VLM_BACKEND', 'unknown')
    with pytest.raises(ValueError, match='hf or vllm'):
        semantic.LocalObjectReviewer(weight.parent)
