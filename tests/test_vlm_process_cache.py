"""Worker-local model reuse cannot cross changed inference assets."""
import os
from types import SimpleNamespace
import pytest

from farm_runtime import semantic_refinement as semantic


@pytest.mark.parametrize('backend,flag', [('hf', 'invalid'), ('vllm', '1')])
def test_grouped_query_mode_is_validated_before_model_load(tmp_path, monkeypatch, backend, flag):
    monkeypatch.setenv('FARM_VLM_BACKEND', backend)
    monkeypatch.setenv('FARM_HF_GROUPED_QUERY_DECODE', flag)
    monkeypatch.setattr(semantic, '_load_reviewer_components', lambda *args: pytest.fail('must not load'))
    with pytest.raises(ValueError, match='GROUPED_QUERY_DECODE'):
        semantic.LocalObjectReviewer(tmp_path)


def test_reviewer_cache_is_explicit_and_invalidates_changed_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic, '_PROCESS_REVIEWER', None)
    (tmp_path / 'config.json').write_text('{}')
    weight = tmp_path / 'model.safetensors'
    weight.write_bytes(b'original')
    calls = []

    def load(path, torch):
        pair = SimpleNamespace(), SimpleNamespace()
        calls.append(pair)
        return pair

    monkeypatch.setattr(semantic, '_load_reviewer_components', load)
    monkeypatch.delenv('FARM_PROCESS_MODEL_CACHE', raising=False)
    first = semantic.LocalObjectReviewer(tmp_path)
    second = semantic.LocalObjectReviewer(tmp_path)
    assert first.model is not second.model and len(calls) == 2
    assert not first.cache_hit and not second.cache_hit

    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    monkeypatch.setenv('FARM_RUN_FINGERPRINT_CACHE', str(tmp_path / 'hash-cache'))
    first = semantic.LocalObjectReviewer(tmp_path)
    second = semantic.LocalObjectReviewer(tmp_path)
    assert first.model is second.model and first.processor is second.processor
    assert not first.cache_hit and second.cache_hit and len(calls) == 3

    before = weight.stat()
    weight.write_bytes(b'mutated!')
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = semantic.LocalObjectReviewer(tmp_path)
    assert not changed.cache_hit and changed.model is not first.model and len(calls) == 4
    (tmp_path / 'config.json').write_text('{"changed":true}')
    assert not semantic.LocalObjectReviewer(tmp_path).cache_hit and len(calls) == 5


def test_cache_guard_adds_no_second_full_weight_scan(tmp_path, monkeypatch):
    from farm_runtime import file_fingerprints
    monkeypatch.setattr(semantic, '_PROCESS_REVIEWER', None)
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    (tmp_path / 'model.safetensors').write_bytes(b'local loaded model')
    monkeypatch.setattr(semantic, '_load_reviewer_components', lambda *args: (object(), object()))

    def forbidden(*args, **kwargs):
        raise AssertionError('process reuse must not add another complete model read')

    monkeypatch.setattr(file_fingerprints, 'file_sha256', forbidden)
    first = semantic.LocalObjectReviewer(tmp_path)
    assert semantic.LocalObjectReviewer(tmp_path).model is first.model


@pytest.mark.parametrize('name', ['chat_template.jinja', 'chat_templates/custom.jinja'])
def test_changed_chat_template_cannot_reuse_stale_processor(tmp_path, monkeypatch, name):
    monkeypatch.setattr(semantic, '_PROCESS_REVIEWER', None)
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    (tmp_path / 'model.safetensors').write_bytes(b'local loaded model')
    template = tmp_path / name
    template.parent.mkdir(parents=True, exist_ok=True)
    template.write_text('original prompt')
    monkeypatch.setattr(semantic, '_load_reviewer_components', lambda *args: (object(), object()))
    first = semantic.LocalObjectReviewer(tmp_path)
    assert semantic.LocalObjectReviewer(tmp_path).processor is first.processor
    before = template.stat()
    template.write_text('modified prompt')
    os.utime(template, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = semantic.LocalObjectReviewer(tmp_path)
    assert not changed.cache_hit and changed.processor is not first.processor


def test_template_logical_name_is_bound_even_when_symlink_blob_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic, '_PROCESS_REVIEWER', None)
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.safetensors').write_bytes(b'local loaded model')
    blob = tmp_path / 'template-blob'
    blob.write_text('same bytes, different default-template selection')
    template = model / 'chat_template.jinja'
    template.symlink_to(blob)
    monkeypatch.setattr(semantic, '_load_reviewer_components', lambda *args: (object(), object()))
    first = semantic.LocalObjectReviewer(model)
    assert semantic.LocalObjectReviewer(model).processor is first.processor
    named = model / 'chat_templates' / 'custom.jinja'
    named.parent.mkdir()
    template.rename(named)
    assert named.resolve() == blob and named.read_text() == blob.read_text()
    changed = semantic.LocalObjectReviewer(model)
    assert not changed.cache_hit and changed.processor is not first.processor


def test_mutation_during_model_load_cannot_enter_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic, '_PROCESS_REVIEWER', None)
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    weight = tmp_path / 'model.safetensors'
    weight.write_bytes(b'original')

    def changing_load(*args):
        weight.write_bytes(b'changed!')
        return object(), object()

    monkeypatch.setattr(semantic, '_load_reviewer_components', changing_load)
    with pytest.raises(ValueError, match='changed while loading'):
        semantic.LocalObjectReviewer(tmp_path)
    assert semantic._PROCESS_REVIEWER is None
