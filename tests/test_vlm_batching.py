"""Independent request identity, left padding, EOS and compact RGB grounding."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from farm_runtime.semantic_refinement import LocalObjectReviewer, validate_appearance
from farm_runtime.quality.refinement import review_image
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality_baseline import describe_file
from test_label_refinement import profile_args


def test_batch_preserves_independent_ids_padding_and_per_answer_failure(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

    class Batch(dict):
        def __getattr__(self, key):
            return self[key]

        def to(self, device):
            assert device == 'cuda'
            return self

    class Processor:
        tokenizer = SimpleNamespace(padding_side='right')

        def apply_chat_template(self, conversations, **kwargs):
            assert self.tokenizer.padding_side == 'left'
            assert kwargs['padding'] is True
            assert len(conversations) == 3
            assert [r[0]['content'][1]['text'] for r in conversations] == [
                'Sheet image_id=7', 'Sheet image_id=9', 'Sheet image_id=44']
            return Batch(input_ids=torch.ones(3, 5, dtype=torch.long),
                attention_mask=torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 1, 1]]))

        def decode(self, tokens, **kwargs):
            assert tokens[-1] == 2  # Generated padding is not part of the answer.
            if tokens[0] == 12:
                return 'invalid JSON'
            return json.dumps(dict(label='cabinet', caption='a visible cabinet', uncertainty='',
                                   observed_image_ids=[7, 8] if tokens[0] == 11 else [44]))

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[2, 3])

        def generate(self, **kwargs):
            assert kwargs['max_new_tokens'] == 180 and kwargs['do_sample'] is False
            return torch.tensor([[99] * 5 + [11, 2, 0], [99] * 5 + [12, 12, 2],
                                 [99] * 5 + [13, 2, 0]])

    reviewer = LocalObjectReviewer.__new__(LocalObjectReviewer)
    reviewer.torch, reviewer.processor, reviewer.model = torch, Processor(), Model()
    requests = [dict(prompt='grounded prompt', images=[object()] * len(ids), image_ids=ids)
                for ids in ([7, 8], [9], [44])]
    rows = reviewer.ask_many(requests, validate_appearance, max_new_tokens=180)
    assert reviewer.processor.tokenizer.padding_side == 'right'
    assert rows[0]['parsed']['observed_image_ids'] == [7, 8]
    assert rows[1]['parsed'] is None and rows[1]['validation_error']
    assert rows[2]['parsed']['observed_image_ids'] == [44]
    assert [r['input_tokens'] for r in rows] == [3, 5, 2]
    assert [r['output_tokens'] for r in rows] == [2, 3, 2]
    assert sum(r['seconds'] for r in rows) == pytest.approx(rows[0]['batch_seconds'])


def test_empty_and_single_request_keep_legacy_interface(monkeypatch):
    reviewer = LocalObjectReviewer.__new__(LocalObjectReviewer)
    assert reviewer.ask_many([], None) == []
    called = []
    reviewer.ask = lambda *a, **k: called.append((a, k)) or {'raw': 'legacy'}
    request = dict(prompt='prompt', images=['rgb'], image_ids=[4])
    assert reviewer.ask_many([request], None) == [{'raw': 'legacy'}]
    assert called[0][0][:3] == ('prompt', ['rgb'], [4])


def test_compact_panels_preserve_target_rgb_and_unknown_background(tmp_path):
    rgb = np.full((372, 372, 3), [210, 80, 60], np.uint8)
    mask = np.zeros((372, 372), bool)
    mask[80:300, 100:260] = True
    rgb[mask] = [30, 60, 90]
    path = tmp_path / 'mask.npz'
    np.savez_compressed(path, baseline=mask)
    row = dict(masks=describe_file(path))
    sheet = review_image(Image.fromarray(rgb), row, scope=True,
        context=Image.new('RGB', (372, 372), (1, 2, 3)), mask_appearance=True, compact_panels=True)
    assert sheet.size == (768, 410)
    target = np.asarray(sheet)[32:404, 390:762]
    np.testing.assert_array_equal(target[mask], rgb[mask])
    assert (target[~mask] == 128).all()
    with pytest.raises(ValueError, match='context'):
        review_image(Image.fromarray(rgb), row, scope=True, compact_panels=True)


def test_compiled_vlm_modes_are_explicit_and_bind_shared_implementation(tmp_path):
    args = profile_args(tmp_path)
    args.vlm_batch_size, args.mask_appearance, args.compact_panels = 4, True, True
    plan = compile_plan(args)
    stages = {s['id']: s for s in plan['pipeline']['stages']}
    for name in ('scene_vocabulary', 'appearance'):
        stage = stages[name]
        assert stage['command'][stage['command'].index('--vlm-batch-size') + 1] == '4'
        assert any(p.endswith('/semantic_refinement.py') for p in stage['fingerprint_inputs'])
    assert '--compact-panels' in stages['appearance']['command']
    assert '--compact-panels' not in stages['scene_vocabulary']['command']


def test_run_caches_are_explicit_and_forwarded_through_docker(tmp_path):
    import json
    args = profile_args(tmp_path)
    args.reuse_run_caches = True
    args.runtimes.write_text(json.dumps({key: ['docker', 'run', '--rm', 'sha256:' + 'a' * 64]
                                        for key in ('main', 'geometry', 'detector')}))
    plan = compile_plan(args)
    for stage in plan['pipeline']['stages']:
        assert stage['env']['FARM_RUN_FINGERPRINT_CACHE'] == '${run_dir}/quality/cache/fingerprints'
        command = stage['command']
        assert 'FARM_TEXT_PE_CACHE=${run_dir}/quality/cache/text_pe' in command
        assert command.index('FARM_TEXT_PE_CACHE=${run_dir}/quality/cache/text_pe') < command.index('sha256:' + 'a' * 64)
        assert any(p.endswith('/file_fingerprints.py') for p in stage['fingerprint_inputs'])
        assert any(p.endswith('/tools/farm_shaper_bridge') for p in stage['fingerprint_inputs'])


def test_vllm_backend_is_explicit_forwarded_and_fingerprinted(tmp_path):
    args = profile_args(tmp_path)
    args.runtimes.write_text(json.dumps({key: ['docker', 'run', '--rm', 'sha256:' + 'a' * 64]
                                        for key in ('main', 'geometry', 'detector')}))
    baseline = compile_plan(args)
    assert baseline['quality_profile']['vlm']['backend'] == 'hf'
    args.vlm_backend = 'vllm'
    plan = compile_plan(args)
    assert plan['quality_profile']['vlm']['backend'] == 'vllm'
    assert plan['quality_profile']['budgets'] == baseline['quality_profile']['budgets']
    for stage in plan['pipeline']['stages']:
        assert stage['env']['FARM_VLM_BACKEND'] == 'vllm'
        command = stage['command']
        assert command.index('FARM_VLM_BACKEND=vllm') < command.index('sha256:' + 'a' * 64)
        assert any(p.endswith('/vllm_reviewer.py') for p in stage['fingerprint_inputs'])
    args.vlm_backend = 'unknown'
    with pytest.raises(ValueError, match='backend'):
        compile_plan(args)
