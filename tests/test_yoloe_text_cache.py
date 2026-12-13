"""Text PE cache preserves order/dtype/values and rejects corrupted tensors."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
torch = pytest.importorskip('torch')

from farm_runtime.quality.yoloe_modern import _text_embeddings


def test_embeddings_cache_hit_vocabulary_backend_and_corruption(monkeypatch, tmp_path):
    calls = []
    def encode(names, **kwargs):
        calls.append(tuple(names))
        return torch.arange(len(names) * 4, dtype=torch.float16).reshape(1, len(names), 4)
    model = SimpleNamespace(model=SimpleNamespace(model=[SimpleNamespace(embed=4)], get_text_pe=encode))
    stub = SimpleNamespace(MobileCLIPTS=lambda *args: object())
    monkeypatch.setitem(sys.modules, 'ultralytics.nn.text_model', stub)
    original = torch.Tensor.to
    def cpu_to(self, *args, **kwargs):
        if kwargs.get('device') == 'cuda:0':
            kwargs['device'] = 'cpu'
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'to', cpu_to)
    first, a = _text_embeddings(model, ['ladder', 'person'], tmp_path/'weights', dict(backend='v1'), tmp_path)
    second, b = _text_embeddings(model, ['ladder', 'person'], tmp_path/'weights', dict(backend='v1'), tmp_path)
    assert not a['hit'] and b['hit'] and len(calls) == 1
    assert first.dtype == second.dtype and torch.equal(first, second)
    assert not hasattr(model.model, 'clip_model')
    for names, backend in [(['person', 'ladder'], 'v1'), (['ladder', 'person'], 'v2')]:
        _, report = _text_embeddings(model, names, tmp_path/'weights', dict(backend=backend), tmp_path)
        assert not report['hit'] and report['key'] != a['key']
    with np.load(a['path'], allow_pickle=False) as raw:
        record = {k: raw[k] for k in raw.files}
    record['embeddings'][0, 0, 0] = 123
    np.savez(a['path'], **record)
    final, report = _text_embeddings(model, ['ladder', 'person'], tmp_path/'weights', dict(backend='v1'), tmp_path)
    assert not report['hit'] and len(calls) == 4
    assert torch.equal(first, final)
    assert not list(tmp_path.glob('.text-pe-*'))
