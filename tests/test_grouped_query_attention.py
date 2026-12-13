"""Preserve masks, fallback contracts, registry state and actual GPU results."""
import pytest
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from farm_runtime.grouped_query_attention import grouped_query_decode


class Qwen3VLTextAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_key_value_groups = 4
        self.is_causal = True


class CudaContractTensor(torch.Tensor):
    """CPU storage for testing dispatch contracts, never a kernel accuracy test."""
    @property
    def is_cuda(self):
        return True


@pytest.fixture
def inputs():
    layer = Qwen3VLTextAttention()
    model = torch.nn.Sequential(layer).eval()
    query = torch.randn(2, 8, 1, 16, dtype=torch.float16).as_subclass(CudaContractTensor)
    key = torch.randn(2, 2, 9, 16, dtype=torch.float16)
    mask = torch.ones(2, 1, 1, 9, dtype=torch.bool)
    return model, layer, query, key, key.clone(), mask


def test_dispatch_preserves_original_mask_scale_and_unexpanded_KV(inputs, monkeypatch):
    model, layer, query, key, value, mask = inputs
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append((q.shape, k, v, kwargs))
        return q

    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', kernel)
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    with grouped_query_decode(model) as audit:
        out, weights = ALL_ATTENTION_FUNCTIONS['sdpa'](
            layer, query, key, value, mask, scaling=.25)
    assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original
    assert weights is None and out.shape == (2, 1, 8, 16)
    assert torch.equal(out, query.transpose(1, 2))
    assert seen[0][0] == (2, 2, 4, 16)
    assert seen[0][1] is key and seen[0][2] is value
    assert seen[0][3] == dict(attn_mask=mask, dropout_p=0., scale=.25, is_causal=False)
    assert audit['optimized_calls'] == 1


@pytest.mark.parametrize('case', ['prefill', 'head_mask', 'query_mask', 'no_mask',
                                  'dropout', 'training', 'foreign', 'ungrouped'])
def test_unsupported_attention_uses_original_without_changing_arguments(inputs, monkeypatch, case):
    model, layer, query, key, value, mask = inputs
    options = dict(scaling=.25)
    if case == 'prefill':
        query = query.expand(-1, -1, 3, -1)
    elif case == 'head_mask':
        mask = mask.expand(-1, 8, -1, -1)
    elif case == 'query_mask':
        mask = mask.expand(-1, -1, 3, -1)
    elif case == 'no_mask':
        mask = None
    elif case == 'dropout':
        options['dropout'] = .1
    elif case == 'training':
        layer.train()
    elif case == 'foreign':
        layer = Qwen3VLTextAttention().eval()
    elif case == 'ungrouped':
        key, value = key.repeat_interleave(4, 1), value.repeat_interleave(4, 1)
    seen, token = [], object()

    def original(*args, **kwargs):
        seen.append((args, kwargs))
        return token

    previous = ALL_ATTENTION_FUNCTIONS['sdpa']
    ALL_ATTENTION_FUNCTIONS.register('sdpa', original)
    try:
        with grouped_query_decode(model) as audit:
            assert ALL_ATTENTION_FUNCTIONS['sdpa'](layer, query, key, value, mask, **options) is token
        assert audit['optimized_calls'] == 0
        args, kwargs = seen[0]
        assert all(a is b for a, b in zip(args, (layer, query, key, value, mask)))
        assert kwargs['scaling'] == .25 and kwargs['dropout'] == options.get('dropout', 0.)
    finally:
        ALL_ATTENTION_FUNCTIONS.register('sdpa', previous)


def test_exception_restores_registry_and_backend_flags(inputs, monkeypatch):
    model, layer, query, key, value, mask = inputs
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    flags = lambda: (torch.backends.cuda.flash_sdp_enabled(),
                     torch.backends.cuda.mem_efficient_sdp_enabled(),
                     torch.backends.cuda.math_sdp_enabled())
    before = flags()

    def fail(*args, **kwargs):
        raise RuntimeError('kernel error')

    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', fail)
    with pytest.raises(RuntimeError, match='kernel error'):
        with grouped_query_decode(model):
            ALL_ATTENTION_FUNCTIONS['sdpa'](layer, query, key, value, mask)
    assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original and flags() == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason='actual CUDA kernel required')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('length', [16, 1799, 1801])
def test_actual_kernel_is_bitwise_equal_to_original_masked_SDPA(dtype, length):
    torch.manual_seed(20261211)
    layer = Qwen3VLTextAttention()
    model = torch.nn.Sequential(layer).cuda().eval()
    query = torch.randn(3, 32, 1, 128, device='cuda', dtype=dtype)
    key = torch.randn(3, 8, length, 128, device='cuda', dtype=dtype)
    value = torch.randn_like(key)
    mask = (torch.arange(((length + 7) // 8) * 8, device='cuda')[None, None, None, :]
            >= torch.tensor([0, 2, 4], device='cuda')[:, None, None, None])[..., :length]
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    reference, _ = original(layer, query, key, value, mask, scaling=128 ** -.5)
    with grouped_query_decode(model) as audit:
        output, _ = ALL_ATTENTION_FUNCTIONS['sdpa'](
            layer, query, key, value, mask, scaling=128 ** -.5)
    assert audit['optimized_calls'] == 1
    assert torch.equal(reference, output)
