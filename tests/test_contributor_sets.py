"""Vectorized identity selection must equal the independent column protocol."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from farm_runtime.quality.native_evidence import contributor_sets


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('channels', [3, 7, 31])
def test_contributor_sets_preserve_every_index_at_thresholds_and_empty_columns(device, channels):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('host GPU required')
    values = np.random.default_rng(20261211).random((1001, channels), dtype=np.float32)
    values[:5] = np.array([0., .012, .012000001, .011999999, 1.], np.float32)[:, None]
    values[:, 0] = 0
    gradient = torch.tensor(values, device=device)
    allowed = torch.tensor(np.arange(len(values)) % 3 != 0, device=device)
    expected_visible = torch.where(allowed & (gradient[:, -1] >= .012))[0].cpu().numpy().astype(np.int32)
    expected = [torch.where(allowed & (gradient[:, -1] >= .012)
        & (gradient[:, i] >= .012) & (gradient[:, i] >= .8 * gradient[:, -1]))[0].cpu().numpy().astype(np.int32)
        for i in range(channels - 1)]
    visible, actual = contributor_sets(gradient, allowed, .012, .8)
    np.testing.assert_array_equal(visible, expected_visible)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == np.int32
    assert contributor_sets(gradient, allowed, .012, .8, include_visible=False)[0] is None
    np.testing.assert_array_equal(gradient.cpu().numpy(), values)
