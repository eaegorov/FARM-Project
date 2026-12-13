"""Run-local source reuse preserves original rows and rejects accidental edits."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_source_cache_is_opt_in_scale_bound_and_mutation_checked(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA source loader')
    from tools.farm_shaper_bridge import gaussian_lift as lift
    monkeypatch.setattr(lift, '_PROCESS_GAUSSIANS', None)
    path = tmp_path / 'source.ply'
    path.write_bytes(b'original source identity')
    dtype = [(k, '<f4') for k in ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2',
                                'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity']]
    data = np.zeros(3, dtype=dtype)
    data['z'], data['rot_0'] = 2., 1.
    table = SimpleNamespace(path=path, count=3, data=data)
    monkeypatch.delenv('FARM_PROCESS_GAUSSIAN_CACHE', raising=False)
    first, second = lift.load_gaussians(table, 1.), lift.load_gaussians(table, 1.)
    assert first is not second
    monkeypatch.setenv('FARM_PROCESS_GAUSSIAN_CACHE', '1')
    monkeypatch.setenv('FARM_RUN_FINGERPRINT_CACHE', str(tmp_path / 'hash-cache'))
    first = lift.load_gaussians(table, 1.)
    assert first is lift.load_gaussians(table, 1.)
    with pytest.raises(ValueError, match='read-only'):
        first.means_m[0] = 0
    scaled = lift.load_gaussians(table, 2.)
    assert scaled is not first
    np.testing.assert_array_equal(scaled.means_m, first.means_m * 2)
    scaled.opacities.mul_(.5)
    with pytest.raises(RuntimeError, match='mutated'):
        lift.load_gaussians(table, 2.)
    path.write_bytes(b'changed source identity!')
    fresh = lift.load_gaussians(table, 2.)
    assert fresh is not scaled
    np.testing.assert_array_equal(fresh.opacity_cpu, np.full(3, .5, np.float32))
