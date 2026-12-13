import numpy as np
import pytest

from tools.farm_shaper_bridge.background_planes import (
    observed_planes, background_plane_veto, sample_original_rows,
)


def test_plane_witnesses_survive_removing_an_unsampled_background_row():
    rows = np.arange(245000, dtype=np.int64)
    witnesses = sample_original_rows(rows)
    removed = np.setdiff1d(rows, witnesses)[100000]
    np.testing.assert_array_equal(witnesses, sample_original_rows(rows[rows != removed]))
    assert len(witnesses) == len(np.unique(witnesses)) == 2048


def test_plane_sampling_depends_on_original_ids_and_not_input_order():
    rows = np.arange(8192, dtype=np.int64) * 100003 + 9000000000
    selected = sample_original_rows(rows, budget=128)
    shuffled = np.random.default_rng(42).permutation(rows)
    np.testing.assert_array_equal(selected, sample_original_rows(shuffled, budget=128))
    assert np.isin(selected, rows).all()
    assert not np.array_equal(selected, sample_original_rows(rows, budget=128, seed=43))


def test_removing_a_sampled_row_replaces_only_that_witness():
    rows = np.arange(10000, dtype=np.uint64)
    before = sample_original_rows(rows)
    removed = before[500]
    after = sample_original_rows(rows[rows != removed])
    np.testing.assert_array_equal(np.setdiff1d(before, after), [removed])
    assert len(after) == len(before)
    assert len(np.setdiff1d(after, before)) == 1


def test_small_background_pool_is_preserved_in_source_order():
    np.testing.assert_array_equal(sample_original_rows(np.array([80, 2, 9])), [2, 9, 80])
    assert sample_original_rows(np.array([], np.int64)).dtype == np.int64


@pytest.mark.parametrize('rows,budget,seed', [
    ([-1, 0], 2, 1), ([[1, 2]], 2, 1), ([1., 2.], 2, 1),
    ([1, 2], 0, 1), ([1, 2], True, 1), ([1, 2], 2, -1),
])
def test_background_sampling_rejects_invalid_identity_contract(rows, budget, seed):
    with pytest.raises(ValueError):
        sample_original_rows(rows, budget=budget, seed=seed)


def wall():
    x, y = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, 2.21)]


def test_observed_background_vetoes_wall_without_erasing_hidden_foreground():
    p = observed_planes(wall(), .054)
    assert len(p) == 1
    candidate = np.array([[0, 0, 2.21], [0, 0, 2.1], [0, 0, 2.], [0, 0, 2.18]])
    np.testing.assert_array_equal(background_plane_veto(candidate, [p, p], ["1", "2"], .054), [True, False, False, False])
    assert not background_plane_veto(candidate, [p, p], ["1", "1"], .054).any()


@pytest.mark.parametrize("scale", [.001, 1., 1000.])
def test_veto_is_invariant_to_units_rotation_and_translation(scale):
    q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    offset = np.array([4., -12, .2])
    transform = lambda p: (p @ q + offset) * scale
    p = observed_planes(transform(wall()), .054 * scale)
    points = transform(np.array([[0, 0, 2.21], [0, 0, 2.1]]))
    np.testing.assert_array_equal(background_plane_veto(points, [p, p], ["a", "b"], .054 * scale), [True, False])


def test_line_insufficient_and_empty_observations_cannot_invent_a_plane():
    assert observed_planes(wall()[:10], .054).shape == (0, 5)
    line = np.c_[np.linspace(-1, 1, 100), np.zeros(100), np.ones(100)]
    assert not len(observed_planes(line, .054))
    assert not background_plane_veto([[0, 0, 2.21]], [], [], .054).any()


def test_background_samples_require_original_purity_and_protect_all_mask_pixels(monkeypatch):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from tools.farm_shaper_bridge import gaussian_lift as lift
    from tools.farm_shaper_bridge.background_planes import source_background_centres

    means = np.arange(21, dtype=np.float32).reshape(7, 3)
    opacity = torch.ones(7)
    opacity[5] = .001
    radii = np.full(7, .01, np.float32)
    radii[6] = 1.
    gs = SimpleNamespace(means_m=means, opacities=opacity, radius_m=radii)
    frame = SimpleNamespace(depth_size=(7, 7))
    raw = np.zeros((7, 7), bool)
    raw[3, 3] = True
    known = np.ones_like(raw)
    known[0, 0] = False
    cfg = dict(mask=dict(negative_guard_pixels=1), render=dict(evidence_reference_long_side=7,
        invariant_tolerance=2e-5), build=dict(minimum_negative_weight=.01),
        candidate=dict(minimum_opacity=.005, maximum_radius_m=.3))

    def original_source(actual, run, actual_frame, weights, tolerance, **kwargs):
        assert actual is gs and actual_frame is frame
        assert weights[3, 3].tolist() == [1, 0, 1]
        assert weights[3, 2].tolist() == [0, 0, 1]  # guard abstains
        assert weights[0, 0].tolist() == [0, 0, 0]
        assert weights[1, 1].tolist() == [0, 1, 1]
        return torch.tensor([[0, .9, 1], [0, .85, 1], [0, .84, 1],
            [0, .009, .009], [0, 0, 0], [0, 1, 1], [0, 1, 1]]), None, 0

    monkeypatch.setattr(lift, 'contributor_vjp', original_source)
    before = opacity.clone()
    points, count = source_background_centres(gs, None, frame, known, raw, cfg)
    assert count == 2
    np.testing.assert_array_equal(points, means[:2])
    assert torch.equal(opacity, before)
