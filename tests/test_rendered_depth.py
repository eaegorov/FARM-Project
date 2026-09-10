import numpy as np
import pytest

from farm_runtime.rendered_depth import composited_depth_statistics


def test_near_opaque_surface_wins_over_many_background_contributors():
    # A high-opacity wall at depth 2 occludes a far stack. Opacity-only voting
    # would choose the stack; actual compositing places almost all mass near 2.
    median, mean, alpha = composited_depth_statistics(
        np.zeros(11, dtype=np.int64), [2] + list(range(10, 20)), [0.9] + [0.8] * 10, 1
    )
    assert median[0] == 2
    assert 2 < mean[0] < 3
    assert 0.99 < alpha[0] <= 1


def test_two_layers_match_hand_calculation_and_do_not_mix_pixels():
    median, mean, alpha = composited_depth_statistics(
        np.array([1, 0, 1, 0]), [10, 1, 2, 9], [0.5, 0.25, 0.75, 0.5], 3
    )
    # pixel 0: weights .25 and .375; pixel 1: weights .75 and .125.
    np.testing.assert_allclose(alpha, [0.625, 0.875, 0])
    np.testing.assert_allclose(mean, [3.625 / 0.625, 2.75 / 0.875, 0])
    np.testing.assert_array_equal(median, [9, 2, 0])


def test_input_order_and_zero_opacity_do_not_change_statistic():
    p = np.array([0, 2, 0, 2, 1])
    d = np.array([3, 5, 7, 9, 20])
    a = np.array([0.7, 0.8, 0.9, 0.4, 0])
    before = composited_depth_statistics(p, d, a, 4)
    order = np.array([4, 3, 0, 2, 1])
    after = composited_depth_statistics(p[order], d[order], a[order], 4)
    for x, y in zip(before, after):
        np.testing.assert_allclose(x, y)
    assert before[0][1] == 0


@pytest.mark.parametrize("alpha", [[1.0], [-0.1], [np.nan]])
def test_invalid_compositing_opacity_is_rejected(alpha):
    with pytest.raises(ValueError):
        composited_depth_statistics(np.array([0]), [1], alpha, 1)


def test_empty_contributor_stream_is_defined():
    for array in composited_depth_statistics(np.array([], dtype=np.int64), [], [], 2):
        np.testing.assert_array_equal(array, [0, 0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_implementation_matches_reference_on_interleaved_rays(device):
    import torch
    from farm_runtime.rendered_depth import _torch_composited_depth_statistics

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this test runtime")
    rng = np.random.default_rng(47)
    pixels = rng.integers(0, 30, 1200, dtype=np.int64)
    depths = rng.uniform(0.1, 50, 1200).astype(np.float32)
    alphas = rng.uniform(0.001, 0.999, 1200).astype(np.float32)
    reference = composited_depth_statistics(pixels, depths, alphas, 32)
    result = _torch_composited_depth_statistics(
        torch.tensor(pixels, device=device),
        torch.tensor(depths, device=device),
        torch.tensor(alphas, device=device),
        32,
    )
    for expected, actual in zip(reference, result):
        np.testing.assert_allclose(
            actual.cpu().numpy(), expected, rtol=1e-10, atol=1e-10
        )


def test_full_camera_median_roi_and_reference_validation():
    torch = pytest.importorskip("torch")
    gsplat = pytest.importorskip("gsplat")
    if not torch.cuda.is_available():
        pytest.skip("CUDA rasterization requires a GPU")
    from farm_runtime.rendered_depth import median_depth_from_rasterization

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device="cuda")

    with torch.inference_mode():
        rendered, alpha, metadata = gsplat.rasterization(
            means=tensor([[0, 0, 2], [0, 0, 8], [0.6, 0, 3]]),
            quats=tensor([[1, 0, 0, 0]] * 3),
            scales=tensor([[0.5, 0.5, 0.2], [2, 2, 0.3], [0.2, 0.2, 0.1]]),
            opacities=tensor([0.8, 0.7, 0.6]),
            colors=tensor([[0.8, 0.3, 0.2], [0.1, 0.2, 0.7], [0.5, 0.6, 0.1]]),
            viewmats=torch.eye(4, device="cuda")[None],
            Ks=tensor([[[24, 0, 16], [0, 24, 16], [0, 0, 1]]]),
            width=32,
            height=32,
            packed=True,
            render_mode="RGB+ED",
            rasterize_mode="antialiased",
        )
    expected = rendered[0, ..., 3].cpu().numpy()
    opacity = alpha[0, ..., 0].cpu().numpy()
    full, audit = median_depth_from_rasterization(
        metadata, expected, opacity, chunk_size=16
    )
    assert full[16, 16] == 2
    assert expected[16, 16] > 2.5
    assert audit["rejected_numerical_parity_pixels"] == 0
    roi = np.zeros((32, 32), dtype=bool)
    roi[9:23, 10:22] = True
    restricted, _ = median_depth_from_rasterization(
        metadata, expected, opacity, roi=roi
    )
    np.testing.assert_array_equal(restricted[roi], full[roi])
    assert not restricted[~roi].any()
    with pytest.raises(ValueError, match="fail contributor replay"):
        median_depth_from_rasterization(metadata, expected + 0.2, opacity)
    with pytest.raises(ValueError, match="fail contributor replay"):
        median_depth_from_rasterization(metadata, expected, opacity * 0.8)
