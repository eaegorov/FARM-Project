"""Direct sums must preserve gsplat visibility, including occluded layers."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA rasterizer")


def scene(tmp_path, size=32):
    from tools.farm_shaper_bridge.gaussian_lift import GaussianSet
    means = np.array([[0, 0, 2], [.12, 0, 2.2], [0, -.1, 3], [.2, .15, 5], [0, 0, 2.01]], np.float32)
    scales = np.array([[.09, .04, .03], [.05, .08, .03], [.1, .1, .05], [.3, .2, .1], [.03, .03, .03]], np.float32)
    radius = scales.max(1)
    opacity = np.array([.5, .99, .7, .8, .999], np.float32)
    def gpu(a):
        return torch.as_tensor(a, device="cuda")
    gs = GaussianSet(gpu(means), gpu(scales), gpu(np.tile([1., 0, 0, 0], (len(means), 1)).astype(np.float32)),
        gpu(opacity), means, means, radius, opacity, len(means))
    frame = SimpleNamespace(K=np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.]]),
        T_world_cam=np.eye(4), depth_size=(size, size), depth_path=tmp_path / "depth.npy")
    run = SimpleNamespace(meters_per_scene_unit=1., rgbd_config=dict(depth_min_m=.1, depth_max_m=10., radius_clip=0.))
    return gs, run, frame


@pytest.mark.parametrize("channels,size", [(1, 32), (3, 35), (7, 32), (31, 32)])
def test_ungated_matches_vjp_and_keeps_source_opacity(tmp_path, channels, size):
    from tools.farm_shaper_bridge.gaussian_lift import contributor_vjp
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums
    gs, run, frame = scene(tmp_path, size)
    weights = np.random.default_rng(20261211).random((size, size, channels), dtype=np.float32)
    old = gs.opacities.clone()
    expected, alpha, _ = contributor_vjp(gs, run, frame, weights, 2e-5)
    actual, replay, error = contributor_sums(gs, run, frame, weights, 2e-5)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(replay, alpha, rtol=0, atol=0)
    assert error <= 2e-5 and torch.equal(gs.opacities, old)


@pytest.mark.parametrize('gate_positive', [True, False])
@pytest.mark.parametrize('radius_policy', ['max_axis', 'view_covariance'])
def test_pixel_depth_gates_equal_independent_vjp_for_every_gaussian(tmp_path, gate_positive, radius_policy):
    from tools.farm_shaper_bridge.gaussian_lift import contributor_vjp
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums
    gs, run, frame = scene(tmp_path)
    rng = np.random.default_rng(20261211)
    depth = np.where(np.indices((32, 32))[1] < 16, 2., 5.).astype(np.float32)
    depth[::9, ::7] = np.nan
    np.save(frame.depth_path, depth)
    weights = rng.random((32, 32, 3), dtype=np.float32)
    policy = dict(depth_absolute_tolerance_m=.04, depth_relative_tolerance=.015,
                  radius_tolerance_multiplier=2.5, depth_gate_policy="not_behind", gate_positive=gate_positive,
                  depth_radius_policy=radius_policy)
    actual, _, _ = contributor_sums(gs, run, frame, weights, 2e-5, depth_policy=policy)
    for i, z in enumerate(gs.means_m[:, 2]):
        # All fixture rotations are identity, camera looks along world Z.
        radius = gs.scales[i, 2].item() if radius_policy == 'view_covariance' else gs.radius_m[i]
        tau = np.maximum(.04 + .015 * depth, 2.5 * radius)
        known = np.isfinite(depth) & (depth > 0)
        gated = weights.copy()
        gated[..., 0] *= known & ((z <= depth + tau) if gate_positive else True)
        gated[..., 1] *= known & (depth <= z + tau)
        expected, _, _ = contributor_vjp(gs, run, frame, gated, 2e-5)
        torch.testing.assert_close(actual[i], expected[i], rtol=1e-5, atol=1e-5)


def test_invalid_weight_never_becomes_a_contributor(tmp_path):
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums
    gs, run, frame = scene(tmp_path)
    weights = np.ones((32, 32, 3), np.float32)
    weights[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite nonnegative"):
        contributor_sums(gs, run, frame, weights, 2e-5)


def test_empty_tiles_and_completely_offscreen_scene_have_zero_contribution(tmp_path):
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums
    gs, run, frame = scene(tmp_path)
    gs.means[:, 0] += 1000
    gradient, alpha, error = contributor_sums(gs, run, frame, np.ones((32, 32, 3), np.float32), 2e-5)
    assert not gradient.any() and not alpha.any() and error == 0


def test_repeated_forward_only_calls_release_saved_graphs(tmp_path):
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums
    gs, run, frame = scene(tmp_path, size=128)
    weights = np.ones((128, 128, 31), np.float32)
    for _ in range(3):
        result = contributor_sums(gs, run, frame, weights, 2e-5)
        del result
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(40):
        result = contributor_sums(gs, run, frame, weights, 2e-5)
        del result
    torch.cuda.synchronize()
    # Live tensors, not allocator reserve; do not hide retained graphs with
    # empty_cache or periodic garbage collection between calls.
    assert torch.cuda.memory_allocated() - before <= 1024 * 1024


def test_tangent_thin_foreground_is_not_background_in_two_source_views(tmp_path):
    from gsplat import rasterization
    from farm_runtime.binary_morphology import binary_dilation4
    from tools.farm_shaper_bridge import gaussian_lift as lift
    gs, run, frame = scene(tmp_path, size=128)
    means = np.array([[0, 0, 2.], [0, 0, 2.21]], np.float32)
    scales = np.array([[.2, .005, .003], [.3, .3, .003]], np.float32)
    opacity = np.array([.98, .98], np.float32)
    gpu = lambda a: torch.as_tensor(a, device='cuda')
    gs = lift.GaussianSet(gpu(means), gpu(scales),
        gpu(np.array([[1., 0, 0, 0], [1., 0, 0, 0]], np.float32)),
        gpu(opacity), means, means, scales.max(1), opacity, 2)
    colors = gpu(np.array([[1., 0, 0], [0, 1., 0]], np.float32))
    policy = dict(depth_absolute_tolerance_m=.04, depth_relative_tolerance=.015,
        radius_tolerance_multiplier=2.5, depth_gate_policy='not_behind')
    for cx in (-.2, .2):
        frame.T_world_cam[0, 3] = cx
        view, K, h, w = lift.camera_tensors(run, frame)
        with torch.no_grad():
            rgbd, alpha, _ = rasterization(**lift.raster_kwargs(gs, run, view, K, h, w),
                colors=colors, sh_degree=None, render_mode='RGB+ED')
        rgbd, alpha = rgbd[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()
        raw, known = rgbd[..., 0] > .1, alpha > .05
        np.save(frame.depth_path, np.where(known, rgbd[..., -1], 0).astype(np.float32))
        weights = np.stack((raw & known, known & ~binary_dilation4(raw, 2), known), -1).astype(np.float32) * 16
        old, _, _ = lift.contributor_vjp(gs, run, frame, weights, 2e-5,
            backend='direct', depth_policy=policy)
        new, _, _ = lift.contributor_vjp(gs, run, frame, weights, 2e-5,
            backend='direct', depth_policy=dict(policy, depth_radius_policy='view_covariance'))
        assert old[0, 1] >= .01  # False background veto from tangent max scale.
        assert new[0, 0] >= .012 and new[0, 1] < .01
        assert new[1, 1] >= .01
        assert new[1, 0] / new[1, :2].sum() < .55  # Wall cannot make a foreground claim.


@pytest.mark.parametrize("shift", [0.0, 1000.0])
def test_direct_packed_rows_preserve_full_scene_sums(tmp_path, shift):
    from tools.farm_shaper_bridge.contributor_raster import contributor_sums

    gs, run, frame = scene(tmp_path)
    gs.means[:3, 0] += shift
    weights = np.random.default_rng(42).random((32, 32, 7), dtype=np.float32)
    original, _, _ = contributor_sums(gs, run, frame, weights, 2e-5)
    packed, _, _ = contributor_sums(gs, run, frame, weights, 2e-5, packed_rows=True)
    actual = packed.gather(torch.arange(gs.count, device='cuda'))
    torch.testing.assert_close(actual, original, rtol=1e-5, atol=1e-5)
