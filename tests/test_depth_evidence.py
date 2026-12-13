"""Depth bounds must abstain on ambiguity, never invent contributor support."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from tools.farm_shaper_bridge.depth_evidence import footprint_depth_gates

POLICY = dict(depth_absolute_tolerance_m=.04, depth_relative_tolerance=.015,
              radius_tolerance_multiplier=2.5)


@pytest.mark.parametrize('scale', [.001, 1., 1000.])
def test_view_depth_uncertainty_equals_independent_full_covariance(scale):
    from scipy.spatial.transform import Rotation
    from tools.farm_shaper_bridge.depth_evidence import view_depth_standard_deviation
    rng = np.random.default_rng(20261211)
    quats = rng.normal(size=(128, 4))
    rotations = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    scales = rng.uniform(.001, .3, (128, 3))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    covariance = (rotations * scales[:, None, :] ** 2) @ rotations.transpose(0, 2, 1)
    expected = np.sqrt(np.einsum('i,nij,j->n', axis, covariance, axis)) * scale
    actual = view_depth_standard_deviation(torch.tensor(scales), torch.tensor(quats),
        torch.tensor(axis), scale).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * scale)


def test_flat_tangent_splat_has_small_depth_uncertainty_until_rotated_towards_camera():
    from tools.farm_shaper_bridge.depth_evidence import view_depth_standard_deviation
    scales = torch.tensor([[.2, .03, .003], [.2, .03, .003]])
    quats = torch.tensor([[1., 0, 0, 0], [2**-.5, 0, 2**-.5, 0]])
    result = view_depth_standard_deviation(scales, quats, torch.tensor([0., 0, 1.]), 1.)
    torch.testing.assert_close(result, torch.tensor([.003, .2]))


def test_covariance_policy_cannot_silently_use_legacy_max_radius_gate(tmp_path):
    import json
    from pathlib import Path
    from tools.farm_shaper_bridge.gaussian_lift import load_config
    config = json.loads((Path(__file__).parents[1] / 'configs/quality/native_rendered_v3.json').read_text())
    config['candidate']['depth_radius_policy'] = 'view_covariance'
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='requires pixel'):
        load_config(path)
    config['mask']['contributor_depth_policy'] = 'pixel'
    config['render']['contributor_backend'] = 'direct'
    path.write_text(json.dumps(config))
    actual, _ = load_config(path)
    assert actual['candidate']['depth_radius_policy'] == 'view_covariance'


def gates(depth, positive, negative, z=(2., 5., 8.), radius=None, ids=None):
    n = len(z)
    projection = dict(gaussian_ids=torch.arange(n), means2d=torch.full((n, 2), 32.),
                      radii=torch.full((n, 2), 2), depths=torch.tensor(z))
    return tuple(x.tolist() for x in footprint_depth_gates(projection,
        np.arange(n) if ids is None else ids, np.full(n if ids is None else len(ids), .001)
        if radius is None else radius, depth, positive, negative, POLICY, 1.))


def test_front_overlap_is_not_background_and_wall_is_not_foreground():
    raw = np.zeros((64, 64), bool)
    raw[28:36, 28:36] = True
    depth = np.where(raw, 2., 5.)
    p, n = gates(depth, raw, ~raw)
    assert p == [True, False, False]
    assert n == [False, True, True]


def test_one_depth_compatible_negative_preserves_veto():
    raw = np.zeros((64, 64), bool)
    raw[28:36, 28:36] = True
    depth = np.where(raw, 2., 5.)
    depth[16, 16] = 2.  # Inside the raster tile support, outside the ellipse.
    assert gates(depth, raw, ~raw)[1] == [True, True, True]


@pytest.mark.parametrize('bad', [0., np.nan, np.inf])
def test_unknown_depth_empty_evidence_and_unprojected_rows_abstain(bad):
    depth = np.full((64, 64), bad)
    assert gates(depth, depth > -1, depth > -1) == ([True] * 3, [True] * 3)
    projection = dict(gaussian_ids=torch.tensor([9]), means2d=torch.tensor([[32., 32.]]),
                      radii=torch.tensor([[2, 2]]), depths=torch.tensor([2.]))
    p, n = footprint_depth_gates(projection, [1, 10], [.001, .001],
                                np.full((64, 64), 5.), np.zeros((64, 64)),
                                np.ones((64, 64)), POLICY, 1.)
    assert p.all() and n.all()


def test_radius_uncertainty_and_metric_scene_scale_preserve_votes():
    raw = np.zeros((64, 64), bool)
    raw[28:36, 28:36] = True
    depth = np.where(raw, 2., 5.)
    # 2.5 * radius=5: a centre at 8 is still 6 behind the positive depth.
    assert gates(depth, raw, ~raw, radius=[2., 2., 2.]) == ([True, True, False], [True] * 3)
    assert gates(depth, raw, ~raw, radius=[3., 3., 3.]) == ([True] * 3, [True] * 3)
    projection = dict(gaussian_ids=torch.tensor([0]), means2d=torch.tensor([[32., 32.]]),
                      radii=torch.tensor([[2, 2]]), depths=torch.tensor([20.]))
    p, n = footprint_depth_gates(projection, [0], [.001], depth, raw, ~raw, POLICY, .1)
    assert p.item() and not n.item()


def test_enclosing_square_never_removes_vote_from_exhaustive_tile_bound():
    rng = np.random.default_rng(20261211)
    h, w, count = 71, 95, 100
    xy = rng.uniform([0, 0], [w, h], (count, 2))
    radii = rng.integers(1, 14, (count, 2))
    z = rng.uniform(.5, 9., count)
    raw = rng.random((h, w)) > .7
    depth = rng.uniform(1, 8, (h, w))
    projection = dict(gaussian_ids=torch.arange(count), means2d=torch.tensor(xy),
                      radii=torch.tensor(radii), depths=torch.tensor(z))
    p, n = footprint_depth_gates(projection, np.arange(count), np.full(count, .001),
                                depth, raw, ~raw, POLICY, 1.)
    for i in range(count):
        lo = np.maximum(0, (np.floor((xy[i] - radii[i]) / 16) - 1) * 16).astype(int)
        hi = np.minimum([w, h], (np.ceil((xy[i] + radii[i]) / 16) + 1) * 16).astype(int)
        d, m = depth[lo[1]:hi[1], lo[0]:hi[0]], raw[lo[1]:hi[1], lo[0]:hi[0]]
        if not p[i]:
            assert m.any() and z[i] > d[m].max() + .04 + .015 * d[m].max()
        if not n[i]:
            assert (~m).any() and z[i] + .04 + .015 * d[~m].max() < d[~m].min()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('mode', ['surface', 'not_behind'])
def test_tensor_centre_gate_matches_original_numpy_operator(device, mode):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA device unavailable in this test environment')
    from tools.farm_shaper_bridge.depth_evidence import centre_depth_gate
    from tools.farm_shaper_bridge.gaussian_lift import _depth_gate
    from types import SimpleNamespace
    rng = np.random.default_rng(20261211)
    points = rng.uniform([-3, -3, -.1], [3, 3, 8], (15000, 3)).astype(np.float32)
    radius = rng.uniform(.001, .2, len(points)).astype(np.float32)
    angle = .31
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    pose[:3, 3] = [.13, -.2, .5]
    depth = rng.uniform(.1, 8, (64, 96)).astype(np.float32)
    depth[::7, ::3] = 0
    depth[::9, ::5] = np.nan
    frame = SimpleNamespace(T_world_cam=pose, K=np.array([[64.,0,48],[0,64.,32],[0,0,1.]]), depth_size=depth.shape)
    policy = dict(POLICY, depth_gate_policy=mode)
    expected = _depth_gate(SimpleNamespace(means_m=points),
        SimpleNamespace(indices=np.arange(len(points)), radius_m=radius), frame, depth, dict(candidate=policy))
    actual = centre_depth_gate(points, radius, pose, frame.K,
                               torch.tensor(depth, device=device), policy).cpu().numpy()
    np.testing.assert_array_equal(actual, expected)
