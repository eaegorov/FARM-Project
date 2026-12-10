import numpy as np
import pytest
from farm_runtime.native_object_geometry import fit_native_obb, weighted_quantile


def test_native_obb_rejects_low_weight_outlier_without_inventing_poster_thickness():
    rng = np.random.default_rng(8)
    plane = rng.uniform([-1.0, -0.5, -0.0005], [1.0, 0.5, 0.0005], (5000, 3))
    points = np.concatenate([plane, [[20.0, 20.0, 20.0]]])
    weights = np.concatenate([np.ones(len(plane)), [1e-5]])
    obb = fit_native_obb(points, weights, np.eye(3))
    assert obb["dimensions_m"][0] == pytest.approx(2.0, abs=0.04)
    assert obb["dimensions_m"][2] < 0.0011
    assert obb["weighted_center_containment"] > 0.96
    assert obb["minimum_size_padding_applied"] is False


def test_native_obb_preserves_metric_pose_and_rejects_bad_rotation():
    rng = np.random.default_rng(11)
    points = rng.uniform(-1, 1, (1000, 3)) + [3, 4, 5]
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    result = fit_native_obb(points, np.ones(1000), R)
    assert np.allclose(result["center_m"], [3, 4, 5], atol=0.04)
    with pytest.raises(ValueError, match="orientation"):
        fit_native_obb(points, np.ones(1000), np.ones((3, 3)))


def test_zero_weight_outliers_cannot_expand_obb_even_at_extreme_quantiles():
    assert np.array_equal(
        weighted_quantile([-999.0, 1.0, 2.0, 999.0], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0]),
        [1.0, 2.0],
    )
    with pytest.raises(ValueError, match="positive support"):
        weighted_quantile([1.0, 2.0], [0.0, 0.0], [0.5])


def test_native_obb_flags_thickness_sensitive_to_small_outlier_population():
    rng = np.random.default_rng(29)
    plane = rng.uniform([-1, -0.5, -0.001], [1, 0.5, 0.001], (10000, 3))
    plane[:200, 2] = rng.uniform(0.05, 0.2, 200)
    obb = fit_native_obb(plane, np.ones(len(plane)), np.eye(3))
    stability = obb["extent_stability"]
    assert 2 in stability["sensitive_axes"]
    assert stability["probe_dimensions_m"][2] < 0.003
    assert obb["dimensions_m"][2] > 0.05
    assert stability["physical_size_validated"] is False


@pytest.mark.parametrize('tail', [0.0, 0.005, 0.025, 0.05, 0.099])
def test_combined_quantiles_preserve_extents_and_tail_diagnostics_exactly(tail):
    rng = np.random.default_rng(761)
    for case in range(15):
        points = np.round(rng.normal(size=(350, 3)), 1)
        points[:, 2] *= 1e-4
        weights = (10.0 ** rng.uniform(-25, 25, len(points))
                   if case % 3 == 0 else rng.random(len(points)))
        weights[::4] = 0
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation[:, 0] *= np.linalg.det(rotation)
        origin = np.average(points, axis=0, weights=weights)
        local = (points-origin) @ rotation
        extents = np.array([weighted_quantile(local[:, axis], weights, [tail, 1-tail]) for axis in range(3)])
        probe = max(tail, .025)
        probe_extents = np.array([weighted_quantile(local[:, axis], weights, [probe, 1-probe]) for axis in range(3)])
        expected_dimensions = np.maximum(extents[:, 1]-extents[:, 0], 0)
        result = fit_native_obb(points, weights, rotation, tail_fraction=tail)
        assert result['dimensions_m'] == expected_dimensions.tolist()
        assert result['center_m'] == (origin + ((extents[:, 0]+extents[:, 1])*.5) @ rotation.T).tolist()
        assert result['extent_stability']['probe_dimensions_m'] == np.maximum(probe_extents[:, 1]-probe_extents[:, 0], 0).tolist()
