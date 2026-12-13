import numpy as np
import pytest

from tools.farm_shaper_bridge.lift_candidates import (
    backproject_mask_surface,
    surface_candidate_indices,
    CandidateSpatialIndex,
)
from tools.farm_shaper_bridge.gaussian_lift import mask_surface_candidates


def test_mask_surface_preserves_thin_foreground_and_metric_camera_transform():
    mask = np.zeros((8, 8), bool)
    mask[1:7, 1] = True
    depth = np.full((8, 8), 2.0)
    depth[1, 1] = np.nan
    K = np.array([[10.0, 0, 0], [0, 10.0, 0], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[0, 3] = 5.0
    points, far, spacing = backproject_mask_surface(
        mask, depth, K, pose, stride=4, depth_min=0.1, depth_max=10.0
    )
    assert points.shape == (2, 3)
    assert np.allclose(points[:, 0], 5.3)  # COLMAP pixel centre x=1.5, not x=1.
    assert np.allclose(points[:, 2], 2.0)
    assert far == 2.0 and spacing > 0


def test_candidates_include_missing_surface_but_exclude_remote_and_transparent_rows():
    # The supplied surface is deliberately outside the old box around the origin.
    means = np.array(
        [[0.0, 0, 0], [1.0, 0, 2.0], [1.08, 0, 2.0], [1.0, 0, 4.0], [1.0, 0, 2.001]]
    )
    ids, _ = surface_candidate_indices(
        means,
        np.full(5, 0.02),
        np.array([1.0, 1, 1, 1, 0.001]),
        np.array([[1.0, 0, 2.0]]),
        minimum_opacity=0.005,
        maximum_radius=0.3,
        radius_multiplier=2.5,
        surface_tolerance=0.04,
        chunk_size=2,
    )
    assert ids.tolist() == [1, 2]  # Native row IDs, not newly sampled geometry.


@pytest.mark.parametrize('offset', [0., 1e6])
def test_spatial_broad_phase_is_exact_at_radius_boundaries_and_original_order(offset):
    rng = np.random.default_rng(20261211)
    means = rng.uniform(-5, 5, (10000, 3)) + offset
    seeds = rng.uniform(-.1, .1, (20, 3)) + offset
    radii = rng.uniform(.001, .3, len(means))
    opacities = np.ones(len(means))
    policy = dict(minimum_opacity=.005, maximum_radius=.3, radius_multiplier=2.5,
                  surface_tolerance=.04, voxel_size=.01, chunk_size=71)
    # Independent exhaustive nearest-neighbour reference, including voxel policy.
    from scipy.spatial import cKDTree
    _, keep = np.unique(np.floor(seeds / .01).astype(np.int64), axis=0, return_index=True)
    distance, _ = cKDTree(seeds[np.sort(keep)]).query(means)
    expected = np.flatnonzero(distance <= .04 + np.sqrt(3) * .01 + 2.5 * radii)
    direct, _ = surface_candidate_indices(means, radii, opacities, seeds, **policy)
    indexed, audit = surface_candidate_indices(means, radii, opacities, seeds,
                                              spatial_index=CandidateSpatialIndex(means), **policy)
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(indexed, expected)
    assert audit['distance_queries'] < len(means) / 10
    with pytest.raises(ValueError, match='same immutable source'):
        surface_candidate_indices(means.copy(), radii, opacities, seeds,
                                  spatial_index=CandidateSpatialIndex(means), **policy)


def test_candidate_builder_never_opens_heldout_masks(monkeypatch):
    from types import SimpleNamespace
    from tools.farm_shaper_bridge import gaussian_lift

    heldout = SimpleNamespace(image_id=0)
    run = SimpleNamespace(
        frame=lambda _: SimpleNamespace(image_id=0, physical_timestamp="20")
    )
    obj = SimpleNamespace(object_id=1, observations=[heldout])
    gaussian = SimpleNamespace(
        means_m=np.zeros((2, 3)), radius_m=np.ones(2), opacity_cpu=np.ones(2)
    )

    def forbidden(*a, **k):
        raise AssertionError("heldout data was opened")

    monkeypatch.setattr(gaussian_lift, "_load_view_masks", forbidden)
    config = {
        "candidate": {
            "depth_absolute_tolerance_m": 0.04,
            "depth_relative_tolerance": 0.015,
            "minimum_opacity": 0.005,
            "maximum_radius_m": 0.3,
            "radius_tolerance_multiplier": 2.5,
            "surface_voxel_m": 0.01,
        }
    }
    ids, audit = mask_surface_candidates(
        run, obj, gaussian, {"build_timestamps": ["10"]}, config
    )
    assert len(ids) == 0 and audit["heldout_consumed"] is False


def test_surface_candidates_empty_and_bad_alignment():
    common = dict(
        minimum_opacity=0.005,
        maximum_radius=0.3,
        radius_multiplier=2.5,
        surface_tolerance=0.04,
    )
    ids, _ = surface_candidate_indices(
        np.zeros((2, 3)), np.ones(2), np.ones(2), np.empty((0, 3)), **common
    )
    assert len(ids) == 0
    with pytest.raises(ValueError, match="row aligned"):
        surface_candidate_indices(
            np.zeros((2, 3)), np.ones(1), np.ones(2), np.ones((1, 3)), **common
        )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cuda_box_range_is_exact_at_boundaries_for_random_and_degenerate_boxes(dtype):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA candidate index requires the host device')
    rng = np.random.default_rng(20261211)
    points = rng.uniform(-5, 5, (10000, 3)).astype(np.float32)
    index = CandidateSpatialIndex(points, device='cuda')
    for i in range(100):
        lower, upper = np.sort(rng.uniform(-7, 7, (2, 3)).astype(dtype), axis=0)
        if i % 5 == 0:
            lower = upper = points[i].astype(dtype)
        expected = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
        np.testing.assert_array_equal(np.sort(index.surface_bounds(lower, upper)), expected)


def test_float32_bound_conversion_preserves_float64_reference_at_adjacent_values():
    from tools.farm_shaper_bridge.lift_candidates import float32_enclosing_comparison_bounds
    rng = np.random.default_rng(20261211)
    for offset in (0., 1e6, -1e6):
        points = (rng.uniform(-5, 5, (1000, 3)) + offset).astype(np.float32)
        for i in range(50):
            lower = points[i].astype(np.float64)
            upper = points[i + 1].astype(np.float64)
            lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
            lower = np.nextafter(lower, np.inf)
            upper = np.nextafter(upper, -np.inf)
            lo, hi = float32_enclosing_comparison_bounds(lower, upper)
            expected = np.all((points >= lower) & (points <= upper), axis=1)
            np.testing.assert_array_equal(np.all((points >= lo) & (points <= hi), axis=1), expected)
