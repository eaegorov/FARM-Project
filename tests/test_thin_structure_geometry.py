"""CPU geometry/weighting regressions; these do not substitute for GPU VJP A/B."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from farm_runtime.proposal_geometry import GeometryPolicy, project_evidence, surface_points
from farm_runtime.quality.native_observations import write_native_mask
from farm_runtime.quality.scene_profile import compile_plan
from tools.farm_shaper_bridge import gaussian_lift as lift
from tools.farm_shaper_bridge.lift_candidates import backproject_mask_surface
from test_label_refinement import profile_args


def profile(version):
    return lift.load_config(Path(__file__).resolve().parents[1] /
                            f"configs/quality/native_rendered_v{version}.json")[0]


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_distance_weighting_preserves_thin_parts_when_thick_anchor_prevents_legacy_fallback(width):
    raw = np.zeros((64, 96), bool)
    raw[8:40, 8:32] = True
    raw[24:24 + width, 32:88] = True
    inlier = binary_erosion(raw, iterations=2)
    before = lift.positive_mask_weights(raw, inlier, profile(1)["mask"])
    after = lift.positive_mask_weights(raw, inlier, profile(2)["mask"])
    thin = np.zeros_like(raw)
    thin[24:24 + width, 40:88] = True
    assert np.count_nonzero(before) > profile(1)["mask"]["minimum_positive_pixels"]
    assert not before[thin].any()
    assert np.all(after[raw] >= .5) and np.all(after[thin] >= .5)
    assert not after[~raw].any() and after[20, 20] == 1


def test_distance_weights_match_exact_l2_at_borders_and_holes():
    import cv2

    policy = profile(2)["mask"]
    rng = np.random.default_rng(42)
    for shape in [(1, 1), (2, 17), (41, 32)]:
        for fraction in (0, .35, .95, 1.):
            raw = rng.random(shape) < fraction
            distance = cv2.distanceTransform(
                np.pad(raw.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )[1:-1, 1:-1]
            expected = np.where(raw, np.where(distance >= 2., policy["inlier_weight"],
                                              policy["raw_interior_weight"]), 0.).astype(np.float32)
            np.testing.assert_array_equal(lift.positive_mask_weights(raw, raw, policy), expected)


def test_native_mask_path_preserves_guard_unknown_and_exclusion(tmp_path):
    raw = np.zeros((64, 64), bool)
    raw[8:36, 8:28] = True
    raw[24:27, 28:58] = True
    mask_path = tmp_path / "mask.npz"
    write_native_mask(mask_path, raw, raw.shape, 2)
    depth = np.where(raw, 2, 5).astype(np.float32)
    depth_path = tmp_path / "depth.npy"
    np.save(depth_path, depth)
    frame = SimpleNamespace(image_id=0, depth_size=raw.shape, depth_path=depth_path)
    run = SimpleNamespace(run_dir=tmp_path, rgbd_config=dict(depth_min_m=.1, depth_max_m=10),
                          mask_overrides={(1, 0): mask_path})
    obs = SimpleNamespace(object_id=1, image_id=0)
    decoded, _, _, _ = lift._load_view_masks(run, frame, {1: [obs]}, profile(2))
    positive, negative = decoded[1]["positive_weight"], decoded[1]["negative_weight"]
    assert np.all(positive[24:27, 32:56] > 0)
    assert negative[23, 40] == 0 and negative[22, 40] == 0
    assert negative[19, 40] > 0  # Distant visible wall still opposes ownership.
    assert not np.any((positive > 0) & (negative > 0))
    exclusion_path = tmp_path / "excluded.npy"
    np.save(exclusion_path, np.ones(raw.shape, bool))
    from farm_runtime.quality_baseline import describe_file
    run.observation_exclusions = {0: describe_file(exclusion_path)}
    decoded, visible, _, _ = lift._load_view_masks(run, frame, {1: [obs]}, profile(2))
    assert not decoded[1]["positive_weight"].any()
    assert not decoded[1]["negative_weight"].any() and not visible.any()


@pytest.mark.parametrize("translation", [0., .3])
def test_two_pixel_line_backprojects_to_exact_colmap_pixel_centres(translation):
    mask = np.zeros((16, 16), bool)
    mask[3:13, 7:9] = True
    depth = np.full(mask.shape, 2., np.float32)
    K = np.array([[16., 0, 8], [0, 16., 8], [0, 0, 1]])
    pose = np.eye(4)
    pose[0, 3] = translation
    points, _, _ = backproject_mask_surface(mask, depth, K, pose, stride=1, depth_min=.1, depth_max=10)
    from tools.farm_shaper_bridge.common import project_metric
    u, v, _ = project_metric(points, pose, K)
    y, x = np.where(mask)
    np.testing.assert_array_equal(u, x + .5)
    np.testing.assert_array_equal(v, y + .5)
    evidence = project_evidence(points, mask, depth, K, pose, np.zeros_like(mask),
                                mask_is_dilated=True, include_point_indices=True)
    assert evidence["mask_supported"] == len(points)
    assert evidence["mask_opposed"] == 0


def test_depth_gate_samples_pixel_containing_projected_centre(tmp_path):
    # u=.75 belongs to column 0; rounding previously sampled the background in 1.
    frame = SimpleNamespace(K=np.eye(3), T_world_cam=np.eye(4), depth_size=(2, 2))
    means = np.array([[1.5, 1., 2.], [1.5, 1., 5.]])
    gs = SimpleNamespace(means_m=means)
    item = SimpleNamespace(indices=np.array([0, 1]), radius_m=np.full(2, .001))
    depth = np.array([[2., 5.], [5., 5.]], np.float32)
    assert lift._depth_gate(gs, item, frame, depth, profile(1)).tolist() == [True, False]


def test_v2_search_preserves_two_pixel_surface_and_never_uses_heldout(tmp_path, monkeypatch):
    raw = np.zeros((16, 16), bool)
    raw[3:13, 7:9] = True
    depth = np.where(raw, 2., 5.).astype(np.float32)
    K = np.array([[64., 0, 8], [0, 64., 8], [0, 0, 1.]])
    depth_path = tmp_path / "depth.npy"
    np.save(depth_path, depth)
    frame = SimpleNamespace(image_id=0, physical_timestamp="100", K=K,
                            T_world_cam=np.eye(4), depth_path=depth_path)
    run = SimpleNamespace(frame=lambda _: frame, rgbd_config=dict(depth_min_m=.1, depth_max_m=10))
    foreground, _, _ = backproject_mask_surface(raw, depth, K, np.eye(4), stride=1, depth_min=.1, depth_max=10)
    wall = foreground.copy()
    wall[:, 2] = 5.
    means = np.r_[foreground, wall]
    gs = SimpleNamespace(means_m=means, radius_m=np.full(len(means), .001), opacity_cpu=np.ones(len(means)))
    obj = SimpleNamespace(object_id=1, observations=[SimpleNamespace(image_id=0)])
    monkeypatch.setattr(lift, "_load_view_masks", lambda *a: ({1: dict(raw=raw)}, None, [], {}))
    monkeypatch.setattr(lift, "load_observation_exclusion", lambda *a: (None, None))
    before, _ = lift.mask_surface_candidates(run, obj, gs, dict(build_timestamps=["100"]), profile(1))
    after, _ = lift.mask_surface_candidates(run, obj, gs, dict(build_timestamps=["100"]), profile(2))
    assert not len(before)
    assert np.array_equal(after, np.arange(len(foreground)))
    closed, _ = lift.mask_surface_candidates(run, obj, gs, dict(build_timestamps=[]), profile(2))
    assert not len(closed)


def test_explicit_v2_profile_is_fingerprinted_for_native_and_evidence(tmp_path):
    args = profile_args(tmp_path)
    args.catalog_identities = True
    args.native_config = tmp_path / "native_rendered_v2.json"
    plan = compile_plan(args)
    for stage in plan["pipeline"]["stages"]:
        if stage["id"] in ("native", "native_evidence"):
            assert str(args.native_config) in stage["command"]
            assert str(args.native_config) in stage["fingerprint_inputs"]


def test_remote_surface_cannot_reopen_search_through_hollow_core(tmp_path, monkeypatch):
    raw = np.ones((8, 8), bool)
    depth = np.full(raw.shape, 8., np.float32)
    path = tmp_path / "depth.npy"
    np.save(path, depth)
    frame = SimpleNamespace(image_id=0, physical_timestamp="10", K=np.diag([80., 80., 1.]),
                            T_world_cam=np.eye(4), depth_path=path)
    run = SimpleNamespace(frame=lambda _: frame, rgbd_config=dict(depth_min_m=.1, depth_max_m=10))
    obj = SimpleNamespace(object_id=1, observations=[SimpleNamespace(image_id=0)],
                          center_m=np.array([0., 0., 2.]), rotation=np.eye(3), dimensions_m=np.ones(3))
    gs = SimpleNamespace(means_m=np.array([[.05, .05, 8.]]),
                         radius_m=np.array([.01]), opacity_cpu=np.ones(1))
    monkeypatch.setattr(lift, "_load_view_masks", lambda *a: ({1: dict(raw=raw)}, None, [], {}))
    monkeypatch.setattr(lift, "load_observation_exclusion", lambda *a: (None, None))
    cfg = profile(2)
    assert lift.mask_surface_candidates(run, obj, gs, dict(build_timestamps=["10"]), cfg)[0].tolist() == [0]
    cfg["candidate"]["foreground_depth_mode"] = True
    ids, audit = lift.mask_surface_candidates(run, obj, gs, dict(build_timestamps=["10"]), cfg)
    assert not len(ids)
    assert audit["source_views"][0]["remote_seeds_rejected"] > 0
