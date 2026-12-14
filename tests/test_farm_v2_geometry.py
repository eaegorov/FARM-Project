import numpy as np
import pytest

from farm_runtime.depth_modes import foreground_samples
from tools.farm_shaper_bridge.lift_refinement import remote_component_mask
from tools.farm_shaper_bridge.peeling_lift import unknown_hull_candidates
from farm_runtime.quality.support_cleanup import CONNECTION, POLICY


@pytest.mark.parametrize("scale", [0.01, 1, 100])
def test_foreground_mode_keeps_slope_and_rejects_background(scale):
    slope = np.linspace(3, 10, 500)
    depths = np.r_[0.8, slope, np.linspace(22, 24, 450)] * scale
    keep = foreground_samples(depths)
    np.testing.assert_array_equal(depths[keep], slope * scale)
    assert foreground_samples(slope * scale).all()


def test_large_prefilter_uses_hull_and_preserves_original_rows():
    core = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    points = np.full((70000, 3), 0.1)
    points[0] = 0.9
    owner = np.full(len(points), -1)
    owner[1] = 8
    rows, reason = unknown_hull_candidates(points, owner, core, np.array([3]), prefilter=True)
    assert reason == 'frozen_hull'
    np.testing.assert_array_equal(rows, np.r_[2, 4:65539])


def test_fragmented_cleanup_uses_core_and_keeps_protected_and_unknown():
    xyz = np.repeat(np.arange(5)[:, None], [48, 46, 2, 2, 2], axis=0) * np.ones((1, 3))
    purity = np.repeat([1., 1., 0.6, 0., 0.7], [48, 46, 2, 2, 2])
    protected = purity == 1
    protected[-1] = True
    removed, audit = remote_component_mask(xyz, np.full(len(xyz), 0.01), CONNECTION,
                                           POLICY, protected_rows=protected, purity=purity)
    assert audit["anchor"] == "protected_core_vjp"
    assert np.flatnonzero(removed).tolist() == [94, 95]


def test_depth_selection_is_shared_by_proposals_and_surface_candidates():
    from farm_runtime.proposal_geometry import GeometryPolicy, surface_points
    from tools.farm_shaper_bridge.lift_candidates import backproject_mask_surface

    depth = np.full((48, 48), 25.0)
    depth[10:38, 10:38] = 5.0
    mask = np.ones_like(depth, bool)
    pose = np.eye(4)
    pose[2, 3] = 3
    k = np.array([[60, 0, 24], [0, 60, 24], [0, 0, 1]])
    samples, stats = surface_points(mask, depth, k, pose, ~mask,
                                   GeometryPolicy(foreground_depth_mode=True))
    seeds, far, _ = backproject_mask_surface(mask, depth, k, pose, stride=4,
                                             depth_min=0.1, depth_max=80, foreground_depth_mode=True)
    assert stats["sampled_points"] > 0 and len(seeds) and far == 5
    assert np.all(samples[:, 2] == 8) and np.all(seeds[:, 2] == 8)


def test_review_projection_is_non_mutating_and_skips_behind_camera():
    from types import SimpleNamespace
    from farm_runtime.quality.final_mask_audit import projected_box

    frame = SimpleNamespace(T_world_cam=np.eye(4), K=np.array([[80, 0, 50], [0, 80, 50], [0, 0, 1]]))
    photo = np.zeros((100, 100, 3), np.uint8)
    box = dict(dimensions_m=[1, 1, 1], rotation_world_from_box=np.eye(3), center_m=[0, 0, 3])
    assert projected_box(photo, frame, box).any()
    assert not photo.any()
    box["center_m"][-1] = -3
    assert not projected_box(photo, frame, box).any()


def test_source_and_peeling_share_only_connected_core():
    from tools.farm_shaper_bridge.peeling_lift import connected_core_indices

    xyz = np.column_stack((np.arange(24) * .01, np.zeros((24, 2))))
    xyz[-3:] += 10
    assert np.array_equal(connected_core_indices(xyz, np.full(24, .01)), np.arange(21))
