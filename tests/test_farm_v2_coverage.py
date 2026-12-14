import numpy as np
from farm_runtime.quality.discovery_coverage import camera_weights, choose_views, progressive_views
from farm_runtime.quality.visual_association import pool_masks


def test_world_up_limits_poles_independent_of_camera_names():
    frames = {}
    for i in range(75):
        pose = np.eye(4)
        pose[0, 3] = i
        if i % 2 == 0:
            pose[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        frames[str(i)] = dict(frame_id=i, T_world_cam=pose)
    up = [0, -1, 0]
    prior = camera_weights(frames, up)
    selected = progressive_views(frames, 36, world_up=up)
    assert len(selected) == 36 and len(set(selected) & prior[1]) <= 7
    rows, _ = choose_views({n: {int(n): 1.} for n in frames},
                           {int(n): {"source"} for n in frames}, {n:n for n in frames},
                           24, camera_prior=prior)
    assert len(rows) == 24 and len({r["name"] for r in rows} & prior[1]) <= 4


def test_singleton_priority_still_excludes_its_own_capture():
    rows, _ = choose_views({"a": {0: .9}, "b": {1: .8}, "alias": {1: 1.}},
                           {0: {"old"}, 1: {"old"}}, {"a": "2", "b": "3", "alias": "old"},
                           1, singleton_scores={0: .1, 1: .9})
    assert rows[0]["name"] == "b"


def test_mask_pooled_patch_grid_matches_image_rotation():
    patches = np.eye(4).reshape(2, 2, 4)
    mask = np.zeros((8, 8), bool)
    mask[0, 0] = True
    assert pool_masks(patches, [mask], 1).tolist() == [[0., 0., 1., 0.]]
