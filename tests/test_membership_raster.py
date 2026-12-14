"""Packed membership must preserve occlusion and exact threshold decisions."""
import numpy as np
import pytest

from farm_runtime.quality.catalog_observations import _membership_columns


def test_original_row_membership_rejects_overlaps_and_invalid_coordinates():
    np.testing.assert_array_equal(_membership_columns(5, [np.array([1, 3]),
        np.array([4])]), [-1, 0, -1, 0, 1])
    with pytest.raises(ValueError, match='exclusive'):
        _membership_columns(5, [np.array([1, 3]), np.array([3])])
    for indices in ([1, 1], [3, 1], [-1], [5], [1.5]):
        with pytest.raises(ValueError, match='original-row'):
            _membership_columns(5, [np.asarray(indices)])


def test_binary_intersections_match_full_mask_counts_across_blocks():
    torch = pytest.importorskip("torch")
    from farm_runtime.quality.catalog_observations import intersection_counts

    rng = np.random.default_rng(42)
    a = rng.random((1025, 1024, 3)) > .3
    b = rng.random((2, 1025, 1024)) > .6
    expected = np.array([[(mask & col).sum() for col in a.transpose(2, 0, 1)] for mask in b])
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        got = intersection_counts(torch.tensor(a, device=device), torch.tensor(b, device=device))
        np.testing.assert_array_equal(got.cpu().numpy(), expected)
    with pytest.raises(ValueError, match="binary"):
        intersection_counts(torch.tensor(a).float(), torch.tensor(b))


@pytest.mark.parametrize('offscreen', [False, True])
def test_packed_membership_matches_dense_scene_including_empty_tiles(tmp_path, offscreen):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA rasterizer')
    from test_contributor_raster import scene
    from farm_runtime.quality.catalog_observations import _MembershipRenderer, render_memberships
    gs, run, frame = scene(tmp_path, size=35)
    if offscreen:
        gs.means[:, 0] += 1000
    # 17 columns cross a chunk boundary, with empty objects and an unselected
    # opaque foreground row that must still occlude a selected rear row.
    selections = [np.zeros(0, np.int64) for _ in range(17)]
    selections[0], selections[16] = np.array([0]), np.array([2, 3])
    original = gs.opacities.clone()
    actual = list(_MembershipRenderer(gs, run, selections).render(frame))
    expected = [render_memberships(gs, run, frame, selections[b:b+15])
                for b in range(0, len(selections), 15)]
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a >= .04, b >= .04)
    assert torch.equal(gs.opacities, original)
