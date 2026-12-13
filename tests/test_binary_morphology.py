"""Changing a mask-operator backend must preserve every pixel, including edges."""
import numpy as np
import pytest
from scipy import ndimage

from farm_runtime.binary_morphology import (
    binary_dilation4, binary_erosion4, minmax_valid_depth3, outside_euclidean_guard,
)


@pytest.mark.parametrize('shape', [(1, 1), (2, 3), (3, 1), (33, 71)])
@pytest.mark.parametrize('iterations', [-1, 0, 1, 2, 5])
def test_binary_operators_equal_independent_scipy_reference(shape, iterations):
    rng = np.random.default_rng(20261211)
    for values in (rng.random(shape) > .4, np.ones(shape, bool), np.zeros(shape, bool)):
        original = values.copy()
        for actual, expected in ((binary_dilation4, ndimage.binary_dilation),
                                 (binary_erosion4, ndimage.binary_erosion)):
            np.testing.assert_array_equal(actual(values, iterations), expected(values, iterations=iterations))
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape', [(1, 1), (2, 3), (33, 71)])
def test_depth_extrema_preserve_reflected_edges_invalid_sites_and_value_dtype(dtype, shape):
    depth = np.random.default_rng(20261211).uniform(.1, 10, shape).astype(dtype)
    depth[::3, ::5] = np.nan
    valid = np.isfinite(depth) & (depth > 0)
    lo, hi = minmax_valid_depth3(depth, valid)
    np.testing.assert_array_equal(lo, ndimage.minimum_filter(np.where(valid, depth, np.inf), size=3))
    np.testing.assert_array_equal(hi, ndimage.maximum_filter(np.where(valid, depth, -np.inf), size=3))
    assert lo.dtype == depth.dtype == hi.dtype


@pytest.mark.parametrize('dtype', [np.uint16, np.int32, np.int64])
def test_integer_depth_preserves_original_numpy_promotion(dtype):
    depth = np.arange(15, dtype=dtype).reshape(3, 5)
    valid = depth % 3 != 0
    lo, hi = minmax_valid_depth3(depth, valid)
    np.testing.assert_array_equal(lo, ndimage.minimum_filter(np.where(valid, depth, np.inf), size=3))
    np.testing.assert_array_equal(hi, ndimage.maximum_filter(np.where(valid, depth, -np.inf), size=3))
    assert lo.dtype == hi.dtype == np.dtype(np.float64)


def test_euclidean_guard_preserves_the_exact_disk_and_every_border_position():
    for y in range(9):
        for x in range(9):
            mask = np.zeros((9, 9), bool)
            mask[y, x] = True
            original = mask.copy()
            np.testing.assert_array_equal(outside_euclidean_guard(mask),
                                          ndimage.distance_transform_edt(~mask) > 3)
            np.testing.assert_array_equal(mask, original)
    mask = np.zeros((9, 9), bool)
    mask[4, 4] = True
    outside = outside_euclidean_guard(mask)
    assert (~outside).sum() == 29
    assert not outside[6, 6]  # sqrt(8): a repeated Manhattan cross would exclude it.
    assert outside[5, 7]  # sqrt(10): a square/ellipse is not the same radius3 disk.
    assert not outside[4, 7]  # Exact equality at radius3 is still uncertain.


@pytest.mark.parametrize('shape', [(1, 17), (17, 1), (31, 29)])
@pytest.mark.parametrize('guard', [0, 2.5, 3, 4, 20])
def test_euclidean_guard_matches_edt_for_empty_full_sparse_and_fractional_cases(shape, guard):
    rng = np.random.default_rng(20261212)
    for mask in [np.zeros(shape, bool), np.ones(shape, bool), rng.random(shape) < .02]:
        np.testing.assert_array_equal(outside_euclidean_guard(mask, guard),
                                      ndimage.distance_transform_edt(~mask) > guard)
