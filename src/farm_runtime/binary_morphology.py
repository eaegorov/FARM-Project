"""Exact image-mask operators with explicit SciPy-compatible border semantics."""
import operator

import cv2
import numpy as np

CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
SQUARE3 = np.ones((3, 3), np.uint8)
_GY, _GX = np.ogrid[-3:4, -3:4]
EUCLIDEAN_DISK3 = np.asarray(_GX * _GX + _GY * _GY <= 9, np.uint8)


def _binary(mask, iterations, erode):
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError('two-dimensional binary image required')
    iterations = operator.index(iterations)
    if iterations <= 0:
        # SciPy means "until stable", not an identity operation.
        from scipy.ndimage import binary_erosion, binary_dilation
        return (binary_erosion if erode else binary_dilation)(values, iterations=iterations)
    if not values.size:
        return values.copy()
    function = cv2.erode if erode else cv2.dilate
    return function(values.astype(np.uint8), CROSS4, iterations=iterations,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def binary_erosion4(mask, iterations=1):
    return _binary(mask, iterations, True)


def binary_dilation4(mask, iterations=1):
    return _binary(mask, iterations, False)


def outside_euclidean_guard(mask, pixels=3):
    """Exactly the EDT > pixels predicate, without a distance field at radius3.

    A nonempty mask's nearest foreground pixel lies within radius3 precisely
    when the 29-site integer Euclidean disk reaches it. OpenCV's ellipse and
    repeated cross dilation have different diagonal/border semantics.
    Keep the original EDT for other radii and its special all-empty behavior.
    """
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError('two-dimensional binary image required')
    if pixels == 3 and values.size and values.any():
        return cv2.dilate(values.astype(np.uint8), EUCLIDEAN_DISK3,
                          borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~values) > pixels


def minmax_valid_depth3(depth, valid):
    """3x3 extrema with the same half-sample reflection as ndimage filters."""
    depth, valid = np.asarray(depth), np.asarray(valid, dtype=bool)
    if depth.ndim != 2 or valid.shape != depth.shape:
        raise ValueError('aligned depth image and validity required')
    # Preserve NumPy's promotion of integer input, as in the original SciPy
    # implementation. Native floating depth retains its precision.
    minimum = np.where(valid, depth, np.inf)
    maximum = np.where(valid, depth, -np.inf)
    if minimum.dtype not in (np.float32, np.float64):
        raise ValueError('depth must promote to float32 or float64')
    low = cv2.erode(minimum, SQUARE3, borderType=cv2.BORDER_REFLECT)
    high = cv2.dilate(maximum, SQUARE3, borderType=cv2.BORDER_REFLECT)
    return low, high
