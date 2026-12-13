"""Distinguish a resolved volumetric core from a noisy Gaussian surface."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError


def certify_core_volume(points, radius_m):
    """Require interior depth beyond the core's typical 3-sigma footprint.

    A nonzero numerical hull volume alone turns a noisy poster into an invented
    solid. The largest inscribed ball must exceed three median Gaussian scales,
    matching the renderer's Gaussian support convention. This is a conservative
    abstention rule; it never creates object extent or relaxes negative evidence.
    Coordinates are centred/scaled before solving, so the certificate does not
    depend on origin, scene units, or independently unverified metric scale.
    """
    points, radius = np.asarray(points, np.float64), np.asarray(radius_m, np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or radius.shape != (len(points),)
            or not np.isfinite(points).all() or not np.isfinite(radius).all()
            or np.any(radius < 0)):
        raise ValueError('finite row-aligned core centres and nonnegative scales required')
    if len(points) < 4:
        return dict(certified=False, reason='no_volumetric_strong_core')
    centre = np.median(points, axis=0)
    scale = np.linalg.norm(np.ptp(points, axis=0))
    if scale <= 0:
        return dict(certified=False, reason='no_volumetric_strong_core')
    try:
        planes = ConvexHull((points - centre) / scale).equations
    except QhullError:
        return dict(certified=False, reason='no_volumetric_strong_core')
    normals, offset = planes[:, :3], planes[:, 3]
    result = linprog([0., 0., 0., -1.],
        A_ub=np.column_stack([normals, np.linalg.norm(normals, axis=1)]), b_ub=-offset,
        bounds=[(None, None)] * 3 + [(0, None)], method='highs')
    if not result.success:
        return dict(certified=False, reason='unresolved_core_interior')
    interior = float(result.x[3] * scale)
    uncertainty = float(3 * np.median(radius))
    resolved = interior > uncertainty
    return dict(certified=resolved,
        reason='resolved_core_volume' if resolved else 'core_volume_within_gaussian_footprint',
        inscribed_radius_m=interior, median_three_sigma_m=uncertainty,
        metric_scale_independently_verified=False)
