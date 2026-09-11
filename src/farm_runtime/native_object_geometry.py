"""Metric OBB estimates from native Gaussian membership with explicit support.

An observed surface envelope is not a measurement of hidden physical thickness.
No class-specific minimum size or invented thickness is added to a thin object.
"""

from __future__ import annotations

import numpy as np


def weighted_quantile(values, weights, probabilities):
    values, weights = np.asarray(values), np.asarray(weights)
    positive = weights > 0
    values, weights = values[positive], weights[positive]
    if not len(values):
        raise ValueError("weighted quantiles require positive support")
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return np.interp(probabilities, cumulative, values)


def fit_native_obb(points, weights, prior_rotation, *, tail_fraction=0.005):
    """Refit extents in a supplied, independently established orientation.

    Keeping orientation provenance avoids unstable PCA yaw for symmetric or
    incomplete objects. Mask completeness and orientation are reviewed separately.
    """
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    rotation = np.asarray(prior_rotation, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or weights.shape != (len(points),):
        raise ValueError("point and weight arrays must be aligned")
    if (
        len(points) < 8
        or not np.isfinite(points).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("insufficient finite positive-weight geometry")
    if (
        rotation.shape != (3, 3)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or np.linalg.det(rotation) < 0.999
    ):
        raise ValueError("orientation must be a proper orthonormal rotation")
    if not 0 <= tail_fraction < 0.1:
        raise ValueError("tail fraction must be within [0, .1)")
    origin = np.average(points, axis=0, weights=weights)
    local = (points - origin) @ rotation
    extents = np.array(
        [
            weighted_quantile(
                local[:, axis], weights, [tail_fraction, 1 - tail_fraction]
            )
            for axis in range(3)
        ]
    )
    lo, hi = extents[:, 0], extents[:, 1]
    center = origin + ((lo + hi) * 0.5) @ rotation.T
    dimensions = np.maximum(hi - lo, 0.0)
    inside = np.all((local >= lo) & (local <= hi), axis=1)
    probe_tail = max(tail_fraction, 0.025)
    probe_extents = np.array(
        [
            weighted_quantile(local[:, axis], weights, [probe_tail, 1 - probe_tail])
            for axis in range(3)
        ]
    )
    probe_dimensions = np.maximum(probe_extents[:, 1] - probe_extents[:, 0], 0)
    sensitivity = np.maximum(dimensions - probe_dimensions, 0)
    relative = sensitivity / np.maximum(dimensions, 1e-12)
    return {
        "center_m": center.tolist(),
        "dimensions_m": dimensions.tolist(),
        "rotation_world_from_box": rotation.tolist(),
        "units": "metres",
        "source_points": len(points),
        "weighted_center_containment": float(weights[inside].sum() / weights.sum()),
        "center_containment": float(inside.mean()),
        "tail_fraction": tail_fraction,
        "orientation_source": "prior geometry; orientation not silently refitted",
        "size_semantics": "robust observed Gaussian-center envelope",
        "physical_hidden_extent_known": False,
        "minimum_size_padding_applied": False,
        "extent_stability": {
            "probe_tail_fraction": probe_tail,
            "probe_dimensions_m": probe_dimensions.tolist(),
            "sensitivity_m": sensitivity.tolist(),
            "relative_sensitivity": relative.tolist(),
            "sensitive_axes": np.flatnonzero(
                (relative >= 0.20) & (sensitivity >= 0.01)
            ).tolist(),
            "interpretation": "tail-sensitivity diagnostic, not a physical confidence interval",
            "physical_size_validated": False,
        },
    }


# One policy for every object; these are proposal guards, not quality scores.
NATIVE_YAW_POLICY = {
    "angular_step_degrees": 1.0,
    "probe_tail_fraction": 0.025,
    "minimum_area_gain": 0.10,
    "maximum_probe_yaw_change_degrees": 5.0,
    "maximum_containment_loss": 0.01,
    "minimum_points": 32,
    "required_up_alignment": 0.999999,
}


def propose_native_yaw(
    points, weights, prior_rotation, world_up, *, tail_fraction=0.005
):
    """Propose a final observed envelope without changing native membership.

    Search rotation around the existing vertical axis. Require a meaningful
    horizontal-area reduction, agreement when trimming more tail weight, and
    preserved weighted containment. Tilted priors retain their orientation.
    This does not infer hidden geometry or the physical heading of an object.
    Call after membership decisions, never from intermediate selection gates.
    """
    policy = NATIVE_YAW_POLICY
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    rotation = np.asarray(prior_rotation, dtype=np.float64)
    up = np.asarray(world_up, dtype=np.float64)
    baseline = fit_native_obb(points, weights, rotation, tail_fraction=tail_fraction)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError("finite nonzero world-up vector required")
    up = up / np.linalg.norm(up)
    axis = int(np.argmax(np.abs(up @ rotation)))
    audit = dict(accepted=False, baseline=baseline, candidate=None, up_axis=axis)
    if np.count_nonzero(weights > 0) < policy["minimum_points"]:
        return dict(audit, reason="insufficient_surface")
    if abs(up @ rotation[:, axis]) < policy["required_up_alignment"]:
        return dict(audit, reason="prior_not_gravity_aligned")
    plane = [k for k in range(3) if k != axis]
    origin = np.average(points, weights=weights, axis=0)
    local = (points - origin) @ rotation
    x, y = local[:, plane[0]], local[:, plane[1]]
    angles = np.arange(0.0, 90.0, policy["angular_step_degrees"])
    tails = [tail_fraction, max(tail_fraction, policy["probe_tail_fraction"])]
    areas = np.empty((2, len(angles)))
    for j, angle in enumerate(angles):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        ranges = []
        for values in (c * x + s * y, -s * x + c * y):
            q = weighted_quantile(
                values, weights, [tails[0], 1 - tails[0], tails[1], 1 - tails[1]]
            )
            ranges.append([q[1] - q[0], q[3] - q[2]])
        areas[:, j] = np.prod(ranges, axis=0)
    best = np.argmin(areas, axis=1)
    angle, probe = float(angles[best[0]]), float(angles[best[1]])
    old, new = float(areas[0, 0]), float(areas[0, best[0]])
    gain = 1 - new / max(old, np.finfo(float).tiny)
    distance = abs((angle - probe + 45.0) % 90.0 - 45.0)
    transform = np.eye(3)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    transform[np.ix_(plane, plane)] = [[c, -s], [s, c]]
    candidate = fit_native_obb(
        points, weights, rotation @ transform, tail_fraction=tail_fraction
    )
    candidate["orientation_source"] = (
        "final gravity-constrained weighted native surface yaw"
    )
    loss = (
        baseline["weighted_center_containment"]
        - candidate["weighted_center_containment"]
    )
    audit.update(
        candidate=candidate,
        yaw_change_degrees=abs((angle + 45.0) % 90.0 - 45.0),
        rotation_angle_degrees=angle,
        probe_angle_degrees=probe,
        probe_yaw_change_degrees=distance,
        area_gain=gain,
        containment_loss=loss,
    )
    if gain < policy["minimum_area_gain"]:
        return dict(audit, reason="insufficient_geometric_gain")
    if distance > policy["maximum_probe_yaw_change_degrees"]:
        return dict(audit, reason="unstable_tail_orientation")
    if loss > policy["maximum_containment_loss"]:
        return dict(audit, reason="lost_weighted_surface_containment")
    return dict(audit, accepted=True, reason="stable_observed_envelope")
