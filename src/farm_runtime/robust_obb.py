"""NumPy-only OBB fitting shared by registration and native lifting."""

import math

import numpy as np
from scripts.geometry.farm_geometry_axes import horizontal_plane_basis, normalize_up_vector


def _matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a deterministic unit quaternion."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray([0.25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale])
    else:
        axis = int(np.argmax(np.diag(m)))
        if axis == 0:
            scale = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1.0e-12)) * 2.0
            quat = np.asarray([(m[2, 1] - m[1, 2]) / scale, 0.25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale])
        elif axis == 1:
            scale = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1.0e-12)) * 2.0
            quat = np.asarray([(m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, 0.25 * scale, (m[1, 2] + m[2, 1]) / scale])
        else:
            scale = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1.0e-12)) * 2.0
            quat = np.asarray([(m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, 0.25 * scale])
    quat /= max(float(np.linalg.norm(quat)), 1.0e-12)
    if quat[0] < 0.0:
        quat *= -1.0
    return quat.astype(np.float32)


def _fit_robust_obb(
    points: np.ndarray,
    quantile: float,
    *,
    orientation_mode: str,
    up_axis_index: int = 1,
    up_vector: object | None = None,
) -> dict:
    """Fit a deterministic robust OBB with either free 3D or gravity-yaw orientation."""
    origin = np.median(points, axis=0).astype(np.float64)
    centered = points.astype(np.float64) - origin
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    if up_vector is None:
        up = np.zeros((3,), dtype=np.float64)
        up[int(up_axis_index)] = 1.0
    else:
        up = normalize_up_vector(up_vector)
    if orientation_mode == "gravity_yaw":
        plane_basis = horizontal_plane_basis(up)
        plane_points = centered @ plane_basis
        plane_covariance = plane_points.T @ plane_points / max(plane_points.shape[0] - 1, 1)
        plane_eigenvalues, plane_eigenvectors = np.linalg.eigh(plane_covariance)
        plane_order = np.argsort(plane_eigenvalues)[::-1]
        plane_eigenvalues = plane_eigenvalues[plane_order]
        yaw_vector = plane_eigenvectors[:, plane_order[0]]
        horizontal_major = plane_basis @ yaw_vector
        major = int(np.argmax(np.abs(horizontal_major)))
        if horizontal_major[major] < 0.0:
            horizontal_major *= -1.0
        horizontal_major /= max(float(np.linalg.norm(horizontal_major)), 1.0e-12)
        horizontal_minor = np.cross(up, horizontal_major)
        horizontal_minor /= max(float(np.linalg.norm(horizontal_minor)), 1.0e-12)
        # Local dimensions are length × width × height.  The third OBB axis is
        # exactly the scene gravity axis, so every face is parallel or normal
        # to the floor while yaw remains data-driven.
        basis = np.column_stack((horizontal_major, horizontal_minor, up))
        if np.linalg.det(basis) < 0.0:
            basis[:, 1] *= -1.0
        eigenvalues = np.diag(basis.T @ covariance @ basis)
        orientation_confidence = float(
            np.clip(
                (plane_eigenvalues[0] - plane_eigenvalues[1])
                / max(float(plane_eigenvalues[0]), 1.0e-12),
                0.0,
                1.0,
            )
        )
    else:
        eigenvalues, basis = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, basis = eigenvalues[order], basis[:, order]
        for column in range(3):
            major = int(np.argmax(np.abs(basis[:, column])))
            if basis[major, column] < 0.0:
                basis[:, column] *= -1.0
        if np.linalg.det(basis) < 0.0:
            basis[:, 2] *= -1.0
        long_gap = float((eigenvalues[0] - eigenvalues[1]) / max(eigenvalues[0], 1.0e-12))
        plane_gap = float((eigenvalues[1] - eigenvalues[2]) / max(eigenvalues[1], 1.0e-12))
        orientation_confidence = float(np.clip(min(long_gap, plane_gap), 0.0, 1.0))
    local = centered @ basis
    q = float(np.clip(quantile, 0.0, 0.20))
    lo, hi = np.quantile(local, [q, 1.0 - q], axis=0)
    dimensions = np.maximum(hi - lo, 0.08)
    padding = np.maximum(0.025, dimensions * 0.025)
    dimensions = dimensions + 2.0 * padding
    local_center = 0.5 * (lo + hi)
    center = origin + basis @ local_center
    signs = np.asarray([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=np.float64)
    corners = center + (signs * (0.5 * dimensions)) @ basis.T
    vertical_alignment = float(np.max(np.abs(basis.T @ up)))
    gravity_tilt_degrees = float(np.degrees(np.arccos(np.clip(vertical_alignment, 0.0, 1.0))))
    return {
        "center": center.astype(np.float32),
        "dimensions": dimensions.astype(np.float32),
        "rotation_matrix": basis.astype(np.float32),
        "wxyz": _matrix_to_wxyz(basis),
        "corners": corners.astype(np.float32),
        "orientation_confidence": orientation_confidence,
        "orientation_mode": orientation_mode,
        "up_axis_index": int(up_axis_index),
        "up_vector": up.astype(np.float32),
        "gravity_alignment": vertical_alignment,
        "gravity_tilt_degrees": gravity_tilt_degrees,
        "eigenvalues": eigenvalues.astype(np.float32),
    }
