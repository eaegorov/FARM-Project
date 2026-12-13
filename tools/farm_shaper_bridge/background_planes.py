"""Conservative growth veto from repeatedly observed background planes.

A convex foreground envelope can contain a wall visible through a mistakenly
filled mask hole. Planes use original Gaussian centres with strong contributor
evidence outside all BUILD masks. Expected-depth backprojections can mix two
surfaces and must not establish a background plane. A plane can veto growth,
never assign rows or declare an object's physical relation to the background.
"""
import numpy as np


def sample_original_rows(indices, *, budget=2048, seed=20260819):
    """Choose bounded background samples by row identity, not pool position.

    Removing one unsampled row must not replace unrelated plane witnesses.
    SplitMix64 is a fixed bijective priority on uint64 row IDs; it neither
    reads coordinates nor changes the foreground/background eligibility rule.
    Return source order so the downstream plane fit is also reproducible.
    """
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or type(budget) is not int or budget < 1
            or type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError('nonnegative original-row vector, positive budget and uint64 seed required')
    if len(indices) <= budget:
        return np.sort(indices)
    priority = indices.astype(np.uint64) ^ np.uint64(seed)
    priority = priority + np.uint64(0x9E3779B97F4A7C15)
    priority = (priority ^ (priority >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    priority = (priority ^ (priority >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    priority ^= priority >> np.uint64(31)
    selected = np.argpartition(priority, budget - 1)[:budget]
    return np.sort(indices[selected])


def observed_planes(points, uncertainty, *, seed=20260819, budget=2048):
    points = np.asarray(points, np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not np.isfinite(uncertainty) or uncertainty <= 0):
        raise ValueError("finite background points and positive geometric uncertainty required")
    if len(points) > budget:
        points = points[np.linspace(0, len(points) - 1, budget, dtype=int)]
    minimum = max(32, int(np.ceil(.1 * len(points))))
    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(3):
        if len(points) < minimum:
            break
        best = np.zeros(len(points), bool)
        for _ in range(64):
            triangle = points[rng.choice(len(points), 3, replace=False)]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = np.linalg.norm(normal)
            if length <= np.finfo(float).eps:
                continue
            normal /= length
            keep = np.abs((points - triangle[0]) @ normal) <= uncertainty
            if keep.sum() > best.sum():
                best = keep
        if best.sum() < minimum:
            break
        numerical = 8 * np.finfo(np.float32).eps * max(np.max(np.abs(points)), np.finfo(float).tiny)
        # A broad RANSAC slab can mix a wall with a floor or partially
        # transmitting foreground. Refit only a resolved robust surface; do
        # not extrapolate the first least-squares compromise into the object.
        for _ in range(5):
            inliers = points[best]
            centre = inliers.mean(0)
            _, singular, axes = np.linalg.svd(inliers - centre, full_matrices=False)
            normal = axes[-1]
            offset = -float(np.median(inliers @ normal))
            residual = np.abs(points @ normal + offset)
            robust = max(float(3 * np.median(residual[best])), numerical)
            refined = residual <= min(uncertainty, robust)
            if refined.sum() < minimum or np.array_equal(refined, best):
                break
            best = refined
        # A line/noisy clump cannot establish a plane. Resolve two tangent
        # directions beyond the same three-sigma Gaussian support scale.
        if singular[1] / np.sqrt(len(inliers)) <= uncertainty:
            break
        if refined.sum() < minimum:
            break
        # Fitting uses Gaussian support as a broad search bound. A growth
        # veto requires coplanarity at the *measured plane's* residual scale;
        # mere overlap of a foreground footprint with a floor is insufficient.
        offset = -float(np.median(points[refined] @ normal))
        measured = np.abs(points[refined] @ normal + offset)
        plane_uncertainty = min(uncertainty, max(float(3 * np.median(measured)), numerical))
        planes.append(np.r_[normal, offset, plane_uncertainty])
        points = points[~refined]
    return np.asarray(planes, np.float64).reshape(-1, 5)


def background_plane_veto(points, per_view_planes, timestamps, uncertainty):
    """Only two independent physical captures can veto a candidate's growth."""
    points = np.asarray(points, np.float64)
    if len(per_view_planes) != len(timestamps):
        raise ValueError("aligned background views and capture identities required")
    per_capture = {}
    for planes, timestamp in zip(per_view_planes, timestamps):
        planes = np.asarray(planes, np.float64).reshape(-1, 5)
        near = np.zeros(len(points), bool)
        if len(planes):
            near = np.any(np.abs(points @ planes[:, :3].T + planes[:, 3])
                          <= np.minimum(uncertainty, planes[:, 4]), axis=1)
        per_capture.setdefault(str(timestamp), np.zeros(len(points), bool))[:] |= near
    votes = np.sum(list(per_capture.values()), axis=0) if per_capture else np.zeros(len(points), int)
    return votes >= 2


def source_background_centres(gaussians, run, frame, known, all_raw, config):
    """Bounded original-row samples; no private opacity or post-cut labels.

    The guard band abstains. At least 85% of the original visible contribution
    must land in known background, so a tiny tail outside a mask cannot turn a
    foreground Gaussian into a plane sample. Masks from other objects protect
    their surfaces as well. This evidence is not final background ownership.
    """
    import torch
    from farm_runtime.binary_morphology import binary_dilation4
    from tools.farm_shaper_bridge import gaussian_lift as lift

    known, all_raw = np.asarray(known, bool), np.asarray(all_raw, bool)
    if known.shape != all_raw.shape or known.shape != frame.depth_size:
        raise ValueError('aligned original visibility and BUILD masks required')
    guard = int(config['mask'].get('negative_guard_pixels', 0))
    protected = binary_dilation4(all_raw, guard) if guard else all_raw
    weights = np.stack((known & all_raw, known & ~protected, known), axis=-1).astype(np.float32)
    normalizer = (config['render']['evidence_reference_long_side'] / max(known.shape)) ** 2
    weights *= normalizer
    gradient, alpha, _ = lift.contributor_vjp(gaussians, run, frame, weights,
        config['render']['invariant_tolerance'],
        backend=config['render'].get('contributor_backend', 'autograd'))
    negative, visible = gradient[:, 1], gradient[:, 2]
    eligible = ((negative >= config['build']['minimum_negative_weight'])
                & (negative >= .85 * visible)
                & (gaussians.opacities >= config['candidate']['minimum_opacity'])
                & (torch.as_tensor(gaussians.radius_m, device=gradient.device)
                   <= config['candidate']['maximum_radius_m']))
    ids = torch.where(eligible)[0].cpu().numpy()
    count = len(ids)
    ids = sample_original_rows(ids, seed=int(config.get('seed', 20260819)))
    centres = gaussians.means_m[ids].copy()
    del gradient, alpha
    return centres, count
