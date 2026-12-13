"""Conservative depth bounds for contributor evidence, on the render device.

An alpha footprint can cross a segmentation boundary. Background at a deeper
surface must not veto an entirely nearer Gaussian; conversely a Gaussian behind
every positive pixel must not acquire the foreground label. Bounds include all
raster tiles intersected by the projected ellipse, plus a guard tile. They never
expand a segmentation mask or create support. Mixed/unknown bounds abstain.
"""

from __future__ import annotations


def view_depth_standard_deviation(scales, quaternions, optical_axis, meters_per_scene_unit):
    """sqrt(v.T @ covariance @ v), using gsplat's wxyz rotation convention.

    A long tangent axis does not create depth uncertainty for a flat splat.
    Scales are source units; the returned depth standard deviation is metric.
    This is the marginal 3D covariance, not the projected screen-space radius.
    """
    import torch
    if (scales.ndim != 2 or scales.shape[1] != 3
            or quaternions.shape != (len(scales), 4) or optical_axis.shape != (3,)):
        raise ValueError('aligned Nx3 scales, Nx4 wxyz quaternions and optical axis required')
    q = torch.nn.functional.normalize(quaternions, dim=-1)
    vector = optical_axis.expand_as(scales)
    cross = torch.linalg.cross(q[:, 1:], vector, dim=-1)
    local = vector - 2 * q[:, :1] * cross + 2 * torch.linalg.cross(q[:, 1:], cross, dim=-1)
    return torch.linalg.vector_norm(local * scales, dim=-1) * meters_per_scene_unit


def centre_depth_gate(points_m, radius_m, pose, intrinsic, depth, policy):
    """The native CPU gate on the tensor's device, retaining float64 projection.

    Pixel centres, floor sampling, float32 depth tolerance and the surface versus
    not-behind comparison deliberately match the original operator.
    """
    import torch
    device = depth.device
    points = torch.as_tensor(points_m, dtype=torch.float64, device=device)
    radius = torch.as_tensor(radius_m, dtype=torch.float32, device=device)
    pose = torch.as_tensor(pose, dtype=torch.float64, device=device)
    intrinsic = torch.as_tensor(intrinsic, dtype=torch.float64, device=device)
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    safe = z.clamp(min=1e-8)
    x = torch.floor(intrinsic[0, 0] * camera[:, 0] / safe + intrinsic[0, 2]).long()
    y = torch.floor(intrinsic[1, 1] * camera[:, 1] / safe + intrinsic[1, 2]).long()
    height, width = depth.shape
    inside = ((z > float(policy['depth_absolute_tolerance_m']))
              & (x >= 0) & (x < width) & (y >= 0) & (y < height))
    reference = depth[y.clamp(0, height - 1), x.clamp(0, width - 1)]
    tolerance = torch.maximum(float(policy['depth_absolute_tolerance_m'])
        + float(policy['depth_relative_tolerance']) * reference,
        float(policy['radius_tolerance_multiplier']) * radius)
    residual = z - reference
    compatible = residual <= tolerance if policy.get('depth_gate_policy', 'surface') == 'not_behind' else residual.abs() <= tolerance
    return (inside & torch.isfinite(reference)
            & (reference >= float(policy['depth_absolute_tolerance_m'])) & compatible)


def footprint_depth_gates(projection, indices, radius_m, depth, positive, negative,
                          policy, meters_per_scene_unit, *, tile_size=16):
    """Return aligned (positive_keep, negative_keep), without changing VJP mass.

    Only a proof that *all* weighted pixels in a conservative footprint lie on
    the incompatible side can remove a vote. Expected rendered depths are input
    evidence, not ground truth or a metric-scale calibration.
    """
    import torch
    import torch.nn.functional as functional

    device = projection['means2d'].device
    ids = torch.as_tensor(indices, dtype=torch.long, device=device)
    radius = torch.as_tensor(radius_m, dtype=torch.float32, device=device)
    reference = (depth.to(dtype=torch.float32, device=device) if torch.is_tensor(depth)
                 else torch.tensor(depth, dtype=torch.float32, device=device))
    pos = torch.as_tensor(positive, device=device) > 0
    neg = torch.as_tensor(negative, device=device) > 0
    if reference.ndim != 2 or pos.shape != reference.shape or neg.shape != reference.shape:
        raise ValueError('depth and evidence weights must share one pixel grid')
    if radius.shape != ids.shape or tile_size < 1:
        raise ValueError('row-aligned radii and a positive raster tile size required')
    keep_p = torch.ones_like(ids, dtype=torch.bool)
    keep_n = torch.ones_like(keep_p)
    # Several objects share this one packed projection within a render batch.
    # Reuse its lookup order; never repeat a full-scene sort per object.
    if '_sorted_rows' not in projection:
        projection['_sorted_rows'] = torch.sort(projection['gaussian_ids'].long())
    projected_ids, order = projection['_sorted_rows']
    if not len(ids) or not len(projected_ids):
        return keep_p, keep_n
    location = torch.searchsorted(projected_ids, ids)
    found = location < len(projected_ids)
    found &= projected_ids[location.clamp(max=len(projected_ids) - 1)] == ids
    selected = torch.where(found)[0]
    projected = order[location[found]]
    means = projection['means2d'][projected].float()
    radii = projection['radii'][projected]
    if radii.ndim == 1:
        radii = radii[:, None].expand(-1, 2)
    z = projection['depths'][projected].float() * meters_per_scene_unit
    height, width = reference.shape
    # gsplat rasterizes intersected tiles. Round outward and include one extra
    # tile on each side so float/int boundary conventions cannot narrow support.
    lower = (torch.floor((means - radii) / tile_size) - 1) * tile_size
    upper = (torch.ceil((means + radii) / tile_size) + 1) * tile_size
    lower = lower.long().clamp(min=0)
    upper = upper.long()
    lower[:, 0].clamp_(max=width - 1)
    lower[:, 1].clamp_(max=height - 1)
    upper[:, 0].clamp_(min=1, max=width)
    upper[:, 1].clamp_(min=1, max=height)
    extent = (upper - lower).amax(dim=1).clamp(min=1)
    levels = torch.ceil(torch.log2(extent.float())).long()
    # A dyadic square containing the complete rectangle. Extra pixels make a
    # decision more conservative. Padding has no evidence, so it cannot vote.
    valid = torch.isfinite(reference) & (reference > 0)
    inf = float('inf')
    bounds = torch.stack((torch.where(neg & valid, reference, inf),
                          torch.where(neg & valid, reference, -inf),
                          torch.where(pos & valid, reference, -inf)))
    max_level = int(levels.max().item()) if len(levels) else -1
    for level in range(max_level + 1):
        chosen = torch.where(levels == level)[0]
        if len(chosen):
            x, y = lower[chosen].unbind(dim=1)
            minimum_n, maximum_n, maximum_p = bounds[:, y, x]
            r = float(policy['radius_tolerance_multiplier']) * radius[selected[chosen]]
            absolute = float(policy['depth_absolute_tolerance_m'])
            relative = float(policy['depth_relative_tolerance'])
            tolerance_n = torch.maximum(absolute + relative * maximum_n, r)
            tolerance_p = torch.maximum(absolute + relative * maximum_p, r)
            finite_z = torch.isfinite(z[chosen])
            veto_n = (finite_z & torch.isfinite(minimum_n) & torch.isfinite(maximum_n)
                      & (z[chosen] + tolerance_n < minimum_n))
            veto_p = (finite_z & torch.isfinite(maximum_p)
                      & (z[chosen] > maximum_p + tolerance_p))
            keep_n[selected[chosen]] = ~veto_n
            keep_p[selected[chosen]] = ~veto_p
        if level == max_level:
            break
        shift = 1 << level
        parts = []
        for channel, fill in zip(bounds, (inf, -inf, -inf)):
            padded = functional.pad(channel, (0, shift, 0, shift), value=fill)
            stack = torch.stack((padded[:height, :width], padded[shift:shift + height, :width],
                                 padded[:height, shift:shift + width],
                                 padded[shift:shift + height, shift:shift + width]))
            parts.append(stack.amin(0) if fill > 0 else stack.amax(0))
        bounds = torch.stack(parts)
    return keep_p, keep_n
