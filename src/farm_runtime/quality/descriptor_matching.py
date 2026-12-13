"""Exact mutual SIFT matching with a bounded optional CUDA distance backend."""
import cv2
import numpy as np


def _cpu_matches(a, b):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(a, b, k=2)
    reverse = matcher.knnMatch(b, a, k=2)
    backward = {m.queryIdx: m.trainIdx for pair in reverse if len(pair) == 2
                for m, n in [pair] if m.distance < .75 * n.distance}
    return [m for pair in forward if len(pair) == 2 for m, n in [pair]
            if m.distance < .75 * n.distance and backward.get(m.trainIdx) == m.queryIdx]


def mutual_descriptor_matches(a, b, *, use_cuda=False):
    """Preserve the original float32-distance reciprocal Lowe test exactly.

    SIFT's bounded integer histograms admit exact FP32 arithmetic: even the
    largest intermediate, 2*128*255**2, is below2**24. One distance matrix can
    serve both directions. Keep its allocation bounded to144MB; unsupported
    descriptors, precision settings and unavailable CUDA use the old matcher.
    Squared Lowe comparisons would change rounding at the strict .75 boundary,
    so selected distances use the same float32 square root before double tests.
    """
    if min(len(a), len(b)) < 2:
        return []
    if not use_cuda:
        return _cpu_matches(a, b)
    import torch
    eligible = (torch.cuda.is_available()
        and a.dtype == b.dtype == np.float32 and a.ndim == b.ndim == 2
        and a.shape[1] == b.shape[1] == 128 and max(len(a), len(b)) <= 6000
        and np.isfinite(a).all() and np.isfinite(b).all()
        and a.min() >= 0 and b.min() >= 0 and a.max() <= 255 and b.max() <= 255
        and np.array_equal(a, np.rint(a)) and np.array_equal(b, np.rint(b))
        and torch.get_float32_matmul_precision() in ('highest', 'high'))
    if not eligible:
        return _cpu_matches(a, b)
    with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
        x = torch.as_tensor(np.ascontiguousarray(a), device='cuda')
        y = torch.as_tensor(np.ascontiguousarray(b), device='cuda')
        squared = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * (x @ y.T)
        if not bool((squared >= 0).all()):
            # Never repair unexpected arithmetic by clamping a changed metric.
            return _cpu_matches(a, b)
        first, fi = squared.min(1)
        ri = torch.arange(len(a), device='cuda')
        saved = squared[ri, fi].clone()
        squared[ri, fi] = float('inf')
        second, _ = squared.min(1)
        squared[ri, fi] = saved
        back, bi = squared.min(0)
        ci = torch.arange(len(b), device='cuda')
        saved = squared[bi, ci].clone()
        squared[bi, ci] = float('inf')
        back2, _ = squared.min(0)
        # Convert only the nearest distances/indices, not the full matrix.
        forward = np.sqrt(torch.stack([first, second], 1).cpu().numpy()).astype(np.float64)
        reverse = np.sqrt(torch.stack([back, back2], 1).cpu().numpy()).astype(np.float64)
        fi, bi = fi.cpu().numpy(), bi.cpu().numpy()
    keep = ((forward[:, 0] < .75 * forward[:, 1])
            & (reverse[fi, 0] < .75 * reverse[fi, 1])
            & (bi[fi] == np.arange(len(a))))
    return [cv2.DMatch(int(i), int(fi[i]), float(forward[i, 0])) for i in np.flatnonzero(keep)]
