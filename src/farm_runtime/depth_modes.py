"""Foreground selection in camera Z, independent of world units."""

import numpy as np


def foreground_samples(z):
    """Keep the first substantial connected interval in relative depth.

    Work on equal-mass bins so a few mixed-depth edge pixels cannot bridge
    two well-separated surfaces. A continuous slope has no intervening gap.
    For sparse or inconclusive evidence keep the original support.
    """
    if len(z) < 20:
        return np.ones(len(z), bool)
    order = np.argsort(z, kind="stable")
    values = z[order]
    step = max(1, len(z) // 100)
    gaps = np.flatnonzero(values[step:] > 1.12 * values[:-step])
    if len(gaps):
        starts = np.r_[0, np.flatnonzero(np.diff(gaps) > step) + 1]
        ends = np.r_[starts[1:] - 1, len(gaps) - 1]
        cuts = []
        for start, end in zip(gaps[starts], gaps[ends] + step):
            window = values[start:end + 1]
            cuts.append(start + 1 + np.argmax(window[1:] / window[:-1]))
        lo = [0, *cuts]
        hi = [*cuts, len(z)]
        for a, b in zip(lo, hi):
            if b - a >= 0.15 * len(z):
                return (z >= values[a]) & (z <= values[b - 1])
    return np.ones(len(z), bool)
