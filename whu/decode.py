"""Decode two neural pointer directions into vertex-disjoint time-ordered paths."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def paths(forward, backward, time, reciprocal=False):
    """Assign at most one predecessor and one successor per observation.

    Starting all paths as singletons, adding j -> i replaces i's NEW and j's
    END logits. Strict time order excludes cycles and equal-frame collisions.
    """
    n = len(time)
    if not n:
        return np.empty(0, dtype=int)
    if any(
        p.shape != (n, n) or not np.isfinite(p).all() or np.any(p < 0)
        for p in (forward, backward)
    ):
        raise ValueError("Invalid probability matrix")
    f, b = (np.log(np.maximum(p.astype(float), 1e-30)) for p in (forward, backward))
    gain = (f - f.diagonal()[:, None]) + (b - b.diagonal()[:, None]).T
    if reciprocal:
        # Both directions must prefer this edge over terminating the track.
        gain[(f <= f.diagonal()[:, None]) | (b <= b.diagonal()[:, None]).T] = -np.inf
    gain[time[:, None] <= time[None, :]] = -np.inf
    i, j = linear_sum_assignment(np.c_[gain, np.zeros((n, n))], maximize=True)
    parent = np.arange(n)
    use = j < n
    parent[i[use]] = j[use]
    ids = np.arange(n) + 1
    for k in np.argsort(time):
        ids[k] = ids[parent[k]]
    return ids
