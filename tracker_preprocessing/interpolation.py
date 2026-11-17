"""Layer 1, step 3: fill short gaps inside one slot, but only when the gap is not a swap.

A gap is a run of NaN in one slot with data on both sides. It is filled linearly when it is short
(MAX_INTERP_GAP frames), stays inside one period, and the positions on either side are reachable
from each other at player speed. Otherwise the slot probably re-acquired a different person, and
the gap is left NaN for the stitching step to judge.

Filled frames are flagged, and the tracklets on both sides of a filled gap are merged into one.
"""

import numpy as np

from . import config
from .utils import compact_ids, runs_of_true


def find_gaps(X, max_gap=None):
    """List of (slot, first_nan, last_nan) for NaN runs bounded by data on both sides."""
    n, n_slots = X.shape
    present = ~np.isnan(X)
    out = []
    for s in range(n_slots):
        gs, ge = runs_of_true(~present[:, s])
        keep = (gs > 0) & (ge < n - 1)
        if max_gap is not None:
            keep &= (ge - gs + 1) <= max_gap
        out.extend((s, int(a), int(b)) for a, b in zip(gs[keep], ge[keep]))
    return out


def gap_is_plausible(X, Y, slot, first, last, period_id, max_speed=config.MAX_PLAYER_SPEED,
                     noise=config.POSITION_NOISE, fps=config.FPS):
    """True when the frames either side of the gap are reachable at player speed, same period."""
    before, after = first - 1, last + 1
    if period_id[before] != period_id[after]:
        return False
    dist = np.hypot(X[after, slot] - X[before, slot], Y[after, slot] - Y[before, slot])
    return bool(dist <= max_speed * (after - before) / fps + noise)


def interpolate_short_gaps(X, Y, tid, period_id, max_gap=config.MAX_INTERP_GAP,
                           max_speed=config.MAX_PLAYER_SPEED, noise=config.POSITION_NOISE,
                           fps=config.FPS):
    """(Xi, Yi, interp_flag, tid_new, n_filled_gaps).

    Xi, Yi: copies with plausible short gaps filled linearly. interp_flag: (N, S) bool.
    tid_new: tracklet ids with the two sides of each filled gap merged, renumbered 0..k-1.
    """
    Xi, Yi = X.copy(), Y.copy()
    flag = np.zeros(X.shape, dtype=bool)
    tid = tid.copy()
    merges = []  # (later_tid, earlier_tid)

    for s, first, last in find_gaps(X, max_gap):
        if not gap_is_plausible(X, Y, s, first, last, period_id, max_speed, noise, fps):
            continue
        before, after = first - 1, last + 1
        frac = (np.arange(first, last + 1) - before) / float(after - before)
        Xi[first:last + 1, s] = X[before, s] + frac * (X[after, s] - X[before, s])
        Yi[first:last + 1, s] = Y[before, s] + frac * (Y[after, s] - Y[before, s])
        flag[first:last + 1, s] = True
        merges.append((tid[after, s], tid[before, s]))
        tid[first:last + 1, s] = tid[before, s]

    # Resolve chains a <- b <- c: process by increasing later id so every earlier id is final.
    parent = np.arange(tid.max() + 1, dtype=np.int32)
    for later, earlier in sorted(merges):
        parent[later] = parent[earlier]
    valid = tid >= 0
    tid[valid] = parent[tid[valid]]
    tid, _ = compact_ids(tid)
    return Xi, Yi, flag, tid, len(merges)
