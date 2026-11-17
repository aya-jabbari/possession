"""Small array helpers shared by the steps."""

import numpy as np


def runs_of_true(mask):
    """(starts, ends) of the runs of True in a 1-D bool array; ends are inclusive."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    change = np.diff(padded.astype(np.int8))
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1


def compact_ids(ids):
    """Renumber non-negative ids to 0..k-1 keeping their order; -1 stays -1. Returns (new, k)."""
    out = np.full(ids.shape, -1, dtype=np.int32)
    valid = ids >= 0
    uniq, inverse = np.unique(ids[valid], return_inverse=True)
    out[valid] = inverse
    return out, len(uniq)


def smoothed_velocity(X, Y, fps, half=2):
    """Central-difference velocity over +/- half frames, m/s. NaN where either end is missing.

    Used internally by the duplicate test only; the delivered _s channel is left untouched.
    """
    vx = np.full(X.shape, np.nan, dtype=np.float32)
    vy = np.full(X.shape, np.nan, dtype=np.float32)
    scale = np.float32(fps / (2.0 * half))
    vx[half:-half] = (X[2 * half:] - X[:-2 * half]) * scale
    vy[half:-half] = (Y[2 * half:] - Y[:-2 * half]) * scale
    return vx, vy
