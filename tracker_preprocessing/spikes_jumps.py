"""Layer 1, steps 1-2: single-frame spikes, impossible jumps, and the split into tracklets.

A *tracklet* is one continuous stretch of one slot in which the motion is physically plausible.
A slot ends a tracklet when it goes absent, when it jumps further than a player can move in one
frame (the slot has started following someone else), or at a period boundary.
"""

import numpy as np

from . import config


def jump_threshold(max_speed=config.MAX_PLAYER_SPEED, noise=config.POSITION_NOISE,
                   fps=config.FPS):
    """Largest believable displacement between two consecutive frames, metres."""
    return max_speed / fps + noise


def step_distance(X, Y):
    """(N, S) distance moved since the previous frame; NaN on frame 0 or where either is absent."""
    d = np.full(X.shape, np.nan, dtype=np.float32)
    d[1:] = np.hypot(X[1:] - X[:-1], Y[1:] - Y[:-1])
    return d


def implied_speed(X, Y, fps=config.FPS):
    """(N, S) speed implied by consecutive positions, m/s."""
    return step_distance(X, Y) * np.float32(fps)


def detect_spikes(X, Y, max_frames=config.SPIKE_MAX_FRAMES, max_speed=config.MAX_PLAYER_SPEED,
                  noise=config.POSITION_NOISE, fps=config.FPS):
    """(N, S) bool: points that jump away and come straight back within max_frames.

    A segment t..t+L-1 is a spike when the step into it and the step out of it are both
    impossible, but the positions just before and just after are consistent with each other.
    That is detector noise, not an identity change, so the points are dropped and later
    re-interpolated rather than splitting the tracklet.
    """
    n = X.shape[0]
    thr = jump_threshold(max_speed, noise, fps)
    d = step_distance(X, Y)
    spike = np.zeros(X.shape, dtype=bool)
    for length in range(1, max_frames + 1):
        if n < length + 2:
            break
        # t runs over 1 .. n-length-1; before = t-1, after = t+length
        jump_in = d[1:n - length] > thr
        jump_out = d[1 + length:n] > thr
        bridge = np.hypot(X[length + 1:n] - X[0:n - length - 1],
                          Y[length + 1:n] - Y[0:n - length - 1])
        consistent = bridge <= max_speed * (length + 1) / fps + noise
        hit = jump_in & jump_out & consistent
        for k in range(length):
            spike[1 + k:n - length + k] |= hit
    return spike


def remove_spikes(X, Y, spike_mask):
    """Copies of X, Y with spike points set to NaN. The raw arrays are untouched."""
    Xc, Yc = X.copy(), Y.copy()
    Xc[spike_mask] = np.nan
    Yc[spike_mask] = np.nan
    return Xc, Yc


def detect_jumps(X, Y, max_speed=config.MAX_PLAYER_SPEED, noise=config.POSITION_NOISE,
                 fps=config.FPS):
    """(N, S) bool: True on the frame where a slot lands after an impossible one-frame step."""
    return step_distance(X, Y) > jump_threshold(max_speed, noise, fps)


def detect_glides(jump_mask):
    """(N, S) bool: cells in the middle of a run of consecutive impossible steps.

    Measured on this match, the tracker never teleports a slot in one frame: every impossible
    step belongs to a run of 3-52 of them. The slot *slides* at 20-40 m/s from one place (usually
    one person) to another. For a run of jump flags on frames t..t+k, frames t..t+k-1 are the
    slide itself -- positions nobody occupied -- and t+k is where the slot lands. The slide cells
    are returned so they can be masked; an isolated jump (k = 1) has no slide cells.
    """
    glide = jump_mask.copy()
    glide[:-1] &= jump_mask[1:]       # keep a jump frame only if the next frame is a jump too
    glide[-1] = False
    return glide


def split_tracklets(X, period_id, jump_mask):
    """(N, S) int32 tracklet ids, -1 where absent.

    A new tracklet starts wherever a slot becomes present, jumps, or crosses a period boundary.
    Ids are unique across slots, numbered slot by slot in time order.
    """
    present = ~np.isnan(X)
    prev_present = np.zeros_like(present)
    prev_present[1:] = present[:-1]
    period_change = np.zeros(X.shape[0], dtype=bool)
    period_change[1:] = period_id[1:] != period_id[:-1]

    starts = present & (~prev_present | jump_mask | period_change[:, None])
    per_slot = starts.sum(axis=0)
    offset = np.concatenate(([0], np.cumsum(per_slot)[:-1]))
    tid = np.cumsum(starts, axis=0, dtype=np.int32) - 1 + offset[None, :].astype(np.int32)
    tid[~present] = -1
    return tid
