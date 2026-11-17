"""Layer 2, step 6: flag slots that track the same person. Nothing is deleted.

Two slots closer than DUP_MAX_DIST in a frame are a candidate pair. Consecutive candidate frames
of one pair form a *run*, and each run is scored:

    true duplicate (one person, two slots)      two real players close together (a duel)
    distance tiny and steady                    distance varies
    velocities nearly identical                 they accelerate / turn at different moments
    lasts a long time                           lasts a few seconds
    one slot appears right on top of the other  they converge from different places

score = length_term * (0.45 * distance_term + 0.35 * velocity_term + 0.20 * onset_term)

When both slots are near-stationary the velocity term is set to 0: two players standing still
next to each other (a wall, a corner) have equal velocities without being one person.

Outputs per (frame, slot): dup_group_id (lowest slot index of the group, -1 if not duplicated),
dup_score (best run score) and count_weight (1/group size) so a duplicated person counts once in
team-level counts while both slots stay in the data.
"""

import numpy as np

from . import config
from .utils import smoothed_velocity


def close_pairs_per_frame(X, Y, max_dist=config.DUP_MAX_DIST, chunk=20000):
    """(frame, slot_a, slot_b, dist) arrays for every pair closer than max_dist, a < b."""
    a_idx, b_idx = np.triu_indices(X.shape[1], 1)
    frames, pa, pb, dist = [], [], [], []
    for c0 in range(0, X.shape[0], chunk):
        xs, ys = X[c0:c0 + chunk], Y[c0:c0 + chunk]
        d = np.hypot(xs[:, a_idx] - xs[:, b_idx], ys[:, a_idx] - ys[:, b_idx])
        with np.errstate(invalid="ignore"):
            f, p = np.nonzero(d <= max_dist)
        frames.append(f + c0)
        pa.append(a_idx[p])
        pb.append(b_idx[p])
        dist.append(d[f, p])
    return (np.concatenate(frames), np.concatenate(pa).astype(np.int16),
            np.concatenate(pb).astype(np.int16), np.concatenate(dist))


def pair_runs(frames, pa, pb):
    """Sort records by (pair, frame) and label consecutive frames of one pair: (order, run_id)."""
    key = pa.astype(np.int64) * 64 + pb
    order = np.lexsort((frames, key))
    k, f = key[order], frames[order]
    new_run = np.ones(len(order), dtype=bool)
    new_run[1:] = (k[1:] != k[:-1]) | (f[1:] != f[:-1] + 1)
    return order, np.cumsum(new_run) - 1


def score_runs(frames, pa, pb, dist, run_id, X, Y, tracklet_start, fps=config.FPS):
    """Per-run statistics and score. Inputs must already be sorted by (pair, frame).

    tracklet_start: (N, S) frame on which each cell's tracklet began (for the onset test).
    Returns dict of per-run arrays: length, mean_dist, vel_diff, static, onset, score, first.
    """
    n_runs = int(run_id[-1]) + 1 if len(run_id) else 0
    vx, vy = smoothed_velocity(X, Y, fps)
    dv = np.hypot(vx[frames, pa] - vx[frames, pb], vy[frames, pa] - vy[frames, pb])
    speed = 0.5 * (np.hypot(vx[frames, pa], vy[frames, pa]) + np.hypot(vx[frames, pb], vy[frames, pb]))

    length = np.bincount(run_id, minlength=n_runs)
    mean_dist = np.bincount(run_id, weights=dist, minlength=n_runs) / length
    ok = ~np.isnan(dv)
    n_ok = np.bincount(run_id[ok], minlength=n_runs)
    vel_diff = np.bincount(run_id[ok], weights=dv[ok], minlength=n_runs) / np.maximum(n_ok, 1)
    mean_speed = np.bincount(run_id[ok], weights=speed[ok], minlength=n_runs) / np.maximum(n_ok, 1)
    vel_known = n_ok > 0

    first = np.flatnonzero(np.r_[True, run_id[1:] != run_id[:-1]])
    f0, a0, b0 = frames[first], pa[first], pb[first]
    onset = ((f0 - tracklet_start[f0, a0]) <= config.DUP_ONSET_FRAMES) | \
            ((f0 - tracklet_start[f0, b0]) <= config.DUP_ONSET_FRAMES)

    static = vel_known & (mean_speed < config.DUP_STATIC_SPEED)
    s_len = np.minimum(1.0, length / float(config.DUP_MIN_FRAMES))
    s_dist = np.clip(1.0 - mean_dist / config.DUP_MAX_DIST, 0.0, 1.0)
    s_vel = np.where(vel_known & ~static, np.exp(-vel_diff / config.DUP_VEL_SCALE), 0.0)
    score = s_len * (0.45 * s_dist + 0.35 * s_vel + 0.20 * onset)
    return dict(length=length, mean_dist=mean_dist, vel_diff=vel_diff, static=static,
                onset=onset, score=score, first=f0, slot_a=a0, slot_b=b0)


def duplicate_groups(frames, pa, pb, record_score, shape, threshold=config.DUP_SCORE_THRESHOLD):
    """(dup_group_id (N, S) int8, dup_score (N, S) float32) from per-record run scores."""
    dup_score = np.zeros(shape, dtype=np.float32)
    np.maximum.at(dup_score, (frames, pa), record_score.astype(np.float32))
    np.maximum.at(dup_score, (frames, pb), record_score.astype(np.float32))

    keep = record_score >= threshold
    f, a, b = frames[keep], pa[keep], pb[keep]
    rep = np.tile(np.arange(shape[1], dtype=np.int16), (shape[0], 1))
    for _ in range(shape[1]):            # propagate the minimum slot index through each group
        before = rep[f, a].copy(), rep[f, b].copy()
        low = np.minimum(rep[f, a], rep[f, b])
        np.minimum.at(rep, (f, a), low)
        np.minimum.at(rep, (f, b), low)
        if np.array_equal(before[0], rep[f, a]) and np.array_equal(before[1], rep[f, b]):
            break

    group = np.full(shape, -1, dtype=np.int8)
    member = np.zeros(shape, dtype=bool)
    member[f, a] = True
    member[f, b] = True
    group[member] = rep[member]
    return group, dup_score


def count_weights(dup_group_id, present):
    """(N, S) float32: 1 / group size for duplicated slots, 1 otherwise, 0 where absent."""
    weight = present.astype(np.float32)
    f, s = np.nonzero(dup_group_id >= 0)
    key = f.astype(np.int64) * 64 + dup_group_id[f, s]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    weight[f, s] = 1.0 / counts[inverse]
    return weight


def flag_duplicates(X, Y, tracklet_start):
    """Full step: (dup_group_id, dup_score, count_weight, run_table dict)."""
    present = ~np.isnan(X)
    frames, pa, pb, dist = close_pairs_per_frame(X, Y)
    if len(frames) == 0:
        empty = np.full(X.shape, -1, dtype=np.int8)
        return empty, np.zeros(X.shape, np.float32), present.astype(np.float32), {}
    order, run_id = pair_runs(frames, pa, pb)
    frames, pa, pb, dist = frames[order], pa[order], pb[order], dist[order]
    runs = score_runs(frames, pa, pb, dist, run_id, X, Y, tracklet_start)
    group, score = duplicate_groups(frames, pa, pb, runs["score"][run_id], X.shape)
    return group, score, count_weights(group, present), runs
