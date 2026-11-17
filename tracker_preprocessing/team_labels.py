"""Layer 2, step 7: re-decide each stitched track's team by combining weak votes.

The static label is right most of the time, so it is the prior. A track is flipped only when the
independent evidence clearly outweighs it:

    logit(home) = PRIOR_STRENGTH * (2 * static_home_share - 1)
                + W_NEIGHBOUR     * neighbour log-likelihood ratio
                + W_GOALKEEPER    * goalkeeper vote (+1 home, -1 away, 0 none)
                + W_SMART_TAGGING * smart-tagging prior (hook, 0 until filled)

Neighbour vote: in every frame, the share of a slot's K nearest present slots (excluding its own
duplicates) that carry the home label. Averaged over a track, home and away tracks have different
typical shares; the means and spreads are calibrated on long tracks of each label (most labels are
right, so the calibration survives a few wrong ones) and turned into a log-likelihood ratio.
Averaging over the whole track is what keeps a counter-attack -- a few seconds where both teams run
the same way, or a defender next to the forward they mark -- from flipping anyone.

Goalkeeper vote: over a half, a track that is the deepest player on the pitch most of the time is
a goalkeeper of the team defending that end. Corners and penalties are short, so they do not move
a fraction measured over minutes. Ends are worked out per half, so the half-time switch is handled.
"""

import numpy as np
import pandas as pd

from . import config


def frame_labels(tid, team_per_tid):
    """(N, S) int8 team per present cell (-1 where absent)."""
    out = np.full(tid.shape, -1, dtype=np.int8)
    valid = tid >= 0
    out[valid] = team_per_tid[tid[valid]]
    return out


def neighbour_fraction(X, Y, labels, dup_group, k=config.NEIGHBOUR_K, chunk=4000):
    """(N, S) float32 share of home among the k nearest other present slots; NaN if < 2 found."""
    n, n_slots = X.shape
    out = np.full((n, n_slots), np.nan, dtype=np.float32)
    eye = np.eye(n_slots, dtype=bool)
    for c0 in range(0, n, chunk):
        xs, ys, lab, grp = X[c0:c0 + chunk], Y[c0:c0 + chunk], labels[c0:c0 + chunk], dup_group[c0:c0 + chunk]
        d = np.hypot(xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :])
        same_group = (grp[:, :, None] == grp[:, None, :]) & (grp[:, :, None] >= 0)
        d[np.isnan(d) | eye[None] | same_group] = np.inf
        nearest = np.argpartition(d, k, axis=2)[:, :, :k]
        nd = np.take_along_axis(d, nearest, axis=2)
        nl = np.take_along_axis(np.broadcast_to(lab[:, None, :], d.shape), nearest, axis=2)
        valid = np.isfinite(nd)
        n_valid = valid.sum(axis=2)
        home = ((nl == 0) & valid).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = home / n_valid
        frac[(n_valid < 2) | np.isnan(xs)] = np.nan
        out[c0:c0 + chunk] = frac
    return out


def per_track_mean(values, track_id, n_tracks):
    """(mean (n_tracks,), count (n_tracks,)) of a per-cell value over each track, NaN ignored."""
    ok = (track_id >= 0) & ~np.isnan(values)
    count = np.bincount(track_id[ok], minlength=n_tracks)
    total = np.bincount(track_id[ok], weights=values[ok], minlength=n_tracks)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count, count


def neighbour_vote(track_frac, track_obs, track_home_share, min_frames=config.TEAM_MIN_TRACK_FRAMES,
                   clip=config.NEIGHBOUR_LLR_CLIP):
    """Log-likelihood ratio (home vs away) per track from its mean neighbour share."""
    long_ = (track_obs >= min_frames) & ~np.isnan(track_frac)
    home_ref = track_frac[long_ & (track_home_share >= 0.5)]
    away_ref = track_frac[long_ & (track_home_share < 0.5)]
    if len(home_ref) < 3 or len(away_ref) < 3:
        return np.zeros_like(track_frac), {}
    mu_h, sd_h = home_ref.mean(), max(home_ref.std(), 0.02)
    mu_a, sd_a = away_ref.mean(), max(away_ref.std(), 0.02)
    f = np.nan_to_num(track_frac, nan=0.5 * (mu_h + mu_a))
    llr = (-0.5 * ((f - mu_h) / sd_h) ** 2 - np.log(sd_h)) - (-0.5 * ((f - mu_a) / sd_a) ** 2 - np.log(sd_a))
    reliability = np.minimum(1.0, track_obs / float(min_frames))
    calib = dict(mu_home=float(mu_h), sd_home=float(sd_h), mu_away=float(mu_a), sd_away=float(sd_a),
                 n_home=int(len(home_ref)), n_away=int(len(away_ref)))
    return np.clip(llr, -clip, clip) * reliability, calib


def goalkeeper_vote(X, Y, track_id, labels, period_id, n_tracks, min_frames=config.GK_MIN_FRAMES,
                    fraction=config.GK_DEEPEST_FRACTION, min_present=config.GK_MIN_PRESENT,
                    margin=1.0):
    """(+1 home goalkeeper / -1 away goalkeeper / 0 per track, details list).

    Positions more than `margin` m off the pitch are ignored: on the first run, slots standing
    behind the goal line (photographers, ball crew) were "deeper" than the goalkeeper.
    """
    vote = np.zeros(n_tracks)
    details = []
    with np.errstate(invalid="ignore"):
        on_pitch = ((X >= -margin) & (X <= config.PITCH_LENGTH + margin) &
                    (Y >= -margin) & (Y <= config.PITCH_WIDTH + margin))
    for period in config.PLAY_PERIODS:
        rows = np.flatnonzero(period_id == period)
        if len(rows) == 0:
            continue
        xs = np.where(on_pitch[rows], X[rows], np.nan)
        tr, lab = track_id[rows], labels[rows]
        home_x = np.nanmean(np.where(lab == 0, xs, np.nan))
        away_x = np.nanmean(np.where(lab == 1, xs, np.nan))
        home_defends_low = home_x < away_x

        ok = (~np.isnan(xs)).sum(axis=1) >= min_present
        frames_in_half = np.bincount(tr[tr >= 0], minlength=n_tracks)
        for end, picker in (("low", np.nanargmin), ("high", np.nanargmax)):
            col = picker(xs[ok], axis=1)
            deepest = tr[ok][np.arange(ok.sum()), col]
            deepest = deepest[deepest >= 0]
            share = np.bincount(deepest, minlength=n_tracks) / np.maximum(frames_in_half, 1)
            team_home = (end == "low") == home_defends_low
            for t in np.flatnonzero((frames_in_half >= min_frames) & (share >= fraction)):
                vote[t] = 1.0 if team_home else -1.0
                details.append(dict(period=int(period), end=end, track=int(t),
                                    share=float(share[t]), team="home" if team_home else "away"))
    return vote, details


def overfull_share(labels, track_id, n_tracks, period_id, limit=config.MAX_PER_TEAM):
    """Per track: share of its play frames where its own team shows >= 12 and the other <= 10.

    A review signal only (the head-count trigger agreed for this step): a track with a high share
    is a candidate mislabel -- or a referee carrying a team label. It never flips anything.
    """
    home = (labels == 0).sum(axis=1)
    away = (labels == 1).sum(axis=1)
    play = np.isin(period_id, config.PLAY_PERIODS)
    home_over = play & (home > limit) & (away < limit)
    away_over = play & (away > limit) & (home < limit)
    hit = ((labels == 0) & home_over[:, None]) | ((labels == 1) & away_over[:, None])
    in_play = (track_id >= 0) & play[:, None]
    total = np.bincount(track_id[in_play], minlength=n_tracks)
    hits = np.bincount(track_id[hit & (track_id >= 0)], minlength=n_tracks)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, hits / np.maximum(total, 1), np.nan)


def veto_flips(team, home_share, labels, track_id, period_id, limit=config.MAX_PER_TEAM):
    """Reject any flip that makes its lifetime more over-full. Returns (team, vetoed bool array).

    The head count can block a flip, never cause one: if moving a track to the other team gives
    that team more frames with > 11 players than the track's current team had, the votes were
    wrong (seen on the full match: a goalkeeper vote that would have created 12 home players in
    most of a track's frames). Flips are checked one by one, in order of track length.
    """
    team = team.copy()
    original = np.where(home_share >= 0.5, 0, 1).astype(np.int8)
    vetoed = np.zeros(len(team), dtype=bool)
    candidates = np.flatnonzero(team != original)
    if len(candidates) == 0:
        return team, vetoed
    play = np.isin(period_id, config.PLAY_PERIODS)
    home = (labels == 0).sum(axis=1)
    away = (labels == 1).sum(axis=1)
    lengths = np.bincount(track_id[track_id >= 0], minlength=len(team))
    for t in candidates[np.argsort(-lengths[candidates])]:
        rows = np.flatnonzero(np.any(track_id == t, axis=1) & play)
        if original[t] == 0:          # home -> away
            before = (home[rows] > limit).sum()
            after = (away[rows] + 1 > limit).sum()
        else:                         # away -> home
            before = (away[rows] > limit).sum()
            after = (home[rows] + 1 > limit).sum()
        if after > before:
            team[t] = original[t]
            vetoed[t] = True
        else:                         # accepted: update counts for the next candidate
            delta = 1 if original[t] == 1 else -1
            home[rows] += delta
            away[rows] -= delta
    return team, vetoed


def smart_tagging_prior(n_tracks):
    """Hook for the Smart Tagging owner: per-track log-odds of home. Zeros until implemented."""
    return np.zeros(n_tracks)


def combine_votes(track_home_share, neighbour, goalkeeper, smart_tagging,
                  prior_strength=config.PRIOR_STRENGTH, w_n=config.W_NEIGHBOUR,
                  w_gk=config.W_GOALKEEPER, w_st=config.W_SMART_TAGGING):
    """(team_corrected per track (0 home / 1 away), confidence in [0, 1], logit)."""
    logit = (prior_strength * (2.0 * track_home_share - 1.0) + w_n * neighbour
             + w_gk * goalkeeper + w_st * smart_tagging)
    p_home = 1.0 / (1.0 + np.exp(-logit))
    team = np.where(p_home >= 0.5, 0, 1).astype(np.int8)
    return team, np.abs(2.0 * p_home - 1.0), logit


def correct_team_labels(X, Y, tid, stitched_per_tid, team_per_tid, dup_group, period_id,
                        smart_prior=None):
    """Full step. Returns (team_corrected (N,S), team_confidence (N,S), track DataFrame, info)."""
    track_id = np.full(tid.shape, -1, dtype=np.int32)
    valid = tid >= 0
    track_id[valid] = stitched_per_tid[tid[valid]]
    n_tracks = int(stitched_per_tid.max()) + 1

    labels = frame_labels(tid, team_per_tid)
    home_share, n_frames = per_track_mean((labels == 0).astype(np.float32) * np.where(valid, 1, np.nan),
                                          track_id, n_tracks)
    frac = neighbour_fraction(X, Y, labels, dup_group)
    track_frac, track_obs = per_track_mean(frac, track_id, n_tracks)

    neighbour, calib = neighbour_vote(track_frac, track_obs, home_share)
    goalkeeper, gk_details = goalkeeper_vote(X, Y, track_id, labels, period_id, n_tracks)
    overfull = overfull_share(labels, track_id, n_tracks, period_id)
    smart = smart_tagging_prior(n_tracks) if smart_prior is None else smart_prior
    team, confidence, logit = combine_votes(home_share, neighbour, goalkeeper, smart)
    team, vetoed = veto_flips(team, home_share, labels, track_id, period_id)

    tracks = pd.DataFrame({"frames": n_frames, "static_home_share": home_share,
                           "neighbour_share": track_frac, "neighbour_llr": neighbour,
                           "goalkeeper_vote": goalkeeper, "smart_tagging": smart,
                           "overfull_share": overfull,
                           "logit_home": logit, "team_corrected": team,
                           "team_confidence": confidence, "flip_vetoed": vetoed})
    tracks.index.name = "track"
    confidence = np.where(vetoed, 0.0, confidence)   # a vetoed flip leaves the label uncertain
    tracks["flipped"] = (tracks["static_home_share"] >= 0.5) != (tracks["team_corrected"] == 0)

    team_frames = np.full(tid.shape, -1, dtype=np.int8)
    conf_frames = np.zeros(tid.shape, dtype=np.float32)
    team_frames[valid] = team[track_id[valid]]
    conf_frames[valid] = confidence[track_id[valid]]
    return team_frames, conf_frames, tracks, dict(neighbour_calibration=calib, goalkeepers=gk_details)


def headcount_triggers(team_frames, count_weight, max_per_team=config.MAX_PER_TEAM):
    """(home_count (N,), away_count (N,), over (N,) bool): duplicate-weighted counts per team."""
    home = np.where(team_frames == 0, count_weight, 0).sum(axis=1)
    away = np.where(team_frames == 1, count_weight, 0).sum(axis=1)
    return home, away, (home > max_per_team + 1e-6) | (away > max_per_team + 1e-6)
