"""Synthetic-corruption tests: inject errors with a known answer, measure what each step recovers.

The public 5 minutes hold ~17 possessions and no tracking truth, so they cannot tune these
thresholds. Instead each test takes the real match (first 20 minutes of play), corrupts it in one
controlled way, runs the step, and scores the recovery against the injected truth.

    python -m tracker_preprocessing.validate          # prints and saves a JSON summary
"""

import json
import os

import numpy as np

from . import config, duplicates, interpolation, spikes_jumps, stitching, team_labels, tracklets
from . import io as atd_io

OUT = os.path.join(config.PROCESSED_DIR, "{}_tactical_validation.json".format(config.GAME))
SLICE = (config.half_video_spans()[1][0], config.half_video_spans()[1][0] + 30000)


def _slice():
    raw = atd_io.load_raw_cached()
    X, Y = atd_io.to_metres(raw["X"], raw["Y"])
    a, b = SLICE
    period = atd_io.period_ids()[a:b]
    return X[a:b].copy(), Y[a:b].copy(), raw["team_static"], period


def _long_runs(X, min_len):
    """(slot, start, end) of presence runs at least min_len long."""
    from .utils import runs_of_true
    out = []
    for s in range(X.shape[1]):
        st, en = runs_of_true(~np.isnan(X[:, s]))
        out += [(s, a, b) for a, b in zip(st, en) if b - a + 1 >= min_len]
    return out


def _tracklets(X, Y, team_static, period):
    jump = spikes_jumps.detect_jumps(X, Y)
    X, Y = spikes_jumps.remove_spikes(X, Y, spikes_jumps.detect_glides(jump))
    tid = spikes_jumps.split_tracklets(X, period, spikes_jumps.detect_jumps(X, Y))
    return X, Y, tid


def test_teleport(X, Y, team_static, period, rng, n=200):
    """Swap two slots' positions from frame t on (a one-frame identity swap): is t detected?"""
    runs = _long_runs(X, 200)
    results = {"1-2 m": [0, 0], "2-5 m": [0, 0], ">5 m": [0, 0], "<1 m": [0, 0]}
    for _ in range(n):
        s1, a1, b1 = runs[rng.integers(len(runs))]
        t = int(rng.integers(a1 + 50, b1 - 50))
        partners = [s for s in range(X.shape[1]) if s != s1 and not np.isnan(X[t - 1:t + 2, s]).any()]
        if not partners:
            continue
        s2 = partners[rng.integers(len(partners))]
        d = float(np.hypot(X[t, s1] - X[t, s2], Y[t, s1] - Y[t, s2]))
        Xc, Yc = X[t - 5:t + 5].copy(), Y[t - 5:t + 5].copy()
        Xc[5:, [s1, s2]] = Xc[5:, [s2, s1]]
        Yc[5:, [s1, s2]] = Yc[5:, [s2, s1]]
        hit = bool(spikes_jumps.detect_jumps(Xc, Yc)[5, s1])
        key = "<1 m" if d < 1 else "1-2 m" if d < 2 else "2-5 m" if d < 5 else ">5 m"
        results[key][0] += hit
        results[key][1] += 1
    return {k: dict(detected=v[0], injected=v[1], rate=(v[0] / v[1] if v[1] else None))
            for k, v in results.items()}


def test_interpolation(X, Y, team_static, period, rng, n=300):
    """Blank 1-10 frames inside long runs: are they filled, and how close to the truth?"""
    Xg, Yg = X.copy(), Y.copy()
    truth = []
    used = set()
    for s, a, b in _long_runs(X, 400):
        for _ in range(3):
            g = int(rng.integers(1, config.MAX_INTERP_GAP + 1))
            t = int(rng.integers(a + 20, b - 20 - g))
            if (s, t // 100) in used:
                continue
            used.add((s, t // 100))
            truth.append((s, t, g))
            Xg[t:t + g, s] = np.nan
            Yg[t:t + g, s] = np.nan
        if len(truth) >= n:
            break
    Xg, Yg, tid = _tracklets(Xg, Yg, team_static, period)
    Xi, Yi, flag, _, _ = interpolation.interpolate_short_gaps(Xg, Yg, tid, period)
    filled, errs = 0, []
    for s, t, g in truth:
        if flag[t:t + g, s].all():
            filled += 1
            errs.append(np.hypot(Xi[t:t + g, s] - X[t:t + g, s], Yi[t:t + g, s] - Y[t:t + g, s]))
    errs = np.concatenate(errs) if errs else np.array([np.nan])
    return dict(injected=len(truth), filled=filled, fill_rate=filled / max(len(truth), 1),
                mean_error_m=float(np.nanmean(errs)), p90_error_m=float(np.nanpercentile(errs, 90)))


def test_stitching(X, Y, team_static, period, rng, n=100):
    """Cut a run, hide 20-50 frames, continue it in an empty same-label slot: is it re-linked?"""
    Xs, Ys = X.copy(), Y.copy()
    truth = []
    runs = _long_runs(X, 600)
    rng.shuffle(runs)
    for s, a, b in runs:
        if len(truth) >= n:
            break
        g = int(rng.integers(20, config.STITCH_MAX_GAP + 1))
        t = int(rng.integers(a + 100, b - 300))
        end = min(b, t + 300)
        empty = [e for e in range(X.shape[1]) if e != s and team_static[e] == team_static[s]
                 and np.isnan(Xs[t - 60:end + 60, e]).all()]
        if not empty:
            continue
        e = empty[rng.integers(len(empty))]
        Xs[t + g:end + 1, e], Ys[t + g:end + 1, e] = Xs[t + g:end + 1, s], Ys[t + g:end + 1, s]
        Xs[t:end + 1, s] = np.nan
        Ys[t:end + 1, s] = np.nan
        truth.append((s, t - 1, e, t + g))
    Xs, Ys, tid = _tracklets(Xs, Ys, team_static, period)
    table = tracklets.build_tracklet_table(tid, Xs, Ys, team_static, period)
    stitched, links = stitching.stitch_tracklets(table)
    linked = {(int(i), int(j)) for i, j, _ in links}
    correct = 0
    wrong = 0
    for s, t_end, e, t_start in truth:
        i, j = tid[t_end, s], tid[t_start, e]
        if (i, j) in linked:
            correct += 1
        elif any(li == i for li, _ in linked) or any(lj == j for _, lj in linked):
            wrong += 1
    return dict(injected=len(truth), relinked=correct, recall=correct / max(len(truth), 1),
                linked_elsewhere=wrong, total_links=len(links))


def test_duplicates(X, Y, team_static, period, rng, n=60, noise=0.1):
    """Copy 100-400 frames of a slot (+0.1 m noise) into an empty slot: is the pair flagged?"""
    Xd, Yd = X.copy(), Y.copy()
    truth = []
    runs = _long_runs(X, 600)
    rng.shuffle(runs)
    for s, a, b in runs:
        if len(truth) >= n:
            break
        L = int(rng.integers(100, 400))
        t = int(rng.integers(a + 50, b - L - 50))
        empty = [e for e in range(X.shape[1]) if np.isnan(Xd[t - 10:t + L + 10, e]).all()]
        if not empty:
            continue
        e = empty[rng.integers(len(empty))]
        Xd[t:t + L, e] = Xd[t:t + L, s] + rng.normal(0, noise, L)
        Yd[t:t + L, e] = Yd[t:t + L, s] + rng.normal(0, noise, L)
        truth.append((s, e, t, L))
    present = ~np.isnan(Xd)
    Xd2, Yd2, tid = _tracklets(Xd, Yd, team_static, period)
    table = tracklets.build_tracklet_table(tid, Xd2, Yd2, team_static, period)
    start_of = np.zeros(Xd2.shape, dtype=np.int64)
    ok = tid >= 0
    start_of[ok] = table["start"].to_numpy()[tid[ok]]
    group, score, weight, runs_ = duplicates.flag_duplicates(Xd2, Yd2, start_of)
    hit_frames = []
    for s, e, t, L in truth:
        both = (group[t:t + L, s] >= 0) & (group[t:t + L, s] == group[t:t + L, e])
        hit_frames.append(both.mean())
    injected_cells = np.zeros(X.shape, dtype=bool)
    for s, e, t, L in truth:
        injected_cells[t:t + L, [s, e]] = True
    other = (group >= 0) & ~injected_cells
    return dict(injected=len(truth), pairs_detected=int(sum(h > 0.5 for h in hit_frames)),
                mean_frame_coverage=float(np.mean(hit_frames)),
                other_flagged_cells=int(other.sum()), present_cells=int(present.sum()),
                other_flagged_share=float(other.sum() / present.sum()))


def test_team_flips(X, Y, team_static, period, rng, share=0.05):
    """Flip the label of 5% of long tracks: are they flipped back, and is anything else flipped?"""
    Xc, Yc, tid = _tracklets(X, Y, team_static, period)
    table = tracklets.build_tracklet_table(tid, Xc, Yc, team_static, period)
    stitched, _ = stitching.stitch_tracklets(table)
    team = table["team_static"].to_numpy().astype(np.int8)
    lengths = np.bincount(stitched, weights=table["length"].to_numpy())
    long_tracks = np.flatnonzero(lengths >= config.TEAM_MIN_TRACK_FRAMES)
    chosen = rng.choice(long_tracks, max(1, int(share * len(long_tracks))), replace=False)
    corrupted = team.copy()
    flip_tid = np.isin(stitched, chosen)
    corrupted[flip_tid] = 1 - corrupted[flip_tid]
    dup = np.full(Xc.shape, -1, dtype=np.int8)
    frames, conf, tracks, _ = team_labels.correct_team_labels(Xc, Yc, tid, stitched, corrupted,
                                                              dup, np.full(len(Xc), 1, np.int8))
    recovered = int(tracks.loc[chosen, "flipped"].sum())
    others = tracks.drop(index=chosen)
    return dict(long_tracks=int(len(long_tracks)), injected_flips=int(len(chosen)),
                recovered=recovered, recall=recovered / len(chosen),
                vetoed_on_injected=int(tracks.loc[chosen, "flip_vetoed"].sum()),
                false_flips=int(others["flipped"].sum()))


def test_kickoff_flips(rng, trials=20, n_flip=3):
    """Give 3 slots that the kickoff step confirmed the wrong static label: are they flipped back?

    Runs on the full match (the kickoffs are spread over both halves). A false flip is any other
    slot whose decision changes from 'confirmed' to 'flipped'.
    """
    from . import kickoff, pipeline, smart_tagging
    clean = pipeline.load()
    kos = smart_tagging.kickoff_events(smart_tagging.load_events(), atd_io.load_raw_cached()["team_names"])
    args = (clean["X"], clean["Y"], clean["tracklet_id"])
    base = kickoff.kickoff_evidence(kos, *args, clean["team_static"], clean["ball"], clean["count_weight"])
    confirmed = base[base["status"] == "confirmed"]
    injected = recovered = false_flips = 0
    for _ in range(trials):
        slots = rng.choice(confirmed["slot"].unique(), n_flip, replace=False)
        corrupted = clean["team_static"].copy()
        corrupted[slots - 1] = 1 - corrupted[slots - 1]
        ev = kickoff.kickoff_evidence(kos, *args, corrupted, clean["ball"], clean["count_weight"])
        merged = base[["kickoff", "slot", "status", "team_kickoff"]].merge(
            ev[["kickoff", "slot", "status", "team_kickoff"]], on=["kickoff", "slot"],
            suffixes=("_base", "_corrupt"))
        target = merged["slot"].isin(slots) & (merged["status_base"] == "confirmed")
        injected += int(target.sum())
        recovered += int((target & (merged["status_corrupt"] == "flipped")
                          & (merged["team_kickoff_corrupt"] == merged["team_kickoff_base"])).sum())
        false_flips += int((~merged["slot"].isin(slots) & (merged["status_corrupt"] == "flipped")).sum())
    return dict(trials=trials, slots_flipped_per_trial=n_flip, injected_decisions=injected,
                recovered=recovered, recall=recovered / max(injected, 1), false_flips=false_flips)


def run_all(seed=0):
    rng = np.random.default_rng(seed)
    X, Y, team_static, period = _slice()
    results = {}
    for name, fn in (("teleport_swap_detection", test_teleport),
                     ("short_gap_interpolation", test_interpolation),
                     ("stitching_reacquisition", test_stitching),
                     ("duplicate_detection", test_duplicates),
                     ("team_label_recovery", test_team_flips)):
        results[name] = fn(X, Y, team_static, period, rng)
        print(name, json.dumps(results[name], indent=1, default=float), flush=True)
    results["kickoff_label_recovery"] = test_kickoff_flips(rng)
    print("kickoff_label_recovery", json.dumps(results["kickoff_label_recovery"], indent=1), flush=True)
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(dict(slice=SLICE, seed=seed, results=results), handle, indent=2, default=float)
    return results


if __name__ == "__main__":
    run_all()
