"""Run every step on the full match and save the cleaned layer next to the raw data.

    python -m tracker_preprocessing.pipeline                 # all steps
    python -m tracker_preprocessing.pipeline --skip kickoff  # switch a step off to measure it

Steps, in order (names usable with --skip):
    Layer 1   spikes         1-2 frame jump-and-return points masked     (spikes_jumps.py)
              glides         impossible-speed slides masked, isolated jumps flagged
              (tracklets)    split into continuous plausible stretches   (always run)
              interpolation  short plausible gaps filled                 (interpolation.py)
              (bounds)       off-pitch / linesman / static flags         (always run)
    Layer 2   stitching      Hungarian linking of lost/re-found players  (stitching.py)
              duplicates     two slots on one person, count weights      (duplicates.py)
              team           neighbour + goalkeeper votes with veto      (team_labels.py)
              kickoff        kickoff-formation evidence from Smart Tagging kickoffs; overrides
                             the team of the tracklets it decides        (kickoff.py, smart_tagging.py)

Outputs (data/processed/):
    BAR-ATH_tactical_atd_clean.npz        per-frame arrays, (199319, 46) unless noted
    BAR-ATH_tactical_tracklets.csv        one row per tracklet (flags, stitched_track, kickoff_team)
    BAR-ATH_tactical_tracks.csv           one row per stitched track, with the team votes
    BAR-ATH_tactical_kickoff_evidence.csv one row per (kickoff, slot): rule, decision, skip reason
    BAR-ATH_tactical_clean_report.json    every count quoted in TRACKER_PREPROCESSING.md

The raw ATD file is only read. Arrays in the .npz:
    X_raw, Y_raw          raw positions in metres (absent = NaN)
    X, Y                  cleaned positions in metres (spikes/glides masked, short gaps filled)
    S_raw                 delivered speed channel, untouched
    ball                  (N, 3) ball x, y (metres) and s, untouched apart from units
    team_static           (46,) delivered labels, 0 = home (Barcelona), 1 = away
    period_id             (N,) 0 pre, 1 first half, 2 break, 3 second half, 4 post
    spike_flag, glide_flag, jump_flag, interp_flag, oob_flag     bool
    tracklet_id, stitched_track_id                               int32, -1 absent
    dup_group_id (int8), dup_score (float32), count_weight (float32)
    team_corrected (int8, -1 absent), team_confidence (float32; 1.0 on kickoff-decided tracklets)
"""

import argparse
import json
import os
import time

import numpy as np

from . import (bounds, config, diagnostics, duplicates, interpolation, kickoff, smart_tagging,
               spikes_jumps, stitching, team_labels, tracklets)
from . import io as atd_io
from .utils import runs_of_true

STEPS = ("spikes", "glides", "interpolation", "stitching", "duplicates", "team", "kickoff")
OUT_NPZ = os.path.join(config.PROCESSED_DIR, "{}_tactical_atd_clean.npz".format(config.GAME))
OUT_TRACKLETS = os.path.join(config.PROCESSED_DIR, "{}_tactical_tracklets.csv".format(config.GAME))
OUT_TRACKS = os.path.join(config.PROCESSED_DIR, "{}_tactical_tracks.csv".format(config.GAME))
OUT_REPORT = os.path.join(config.PROCESSED_DIR, "{}_tactical_clean_report.json".format(config.GAME))
OUT_KICKOFF = os.path.join(config.PROCESSED_DIR, "{}_tactical_kickoff_evidence.csv".format(config.GAME))


def _log(msg, t0):
    print("[{:6.1f}s] {}".format(time.time() - t0, msg), flush=True)


def run(skip=(), verbose=True):
    """Run the pipeline. Returns (clean arrays, tracklet table, track table, report, kickoff evidence)."""
    t0 = time.time()
    log = (lambda m: _log(m, t0)) if verbose else (lambda m: None)
    rep = {"skipped_steps": list(skip)}

    raw = atd_io.load_raw_cached()
    X_raw, Y_raw = atd_io.to_metres(raw["X"], raw["Y"])
    team_static = raw["team_static"]
    period = atd_io.period_ids(X_raw.shape[0])
    play = np.isin(period, config.PLAY_PERIODS)
    rep["raw"] = diagnostics.summary(X_raw, team_static, play)
    log("loaded raw ATD: {} frames, mean {:.2f} slots present in play".format(
        X_raw.shape[0], rep["raw"]["present_mean"]))

    # Layer 1 -- spikes
    spike = (spikes_jumps.detect_spikes(X_raw, Y_raw) if "spikes" not in skip
             else np.zeros(X_raw.shape, bool))
    X, Y = spikes_jumps.remove_spikes(X_raw, Y_raw, spike)
    rep["spike_cells"] = int(spike.sum())

    # Layer 1 -- glides and jumps
    jumps_raw = spikes_jumps.detect_jumps(X, Y)
    glide = (spikes_jumps.detect_glides(jumps_raw) if "glides" not in skip
             else np.zeros(X.shape, bool))
    X, Y = spikes_jumps.remove_spikes(X, Y, glide)
    jump = spikes_jumps.detect_jumps(X, Y)
    n_runs = sum(len(runs_of_true(glide[:, s])[0]) for s in range(glide.shape[1]))
    rep.update(jump_frames_raw=int(jumps_raw.sum()), glide_runs=int(n_runs),
               glide_cells=int(glide.sum()), glide_cells_in_play=int(glide[play].sum()),
               isolated_jumps=int(jump.sum()))
    log("spikes {}, glide runs {} ({} cells masked), isolated jumps {}".format(
        rep["spike_cells"], n_runs, rep["glide_cells"], rep["isolated_jumps"]))

    tid = spikes_jumps.split_tracklets(X, period, jump)
    rep["tracklets_after_split"] = int(tid.max() + 1)

    # Layer 1 -- interpolation
    if "interpolation" not in skip:
        X, Y, interp, tid, n_filled = interpolation.interpolate_short_gaps(X, Y, tid, period)
    else:
        interp, n_filled = np.zeros(X.shape, bool), 0
    rep.update(filled_gaps=int(n_filled), interpolated_cells=int(interp.sum()),
               tracklets=int(tid.max() + 1))
    log("interpolated {} gaps ({} cells); {} tracklets".format(
        n_filled, rep["interpolated_cells"], rep["tracklets"]))

    # Layer 1 -- bounds and tracklet table
    oob = bounds.out_of_bounds_mask(X, Y)
    table = bounds.flag_tracklets(
        tracklets.build_tracklet_table(tid, X, Y, team_static, period))
    rep.update(oob_cells_in_play=int(oob[play].sum()),
               tracklet_flags={k: int(table[k].sum()) for k in
                               ("flag_touchline", "flag_low_motion", "flag_outside")},
               tracklet_length=diagnostics.length_summary(table["length"]))

    # Layer 2 -- stitching
    if "stitching" not in skip:
        stitched_per_tid, links = stitching.stitch_tracklets(table)
    else:
        stitched_per_tid, links = np.arange(len(table)), []
    table["stitched_track"] = stitched_per_tid
    stitched = stitching.to_frame_array(tid, stitched_per_tid)
    track_len = np.bincount(stitched[stitched >= 0])
    gaps = [table["start"].iat[j] - table["end"].iat[i] for i, j, _ in links]
    rep.update(stitch_links=len(links), stitched_tracks=int(stitched_per_tid.max() + 1),
               cross_label_links=int(sum(table["team_static"].iat[i] != table["team_static"].iat[j]
                                         for i, j, _ in links)),
               stitch_gap=diagnostics.length_summary(gaps),
               track_length=diagnostics.length_summary(track_len),
               tracklet_length_play=diagnostics.length_summary(
                   table.loc[table["period"].isin(config.PLAY_PERIODS), "length"]),
               track_length_play=diagnostics.length_summary(
                   [n for n in np.bincount(stitched[play][stitched[play] >= 0]) if n > 0]))
    log("stitching: {} links -> {} tracks".format(len(links), rep["stitched_tracks"]))

    # Layer 2 -- duplicates
    present = ~np.isnan(X)
    if "duplicates" not in skip:
        start_of = np.full(X.shape, 0, dtype=np.int64)
        start_of[present] = table["start"].to_numpy()[tid[present]]
        dup_group, dup_score, count_weight, runs = duplicates.flag_duplicates(X, Y, start_of)
        is_dup = runs.get("score", np.array([])) >= config.DUP_SCORE_THRESHOLD
        rep.update(candidate_close_runs=int(len(is_dup)), duplicate_runs=int(is_dup.sum()),
                   duplicate_cells_in_play=int((dup_group[play] >= 0).sum()),
                   frames_with_duplicate_in_play=int((dup_group[play] >= 0).any(axis=1).sum()),
                   duplicate_run_length=diagnostics.length_summary(runs["length"][is_dup])
                   if len(is_dup) else {})
    else:
        dup_group = np.full(X.shape, -1, np.int8)
        dup_score = np.zeros(X.shape, np.float32)
        count_weight = present.astype(np.float32)
    rep["after_dedup_static_labels"] = diagnostics.summary(X, team_static, play, count_weight)
    log("duplicates: {} runs flagged, {} frames in play contain one".format(
        rep.get("duplicate_runs", 0), rep.get("frames_with_duplicate_in_play", 0)))

    # Layer 2 -- team labels
    team_per_tid = table["team_static"].to_numpy().astype(np.int8)
    if "team" not in skip:
        team_frames, team_conf, tracks, info = team_labels.correct_team_labels(
            X, Y, tid, stitched_per_tid, team_per_tid, dup_group, period)
        rep.update(team_info=info, tracks_flipped=int(tracks["flipped"].sum()),
                   flips_vetoed=int(tracks["flip_vetoed"].sum()),
                   cells_flipped_in_play=int(((team_frames != team_static[None, :]) &
                                              present & play[:, None]).sum()))
    else:
        team_frames = np.where(present, team_static[None, :], -1).astype(np.int8)
        team_conf = present.astype(np.float32)
        tracks = None
    rep["after_team_votes"] = diagnostics.summary(X, team_frames, play, count_weight)
    log("team votes: {} tracks flipped".format(rep.get("tracks_flipped", 0)))

    ball = raw["ball"].copy()
    ball[:, 0] *= config.PITCH_LENGTH
    ball[:, 1] *= config.PITCH_WIDTH

    # Layer 2 -- kickoff evidence (overrides the team of the tracklets it decides)
    evidence = None
    table["kickoff_team"] = -1
    if "kickoff" not in skip:
        kickoffs = smart_tagging.kickoff_events(smart_tagging.load_events(), raw["team_names"])
        evidence = kickoff.kickoff_evidence(kickoffs, X, Y, tid, team_static, ball, count_weight)
        before = team_frames
        team_frames, team_conf, override, info = kickoff.apply_kickoff_evidence(
            evidence, tid, team_frames, team_conf, len(table))
        table["kickoff_team"] = override
        per_kick = []
        for n, k in enumerate(kickoffs):
            ev = evidence[evidence["kickoff"] == n]
            per_kick.append(dict(type=k["type"], half=k["half"], window_start=k["window_start"],
                                 kick_frame=int(ev["kick_frame"].iat[0]) if len(ev) else None,
                                 timing=ev["timing"].iat[0] if len(ev) else None,
                                 kicking_team=k["kicking_team"], kicking_source=k["kicking_source"],
                                 side_agreement=float(ev["side_agreement"].iat[0]) if len(ev) else None,
                                 status=ev["status"].value_counts().to_dict()))
        rep.update(kickoffs=per_kick, kickoff_info=info,
                   kickoff_cells_changed_in_play=int(((team_frames != before) & play[:, None]).sum()),
                   kickoff_frames_changed_in_play=int(((team_frames != before) & play[:, None])
                                                      .any(axis=1).sum()))
        log("kickoffs: {} tracklets decided, {} cells changed ({} in play)".format(
            info["tracklets_decided"], info["cells_changed"], rep["kickoff_cells_changed_in_play"]))

    home, away, _ = team_labels.headcount_triggers(team_frames, count_weight)
    rep["final"] = diagnostics.summary(X, team_frames, play, count_weight)
    rep["cells_team_changed_in_play"] = int(((team_frames != team_static[None, :]) & present &
                                             play[:, None]).sum())
    log("final: frames >11 in play: raw {} -> final {}".format(
        rep["raw"]["frames_over_11"], rep["final"]["frames_over_11"]))

    clean = dict(X_raw=X_raw, Y_raw=Y_raw, X=X, Y=Y, S_raw=raw["S"], ball=ball,
                 team_static=team_static, period_id=period, spike_flag=spike, glide_flag=glide,
                 jump_flag=jump, interp_flag=interp, oob_flag=oob, tracklet_id=tid,
                 stitched_track_id=stitched, dup_group_id=dup_group, dup_score=dup_score,
                 count_weight=count_weight, team_corrected=team_frames, team_confidence=team_conf)
    rep["seconds"] = round(time.time() - t0, 1)
    return clean, table, tracks, rep, evidence


def save(clean, table, tracks, rep, evidence=None):
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    if evidence is not None:
        evidence.to_csv(OUT_KICKOFF, index=False)
    np.savez_compressed(OUT_NPZ, **clean)
    table.to_csv(OUT_TRACKLETS)
    if tracks is not None:
        tracks.to_csv(OUT_TRACKS)
    with open(OUT_REPORT, "w") as handle:
        json.dump(rep, handle, indent=2, default=float)
    return OUT_NPZ


def load(path=OUT_NPZ):
    """The saved clean arrays as a dict."""
    return atd_io.load_cache(path)


def to_long_dataframe(clean, start, end):
    """Long-format (frame, slot) DataFrame for frames start..end-1, present cells only."""
    import pandas as pd
    present = ~np.isnan(clean["X"][start:end])
    f, s = np.nonzero(present)
    cols = {"frame": f + start, "slot": s + 1}
    for key in ("X", "Y", "tracklet_id", "stitched_track_id", "dup_group_id", "dup_score",
                "count_weight", "team_corrected", "team_confidence", "interp_flag", "oob_flag"):
        cols[key] = clean[key][start:end][f, s]
    cols["team_static"] = clean["team_static"][s]
    return pd.DataFrame(cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean the tactical ATD.")
    parser.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    clean, table, tracks, rep, evidence = run(skip=tuple(args.skip))
    if not args.no_save:
        path = save(clean, table, tracks, rep, evidence)
        print("saved", path)
    print(json.dumps({k: rep[k] for k in ("raw", "after_dedup_static_labels", "after_team_votes", "final")
                      if k in rep}, indent=2))
