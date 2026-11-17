"""Run starter/baseline.py's method on the raw and on the cleaned ATD, through one code path.

Same nearest-player rule, same smoothing (baseline.smooth), same windows, same writer. The only
thing that differs between the two runs is the input arrays:

    raw    X_raw, Y_raw (metres) + static slot labels      -> must reproduce the published files
    clean  X, Y (cleaned, metres) + team_corrected labels  -> baseline_clean_*.csv

Ball positions are identical in both (the cleaning does not touch the ball).

    python -m tracker_preprocessing.run_baseline_clean
"""

import os
import sys

import numpy as np

from . import config
from . import pipeline

sys.path.insert(0, os.path.join(config.ROOT, "starter"))
import baseline  # noqa: E402

RESULTS_DIR = os.path.join(config.ROOT, "evaluation", "results")
WINDOWS = (0, 25, 50, 125)


def nearest_player_codes(X, Y, team, ball_xy):
    """Per frame: team (0/1) of the present slot nearest the ball, -1 if no ball or no player.

    team may be (S,) static or (N, S) per-cell labels. Ties go to the lowest slot index, as in
    baseline.nearest_player_labels (strict < while scanning slots in order).
    """
    n = X.shape[0]
    codes = np.full(n, baseline.NOBODY, dtype=np.int8)
    team = np.broadcast_to(team, X.shape)
    has_ball = ~np.isnan(ball_xy[:, 0])
    d2 = (X - ball_xy[:, :1]) ** 2 + (Y - ball_xy[:, 1:2]) ** 2
    any_player = ~np.all(np.isnan(d2), axis=1)
    rows = np.flatnonzero(has_ball & any_player)
    best = np.nanargmin(d2[rows], axis=1)
    codes[rows] = team[rows, best]
    return codes


def write_variants(prefix, codes):
    paths = []
    for window in WINDOWS:
        name = "{}_raw".format(prefix) if window == 0 else "{}_smooth{}".format(prefix, window)
        path = os.path.join(RESULTS_DIR, name + ".csv")
        baseline.write_submission(path, baseline.smooth(codes, window))
        paths.append(path)
    return paths


def check_reproduction(codes_raw):
    """Compare our raw-array labels with the committed baseline files, frame by frame."""
    report = {}
    for window in WINDOWS:
        name = "baseline_raw" if window == 0 else "baseline_smooth{}".format(window)
        path = os.path.join(RESULTS_DIR, name + ".csv")
        if not os.path.exists(path):
            continue
        published = np.loadtxt(path, delimiter=",", skiprows=1, dtype=str, usecols=1)
        ours = baseline.smooth(codes_raw, window)
        report[name] = int((published != ours).sum())
    return report


if __name__ == "__main__":
    clean = pipeline.load()
    ball = clean["ball"][:, :2]
    print("frames:", clean["X"].shape[0])

    codes_raw = nearest_player_codes(clean["X_raw"], clean["Y_raw"], clean["team_static"], ball)
    codes_clean = nearest_player_codes(clean["X"], clean["Y"], clean["team_corrected"], ball)

    print("reproduction of published baselines (frames that differ):", check_reproduction(codes_raw))
    print("raw vs clean nearest-player codes differ on {} of {} frames".format(
        int((codes_raw != codes_clean).sum()), len(codes_raw)))
    for path in write_variants("baseline_clean", codes_clean):
        print("wrote", os.path.relpath(path, config.ROOT))
