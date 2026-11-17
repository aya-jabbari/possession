"""Counts and before/after summaries. Every number in the write-up comes from here."""

import numpy as np
import pandas as pd

from . import config


def present_mask(X):
    return ~np.isnan(X)


def present_per_frame(X):
    return present_mask(X).sum(axis=1)


def team_counts(X, team, weight=None):
    """(home (N,), away (N,)) present slots per team.

    team: (S,) static labels or (N, S) per-cell labels. weight: optional (N, S) count weights.
    """
    present = present_mask(X)
    team = np.broadcast_to(team, X.shape)
    w = present.astype(np.float32) if weight is None else np.where(present, weight, 0)
    return (np.where(team == 0, w, 0).sum(axis=1), np.where(team == 1, w, 0).sum(axis=1))


def slot_occupancy(X):
    """Per slot: frames active, number of active runs, longest run."""
    from .utils import runs_of_true
    rows = []
    for s in range(X.shape[1]):
        a, b = runs_of_true(~np.isnan(X[:, s]))
        lengths = b - a + 1
        rows.append(dict(slot=s + 1, frames=int(lengths.sum()), runs=len(lengths),
                         longest=int(lengths.max()) if len(lengths) else 0))
    return pd.DataFrame(rows).set_index("slot")


def over_eleven(home, away, mask=None, limit=config.MAX_PER_TEAM):
    over = (home > limit + 1e-6) | (away > limit + 1e-6)
    return int(over[mask].sum()) if mask is not None else int(over.sum())


def length_summary(lengths):
    lengths = np.asarray(lengths)
    if len(lengths) == 0:
        return {}
    p = np.percentile(lengths, [10, 50, 90])
    return dict(count=int(len(lengths)), p10=float(p[0]), median=float(p[1]), p90=float(p[2]),
                mean=float(lengths.mean()))


def summary(X, team, play_mask, weight=None):
    """One-line state of the data on the graded play periods."""
    present = present_per_frame(X)[play_mask]
    home, away = team_counts(X, team, weight)
    return dict(present_mean=float(present.mean()), present_p5=float(np.percentile(present, 5)),
                home_mean=float(home[play_mask].mean()), away_mean=float(away[play_mask].mean()),
                frames_over_11=over_eleven(home, away, play_mask),
                frames_home_over_11=int((home[play_mask] > 11 + 1e-6).sum()),
                frames_away_over_11=int((away[play_mask] > 11 + 1e-6).sum()))


def report(before, after):
    """DataFrame comparing two summary() dicts."""
    return pd.DataFrame({"before": before, "after": after})
