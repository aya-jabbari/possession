"""The tracklet table: one row per tracklet, everything the stitching and voting steps need.

Built once from the (N, S) tracklet-id array. Tracklets are contiguous inside one slot, so a
tracklet's start/end positions and edge velocities can be read straight from that slot's column.
"""

import numpy as np
import pandas as pd

from . import config


def _cells_by_tracklet(tid):
    """Present cells sorted by (tracklet, time): (ids, t, s)."""
    t_idx, s_idx = np.nonzero(tid >= 0)
    ids = tid[t_idx, s_idx]
    order = np.lexsort((t_idx, ids))
    return ids[order], t_idx[order], s_idx[order]


def velocity_at_edge(X, Y, slot, start, end, k, fps, side):
    """Mean velocity over the first ('start') or last ('end') k frames of tracklets, m/s.

    Vectorised over arrays of tracklets; k is shortened for short tracklets, 0 for single frames.
    """
    k_eff = np.minimum(k, end - start)
    a = end - k_eff if side == "end" else start
    b = a + k_eff
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = np.where(k_eff > 0, (X[b, slot] - X[a, slot]) * fps / np.maximum(k_eff, 1), 0.0)
        vy = np.where(k_eff > 0, (Y[b, slot] - Y[a, slot]) * fps / np.maximum(k_eff, 1), 0.0)
    return vx.astype(np.float32), vy.astype(np.float32)


def build_tracklet_table(tid, X, Y, team_static, period_id, fps=config.FPS,
                         edge_k=config.EDGE_VEL_FRAMES, length=config.PITCH_LENGTH,
                         width=config.PITCH_WIDTH, oob_margin=config.OOB_MARGIN,
                         band=config.TOUCHLINE_BAND):
    """DataFrame indexed by tracklet id.

    Columns: slot, start, end, length, period, team_static, start_x/y, end_x/y, start_vx/vy,
    end_vx/vy, median_x, median_y, frac_oob, frac_touchline, mean_speed (1 s sampling).
    """
    ids, t, s = _cells_by_tracklet(tid)
    x, y = X[t, s], Y[t, s]
    uniq, first, counts = np.unique(ids, return_index=True, return_counts=True)
    last = first + counts - 1
    slot, start, end = s[first], t[first], t[last]

    table = pd.DataFrame({
        "slot": slot.astype(np.int16), "start": start, "end": end,
        "length": counts, "period": period_id[start],
        "team_static": team_static[slot],
        "start_x": x[first], "start_y": y[first], "end_x": x[last], "end_y": y[last],
    }, index=pd.Index(uniq, name="tid"))

    svx, svy = velocity_at_edge(X, Y, slot, start, end, edge_k, fps, "start")
    evx, evy = velocity_at_edge(X, Y, slot, start, end, edge_k, fps, "end")
    table["start_vx"], table["start_vy"], table["end_vx"], table["end_vy"] = svx, svy, evx, evy

    oob = (x < -oob_margin) | (x > length + oob_margin) | (y < -oob_margin) | (y > width + oob_margin)
    touch = (y < band) | (y > width - band)
    cells = pd.DataFrame({"tid": ids, "x": x, "y": y, "oob": oob, "touch": touch})
    grouped = cells.groupby("tid", sort=True)
    table["median_x"] = grouped["x"].median().to_numpy()
    table["median_y"] = grouped["y"].median().to_numpy()
    table["frac_oob"] = grouped["oob"].mean().to_numpy()
    table["frac_touchline"] = grouped["touch"].mean().to_numpy()

    # Mean speed sampled once per second, so tracker jitter does not inflate the path length.
    start_of_cell = np.repeat(start, counts)
    sampled = ((t - start_of_cell) % fps) == 0
    sid, sx, sy = ids[sampled], x[sampled], y[sampled]
    same = sid[1:] == sid[:-1]
    step = np.hypot(np.diff(sx), np.diff(sy))[same]
    path = np.bincount(np.searchsorted(uniq, sid[1:][same]), weights=step, minlength=len(uniq))
    duration = np.maximum(counts - 1, 1) / float(fps)
    table["mean_speed"] = np.where(counts > fps, path / duration, np.nan)
    return table
