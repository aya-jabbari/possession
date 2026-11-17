"""Layer 2, step 5: link tracklets that are probably the same person (Hungarian assignment).

When the tracker loses someone and re-acquires them, the continuation usually appears in a
*different* slot a little later. Stitching links the tracklet that ended to the tracklet that
started, when the start is where the end was heading.

Every (end i, start j) pair with 0 < start_j - end_i <= STITCH_MAX_GAP in the same period is a
candidate. Its cost is the distance between where i would be at start_j (extrapolated from its
end velocity, capped) and where j actually starts. A pair is impossible when j starts further away
than a player could run in the gap, or when the cost exceeds a budget that grows with the gap.
Differing static team labels add a penalty, not a ban -- the label may be what is wrong.

Each end may link to at most one start and vice versa, so this is an assignment problem. The
candidate graph splits into small independent components; each is solved exactly with
scipy.optimize.linear_sum_assignment, which gives the global optimum of the whole match.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import config
from .utils import compact_ids

BIG = 1e9


def candidate_pairs(table, max_gap=config.STITCH_MAX_GAP):
    """(end_idx, start_idx) row positions of every time-feasible pair, same period."""
    ends = table["end"].to_numpy()
    starts = table["start"].to_numpy()
    periods = table["period"].to_numpy()
    order = np.argsort(starts, kind="stable")
    sorted_starts = starts[order]

    lo = np.searchsorted(sorted_starts, ends + 1, side="left")
    hi = np.searchsorted(sorted_starts, ends + max_gap, side="right")
    counts = hi - lo
    end_idx = np.repeat(np.arange(len(table)), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    start_idx = order[np.repeat(lo, counts) + offsets]
    same = periods[end_idx] == periods[start_idx]
    return end_idx[same], start_idx[same]


def extrapolate(table, end_idx, gap, fps=config.FPS, cap=config.EXTRAPOLATE_MAX_FRAMES):
    """Predicted (x, y) of tracklet end_idx after `gap` frames, velocity applied for <= cap."""
    horizon = np.minimum(gap, cap) / float(fps)
    x = table["end_x"].to_numpy()[end_idx] + table["end_vx"].to_numpy()[end_idx] * horizon
    y = table["end_y"].to_numpy()[end_idx] + table["end_vy"].to_numpy()[end_idx] * horizon
    return x, y


def pair_costs(table, end_idx, start_idx, fps=config.FPS, max_speed=config.MAX_PLAYER_SPEED,
               noise=config.POSITION_NOISE, base=config.STITCH_BASE_COST,
               per_second=config.STITCH_COST_PER_SECOND, team_penalty=config.STITCH_TEAM_PENALTY,
               team=None):
    """Cost per candidate pair, BIG where the link is impossible.

    `team` overrides the per-tracklet label used for the penalty (default: team_static).
    """
    gap = table["start"].to_numpy()[start_idx] - table["end"].to_numpy()[end_idx]
    sx = table["start_x"].to_numpy()[start_idx]
    sy = table["start_y"].to_numpy()[start_idx]
    reach = np.hypot(sx - table["end_x"].to_numpy()[end_idx],
                     sy - table["end_y"].to_numpy()[end_idx])
    px, py = extrapolate(table, end_idx, gap, fps)
    cost = np.hypot(sx - px, sy - py)

    labels = table["team_static"].to_numpy() if team is None else np.asarray(team)
    differ = labels[end_idx] != labels[start_idx]
    if np.isfinite(team_penalty):
        cost = cost + team_penalty * differ
        allowed = np.ones(len(cost), dtype=bool)
    else:
        allowed = ~differ

    budget = base + per_second * gap / float(fps)
    feasible = allowed & (reach <= max_speed * gap / fps + noise) & (cost <= budget)
    return np.where(feasible, cost, BIG), gap


def solve_assignment(end_idx, start_idx, cost):
    """Optimal one-to-one links among feasible pairs: list of (end_idx, start_idx, cost)."""
    keep = cost < BIG
    end_idx, start_idx, cost = end_idx[keep], start_idx[keep], cost[keep]
    if len(cost) == 0:
        return []

    e_nodes, e_inv = np.unique(end_idx, return_inverse=True)
    s_nodes, s_inv = np.unique(start_idx, return_inverse=True)
    n_e, n_s = len(e_nodes), len(s_nodes)
    graph = coo_matrix((np.ones(len(cost)), (e_inv, n_e + s_inv)), shape=(n_e + n_s,) * 2)
    _, comp = connected_components(graph, directed=False)
    edge_comp = comp[e_inv]

    links = []
    order = np.argsort(edge_comp, kind="stable")
    bounds = np.flatnonzero(np.diff(edge_comp[order])) + 1
    for edges in np.split(order, bounds):
        if len(edges) == 1:
            k = edges[0]
            links.append((end_idx[k], start_idx[k], cost[k]))
            continue
        rows, r_inv = np.unique(e_inv[edges], return_inverse=True)
        cols, c_inv = np.unique(s_inv[edges], return_inverse=True)
        matrix = np.full((len(rows), len(cols)), BIG)
        matrix[r_inv, c_inv] = cost[edges]
        r, c = linear_sum_assignment(matrix)
        for i, j in zip(r, c):
            if matrix[i, j] < BIG:
                links.append((e_nodes[rows[i]], s_nodes[cols[j]], matrix[i, j]))
    return links


def stitch_tracklets(table, team=None, **cost_kwargs):
    """(stitched id per tracklet row (k,), links) -- chains of linked tracklets share an id."""
    end_idx, start_idx = candidate_pairs(table)
    cost, _ = pair_costs(table, end_idx, start_idx, team=team, **cost_kwargs)
    links = solve_assignment(end_idx, start_idx, cost)

    root = np.arange(len(table))
    starts = table["start"].to_numpy()
    # Links run forward in time, so processing them by the start of the later tracklet
    # guarantees the earlier tracklet's root is already final.
    for i, j, _ in sorted(links, key=lambda link: starts[link[1]]):
        root[j] = root[i]
    stitched, _ = compact_ids(root)
    return stitched, links


def to_frame_array(tid, stitched_per_tid):
    """(N, S) stitched_track_id from the tracklet-id array; -1 where absent."""
    out = np.full(tid.shape, -1, dtype=np.int32)
    valid = tid >= 0
    out[valid] = stitched_per_tid[tid[valid]]
    return out
