"""Layer 2, step 8: team labels from kickoff formations (strong evidence, overrides the label).

The Laws of the Game fix where everyone stands at a kickoff:
  - every player is in his own half;
  - only the kicking team may be inside the centre circle (opponents stay >= 9.15 m from the ball).

So at the frame just before each kickoff, a slot's position tells its team, with no reference to
the static label. Smart Tagging gives the kickoff windows and the kicking team
(smart_tagging.kickoff_events); this module times the kick, applies the rules, and overrides the
team of the tracklet(s) that slot is on.

Rules, in priority order, for each slot present at the evaluation frame:
  1. off the pitch                         -> undecided
  2. >= HALFWAY_MARGIN from the halfway line -> team of that half          (side rule)
  3. within KICK_TAKER_RADIUS (3 m) of the centre spot -> kicking team (circle rule). Slots
     elsewhere in the circle near the line are undecided: that is where the referee stands.
  4. otherwise (on the line, at the circle edge) -> undecided
  then
  5. movement: a non-goalkeeper slot must move >= KICKOFF_MOVE_MIN within 5 s of the kick, or it
     is not attached to a player (seen: a static away-labelled slot near the home goal). The
     goalkeeper is exempt -- identified as the *only* slot in that penalty area.
  6. at most 11 per team: if the decisions put more than 11 slots on a team, its circle-rule
     decisions are dropped (most likely the referee standing near the centre); if it is still over
     11, none of that team's decisions at this kickoff are used.
"""

import numpy as np
import pandas as pd

from . import config

CX, CY = config.PITCH_LENGTH / 2.0, config.PITCH_WIDTH / 2.0


def detect_kickoff_frame(window_start, window_end, ball):
    """(kick frame, source). The frame in the tag window where the visible ball is nearest the
    centre spot, if it comes within KICKOFF_BALL_MAX_DIST; else window_start + fallback offset."""
    lo, hi = max(window_start, 0), min(window_end, len(ball) - 1)
    d = np.hypot(ball[lo:hi + 1, 0] - CX, ball[lo:hi + 1, 1] - CY)
    if np.any(~np.isnan(d)) and np.nanmin(d) <= config.KICKOFF_BALL_MAX_DIST:
        return int(lo + np.nanargmin(d)), "ball nearest centre spot"
    return int(window_start + config.KICKOFF_FALLBACK_OFFSET), "fallback offset (ball not seen)"


def side_teams(x, team_static):
    """(team on the left, agreement share) from the static labels of slots clearly in each half."""
    clear = np.abs(x - CX) >= config.HALFWAY_MARGIN
    left = x < CX
    lab = team_static
    home_left = ((lab == 0) & left & clear).sum() + ((lab == 1) & ~left & clear).sum()
    away_left = ((lab == 1) & left & clear).sum() + ((lab == 0) & ~left & clear).sum()
    team_left = 0 if home_left >= away_left else 1
    n = clear.sum()
    return team_left, (max(home_left, away_left) / n if n else 0.0)


def goalkeepers(x, y):
    """Bool per slot: the only slot inside its penalty area (an area with 2+ slots has none)."""
    in_y = np.abs(y - CY) <= config.PENALTY_AREA_WIDTH / 2.0
    left_box = in_y & (x <= config.PENALTY_AREA_DEPTH)
    right_box = in_y & (x >= config.PITCH_LENGTH - config.PENALTY_AREA_DEPTH)
    gk = np.zeros(len(x), dtype=bool)
    for box in (left_box, right_box):
        if box.sum() == 1:
            gk |= box
    return gk


def evaluate_kickoff(k, X, Y, tid, team_static, ball, count_weight):
    """Rows (one per present slot) describing the decision at one kickoff."""
    kick, timing = detect_kickoff_frame(k["window_start"], k["window_end"], ball)
    f = kick - config.KICKOFF_EVAL_BEFORE
    slots = np.flatnonzero(~np.isnan(X[f]))
    x, y = X[f, slots], Y[f, slots]
    lab = team_static[slots]
    team_left, agreement = side_teams(x, lab)
    gk = goalkeepers(x, y)
    r = np.hypot(x - CX, y - CY)
    line = np.abs(x - CX)
    off = ((x < -1) | (x > config.PITCH_LENGTH + 1) | (y < -1) | (y > config.PITCH_WIDTH + 1))

    # Cross-check the Smart Tagging kicking team against the formation: if most slots inside the
    # circle carry the *other* static label, the two sources disagree and the circle rule is not
    # used at this kickoff (seen at the kickoff after the goal at 62012: Smart Tagging implies
    # Barcelona kicks off, but 4 away-labelled slots stand in the circle and all other away slots
    # are in their half -- an Athletic kickoff formation).
    kicking = k["kicking_team"]
    in_circle = r <= config.CENTRE_CIRCLE_RADIUS - config.CIRCLE_INNER_MARGIN
    at_spot = r <= config.KICK_TAKER_RADIUS
    kicking_disputed = False
    if kicking is not None and in_circle.any():
        agree = (lab[in_circle] == kicking).sum()
        if agree < (lab[in_circle] != kicking).sum():
            kicking_disputed = True
            kicking = None

    rows = []
    for i, s in enumerate(slots):
        row = dict(kick_frame=kick, timing=timing, eval_frame=f, type=k["type"], half=k["half"],
                   kicking_team=k["kicking_team"], kicking_disputed=kicking_disputed,
                   slot=int(s) + 1, x=float(x[i]), y=float(y[i]),
                   r_centre=float(r[i]), dist_halfway=float(line[i]), team_static=int(lab[i]),
                   goalkeeper=bool(gk[i]), side_agreement=float(agreement), rule=None,
                   team_kickoff=None, moved_m=np.nan, status=None,
                   tracklets=sorted({int(tid[f, s]), int(tid[kick, s])} - {-1}))
        if agreement < config.KICKOFF_MIN_AGREEMENT:
            row["status"] = "skipped: frame is not a kickoff formation"
        elif off[i]:
            row["status"] = "skipped: off the pitch"
        elif line[i] >= config.HALFWAY_MARGIN:
            row["rule"] = "side"
            row["team_kickoff"] = team_left if x[i] < CX else 1 - team_left
        elif at_spot[i]:
            if kicking_disputed:
                row["status"] = "skipped: kicking team disputed by the formation"
            elif kicking is None:
                row["status"] = "skipped: kicking team unknown"
            else:
                row["rule"] = "circle"
                row["team_kickoff"] = int(kicking)
        elif in_circle[i]:
            row["status"] = "skipped: in the circle but away from the spot (kick-taker or referee?)"
        else:
            row["status"] = "skipped: on the halfway line / circle edge"

        if row["team_kickoff"] is not None:
            t_kick = tid[kick, s]
            if t_kick < 0:
                row["status"] = "skipped: slot absent at the kick"
                row["team_kickoff"] = None
            else:
                seg = slice(kick, min(kick + config.KICKOFF_MOVE_FRAMES, len(X)))
                same = tid[seg, s] == t_kick
                disp = np.hypot(X[seg, s][same] - X[f, s], Y[seg, s][same] - Y[f, s])
                row["moved_m"] = float(np.nanmax(disp)) if same.any() else 0.0
                if not gk[i] and row["moved_m"] < config.KICKOFF_MOVE_MIN:
                    row["status"] = "skipped: not moving (not attached to a player)"
                    row["team_kickoff"] = None
        rows.append(row)

    # At most 11 per team at this kickoff, counting every slot on the pitch: decided slots with
    # their kickoff team, undecided slots with their current label (duplicates count once).
    def team_count(team):
        total = 0.0
        for r_ in rows:
            label = r_["team_kickoff"] if r_["team_kickoff"] is not None else r_["team_static"]
            if label == team and not str(r_["status"]).startswith("skipped: off the pitch"):
                total += count_weight[f, r_["slot"] - 1]
        return total

    for team in (0, 1):
        if team_count(team) > config.MAX_PER_TEAM + 1e-6:
            for r_ in rows:   # first drop flips *into* this team made by the circle rule
                if r_["team_kickoff"] == team and r_["rule"] == "circle" and r_["team_static"] != team:
                    r_["team_kickoff"], r_["status"] = None, "skipped: would make 12 on a team"
        if team_count(team) > config.MAX_PER_TEAM + 1e-6:
            for r_ in rows:   # then any remaining flip into this team
                if r_["team_kickoff"] == team and r_["team_static"] != team:
                    r_["team_kickoff"], r_["status"] = None, "skipped: would make 12 on a team"

    for r_ in rows:
        if r_["team_kickoff"] is not None:
            r_["status"] = "confirmed" if r_["team_kickoff"] == r_["team_static"] else "flipped"
    return rows


def kickoff_evidence(kickoffs, X, Y, tid, team_static, ball, count_weight):
    """DataFrame of every (kickoff, slot) decision."""
    rows = []
    for n, k in enumerate(kickoffs):
        for r_ in evaluate_kickoff(k, X, Y, tid, team_static, ball, count_weight):
            r_["kickoff"] = n
            rows.append(r_)
    return pd.DataFrame(rows)


def apply_kickoff_evidence(evidence, tid, team_frames, conf_frames, n_tracklets):
    """Override the team of every tracklet with a kickoff decision. Returns (team, conf, info).

    A tracklet that received contradictory decisions at two kickoffs is left unchanged.
    """
    decided = evidence[evidence["team_kickoff"].notna()]
    votes = {}
    for _, r_ in decided.iterrows():
        for t in r_["tracklets"]:
            votes.setdefault(t, set()).add(int(r_["team_kickoff"]))
    override = np.full(n_tracklets, -1, dtype=np.int8)
    conflicts = [t for t, v in votes.items() if len(v) > 1]
    for t, v in votes.items():
        if len(v) == 1:
            override[t] = v.pop()

    team_frames = team_frames.copy()
    conf_frames = conf_frames.copy()
    valid = tid >= 0
    hit = np.zeros(tid.shape, dtype=bool)
    hit[valid] = override[tid[valid]] >= 0
    changed = hit & (team_frames != override[np.where(valid, tid, 0)])
    team_frames[hit] = override[tid[hit]]
    conf_frames[hit] = 1.0
    info = dict(tracklets_decided=int((override >= 0).sum()), tracklet_conflicts=len(conflicts),
                cells_overridden=int(hit.sum()), cells_changed=int(changed.sum()))
    return team_frames, conf_frames, override, info
