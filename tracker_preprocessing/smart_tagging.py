"""Smart Tagging events used by the preprocessing: kickoff windows, scoring teams, kicking teams.

Uses starter/load_smart_tagging.py to read the XML (seconds x 25 = video frame, no offset). Two
facts from starter/01_smart_tagging.ipynb shape this module:

- Every kickoff is tagged with Team = "N/A", so the kicking team must come from elsewhere:
    * after a goal, the team that conceded kicks off (the GOALS tag carries the scorer);
    * at a half start, the team of the first in-possession phase tagged after the kickoff.
- A tag is a ~5 s window that opens ~3.5 s *before* the real restart, not the instant itself.
  The exact kickoff frame is therefore found in the tracking data (kickoff.py).
"""

import os
import sys

from . import config

sys.path.insert(0, os.path.join(config.ROOT, "starter"))
import load_smart_tagging  # noqa: E402

# Phase codes that describe the team *without* the ball. Any other team-tagged phase starting
# after a kickoff is taken as the kicking team's possession.
DEFENDING_CODES = ("defending in", "defensive transition")


def load_events():
    return load_smart_tagging.load()


def team_index(name, team_names):
    """'Barcelona' -> 0, 'Atletic Club' -> 1 (metadata order); None for N/A or unknown."""
    names = [str(n).lower() for n in team_names]
    return names.index(name.lower()) if name and name.lower() in names else None


def kickoff_events(events, team_names, search_frames=500):
    """List of kickoff dicts: window, type, half, kicking team (0/1 or None) and its source."""
    goals = [e for e in events if e["code"].lower() == "goals"]
    out = []
    for e in events:
        kind = e["tags"].get("Type", "")
        if e["code"].lower() != "set pieces" or not kind.lower().startswith("kick off"):
            continue
        k = dict(window_start=e["start_frame"], window_end=e["end_frame"], type=kind,
                 half=e["tags"].get("Half"), kicking_team=None, kicking_source=None)
        if "after goal" in kind.lower():
            # The goal interval runs from the goal to the restart, so it overlaps the window.
            near = [g for g in goals if g["start_frame"] <= e["end_frame"]
                    and g["end_frame"] >= e["start_frame"] - 250]
            if near:
                g = max(near, key=lambda g: g["end_frame"])
                scorer = team_index(g["tags"].get("Team"), team_names)
                if scorer is not None:
                    k["kicking_team"] = 1 - scorer
                    k["kicking_source"] = "conceded goal ({} scored)".format(g["tags"].get("Team"))
        else:
            after = sorted((p for p in events
                            if e["start_frame"] <= p["start_frame"] <= e["end_frame"] + search_frames
                            and team_index(p["tags"].get("Team"), team_names) is not None
                            and not p["code"].lower().startswith(DEFENDING_CODES)),
                           key=lambda p: p["start_frame"])
            if after:
                k["kicking_team"] = team_index(after[0]["tags"]["Team"], team_names)
                k["kicking_source"] = "first possession phase: {} ({})".format(
                    after[0]["code"], after[0]["tags"]["Team"])
        out.append(k)
    return out
