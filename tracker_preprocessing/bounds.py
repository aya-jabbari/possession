"""Layer 1, step 4: out-of-bounds positions and likely non-players. Flags only, nothing deleted.

Referees, linesmen and people by the touchline are tracked too, and every slot carries a team
label, so they can leak into team-level features. They are flagged here so later layers can
down-weight them; goalkeepers are also slow, which is why "static" is a flag and not a removal.
"""

import numpy as np

from . import config


def out_of_bounds_mask(X, Y, length=config.PITCH_LENGTH, width=config.PITCH_WIDTH,
                       margin=config.OOB_MARGIN):
    """(N, S) bool: positions more than `margin` metres outside the pitch."""
    with np.errstate(invalid="ignore"):
        return (X < -margin) | (X > length + margin) | (Y < -margin) | (Y > width + margin)


def touchline_tracklets(table, fraction=config.TOUCHLINE_FRACTION,
                        min_frames=config.MIN_FLAG_FRAMES):
    """Bool Series: long tracklets that live along a touchline (linesman-like)."""
    return (table["length"] >= min_frames) & (table["frac_touchline"] >= fraction)


def low_motion_tracklets(table, max_speed=config.LOW_MOTION_SPEED,
                         min_frames=config.MIN_FLAG_FRAMES):
    """Bool Series: long tracklets that barely move (could be a goalkeeper -- a flag only)."""
    return (table["length"] >= min_frames) & (table["mean_speed"] < max_speed)


def outside_tracklets(table, fraction=0.5):
    """Bool Series: tracklets spending at least `fraction` of their life out of bounds."""
    return table["frac_oob"] >= fraction


def flag_tracklets(table):
    """Adds flag_touchline, flag_low_motion, flag_outside columns to the tracklet table."""
    table = table.copy()
    table["flag_touchline"] = touchline_tracklets(table)
    table["flag_low_motion"] = low_motion_tracklets(table)
    table["flag_outside"] = outside_tracklets(table)
    return table
