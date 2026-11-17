"""Every constant and threshold in one place.

Distances are metres, durations are frames (25 fps) unless the name says otherwise. Each threshold
carries the reason for its value, so changing one is a decision rather than a guess.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from games import GAME, GAMES, DATA_DIR, asset_paths  # noqa: E402

# ---------------------------------------------------------------- match constants
PITCH_LENGTH, PITCH_WIDTH = GAMES[GAME]["pitch"]   # 105.3 x 68.0 m; raw is normalised 0-1
FPS = GAMES[GAME]["fps"]                          # 25
N_FRAMES = GAMES[GAME]["n_video_frames"]          # 199319
N_SLOTS = 46

PATHS = asset_paths(GAME, source="tactical")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
RAW_CACHE = os.path.join(PROCESSED_DIR, "{}_tactical_atd_raw.npz".format(GAME))

# Period ids. Nothing is interpolated or stitched across a period boundary.
PERIOD_PRE, PERIOD_FIRST, PERIOD_BREAK, PERIOD_SECOND, PERIOD_POST = 0, 1, 2, 3, 4
PLAY_PERIODS = (PERIOD_FIRST, PERIOD_SECOND)


def half_video_spans(game=GAME):
    """{1: (first, last), 2: (first, last)} video frames of each half, derived from games.py.

    games.py stores each half as an IdFrame span plus a per-half offset; video = id - offset.
    """
    entry = GAMES[game]
    return {half: (lo - entry["offsets"][half], hi - entry["offsets"][half])
            for half, (lo, hi) in entry["halves"].items()}


# ---------------------------------------------------------------- Layer 1: spikes and jumps
# The fastest recorded sprint (Mbappe, 37.6 km/h = 10.4 m/s) is below 11 m/s (39.6 km/h). Per
# frame that is 0.44 m, which is close to the tracker's own positional jitter, so a noise margin
# is added before a step is called physically impossible:
#     threshold = MAX_PLAYER_SPEED / FPS + POSITION_NOISE = 0.44 + 0.30 = 0.74 m per frame.
# Measured on the full match (play periods): per-frame step is 0.05 m median, 0.26 m at the 99th
# and 0.35 m at the 99.9th percentile, so 0.3 m of margin sits well above the jitter and still
# far below a genuine identity change.
MAX_PLAYER_SPEED = 11.0          # m/s
POSITION_NOISE = 0.3             # m
SPIKE_MAX_FRAMES = 2             # a jump away and back within this many frames is noise

# ---------------------------------------------------------------- Layer 1: interpolation
# Measured: the raw file has no gap shorter than 51 frames -- the tracker already bridges losses
# of up to 2 s itself. So in practice this step only fills short holes created by masking spikes
# and glides, and only when both sides are the same person (the plausibility test).
MAX_INTERP_GAP = 10              # frames (0.4 s); longer gaps stay NaN

# ---------------------------------------------------------------- Layer 1: bounds flags
OOB_MARGIN = 3.0                 # m outside the lines before a position is "out of bounds"
TOUCHLINE_BAND = 3.0             # m from a touchline
TOUCHLINE_FRACTION = 0.9         # share of a tracklet's frames inside that band
LOW_MOTION_SPEED = 0.5           # m/s mean speed (1 s sampling) below which a tracklet is static
MIN_FLAG_FRAMES = 250            # only tracklets of 10 s or more get touchline / static flags

# ---------------------------------------------------------------- Layer 2: stitching
EDGE_VEL_FRAMES = 10             # frames averaged for a tracklet's start/end velocity
STITCH_MAX_GAP = 50              # frames (2 s) between an end and a start
EXTRAPOLATE_MAX_FRAMES = 12      # velocity extrapolation is capped -- players do not run straight
STITCH_BASE_COST = 1.5           # m accepted at zero gap ...
STITCH_COST_PER_SECOND = 3.0     # ... plus this per second of gap
# Originally a soft 1 m penalty. On the full match that let 374 of 582 links join slots with
# different labels, and relabelling those mixed tracks tripled the frames with >11 per team -- the
# static label is more reliable than a proximity link in a crowd. So a cross-label link is now
# forbidden by default; set a finite value to experiment.
STITCH_TEAM_PENALTY = float("inf")

# ---------------------------------------------------------------- Layer 2: duplicates
DUP_MAX_DIST = 0.75              # m: closer than this in a frame makes a candidate pair
DUP_MIN_FRAMES = 25              # a full-score duplicate run lasts at least 1 s
DUP_VEL_SCALE = 1.0              # m/s scale of the velocity-difference term
DUP_STATIC_SPEED = 0.5           # m/s: below this, velocity similarity carries no information
DUP_ONSET_FRAMES = 5             # "appeared on top": a slot whose tracklet began this recently
DUP_SCORE_THRESHOLD = 0.6        # run score at or above which the pair is one person

# ---------------------------------------------------------------- Layer 2: team labels
NEIGHBOUR_K = 4                  # nearest present slots used by the neighbour vote
TEAM_MIN_TRACK_FRAMES = 250      # tracks shorter than 10 s get proportionally weaker votes
NEIGHBOUR_LLR_CLIP = 4.0
PRIOR_STRENGTH = 3.0             # log-odds behind the original static label
W_NEIGHBOUR = 1.0
W_GOALKEEPER = 4.0
W_SMART_TAGGING = 1.0
GK_MIN_FRAMES = 1500             # a goalkeeper vote needs a track of 60 s or more in the half
GK_DEEPEST_FRACTION = 0.7        # ... that is the deepest player on the pitch this often
GK_MIN_PRESENT = 10              # frames with fewer present slots are ignored by the GK vote
MAX_PER_TEAM = 11

# ---------------------------------------------------------------- Layer 2: kickoff evidence
# At every kickoff each player must be in his own half, and only the kicking team may be inside
# the centre circle. Smart Tagging gives the kickoff windows (2 half starts + 1 per goal) and, for
# goals, the scoring team; the exact kickoff frame is found in the tracking data.
CENTRE_CIRCLE_RADIUS = 9.15      # m (Laws of the Game)
CIRCLE_INNER_MARGIN = 1.0        # m: "in the circle" means r <= 9.15 - 1.0. Opponents stand right
                                 # on the edge, and positions carry ~0.5 m of error (seen: a home
                                 # slot at r = 9.0 m inside its own half at the 1st-half kickoff)
HALFWAY_MARGIN = 2.0             # m: the side rule is used only this far from the halfway line
                                 # (seen: a home slot 1.1 m on the wrong side of the line)
KICK_TAKER_RADIUS = 3.0          # m: the circle rule is applied only this close to the centre spot.
                                 # Every kick-taker seen at the 6 kickoffs stood 0.5-2.3 m from the
                                 # spot; the referee usually stands inside the circle near the line
                                 # (seen: an away slot 7.7 m from the spot on the line at the 2nd-half
                                 # kickoff; relabelling it home added 1,308 frames with 12 home slots)
PENALTY_AREA_DEPTH, PENALTY_AREA_WIDTH = 16.5, 40.3
KICKOFF_BALL_MAX_DIST = 5.0      # m: the ball must come this close to the centre spot to time the kick
KICKOFF_FALLBACK_OFFSET = 85     # frames after the tag window opens (measured: 88 and 82 frames
                                 # on the two known kickoffs) when the ball is never seen
KICKOFF_EVAL_BEFORE = 12         # frames (0.5 s) before the kick at which positions are read
KICKOFF_MOVE_FRAMES = 125        # frames (5 s) after the kick for the movement check
KICKOFF_MOVE_MIN = 1.0           # m: a non-goalkeeper slot must move at least this much
KICKOFF_MIN_AGREEMENT = 0.8      # share of side-rule slots that must agree with the side majority,
                                 # otherwise the frame is not a kickoff formation and is skipped
