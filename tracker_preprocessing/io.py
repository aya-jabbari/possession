"""Raw ATD -> numpy arrays, metres, caching, periods.

The raw line is "<frame>:<x,y,s>;<x,y,s>;...(46 slots):<ball x,y,s>". Turning both separators into
commas makes it a plain 142-column CSV that pandas' C parser reads in seconds, instead of the
minutes a Python loop or a full kloppy load costs.
"""

import io as _io
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import config

N_COLUMNS = 1 + 3 * config.N_SLOTS + 3


def load_raw_atd(raw_path=None, n_frames=config.N_FRAMES):
    """(X, Y, S, ball) straight from the raw file, in the file's normalised 0-1 units.

    X, Y, S: (n_frames, 46) float32, NaN where a slot is absent. ball: (n_frames, 3) = x, y, s.
    Row i is video frame i (= frame_id - 1).
    """
    raw_path = raw_path or config.PATHS["atd_raw"]
    with open(raw_path) as handle:
        text = handle.read().replace(":", ",").replace(";", ",")
    table = pd.read_csv(_io.StringIO(text), header=None, dtype=np.float32,
                        engine="c").to_numpy()
    del text
    if table.shape[1] != N_COLUMNS:
        raise ValueError("expected {} columns, got {}".format(N_COLUMNS, table.shape[1]))

    rows = table[:, 0].astype(np.int64) - 1
    shape = (n_frames, config.N_SLOTS)
    X = np.full(shape, np.nan, np.float32)
    Y = np.full(shape, np.nan, np.float32)
    S = np.full(shape, np.nan, np.float32)
    ball = np.full((n_frames, 3), np.nan, np.float32)
    end = 1 + 3 * config.N_SLOTS
    X[rows] = table[:, 1:end:3]
    Y[rows] = table[:, 2:end:3]
    S[rows] = table[:, 3:end:3]
    ball[rows] = table[:, end:end + 3]
    return X, Y, S, ball


def load_slot_teams(meta_path=None):
    """(team_static (46,) int8 with 0 = home / 1 = away, (home_name, away_name)).

    The first Team in the EPTS metadata is the home side (Barcelona), as in starter/baseline.py.
    """
    root = ET.parse(meta_path or config.PATHS["atd_meta"]).getroot()
    teams = list(root.iter("Team"))
    home_id = teams[0].get("id")
    slots = [player.get("teamId") for player in root.iter("Player")]
    if len(slots) != config.N_SLOTS:
        raise ValueError("expected {} slots, found {}".format(config.N_SLOTS, len(slots)))
    team = np.array([0 if t == home_id else 1 for t in slots], dtype=np.int8)
    return team, tuple(t.findtext("Name") for t in teams)


def to_metres(X, Y, length=config.PITCH_LENGTH, width=config.PITCH_WIDTH):
    """Normalised 0-1 -> metres on the real pitch. Returns new arrays."""
    return X * np.float32(length), Y * np.float32(width)


def period_ids(n_frames=config.N_FRAMES):
    """(n_frames,) int8: pre-match, first half, break, second half, post-match."""
    spans = config.half_video_spans()
    (a, b), (c, d) = spans[1], spans[2]
    pid = np.full(n_frames, config.PERIOD_PRE, dtype=np.int8)
    pid[a:b + 1] = config.PERIOD_FIRST
    pid[b + 1:c] = config.PERIOD_BREAK
    pid[c:d + 1] = config.PERIOD_SECOND
    pid[d + 1:] = config.PERIOD_POST
    return pid


def save_cache(path, **arrays):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_cache(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def load_raw_cached(cache_path=config.RAW_CACHE, raw_path=None, meta_path=None, rebuild=False):
    """Raw arrays (normalised units), parsed once and cached as .npz next to the outputs."""
    if os.path.exists(cache_path) and not rebuild:
        return load_cache(cache_path)
    X, Y, S, ball = load_raw_atd(raw_path)
    team, names = load_slot_teams(meta_path)
    arrays = dict(X=X, Y=Y, S=S, ball=ball, team_static=team, team_names=np.array(names))
    save_cache(cache_path, **arrays)
    return arrays
