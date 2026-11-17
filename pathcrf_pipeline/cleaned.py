"""Read the teammate's cleaned tracking without altering its data or code."""
import numpy as np

from games import GAME, GAMES, half_video_blocks
from . import ROOT
from .prepare import load_tracking, make_window, file_sha256


def load_clean_tracking():
    from tracker_preprocessing.pipeline import OUT_NPZ
    from starter.ball_interpolation import interpolate_gaps
    data = load_tracking()
    with np.load(OUT_NPZ) as z:
        clean = {k:z[k] for k in ('X','Y','ball','team_static','team_corrected',
                                  'tracklet_id','glide_flag','interp_flag')}
    pitch = np.asarray(GAMES[GAME]['pitch'],np.float32)
    positions = np.stack([clean['X'],clean['Y']],axis=-1)/pitch
    if positions.shape != data['positions'].shape:
        raise ValueError('Clean/raw shape mismatch')
    if not np.array_equal(clean['team_static'],data['team']):
        raise ValueError('Clean/raw team order mismatch')
    # Check frame alignment and unit conversion against our independent raw parser.
    observed = ~clean['glide_flag'] & ~clean['interp_flag'] & np.isfinite(positions).all(-1)
    if not np.allclose(positions[observed],data['positions'][observed],atol=2e-7):
        raise ValueError('Unexpected position changes or frame alignment')
    ball_observed = clean['ball'][:,:2]/pitch
    if not np.allclose(ball_observed,data['ball'],equal_nan=True,atol=2e-7):
        raise ValueError('Clean ball is not aligned to raw tracking')
    ball = ball_observed.copy()
    interpolated = np.zeros(len(ball),bool)
    # Teammate's short-gap interpolation, separately inside each half.
    for _,a,b in half_video_blocks(GAME):
        x,y,filled = interpolate_gaps(clean['ball'][a:b+1,0],clean['ball'][a:b+1,1])
        ball[a:b+1] = np.stack([x,y],axis=-1)/pitch
        interpolated[a:b+1] = filled
    data.update(positions=positions,ball=ball,ball_observed=ball_observed,
                ball_interpolated=interpolated,tracklet_id=clean['tracklet_id'],
                team_corrected=clean['team_corrected'])
    sources = [ROOT/'tracker_preprocessing'/name for name in (
        'pipeline.py','config.py','spikes_jumps.py','tracklets.py','interpolation.py',
        'stitching.py','duplicates.py','team_labels.py','kickoff.py','io.py','bounds.py',
        'smart_tagging.py','utils.py')]
    sources += [ROOT/'starter'/'ball_interpolation.py']
    data['provenance'] = {'clean_npz_sha256':file_sha256(OUT_NPZ),
        'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in sources},
        'ball_interpolated_frames':int(interpolated.sum()),
        'masked_glide_cells':int(clean['glide_flag'].sum()),
        'derivatives':'within one complete tracklet only; no gap filling',
        'goalkeepers':'unchanged positional per-window fallback',
        'rules':'unchanged rules algorithm applied to cleaned positions and interpolated ball',
        'out_of_bounds_module':'not substituted; retains established rule layer for controlled comparison'}
    return data


def prepare_clean_window(data,start,end,min_team_players=8):
    xy = data['positions'][start:end].copy()
    tid = data['tracklet_id'][start:end]
    labels = data['team_corrected'][start:end]
    stable = (tid[0]>=0) & (tid==tid[0]).all(axis=0)
    stable &= (labels[0]>=0) & (labels==labels[0]).all(axis=0)
    xy[:,~stable] = np.nan
    # The underlying adapter computes movement only after this continuity check.
    return make_window(xy,labels[0],min_team_players,max_gap=0)
