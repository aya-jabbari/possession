# Tracker preprocessing: cleaning the 46-slot tactical ATD

This folder holds an algorithmic cleaning layer for the tactical Automatic Tracking Data (ATD). It
covers **Layer 1** (cleaning each slot on its own) and **Layer 2** (relating slots to each other).
It does not label possessions. It produces cleaner positions, plus flags and confidence values that
the possession logic can build on.

Ground rules this code follows:

- **The raw ATD is never modified.** It is only read. Every step adds new arrays next to the raw ones.
- **No hand annotation.** Every correction comes from an algorithm, and every threshold sits in
  `config.py` with the reason for its value.
- **No per-player analysis.** Slots and tracklets are not identities. They are used only to clean
  the data, never to compute player statistics.
- **Every step can be switched off** (`--skip`), so its effect can be measured.
- **Validated on injected errors with a known answer,** not on the public 5 minutes (17 possessions
  are too few to tune anything).

---

## In a nutshell: what changed in the cleaned file

Compared with the raw ATD, `BAR-ATH_tactical_atd_clean.npz` differs as follows.

**Positions (`X`, `Y`, in metres)**
- **1,554 cells set to NaN** (602 of them during play). These are the 86 *glides*: a slot slides at
  an impossible speed from one person to another, so its positions during the slide belong to
  nobody (section 3.2).
- **Nothing else changed:** 0 spikes and 0 filled gaps, because the tracker already bridges gaps
  of up to 2 s itself.
- The raw positions are kept as `X_raw` and `Y_raw`.

**Team labels (`team_corrected`)**
- **0 changed.** They are identical to the static labels everywhere.
- **What did change is `team_confidence`:** 713,885 cells (106 tracklets) are at 1.0, because the
  kickoff check confirmed their labels (section 3.9). The 2 tracks whose goalkeeper flip was vetoed
  have their confidence lowered (section 3.8).

**New structure (IDs)**
- **2,360 tracklets** (`tracklet_id`): continuous, plausible stretches of one slot.
- **211 stitch links:** a player lost and found again in another slot is linked into one track
  (`stitched_track_id`, 2,149 tracks).

**New flags and weights (nothing is deleted)**
- **Duplicates:** 5 cases where two slots follow one person, in 225 play frames. `count_weight` =
  0.5 so that person counts once.
- **Off the pitch:** 10,850 cells (3,186 in play), `oob_flag`.
- **Suspect tracklets:** 55 look like linesmen, 93 are mostly off the pitch, and 119 barely move
  (flags in the tracklet table).
- **1 isolated jump,** in the pre-match period (`jump_flag`).

**Effect**
- **Frames with more than 11 per team** during play: 20,425 before, 20,417 after.
- **Starter baseline score** on the 5-minute ground truth: unchanged, identical to the raw baseline
  for every smoothing window (`run_baseline_clean.py`).

**What this means.** The cleaned file is mainly a better foundation. It has slide artifacts removed,
duplicate-aware counting, flags for non-players, and track IDs. The most direct gain for a model
such as PathCRF is the velocity and acceleration features, provided they are computed from the
clean `X`, `Y`. The raw slides run at 20–40 m/s, while in the clean file those cells are NaN, so the
feature code must skip or mask them. Team labels did not change, because no signal so far was
confident enough to flip one.

---

## 1. How to reproduce the results

The cleaned data is **not committed** to the repository. `data/` is gitignored, and the outputs are
derived from gated match data, so it is rebuilt locally in about 30 s.

### 1.1 Requirements

- Python 3.8 or newer (developed and run on Python 3.14.5).
- **numpy, pandas and scipy** (scipy is used by the stitching step). kloppy is **not** needed.

```bash
pip install -r requirements.txt
```

### 1.2 Data: make sure these files exist

> **Note:** before running anything, make sure the match data is unpacked in `data/tactical/`
> exactly as described in [`data/README.md`](../data/README.md), keeping the original file names.
> The pipeline needs only these three files:
>
> ```
> data/
> └─ tactical/
>    ├─ BAR-ATH_tactical_atd.xml              tracking metadata (slot -> team labels)
>    ├─ BAR-ATH_tactical_atd.txt              tracking, players and ball
>    └─ BAR-ATH_tactical_smart_tagging.xml    kickoff and goal events (section 3.9)
> ```
>
> The video (`.mp4`) and the homography are not used. If you keep the data elsewhere, point
> `MTAH_DATA_DIR` at it, as `data/README.md` explains. The outputs then go to
> `$MTAH_DATA_DIR/processed/` instead of `data/processed/`.

### 1.3 Commands (from the repository root)

```bash
python -m tracker_preprocessing.pipeline             # 1. clean the full match -> data/processed/  (~30 s)
python -m tracker_preprocessing.validate             # 2. synthetic-corruption tests (optional)
python -m tracker_preprocessing.run_baseline_clean   # 3. starter baseline on raw vs clean (optional)
python evaluation/run_evaluation.py                  # 4. score the submissions on the public 5 min (optional)
```

Only step 1 is needed to produce the cleaned data. To measure a step's effect, switch it off:
`python -m tracker_preprocessing.pipeline --skip kickoff` (step names: `spikes`, `glides`,
`interpolation`, `stitching`, `duplicates`, `team`, `kickoff`).

The first run parses the raw text file (about 6 s) and caches it as
`data/processed/BAR-ATH_tactical_atd_raw.npz`. Later runs reuse the cache.

**Check that you reproduced it.** The pipeline is deterministic, and the validation uses a fixed
seed (0). Step 1 should print these lines (the timings will differ):

```
spikes 0, glide runs 86 (1554 cells masked), isolated jumps 1
interpolated 0 gaps (0 cells); 2360 tracklets
stitching: 211 links -> 2149 tracks
duplicates: 5 runs flagged, 225 frames in play contain one
team votes: 0 tracks flipped
kickoffs: 106 tracklets decided, 0 cells changed (0 in play)
final: frames >11 in play: raw 20425 -> final 20417
```

Step 3 should report `0` differing frames for all four published baselines (the reproduction
check), and nearest-player codes that differ on `24 of 199319` frames between raw and clean.

### 1.4 What gets written, and what git sees

| Output | Location | Committed? |
|---|---|---|
| Cleaned data, tables, report, validation | `data/processed/` | No (`data/*` is gitignored) |
| Raw-array cache | `data/processed/BAR-ATH_tactical_atd_raw.npz` | No |
| Baseline-on-clean submissions | `evaluation/results/baseline_clean_*.csv` | **Yes, unless removed.** They match the `.gitignore` exception `!evaluation/results/baseline_*.csv`. They contain no ground truth (they are computed from the ATD alone), but delete or rename them if you do not want them in the repo |

### 1.5 Using the cleaned data in another model (for example PathCRF)

**Loading.** One compressed file, `data/processed/BAR-ATH_tactical_atd_clean.npz` (about 71 MB on
disk, about 400 MB in memory):

```python
import numpy as np
clean = dict(np.load("data/processed/BAR-ATH_tactical_atd_clean.npz"))
# or, from the repository root:  from tracker_preprocessing import pipeline; clean = pipeline.load()
```

**Format.** Most arrays are **(199,319 frames × 46 slots)**:
- **Row i is video frame i**, which is also submission row i. No offset is needed.
- **Column j is slot j+1** ("Track j+1" in the ATD metadata).
- A slot is a tracker seat, **not a person**: it can follow different people over the match.
- Positions are in **metres**, on a 105.3 × 68.0 pitch, with the same orientation as the raw ATD
  (the raw 0–1 coordinates multiplied by the pitch size).
- **NaN means no position:** the slot is absent, or its frame was masked as a glide.

Full list of arrays in section 5.

**Mapping to typical model inputs:**

| Model input | Take it from | Notes |
|---|---|---|
| x, y | `X`, `Y` | Cleaned positions. NaN = no position: skip or mask, never fill with 0 |
| team indicator (0/1) | `team_corrected` | 0 = home (Barcelona), 1 = away (Athletic), −1 = absent. Currently identical to the static labels (no confident flip found). `team_confidence` in [0, 1] can weight it |
| goalkeeper indicator | `BAR-ATH_tactical_tracks.csv` (`goalkeeper_vote`) + `stitched_track_id` | Not stored per frame; see the snippet below. Covers long goalkeeper tracks only |
| vx, vy, speed, accel | compute from `X`, `Y` **within one tracklet** | Never difference across a tracklet boundary (`tracklet_id` changes): that is a different person. Do not use `S_raw`, which still contains the glide speeds (20–40 m/s) |
| duplicates | `count_weight` | 0.5 for each of two slots on one person; use it when counting players |
| non-players | `oob_flag`, and the tracklet flags `flag_touchline` / `flag_outside` | Consider dropping or down-weighting these |

**Velocity and acceleration within tracklets** (frame-to-frame differences carry about
0.05 m/frame of jitter, roughly 1 m/s of noise, so smoothing is advisable):

```python
fps = 25
X, Y, tid = clean["X"], clean["Y"], clean["tracklet_id"]
same = np.zeros(tid.shape, dtype=bool)
same[1:] = (tid[1:] == tid[:-1]) & (tid[1:] >= 0)          # same person as the previous frame

vx = np.full(X.shape, np.nan, np.float32); vy = vx.copy()
vx[1:] = np.where(same[1:], (X[1:] - X[:-1]) * fps, np.nan)
vy[1:] = np.where(same[1:], (Y[1:] - Y[:-1]) * fps, np.nan)
speed = np.hypot(vx, vy)

accel = np.full(X.shape, np.nan, np.float32)
accel[1:] = np.where(same[1:], (speed[1:] - speed[:-1]) * fps, np.nan)
```

**Goalkeeper indicator per frame and slot.** Use goalkeeper tracks whose vote agrees with their
team. On this match that keeps 11 of the 13 goalkeeper tracks:
- slot 24, the home goalkeeper;
- slot 46, the away goalkeeper (at the away end in both halves).

It drops the 2 slot-46 tracks where that slot drifted to the *home* goal (frames 19808–21549 and
184439–190197). Those are the two goalkeeper flips the veto rejected (section 3.8). The indicator
covers about 250k cells; a goalkeeper outside these long tracks is not marked.

```python
import pandas as pd
tracks = pd.read_csv("data/processed/BAR-ATH_tactical_tracks.csv", index_col=0)
agree = ((tracks["goalkeeper_vote"] > 0) & (tracks["team_corrected"] == 0)) | \
        ((tracks["goalkeeper_vote"] < 0) & (tracks["team_corrected"] == 1))
goalkeeper = np.isin(clean["stitched_track_id"], tracks.index[agree])   # (199319, 46) bool
```

**Long table for inspection** (one row per frame and present slot, for a window of frames):

```python
from tracker_preprocessing import pipeline
df = pipeline.to_long_dataframe(clean, 11185, 11435)
# columns: frame, slot, X, Y, tracklet_id, stitched_track_id, dup_group_id, dup_score,
#          count_weight, team_corrected, team_confidence, interp_flag, oob_flag, team_static
```

---

## 2. What the data looked like (measured before choosing any threshold)

| Fact | Value | Consequence |
|---|---|---|
| Raw line format | `frame:x,y,s;…(46)…:ball x,y,s`, normalised 0–1 | Positions converted to metres with 105.3 × 68.0 |
| `_d` column in `to_df()` | Not in the raw file; kloppy adds it as an empty column (the XML defines only the x, y, s channels) | Ignored, as are `ball_z` and `ball_speed` |
| Static labels | 24 slots home (Barcelona), 22 slots away | The labels are per slot and never change |
| Present slots per play frame | mean 20.49, 5th percentile 14, median 22 | Missing players are normal |
| Per-frame step of a slot | median 0.05 m, 99th pct 0.26 m, 99.9th pct 0.35 m | Positions are very smooth inside a slot |
| Single-frame teleports | **none** | Identity changes do not show up as one-frame jumps |
| Impossible-speed steps (> 0.74 m per frame) | 1,641, in 87 runs: 86 runs of 3–53 frames, plus 1 single step in the pre-match period, at the edge of a slow slide moving at 0.73–0.74 m per frame | The slot *glides* at 20–40 m/s from one person to another (see 3.2) |
| Shortest gap inside a slot | **51 frames** | The tracker already bridges losses of ≤ 2 s. A lost player usually comes back in a *different* slot |
| Speed channel `_s` NaN while x, y present | 8% of play cells | Left as delivered; usually the first frames of a slot |
| Frames with > 11 slots for one team (play) | 20,425 of ~159k (12,921 home, 7,529 away) | Mostly ordinary moving players, not duplicates (see 3.6) |

---

## 3. The steps

The order is: spikes → glides/jumps → tracklets → interpolation → bounds flags → stitching →
duplicates → team labels (votes) → kickoff evidence.

### 3.1 Spikes (`spikes_jumps.detect_spikes`)

**Problem:** a slot jumps to a wrong position for 1 or 2 frames and comes straight back. That is
detector noise, not a different person, so the slot's tracklet must not be split there.

#### The "impossible step" threshold

A step is the distance a slot moves between two consecutive frames. It is called impossible above

```
MAX_PLAYER_SPEED / FPS + POSITION_NOISE = 11 / 25 + 0.30 = 0.44 + 0.30 = 0.74 m per frame
```

- **`MAX_PLAYER_SPEED = 11 m/s` (39.6 km/h).** The fastest recorded sprint is Mbappé's 37.6 km/h
  (10.4 m/s), so no real player exceeds 11 m/s.
- **`POSITION_NOISE = 0.30 m`.** Tracker positions jitter slightly from frame to frame, even for a
  player standing still. On this match, 99.9% of steps are under 0.35 m, so a 0.74 m threshold sits
  more than twice above the jitter and still far below an identity change.

#### Notation

- `d[i]` is the step **from frame i−1 to frame i**. So `d[i]` is the step *into* frame i.
- `L` is the spike's **duration**. It is only ever **1 or 2** (`SPIKE_MAX_FRAMES = 2`).
- `t` is the spike's **first frame**. It can be any frame of the match.

`L` and `t` are different variables: `L` is how long the spike lasts, `t` is where it happens.

#### The three conditions

A spike of duration L that starts at frame t occupies frames t … t+L−1, so:
- for **L = 1**, only frame **t** is wrong;
- for **L = 2**, frames **t and t+1** are wrong.

The last good frame before it is `before = t−1`, and the first good frame after it is
`after = t+L`. The segment is a spike when all three hold:

1. **Jump in:** `d[t]` > 0.74 m. The slot leaves its position.
2. **Jump out:** `d[t+L]` > 0.74 m. The slot leaves the wrong position.
3. **Came back:** the distance between the positions at `before` and `after` is at most
   `MAX_PLAYER_SPEED × (L+1) / FPS + POSITION_NOISE`. That is how far the real player could have
   moved in the L+1 steps between those two frames.

**1-frame spike at frame 500 (L = 1):**
```
frame:  499     500     501
x (m):  40.0    45.0    40.1
        good    WRONG   good
jump in  d[500] = 5.0 m   > 0.74   ✓
jump out d[501] = 4.9 m   > 0.74   ✓
came back: |x501 − x499| = 0.1 m ≤ 11 × 2/25 + 0.3 = 1.18 m   ✓   → frame 500 is a spike
```

**2-frame spike at frames 500–501 (L = 2):**
```
frame:  499     500     501     502
x (m):  40.0    45.0    45.1    40.2
        good    WRONG   WRONG   good
jump in  d[500] = 5.0 m   ✓
jump out d[502] = 4.9 m   ✓          (d[501] = 0.1 m between the two wrong points does not matter)
came back: |x502 − x499| = 0.2 m ≤ 11 × 3/25 + 0.3 = 1.62 m   ✓   → frames 500 and 501 are spikes
```

#### Why condition 3 is needed

Two big steps in a row are not enough on their own. A slot that **glides** from one person to
another also makes several big steps in a row, but it never comes back:

```
frame:  499     500     501     502
x (m):  40.0    41.0    42.0    43.0      every step is 1.0 m > 0.74
came back: |x501 − x499| = 2.0 m > 1.18 m   ✗   → not a spike (it is a glide, see 3.2)
```

Without condition 3, every glide frame would be called a spike and then "repaired" by
interpolating straight through it. That would join two different people into one track, which is
exactly the identity swap the cleaning is meant to avoid. On this match, the two rules give:

| Rule | Frames flagged as spikes |
|---|---|
| Two big steps only (conditions 1 and 2) | 1,554, all of them glide frames |
| All three conditions (the rule used) | **0** |

#### How the code checks every frame at once

The code does not loop over the 199,319 frames in Python. For each L (the outer loop runs only
twice, L = 1 then L = 2) it builds shifted copies of the arrays, lined up so that position j in
each copy describes the same candidate start t = j + 1:

| Array | Contains | Slice |
|---|---|---|
| `jump_in[j]` | `d[t]` | `d[1 : n−L]` |
| `jump_out[j]` | `d[t+L]` | `d[1+L : n]` |
| bridge "after" point | position at `t+L` | `X[L+1 : n]` |
| bridge "before" point | position at `t−1` | `X[0 : n−L−1]` |

`t` runs from 1 (frame 0 has no previous frame) to n−L−1 (so that `after = t+L` still exists).
That is why each slice has n−L−1 elements, and why the slices overlap almost entirely: they cover
every possible start frame, not the duration of the spike. `jump_in & jump_out & consistent` then
tests the three conditions for every t in one operation. The final loop
(`for k in range(L): spike[1+k : n−L+k] |= hit`) marks frame t for L = 1, and frames t and t+1 for
L = 2.

The same result in a plain loop, for reading:

```python
for t in range(1, n - L):
    before, after = t - 1, t + L
    if (d[t] > thr and d[t + L] > thr
            and dist(P[before], P[after]) <= max_speed * (L + 1) / fps + noise):
        spike[t : t + L] = True
```

#### What happens to a cell marked `spike_flag`

The raw ATD file is never changed, and the original value stays in `X_raw` / `Y_raw`. Only the
cleaned copy (`X`, `Y`) is repaired:

1. **Masked:** the 1–2 spike frames are set to NaN in `X`, `Y`, and `spike_flag` is set to True.
   This happens *before* jump detection, so the spike is not mistaken for an identity change.
2. **Filled:** step 3.4 replaces the NaN with a straight line between the last good frame before the
   spike and the first good frame after it, and sets `interp_flag` to True. A spike always
   qualifies, because it is short (≤ 2 frames) and the slot came back to the same place.
3. **Re-joined:** the tracklets on both sides of the spike are merged back into one, so the slot
   keeps one continuous tracklet.

| frame | `X_raw` | final `X` | flags |
|---|---|---|---|
| 499 | 40.0 | 40.0 | — |
| 500 | 45.0 (spike) | 40.05 | `spike_flag`, `interp_flag` |
| 501 | 40.1 | 40.1 | — |

Glide cells (3.2) are different: they are masked but **not** filled, because the slot does not come
back to the same person.

**Result on the match:** 0 spikes. The step is kept because it costs nothing and protects
against other exports.

### 3.2 Glides and jumps (`detect_jumps`, `detect_glides`)

**Problem:** a slot can stop following one person and start following another. This is an identity
change, and the tracklet must be cut at that point. Otherwise one track would mix two people. An
identity change can look like one of two things:

- **Jump:** the slot moves to the new person in a single frame. This gives **one** impossible step
  (> 0.74 m).
- **Glide:** the slot *slides* to the new person over several frames, at 20–40 m/s. This gives a
  **run** of consecutive impossible steps.

On this match, identity changes are almost always glides: 86 of the 87 runs of impossible steps
last 3–53 frames. The positions in the middle of a glide belong to nobody; they are points along
the slide, not where any player stood:

```
frame:   1000      1001    1002    1003     1004      1005
x (m):   30.0      31.0    32.0    33.0     34.0      34.1
         person A  ── slide (nobody) ──     person B  person B
step in:           1.0     1.0     1.0      1.0       0.1
                   (impossible steps: frames 1001–1004)
```

Four impossible steps in a row, landing on frames 1001–1004. Frames 1001–1003 are the slide.
Frame 1004 is where the slot lands on person B: the step into it is still impossible, but the
step after it (0.1 m) is normal again.

A glide is different from a spike (3.1): a spike comes back to the same person, a glide does not.
That is why spike frames are filled in, while glide frames are only masked.

Treating every impossible step as a separate jump does not work for glides. Each frame of the
slide would start a new tracklet, so one glide would become dozens of 1-frame tracklets of
positions nobody occupied. The first version of this pipeline (at 12 m/s) produced 1,362 of them.
The glide has to be recognised as one event: mask the slide, and cut the tracklet once.

**Algorithm:**

- Find each run of consecutive impossible steps in a slot. Call the frames the steps land on
  t … e (e is the last one).
- Frames t … e−1 are the slide. They are set to NaN in the clean copy and flagged (`glide_flag`).
  They are **not** filled in later.
- Frame e, where the slot lands, starts a new tracklet. In the example: t = 1001, e = 1004, slide =
  1001–1003.
- A run of a single step (t = e) has no slide frames. It is an *isolated jump*, an instant identity
  switch: nothing is masked, the tracklet is cut at that frame, and the frame is flagged
  (`jump_flag`).

**Result:** 86 glide runs, 1,554 cells masked (602 inside play periods), 1 isolated jump. That jump
is in the pre-match period, on a slow slide moving at 0.73–0.74 m per frame, right at the
threshold, so it is flagged one frame at a time.

### 3.3 Tracklets (`spikes_jumps.split_tracklets`, `tracklets.build_tracklet_table`)

A **tracklet** is one continuous stretch of one slot with plausible motion. A new tracklet starts when
a slot appears, after a jump or glide, or at a period boundary (pre-match, first half, break, second
half, post-match, taken from `games.py`).

The tracklet table has one row per tracklet: slot, start, end, length, period, static team, start
and end positions, start and end velocities (averaged over 10 frames), median position, share of
frames out of bounds or on a touchline, and mean speed (sampled once per second so jitter does not
inflate it).

**Result:** 2,360 tracklets over the whole recording. Inside play periods there are 1,253, with a
median length of 873 frames (35 s).

### 3.4 Short-gap interpolation (`interpolation.interpolate_short_gaps`)

**Algorithm:**

- A NaN run inside one slot is filled linearly only if all of these hold: it is ≤ 10 frames, it
  stays inside one period, and the positions either side are reachable at player speed (otherwise
  the slot re-acquired someone else).
- Filled cells are flagged (`interp_flag`).
- The tracklets on both sides are merged into one.

**Result:** 0 gaps filled on the match, because the raw file has no gap shorter than 51 frames
(the tracker fills them itself). The step stays in for robustness. Validation shows it works when
such gaps exist (section 4).

### 3.5 Out-of-bounds and non-player flags (`bounds.py`)

These are flags only; nothing is removed.

- `oob_flag`: a position more than 3 m outside the lines (3,186 cells in play).
- `flag_outside`: tracklets out of bounds ≥ 50% of the time (93). These are people beside the pitch.
- `flag_touchline`: tracklets of ≥ 10 s spending ≥ 90% within 3 m of a touchline (55). Likely
  linesmen.
- `flag_low_motion`: tracklets of ≥ 10 s with mean speed < 0.5 m/s (119). This can be a goalkeeper,
  so it must never be used to delete.

### 3.6 Stitching (`stitching.py`)

**Problem:** a lost player usually reappears in a *different* slot a few frames later.

**Algorithm:**

- **Candidates:** every pair (tracklet i ends, tracklet j starts) with 1 ≤ gap ≤ 50 frames, in the
  same period, with the same static label.
- **Cost:** the distance between where i would be at j's start (its end position plus end velocity
  × gap, with the extrapolation capped at 12 frames) and where j actually starts.
- **Impossible pairs:**
  - j starts further away than a player can run in the gap (11 m/s × gap + 0.3 m); or
  - the cost exceeds a budget of 1.5 m + 3 m per second of gap.
- **Assignment:** each end can link to at most one start and vice versa. The candidate graph splits
  into small connected components. Each component is solved exactly with the Hungarian algorithm
  (`scipy.optimize.linear_sum_assignment`), which gives the globally optimal set of links for the
  whole match. Accepted links are chained into `stitched_track_id`.

**Why links between different labels are forbidden.** The first version allowed them with a 1 m
penalty. That produced 374 cross-label links out of 582. Relabelling the resulting mixed tracks
**tripled** the frames with > 11 players per team (20,425 → 60,578). The static label is more
reliable than a proximity link in a crowd, so a cross-label link is now forbidden
(`STITCH_TEAM_PENALTY = inf`).

**Result:** 211 links (median gap 31 frames). In play, 1,253 tracklets become 1,100 tracks, and the
median length rises from 873 to 1,031 frames.

### 3.7 Duplicates (`duplicates.py`)

**Problem:** sometimes two slots follow the same person. They must not be counted twice, but they
also must not be confused with two real players who are close together (a duel or marking).

**Algorithm:**

- **Candidate pairs:** two slots within 0.75 m in a frame. Consecutive frames of one pair form a run.
- **Score per run:**
  `score = length_term × (0.45·distance_term + 0.35·velocity_term + 0.20·onset_term)`
  - `length_term`: reaches 1 at 1 s.
  - `distance_term`: 1 − mean distance / 0.75 m.
  - `velocity_term`: exp(−mean velocity difference / 1 m/s). It is set to 0 when both slots are
    almost stationary, because two players standing still side by side have equal velocities
    without being one person.
  - `onset_term`: 1 if one slot appeared within 5 frames of the run starting ("appeared on top").
- **Duplicate:** a run with score ≥ 0.6 is one person.
- **Outputs:**
  - `dup_group_id`: the lowest slot index of the group.
  - `dup_score`
  - `count_weight`: 1 / group size, so the person counts once in team-level counts. Both slots stay
    in the data.

**Result:** 2,746 close runs, 5 scored as duplicates, 225 play frames contain a duplicate. True
duplicates are rare in this export, so they explain almost none of the frames with > 11 per team.

### 3.8 Team labels (`team_labels.py`)

Each stitched track's team is decided by combining weak evidence, with the static label as a strong
prior:

```
logit(home) = 3.0 · (2·static_home_share − 1)
            + 1.0 · neighbour log-likelihood ratio
            + 4.0 · goalkeeper vote
            + 1.0 · smart-tagging prior     (hook, zeros until filled)
```

- **Neighbour vote:**
  - In each frame, compute the share of a slot's 4 nearest present slots (excluding its own
    duplicates) that carry the home label.
  - Average it over the whole track, so a counter-attack or a marking duel lasting a few seconds
    cannot flip a track.
  - Turn the average into a log-likelihood ratio, using the distributions of long home tracks and
    long away tracks.
- **Goalkeeper vote:**
  - Over a half, a track of ≥ 60 s that is the deepest player on the pitch ≥ 70% of the time is the
    goalkeeper of the team defending that end.
  - The ends are worked out per half, so the half-time switch is handled.
  - Positions more than 1 m off the pitch are ignored. On the first run, people behind the goal
    line appeared "deeper" than the goalkeeper.
- **Veto (the head count used as a trigger only):** a flip is rejected if moving the track to the
  other team gives that team more frames with > 11 players than before. The head count can block a
  flip but never cause one.
- **Review signal:** `overfull_share` per track is the share of its frames where its team shows
  ≥ 12 and the other team ≤ 10. Tracks with a high share are candidates for a wrong label, or a
  referee carrying a team label.

**Result:** the votes proposed 2 flips. Both were goalkeeper votes for away-labelled slots, and both
were vetoed: each would have put 12 home players on the pitch for most of the track's life. So
**0 labels changed.** The output still provides `team_confidence` and `overfull_share` for
downstream weighting.

### 3.9 Kickoff evidence (`smart_tagging.py`, `kickoff.py`)

**Idea:** the Laws of the Game fix where everyone stands at a kickoff. Every player is in their
own half, and only the kicking team may be inside the centre circle (opponents stay at least
9.15 m from the ball). So at the moment just before a kickoff, a slot's *position* tells its team,
without using its static label. This is strong evidence: when it decides a slot, it **overrides**
the team of that slot's tracklet in `team_corrected` and sets `team_confidence` to 1.0.

#### Which kickoffs, and who kicks off (from Smart Tagging)

Smart Tagging tags 6 kickoffs: the 2 half starts and 4 kickoffs after goals. Two facts from
`starter/01_smart_tagging.ipynb` shape how they are used:

- **Every kickoff tag has `Team = N/A`**, so the kicking team has to come from elsewhere:
  - **after a goal:** the team that conceded kicks off. The `GOALS` tag names the scorer, and its
    interval (from the goal to the restart) overlaps the kickoff window;
  - **at a half start:** the team of the first in-possession phase tagged after the kickoff
    (any team-tagged phase except `DEFENDING IN …` and `DEFENSIVE TRANSITION`).
- **A tag is a ~5 s window, not an instant.** It opens about 3.5 s *before* the real restart (the
  gap between the footage and the tagging). The exact kickoff frame is found in the tracking data
  (below).

| Kickoff | Tag window opens | Kicking team | Source |
|---|---|---|---|
| 1st-half start | 11097 | Athletic | first possession phase: `PROGRESSION` (Athletic) |
| After goal | 49631 | Athletic | Barcelona scored |
| After goal | 62012 | Barcelona | Athletic scored (**disputed** by the formation, see below) |
| After goal | 75457 | Barcelona | Athletic scored |
| 2nd-half start | 113660 | Barcelona | first possession phase: `BUILD UP` (Barcelona) |
| After goal | 163000 | Athletic | Barcelona scored |

#### Timing the kick

- **Kick frame:** the frame in the tag window where the visible ball is closest to the centre
  spot, if it comes within 5 m.
- **If the ball is never seen** (only at 62012): the window start + 85 frames, the offset measured
  on the two known kickoffs (88 and 82 frames).
- **Evaluation frame:** positions are read 12 frames (0.5 s) before the kick, while players are
  still in formation.

Checked against the two published kickoff frames: 11187 found vs 11185 real, and 113741 found vs
113742 real.

#### Rules for each slot present at the evaluation frame (in priority order)

1. **Off the pitch** (more than 1 m outside the lines) → undecided.
2. **Side rule:** at least 2 m from the halfway line → the team that plays in that half. Which team
   plays on which side is the majority of static labels of the slots clearly in each half.
   Everyone must be in their own half, kick-takers included, so this rule applies inside the
   circle too.
3. **Circle rule:** within 2 m of the halfway line and within **3 m of the centre spot** → the
   kicking team. These are the kick-takers.
4. **Anything else** (on the halfway line, at the circle edge, or in the circle away from the
   spot) → undecided.
5. **Movement check:** a slot other than the goalkeeper must move at least 1 m in the 5 s after the
   kick, otherwise it is not attached to a player. The goalkeeper may stand still, so they are
   exempt. The goalkeeper is the **only** slot in that penalty area; if two slots are in the box,
   neither is exempt.
6. **At most 11 per team at that kickoff,** counting every slot on the pitch (decided ones with
   their new team, undecided ones with their current label, duplicates once). If a flip would make
   12, it is dropped.

A decided slot's team is applied to the tracklet it is on at the evaluation frame and at the kick
(the same person, until the tracker's next cut). A tracklet that got contradictory decisions at
two kickoffs is left unchanged; this never happened on this match.

#### Why the margins and checks: what the data showed

Each safeguard below exists because applying the plain rules produced a wrong flip on this match:

| Case | Plain rule says | Why it is wrong | Safeguard |
|---|---|---|---|
| Home slot 11, 9.0 m from the spot, 8 m inside its own half (1st-half kickoff) | circle → Athletic | Opponents stand right on the circle edge, and positions carry ~0.5 m of error | Side rule first; "in the circle" needs margin |
| Home slot 17, on the halfway line 1.1 m on the wrong side, outside the circle (2nd half) | side → Athletic | Players line up on the line | 2 m halfway-line margin |
| Away slot 46, near the home goal, moved 0.0 m in 5 s (1st-half kickoff) | side → Barcelona | Slot 46 is the away goalkeeper's slot for most of the match, but here (its pre-match stretch) it is drifted to the home goal, sitting static next to the real home goalkeeper. It is not following a player | Movement check; no goalkeeper exemption when 2 slots are in the box |
| Away slot 36, 7.7 m from the spot, on the line, runs 16 m (2nd half) | circle → Barcelona | Most likely the **referee**, who stands in the circle near the line. Relabelling it added 1,308 frames with 12 home slots | Circle rule only within 3 m of the spot |
| Away slots 28 and 40 at the spot (after the goal at 62012) | circle → Barcelona (Smart Tagging: Athletic scored) | 4 away-labelled slots stand in the circle and all other away slots are in their half: an **Athletic** kickoff formation. The Smart Tagging goal team and the formation disagree | Kicking-team check: if most slots in the circle carry the other label, the circle rule is skipped at that kickoff |
| Home slot 3, 6 m inside the away half (after the goal at 62012) | side → Athletic | Athletic already has 11 slots at that frame | 11-per-team cap |

The first version, without the last three safeguards, changed 11,165 cells and raised the frames
with > 11 per team from 20,417 to 25,687. That is how the problem was found.

#### Result on the match

| | Count |
|---|---|
| Slot decisions confirming the static label | **93** (106 tracklets, ~714k cells, now `team_confidence` = 1.0) |
| Labels changed | **0** |
| Skipped: on the halfway line / circle edge | 21 |
| Skipped: not moving | 7 |
| Skipped: kicking team disputed (62012) | 3 |
| Skipped: in the circle away from the spot | 2 |
| Skipped: would make 12 on a team | 1 |

So on this match the kickoff step **confirms** the static labels of every slot it can decide, and
corrects none. The validation (section 4) shows it does recover wrong labels when they exist. Every
decision is listed, with its reason, in `BAR-ATH_tactical_kickoff_evidence.csv`.

---

## 4. Validation on injected errors (`validate.py`)

All tests except the kickoff test use the first 20 minutes of play (30,000 frames); the kickoff
test uses the full match, because the kickoffs are spread over both halves. Each test injects one
kind of error, whose answer is known, then scores the step against it.

| Test | What was injected | Result |
|---|---|---|
| Swap detection | 200 one-frame identity swaps between two slots | **200/200 detected** (all distance bins ≥ 1 m) |
| Short-gap interpolation | 292 gaps of 1–10 frames inside long runs | **292/292 filled**, mean error **1.2 cm**, 90th pct 3.0 cm |
| Stitching | 100 re-acquisitions: a run hidden for 20–50 frames and continued in an empty same-label slot | **90/100 re-linked**, 1 linked to the wrong tracklet |
| Duplicates | 60 copies of a slot (+10 cm noise, 4–16 s) into an empty slot | **60/60 detected**, 100% of frames covered, 0 other cells flagged |
| Team labels (votes, 3.8) | 4 of 96 long tracks given the wrong label | **0/4 recovered**, 0 false flips |
| Kickoff evidence (3.9) | 20 trials, each giving 3 kickoff-confirmed slots the wrong static label (145 decisions) | **102/145 recovered (70%)**, 2 false flips |

**Kickoff misses and false flips.** The 30% missed are the safety checks working against the
injected errors:
- the kickoff is skipped because 3 wrong labels pull the side agreement below 80%;
- the 11-per-team cap blocks the flip, because the other wrong labels inflate the count;
- the kicking team becomes disputed.

Three wrong labels at one kickoff is harsher than the real data, where none was found. Both false
flips are home slot 3 at the kickoff after the goal at 62012: its side-rule flip, normally blocked
by the cap, goes through when the corrupted labels change the counts.

Reading the votes line honestly: **the team-vote step is safe but does not correct anything.**

- The neighbour signal barely separates the teams. The average share of home neighbours is 0.58
  for home tracks and 0.45 for away tracks, with a spread of about 0.22, because players are often
  nearest to the opponent they mark.
- The goalkeeper vote only covers goalkeepers.
- With a prior of 3.0, nothing reaches a flip.

The infrastructure (votes, veto, confidence) is ready. What it needs is a stronger independent
signal; see section 6.

---

## 5. Outputs (`data/processed/`)

| File | Content |
|---|---|
| `BAR-ATH_tactical_atd_clean.npz` | Per-frame arrays (below) |
| `BAR-ATH_tactical_tracklets.csv` | One row per tracklet, including flags, `stitched_track` and `kickoff_team` (−1 if no kickoff decision) |
| `BAR-ATH_tactical_kickoff_evidence.csv` | One row per (kickoff, slot): position, rule, decision, movement and the reason for every skip |
| `BAR-ATH_tactical_tracks.csv` | One row per stitched track: votes, `team_corrected`, `team_confidence`, `overfull_share`, `flip_vetoed` |
| `BAR-ATH_tactical_clean_report.json` | Every count quoted in this document |
| `BAR-ATH_tactical_validation.json` | Validation results |

Arrays in the `.npz` are (199,319 × 46) unless noted. Row i is video frame i, which is also
submission row i.

| Array | Meaning |
|---|---|
| `X_raw`, `Y_raw` | Raw positions in metres (NaN = absent) |
| `X`, `Y` | **Cleaned positions in metres**: spikes and glides masked, short gaps filled |
| `S_raw` | Delivered speed channel, untouched |
| `ball` | (N, 3) ball x, y in metres and s, untouched apart from units |
| `team_static` | (46,) delivered labels, 0 = home, 1 = away |
| `period_id` | (N,) 0 pre, 1 first half, 2 break, 3 second half, 4 post |
| `spike_flag`, `glide_flag`, `jump_flag`, `interp_flag`, `oob_flag` | Bool flags |
| `tracklet_id`, `stitched_track_id` | int32, −1 where absent |
| `dup_group_id`, `dup_score`, `count_weight` | Duplicate group, score, and 1/group size |
| `team_corrected`, `team_confidence` | Per-cell team (−1 absent) and confidence in [0, 1]; 1.0 on tracklets decided by a kickoff |

**How downstream code should use this:**

- Use `X`, `Y` (not the raw arrays).
- Weight every team count by `count_weight`.
- Down-weight cells with `oob_flag`, and tracklets with `flag_outside` or `flag_touchline`.
- Use `team_corrected` with `team_confidence`.
- Never key a feature on a slot or track id as if it were a player.

---

## 6. Limitations and next steps

1. **Swaps between two players who cross at under ~0.75 m are invisible** to jump and glide
   detection. They look like normal motion. Catching them needs appearance (colour) or a shape
   model.
2. **Possible tracker coasting.** The raw file has no gap shorter than 51 frames, which suggests
   the tracker predicts positions through losses of up to 2 s. Some long, perfectly straight runs
   exist, but positions are rounded to about 1 mm, so coasting can't be separated reliably from
   smooth running. Nothing is flagged; it is worth revisiting with the video.
3. **About 20k play frames still show > 11 slots for one team.** They are not duplicates and not
   touchline people. The most likely causes are wrong labels and referees carrying a team label.
   `overfull_share` lists the candidates.
4. **The kickoff evidence covers only tracklets present at a kickoff,** until their next cut:
   about 106 tracklets out of 2,360. It confirmed all the labels it could decide.
5. **Smart Tagging and the tracking disagree at the kickoff after the goal at 62012.** The `GOALS`
   tag says Athletic scored, so Barcelona should kick off, but the formation is an Athletic
   kickoff. The goal tag may be wrong, or the goal/kickoff pairing may be. The circle rule is
   skipped there rather than trusting either source.
6. **The team-label correction needs a stronger signal.** In order of expected value:
   - the **Smart Tagging team prior** from team-tagged events: fill `team_labels.smart_tagging_prior`;
   - shirt colour sampled from the video at homography-projected positions (an aid to the tracker,
     not a replacement);
   - a formation-template vote in stable open play.

   Each one plugs into `combine_votes` and is measured with `validate.test_team_flips`.
7. **Stitching recall is 90%** with a 2 s window. Raising `STITCH_MAX_GAP` would reconnect longer
   losses, but should be checked with the same validation test before it is adopted.

---

## 7. Files

| File | Purpose |
|---|---|
| `config.py` | Every constant and threshold, with reasons |
| `io.py` | Raw ATD → numpy (fast C parser), metres, periods, cache |
| `utils.py` | Run detection, id compaction, velocity helper |
| `diagnostics.py` | Counts, occupancy, before/after summaries |
| `spikes_jumps.py` | Spikes, impossible steps, glides, tracklet split |
| `interpolation.py` | Plausibility-checked short-gap filling |
| `tracklets.py` | Tracklet table |
| `bounds.py` | Out-of-bounds and non-player flags |
| `stitching.py` | Candidate pairs, costs, component-wise Hungarian assignment |
| `duplicates.py` | Close-pair runs, scoring, groups, count weights |
| `team_labels.py` | Neighbour and goalkeeper votes, Smart Tagging hook, combination, veto |
| `smart_tagging.py` | Kickoff windows, goal/kickoff pairing, kicking team (uses `starter/load_smart_tagging.py`) |
| `kickoff.py` | Kick timing, side and circle rules, movement check, 11-per-team cap, override |
| `pipeline.py` | Runs everything, step toggles (`--skip kickoff` included), save/load, long-format export |
| `validate.py` | Synthetic-corruption tests |
| `run_baseline_clean.py` | Runs the starter baseline on raw and clean arrays through one code path |
