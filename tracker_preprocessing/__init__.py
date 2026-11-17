"""tracker_preprocessing -- algorithmic cleaning of the 46-slot tactical ATD.

Layer 1 (per slot):   spikes -> jumps -> tracklets -> short-gap interpolation -> bounds flags
Layer 2 (cross slot): Hungarian stitching -> duplicate flags -> team-label voting

The raw ATD is never modified. Every step returns new arrays next to the raw ones, and each step
can be switched off in pipeline.run() so its contribution can be measured.

    python -m tracker_preprocessing.pipeline      # full match, writes data/processed/
    python -m tracker_preprocessing.validate      # synthetic-corruption tests

See TRACKER_PREPROCESSING.md for the method.
"""
