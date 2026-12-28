"""Music-metrics battery for 4-track rolls ``(N, 4, n_bars, 16, 84)``.

Adapted from the MuseGAN paper (Dong et al. 2018) to this repo's onset-only
16th-note grid:

- ``empty_bar_ratio_<track>``: share of bars with no onset.
- ``used_pitch_classes_<track>``: mean number of distinct pitch classes per
  non-empty bar (pitched tracks only).
- ``qualified_note_ratio_<track>``: the paper's definition (note at least a 32nd
  long) is always true on a 16th onset grid, so here a note is qualified when it
  is playable by its track: on one of the nine drum lanes, or inside the track's
  register (``TRACK_REGISTER``).
- ``drum_on_grid_ratio``: share of drum onsets on 8th-note positions.
- ``kick_on_beat_ratio``: share of quarter-note beats that carry a kick.
- ``harmonic_consistency``: share of bass+lead+pad onsets, pooled per window,
  inside the single diatonic scale that fits that window best. Uniform random
  pitches score about 0.7; music in one key scores 1.

Ratios with an empty denominator are NaN and are skipped when averaging.
"""
from __future__ import annotations

import numpy as np

from deepTechno.data.multitrack import DRUM_LANE_INDEX, N_PITCHES, PITCH_LOW, TRACK_REGISTER, TRACKS

PITCHED = (1, 2, 3)
KICK = DRUM_LANE_INDEX[0]
_MAJOR = np.zeros(12, dtype=bool)
_MAJOR[[0, 2, 4, 5, 7, 9, 11]] = True
SCALES = np.stack([np.roll(_MAJOR, k) for k in range(12)])  # natural minor is a rotation of major
_PITCH_CLASS = (np.arange(N_PITCHES) + PITCH_LOW) % 12


def as_batch(rolls: np.ndarray) -> np.ndarray:
    rolls = np.asarray(rolls) > 0.5
    return rolls[None] if rolls.ndim == 4 else rolls


def pitch_class_counts(pitched: np.ndarray) -> np.ndarray:
    """Onset counts per pitch class over all leading axes but the first: ``(N, ..., 84) -> (N, 12)``."""
    per_pitch = pitched.reshape(len(pitched), -1, N_PITCHES).sum(1)
    return np.stack([per_pitch[:, _PITCH_CLASS == pc].sum(1) for pc in range(12)], axis=1)


def best_scale(counts: np.ndarray) -> np.ndarray:
    """Boolean ``(N, 12)`` mask of the diatonic scale covering most onsets in each row."""
    return SCALES[(counts @ SCALES.T).argmax(1)]


def _ratio(num: np.ndarray, den: np.ndarray) -> float:
    return float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")


def compute_metrics(rolls: np.ndarray) -> dict[str, float]:
    r = as_batch(rolls)
    out: dict[str, float] = {}
    bar_has_note = r.any(axis=(3, 4))
    for k, name in enumerate(TRACKS):
        out[f"empty_bar_ratio_{name}"] = float(1 - bar_has_note[:, k].mean())

    for k in PITCHED:
        used = np.stack([r[:, k][..., _PITCH_CLASS == pc].any(axis=(2, 3)) for pc in range(12)], -1).sum(-1)
        nonempty = bar_has_note[:, k]
        out[f"used_pitch_classes_{TRACKS[k]}"] = float(used[nonempty].mean()) if nonempty.any() else float("nan")

    lanes = np.zeros(N_PITCHES, dtype=bool)
    lanes[list(DRUM_LANE_INDEX)] = True
    out["qualified_note_ratio_drums"] = _ratio(r[:, 0][..., lanes], r[:, 0])
    for k in PITCHED:
        lo, hi = TRACK_REGISTER[TRACKS[k]]
        out[f"qualified_note_ratio_{TRACKS[k]}"] = _ratio(r[:, k][..., lo - PITCH_LOW: hi - PITCH_LOW + 1], r[:, k])

    drums = r[:, 0]
    out["drum_on_grid_ratio"] = _ratio(drums[:, :, ::2], drums)
    out["kick_on_beat_ratio"] = float(drums[:, :, ::4, KICK].mean())

    counts = pitch_class_counts(r[:, PITCHED])
    out["harmonic_consistency"] = _ratio((counts * best_scale(counts)).sum(1), counts.sum(1))
    return out
