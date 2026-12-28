"""Rule-based SYNTHETIC techno patterns. Not real music data.

Four-on-the-floor kick, off-beat hats, snare on beats 2 and 4, a bass line on
the key root, a sparse lead motif and one pad triad per bar, all in one natural
minor key per window. Used for tests, mini training and as a fallback corpus.
"""
from __future__ import annotations

import numpy as np

from deepTechno.data.multitrack import DRUM_LANE_INDEX, N_PITCHES, N_STEPS_PER_BAR, N_TRACKS

KICK, SNARE, CLOSED_HAT, OPEN_HAT = DRUM_LANE_INDEX[:4]
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
BASS_PATTERNS = (
    (2, 6, 10, 14),
    (2, 3, 6, 7, 10, 11, 14, 15),
    (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15),
    (3, 6, 10, 11, 14),
)
PAD_DEGREES = (0, 3, 4, 5, 6)  # i, iv, v, VI, VII: all plain minor/major triads
BASS_ROOT, PAD_ROOT, LEAD_ROOT = 12, 24, 36  # pitch indices of C2, C3, C4


def _drum_bar(rng: np.random.Generator) -> np.ndarray:
    bar = np.zeros((N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    bar[[0, 4, 8, 12], KICK] = 1
    bar[[2, 6, 10, 14], OPEN_HAT if rng.random() < 0.3 else CLOSED_HAT] = 1
    if rng.random() < 0.3:
        bar[1::2, CLOSED_HAT] = 1
    if rng.random() < 0.8:
        bar[[4, 12], SNARE] = 1
    return bar


def _bass_bar(rng: np.random.Generator, key: int) -> np.ndarray:
    bar = np.zeros((N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    for step in BASS_PATTERNS[rng.integers(len(BASS_PATTERNS))]:
        offset = rng.choice((7, 10, 12)) if rng.random() < 0.2 else 0
        bar[step, BASS_ROOT + key + offset] = 1
    return bar


def _lead_bar(rng: np.random.Generator, key: int) -> np.ndarray:
    bar = np.zeros((N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    steps = rng.choice(N_STEPS_PER_BAR, size=rng.integers(3, 7), replace=False)
    for step in steps:
        bar[step, LEAD_ROOT + key + rng.choice(MINOR_SCALE) + 12 * rng.integers(2)] = 1
    return bar


def _pad_bar(rng: np.random.Generator, key: int, degree: int) -> np.ndarray:
    bar = np.zeros((N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    for i in (0, 2, 4):
        octave, idx = divmod(degree + i, 7)
        bar[0, PAD_ROOT + key + MINOR_SCALE[idx] + 12 * octave] = 1
    return bar


def _vary_drums(rng: np.random.Generator, bar: np.ndarray) -> np.ndarray:
    bar = bar.copy()
    bar[rng.choice((14, 15)), rng.choice((KICK, SNARE))] = 1
    return bar


def _vary_pitched(rng: np.random.Generator, bar: np.ndarray, key: int, root: int) -> np.ndarray:
    """Move one note of a monophonic bar to another scale pitch."""
    bar = bar.copy()
    steps = np.flatnonzero(bar.any(axis=1))
    step = rng.choice(steps)
    bar[step] = 0
    bar[step, root + key + rng.choice(MINOR_SCALE)] = 1
    return bar


def synthetic_techno(n_windows: int, n_bars: int = 2, seed: int = 0, vary: float = 0.3) -> np.ndarray:
    """Return ``(n_windows, 4, n_bars, 16, 84)`` binary rolls. Deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_windows, N_TRACKS, n_bars, N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    for w in range(n_windows):
        key = int(rng.integers(12))
        drums, bass, lead = _drum_bar(rng), _bass_bar(rng, key), _lead_bar(rng, key)
        for b in range(n_bars):
            varied = b > 0
            out[w, 0, b] = _vary_drums(rng, drums) if varied and rng.random() < vary else drums
            out[w, 1, b] = _vary_pitched(rng, bass, key, BASS_ROOT) if varied and rng.random() < vary else bass
            out[w, 2, b] = _vary_pitched(rng, lead, key, LEAD_ROOT) if varied and rng.random() < vary else lead
            degree = 0 if b == 0 else int(rng.choice(PAD_DEGREES))
            out[w, 3, b] = _pad_bar(rng, key, degree)
    return out
