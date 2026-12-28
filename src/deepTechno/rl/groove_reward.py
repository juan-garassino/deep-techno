"""Groove reward for generated 4-track windows ``(N, 4, n_bars, 16, 84)``.

Every term is in [0, 1]; the reward is their weighted mean (``DEFAULT_WEIGHTS``).

- ``kick_on_beat``: F1 between kick onsets and the quarter-note beats (steps
  0, 4, 8, 12). F1, not recall, so a kick on every step does not score.
- ``offbeat_hat``: F1 between closed/open hat onsets and the off-beat 8ths
  (steps 2, 6, 10, 14).
- ``bass_in_key``: share of bass onsets inside the diatonic scale that best fits
  the window's pooled bass+lead+pad onsets. 0 when there is no bass.
- ``bass_off_kick``: share of bass onsets on steps without a kick (the bass
  leaves room for the kick). 0 when there is no bass.
- ``variation``: for each pair of consecutive bars, the Jaccard distance d of
  their onset sets, scored by a tent peaking at ``VARIATION_TARGET``: an exact
  loop scores 0.75, a small change 1, unrelated bars 0. 1 for one-bar windows.
- ``non_empty``: share of (track, bar) cells with at least one onset.
"""
from __future__ import annotations

import numpy as np

from deepTechno.data.multitrack import DRUM_LANE_INDEX
from deepTechno.metrics import PITCHED, _PITCH_CLASS, as_batch, best_scale, pitch_class_counts

KICK, _, CLOSED_HAT, OPEN_HAT = DRUM_LANE_INDEX[:4]
VARIATION_TARGET = 0.2
DEFAULT_WEIGHTS = {
    "kick_on_beat": 0.25,
    "offbeat_hat": 0.20,
    "bass_in_key": 0.15,
    "bass_off_kick": 0.10,
    "variation": 0.15,
    "non_empty": 0.15,
}


def _f1(hits: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Row-wise F1 of boolean ``(N, T)`` hits against a boolean ``(T,)`` target."""
    tp = (hits & target).sum(1)
    return 2 * tp / np.maximum(hits.sum(1) + target.sum(), 1)


def _share(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0, num / np.maximum(den, 1), 0.0)


def groove_terms(rolls: np.ndarray) -> dict[str, np.ndarray]:
    r = as_batch(rolls)
    n, _, n_bars, n_steps, _ = r.shape
    step_in_bar = np.tile(np.arange(n_steps), n_bars)
    drums = r[:, 0].reshape(n, n_bars * n_steps, -1)
    kick = drums[..., KICK]
    hat = drums[..., CLOSED_HAT] | drums[..., OPEN_HAT]
    bass = r[:, 1].reshape(n, n_bars * n_steps, -1)

    scale = best_scale(pitch_class_counts(r[:, PITCHED]))
    bass_per_pitch = bass.sum(1)
    in_key = (bass_per_pitch * scale[:, _PITCH_CLASS]).sum(1)
    bass_steps = bass.any(-1)

    if n_bars > 1:
        bars = r.transpose(0, 2, 1, 3, 4).reshape(n, n_bars, -1)
        a, b = bars[:, :-1], bars[:, 1:]
        distance = _share((a ^ b).sum(-1), (a | b).sum(-1))
        tent = 1 - np.abs(distance - VARIATION_TARGET) / max(VARIATION_TARGET, 1 - VARIATION_TARGET)
        variation = tent.mean(1)
    else:
        variation = np.ones(n)

    return {
        "kick_on_beat": _f1(kick, step_in_bar % 4 == 0),
        "offbeat_hat": _f1(hat, step_in_bar % 4 == 2),
        "bass_in_key": _share(in_key, bass_per_pitch.sum(1)),
        "bass_off_kick": _share((bass_steps & ~kick).sum(1), bass_steps.sum(1)),
        "variation": variation,
        "non_empty": r.any(axis=(3, 4)).mean(axis=(1, 2)),
    }


def groove_reward(rolls: np.ndarray, weights: dict[str, float] = DEFAULT_WEIGHTS) -> np.ndarray:
    """Per-window reward in [0, 1], shape ``(N,)``."""
    terms = groove_terms(rolls)
    return sum(w * terms[name] for name, w in weights.items()) / sum(weights.values())
