"""One token per (track, step) for the cross-track Transformer.

- drums: 9-bit mask over ``DRUM_LANES`` (0..511)
- bass:  0 = rest, 1 + pitch index of the LOWEST active note
- lead:  0 = rest, 1 + pitch index of the HIGHEST active note
- pad:   0 = rest, 1 + 4 * root index + quality, root = lowest active note,
         quality indexes ``PAD_CHORDS`` (single note, fifth, minor triad, major triad)

Lossy by design: bass/lead become monophonic and pad chords snap to the nearest
of four shapes. Exact for the synthetic corpus.
"""
from __future__ import annotations

import numpy as np

from deepTechno.data.multitrack import DRUM_LANE_INDEX, N_PITCHES, N_STEPS_PER_BAR, N_TRACKS

PAD_CHORDS = ((0,), (0, 7), (0, 3, 7), (0, 4, 7))
TRACK_VOCAB = (2 ** len(DRUM_LANE_INDEX), 1 + N_PITCHES, 1 + N_PITCHES, 1 + N_PITCHES * len(PAD_CHORDS))
VOCAB_SIZE = max(TRACK_VOCAB)
_LANES = np.array(DRUM_LANE_INDEX)
_BITS = 2 ** np.arange(len(_LANES))


def roll_to_tokens(rolls: np.ndarray) -> np.ndarray:
    """``(N, 4, n_bars, 16, 84)`` binary rolls -> ``(N, 4, n_bars * 16)`` int64 tokens."""
    r = rolls.reshape(len(rolls), N_TRACKS, -1, N_PITCHES) > 0.5
    active = r.any(-1)
    lowest = r.argmax(-1)
    highest = N_PITCHES - 1 - r[..., ::-1].argmax(-1)
    tokens = np.zeros(r.shape[:3], dtype=np.int64)
    tokens[:, 0] = r[:, 0][..., _LANES] @ _BITS
    tokens[:, 1] = np.where(active[:, 1], lowest[:, 1] + 1, 0)
    tokens[:, 2] = np.where(active[:, 2], highest[:, 2] + 1, 0)

    root = lowest[:, 3]

    def has(interval):
        idx = np.minimum(root + interval, N_PITCHES - 1)
        return np.take_along_axis(r[:, 3], idx[..., None], -1)[..., 0] & (root + interval < N_PITCHES)

    quality = np.where(has(3), 2, np.where(has(4), 3, np.where(has(7), 1, 0)))
    tokens[:, 3] = np.where(active[:, 3], 1 + 4 * root + quality, 0)
    return tokens


def tokens_to_roll(tokens: np.ndarray) -> np.ndarray:
    """``(N, 4, T)`` tokens -> ``(N, 4, T // 16, 16, 84)`` float32 rolls."""
    tokens = np.asarray(tokens)
    n, _, t = tokens.shape
    roll = np.zeros((n, N_TRACKS, t, N_PITCHES), dtype=np.float32)
    roll[:, 0][..., _LANES] = (tokens[:, 0][..., None] & _BITS) > 0
    for k in (1, 2):
        i, s = np.nonzero(tokens[:, k])
        roll[i, k, s, tokens[i, k, s] - 1] = 1
    i, s = np.nonzero(tokens[:, 3])
    root, quality = np.divmod(tokens[i, 3, s] - 1, 4)
    for q, chord in enumerate(PAD_CHORDS):
        for interval in chord:
            keep = (quality == q) & (root + interval < N_PITCHES)
            roll[i[keep], 3, s[keep], root[keep] + interval] = 1
    return roll.reshape(n, N_TRACKS, t // N_STEPS_PER_BAR, N_STEPS_PER_BAR, N_PITCHES)
