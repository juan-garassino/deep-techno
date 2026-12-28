import numpy as np
import pytest

from deepTechno.data.multitrack import DRUM_LANE_INDEX
from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.metrics import compute_metrics

KICK, SNARE, CLOSED_HAT = DRUM_LANE_INDEX[:3]
C2, C3, C4 = 12, 24, 36  # pitch indices


def _empty(n_bars=2):
    return np.zeros((4, n_bars, 16, 84), dtype=np.float32)


def test_empty_bar_ratio():
    roll = _empty()
    roll[0, 0, 0, KICK] = 1
    roll[1, :, 2, C2] = 1
    m = compute_metrics(roll)
    assert m["empty_bar_ratio_drums"] == 0.5
    assert m["empty_bar_ratio_bass"] == 0.0
    assert m["empty_bar_ratio_lead"] == 1.0 and m["empty_bar_ratio_pad"] == 1.0


def test_used_pitch_classes_ignores_octaves_and_empty_bars():
    roll = _empty()
    roll[2, 0, 0, [C4, C4 + 12, C4 + 4, C4 + 7]] = 1   # C, C, E, G -> 3 classes; bar 1 empty
    roll[1, 0, 0, C2] = 1
    roll[1, 1, 0, [C2, C2 + 2]] = 1                    # 1 and 2 classes -> mean 1.5
    m = compute_metrics(roll)
    assert m["used_pitch_classes_lead"] == 3.0
    assert m["used_pitch_classes_bass"] == 1.5
    assert np.isnan(m["used_pitch_classes_pad"])


def test_qualified_note_ratio():
    roll = _empty()
    roll[0, 0, 0, [KICK, SNARE, 0, 83]] = 1     # two lanes, two non-lane pitches
    roll[1, 0, 0, [C2, 83]] = 1                 # one in the bass register, one far above it
    roll[2, 0, 0, [C4, 0]] = 1                  # one in the lead register, one far below it
    m = compute_metrics(roll)
    assert m["qualified_note_ratio_drums"] == 0.5
    assert m["qualified_note_ratio_bass"] == 0.5
    assert m["qualified_note_ratio_lead"] == 0.5
    assert np.isnan(m["qualified_note_ratio_pad"])


def test_drum_grid_and_kick_on_beat():
    roll = _empty()
    roll[0, :, [0, 4, 8], KICK] = 1       # 3 of 4 beats, both bars
    roll[0, 0, [2, 3], CLOSED_HAT] = 1    # one on an 8th, one on a 16th
    m = compute_metrics(roll)
    assert m["kick_on_beat_ratio"] == 0.75
    assert m["drum_on_grid_ratio"] == pytest.approx(7 / 8)


def test_harmonic_consistency():
    in_key, clash = _empty(), _empty()
    for roll in (in_key, clash):
        roll[1, 0, 0, C2] = 1                       # C
        roll[3, 0, 0, [C3, C3 + 4, C3 + 7]] = 1     # C major triad
    in_key[2, 0, [0, 4], [C4 + 2, C4 + 9]] = 1      # D, A: C major scale
    clash[2, 0, [0, 4], [C4 + 1, C4 + 6]] = 1       # C#, F#: no diatonic scale holds all six
    assert compute_metrics(in_key)["harmonic_consistency"] == 1.0
    assert compute_metrics(clash)["harmonic_consistency"] == pytest.approx(5 / 6)


def test_synthetic_scores_better_than_noise():
    real = compute_metrics(synthetic_techno(64, 2, seed=0))
    noise = compute_metrics((np.random.default_rng(0).random((64, 4, 2, 16, 84)) < 0.02).astype(np.float32))
    assert real["harmonic_consistency"] == 1.0 and noise["harmonic_consistency"] < 0.8
    assert real["kick_on_beat_ratio"] == 1.0 and noise["kick_on_beat_ratio"] < 0.1
    assert real["qualified_note_ratio_drums"] == 1.0 and noise["qualified_note_ratio_drums"] < 0.3
    assert set(real) == set(noise) and len(real) == 14
