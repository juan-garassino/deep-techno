import numpy as np
import pytest

from deepTechno.data.multitrack import DRUM_LANE_INDEX
from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.rl.groove_reward import DEFAULT_WEIGHTS, groove_reward, groove_terms

KICK, SNARE, CLOSED_HAT, OPEN_HAT = DRUM_LANE_INDEX[:4]
C2, C3, C4 = 12, 24, 36


def _ideal(n_bars=2):
    roll = np.zeros((4, n_bars, 16, 84), dtype=np.float32)
    roll[0, :, ::4, KICK] = 1
    roll[0, :, 2::4, CLOSED_HAT] = 1
    roll[1, :, 2::4, C2] = 1
    roll[2, :, [1, 5], [C4, C4 + 7]] = 1
    roll[3, :, 0, [C3, C3 + 4, C3 + 7]] = 1
    return roll


def _terms(roll):
    return {k: float(v[0]) for k, v in groove_terms(roll).items()}


def test_weights_sum_to_one_and_cover_all_terms():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(DEFAULT_WEIGHTS) == set(groove_terms(_ideal()))


def test_ideal_loop():
    t = _terms(_ideal())
    assert t["kick_on_beat"] == 1 and t["offbeat_hat"] == 1
    assert t["bass_in_key"] == 1 and t["bass_off_kick"] == 1 and t["non_empty"] == 1
    assert t["variation"] == pytest.approx(0.75)     # exact repetition
    assert groove_reward(_ideal())[0] == pytest.approx(1 - 0.15 * 0.25)


def test_kick_and_hat_are_f1_not_recall():
    roll = _ideal()
    roll[0, :, :, KICK] = 1                           # kick on every step
    roll[0, :, :, CLOSED_HAT] = 0
    roll[0, :, ::2, OPEN_HAT] = 1                     # hats on every 8th
    t = _terms(roll)
    assert t["kick_on_beat"] == pytest.approx(0.4)    # precision 1/4, recall 1
    assert t["offbeat_hat"] == pytest.approx(2 / 3)   # precision 1/2, recall 1
    silent = _ideal()
    silent[0] = 0
    assert _terms(silent)["kick_on_beat"] == 0 and _terms(silent)["offbeat_hat"] == 0


def test_bass_terms():
    roll = _ideal()
    roll[1] = 0
    assert _terms(roll)["bass_in_key"] == 0 and _terms(roll)["bass_off_kick"] == 0
    roll[1, 0, [0, 2], C2] = 1                        # one bass note under a kick, one free
    assert _terms(roll)["bass_off_kick"] == 0.5
    roll[1, 0, 6, C2 + 1] = 1                         # C# against a C major pad and lead
    assert _terms(roll)["bass_in_key"] == pytest.approx(2 / 3)


def test_variation_prefers_small_change_over_loop_or_chaos():
    loop = _ideal()
    small = _ideal()
    small[2, 1, 9, C4 + 2] = 1
    chaos = _ideal()
    chaos[:, 1] = np.roll(chaos[:, 1], 1, axis=1)     # bar 2 shares no onset with bar 1
    v = [_terms(r)["variation"] for r in (loop, small, chaos)]
    assert v[1] > v[0] > v[2] == pytest.approx(0.0)
    assert _terms(_ideal(1))["variation"] == 1


def test_non_empty_counts_track_bar_cells():
    roll = _ideal()
    roll[2, 1] = 0
    roll[3] = 0
    assert _terms(roll)["non_empty"] == pytest.approx(5 / 8)


def test_reward_ranks_synthetic_above_noise_above_silence():
    synthetic = groove_reward(synthetic_techno(64, 2, seed=0))
    noise = groove_reward((np.random.default_rng(0).random((64, 4, 2, 16, 84)) < 0.02).astype(np.float32))
    silence = groove_reward(np.zeros((2, 4, 2, 16, 84), dtype=np.float32))
    assert synthetic.shape == (64,) and (synthetic >= 0).all() and (synthetic <= 1).all()
    assert synthetic.mean() > 0.9 > 0.5 > noise.mean() > silence.mean()
