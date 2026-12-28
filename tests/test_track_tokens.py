import numpy as np

from deepTechno.data.multitrack import DRUM_LANE_INDEX
from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.data.track_tokens import TRACK_VOCAB, VOCAB_SIZE, roll_to_tokens, tokens_to_roll


def test_vocab_sizes():
    assert TRACK_VOCAB == (512, 85, 85, 337) and VOCAB_SIZE == 512


def test_synthetic_round_trip_is_exact():
    rolls = synthetic_techno(32, 2, seed=0)
    tokens = roll_to_tokens(rolls)
    assert tokens.shape == (32, 4, 32) and tokens.dtype == np.int64
    assert all(tokens[:, k].max() < TRACK_VOCAB[k] for k in range(4))
    assert np.array_equal(tokens_to_roll(tokens), rolls)


def test_hand_built_tokens():
    roll = np.zeros((1, 4, 1, 16, 84), dtype=np.float32)
    roll[0, 0, 0, 0, [DRUM_LANE_INDEX[0], DRUM_LANE_INDEX[2]]] = 1   # kick + closed hat
    roll[0, 1, 0, 1, [10, 20]] = 1                                   # bass keeps the lowest
    roll[0, 2, 0, 2, [40, 50]] = 1                                   # lead keeps the highest
    roll[0, 3, 0, 3, [30, 34, 37]] = 1                               # major triad
    roll[0, 3, 0, 4, [30, 33, 37]] = 1                               # minor triad
    roll[0, 3, 0, 5, [30, 37]] = 1                                   # fifth
    roll[0, 3, 0, 6, 83] = 1                                         # single top note
    tokens = roll_to_tokens(roll)[0]
    assert tokens[0, 0] == 0b101
    assert tokens[1, 1] == 11 and tokens[2, 2] == 51
    assert list(tokens[3, 3:7]) == [1 + 120 + 3, 1 + 120 + 2, 1 + 120 + 1, 1 + 4 * 83]
    assert tokens.sum() == tokens[0, 0] + tokens[1, 1] + tokens[2, 2] + tokens[3, 3:7].sum()

    back = tokens_to_roll(tokens[None])
    assert np.flatnonzero(back[0, 1, 0, 1]).tolist() == [10]
    assert np.flatnonzero(back[0, 2, 0, 2]).tolist() == [50]
    assert np.array_equal(back[0, 3], roll[0, 3]) and np.array_equal(back[0, 0], roll[0, 0])


def test_every_token_decodes_in_range():
    tokens = np.stack([np.resize(np.arange(v), 512) for v in TRACK_VOCAB])[None]
    assert np.array_equal(roll_to_tokens(tokens_to_roll(tokens))[0, :3], tokens[0, :3])
