import numpy as np
import pretty_midi
import pytest

from deepTechno.data.multitrack import (
    DRUM_LANE_INDEX, GM_DRUM_TO_LANE, PITCH_LOW, TRACKS,
    assign_role, build_dataset, load_midi_dir, midi_to_roll, roll_to_midi, roll_to_windows,
)
from deepTechno.data.synthetic_techno import BASS_ROOT, synthetic_techno

KICK, SNARE, CLOSED_HAT, OPEN_HAT = DRUM_LANE_INDEX[:4]
STEP = 0.125  # one 16th at 120 BPM, pretty_midi's default tempo


def _write_song(path, numerator=4, n_bars=2):
    """Drums + GM bass + synth lead + synth pad + a low and a high piano, n_bars long."""
    pm = pretty_midi.PrettyMIDI()
    if numerator != 4:
        pm.time_signature_changes.append(pretty_midi.TimeSignature(numerator, 4, 0))

    def inst(program, notes, is_drum=False):
        i = pretty_midi.Instrument(program=program, is_drum=is_drum)
        i.notes = [pretty_midi.Note(100, pitch, step * STEP, step * STEP + 0.1) for step, pitch in notes]
        pm.instruments.append(i)

    last = n_bars * 16 - 1
    inst(0, [(0, 35), (4, 36), (4, 39), (2, 44), (6, 46), (last, 36)], is_drum=True)
    inst(33, [(2, 40)])            # electric bass
    inst(81, [(3, 72)])            # saw lead
    inst(89, [(0, 60), (0, 64), (0, 67)])  # warm pad
    inst(0, [(5, 36)])             # low piano -> bass by register
    inst(0, [(7, 76)])             # high piano -> lead by register
    inst(120, [(1, 60)])           # sound effect -> dropped
    pm.write(str(path))


def test_gm_drum_mapping_covers_core_kit():
    assert GM_DRUM_TO_LANE[35] == GM_DRUM_TO_LANE[36] == 0
    assert GM_DRUM_TO_LANE[38] == GM_DRUM_TO_LANE[39] == GM_DRUM_TO_LANE[40] == 1
    assert GM_DRUM_TO_LANE[42] == GM_DRUM_TO_LANE[44] == 2
    assert GM_DRUM_TO_LANE[46] == 3
    assert len(set(GM_DRUM_TO_LANE.values())) == 9


def test_assign_role_by_program_then_register():
    assert assign_role(0, True, 40) == "drums"
    assert assign_role(38, False, 70) == "bass"
    assert assign_role(81, False, 40) == "lead"
    assert assign_role(89, False, 60) == "pad"
    assert assign_role(48, False, 60) == "pad"
    assert assign_role(0, False, 40) == "bass"
    assert assign_role(0, False, 70) == "lead"
    assert assign_role(120, False, 60) is None


def test_midi_to_roll_assigns_tracks_and_steps(tmp_path):
    _write_song(tmp_path / "song.mid")
    roll = midi_to_roll(str(tmp_path / "song.mid"))
    assert roll.shape == (4, 2, 16, 84)
    drums, bass, lead, pad = roll
    assert drums[0, 0, KICK] == 1 and drums[0, 4, KICK] == 1 and drums[1, 15, KICK] == 1
    assert drums[0, 4, SNARE] == 1          # clap folded onto snare
    assert drums[0, 2, CLOSED_HAT] == 1     # pedal hat folded onto closed hat
    assert drums[0, 6, OPEN_HAT] == 1
    assert drums.sum() == 6
    assert bass[0, 2, 40 - PITCH_LOW] == 1 and bass[0, 5, 36 - PITCH_LOW] == 1 and bass.sum() == 2
    assert lead[0, 3, 72 - PITCH_LOW] == 1 and lead[0, 7, 76 - PITCH_LOW] == 1 and lead.sum() == 2
    assert pad[0, 0].sum() == 3 and pad.sum() == 3


def test_midi_to_roll_rejects_non_4_4(tmp_path):
    _write_song(tmp_path / "waltz.mid", numerator=3)
    assert midi_to_roll(str(tmp_path / "waltz.mid")) is None


def test_load_midi_dir_lakh_layout(tmp_path):
    for sub, bars in (("A/B/C", 4), ("A/D/E", 2)):
        (tmp_path / sub).mkdir(parents=True)
        _write_song(tmp_path / sub / "track.mid", n_bars=bars)
    _write_song(tmp_path / "A" / "waltz.mid", numerator=3)
    (tmp_path / "A" / "broken.mid").write_bytes(b"not a midi file")
    windows = load_midi_dir(str(tmp_path), n_bars=2)
    # 4-bar song: first window kept, second holds one kick and is dropped; 2-bar song: one window
    assert windows.shape == (2, 4, 2, 16, 84)
    assert build_dataset("midi_dir", 10, 2, midi_dir=str(tmp_path)).shape == windows.shape


def test_roll_to_windows_drops_near_empty():
    roll = np.zeros((4, 4, 16, 84), dtype=np.float32)
    roll[0, :2, ::2, KICK] = 1
    assert roll_to_windows(roll, 2).shape == (1, 4, 2, 16, 84)


def test_synthetic_is_seeded_and_techno_shaped():
    a, b = synthetic_techno(8, 2, seed=3), synthetic_techno(8, 2, seed=3)
    assert a.shape == (8, 4, 2, 16, 84) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert not np.array_equal(a, synthetic_techno(8, 2, seed=4))
    assert set(np.unique(a)) == {0.0, 1.0}
    assert (a[:, 0, :, ::4, KICK] == 1).all()                     # four on the floor
    hats = a[:, 0, :, :, CLOSED_HAT] + a[:, 0, :, :, OPEN_HAT]
    assert (hats[:, :, 2::4] >= 1).all()                          # off-beat hats
    assert a[:, 1].sum(-1).max() == 1 and a[:, 2].sum(-1).max() == 1  # monophonic bass and lead
    assert a[:, 1].any(axis=(1, 2))[:, :BASS_ROOT].sum() == 0
    assert (a[:, 3, :, 0].sum(-1) == 3).all()                     # one triad per bar


def test_roll_to_midi_round_trips_through_loader(tmp_path):
    roll = synthetic_techno(1, 2, seed=1)[0]
    pm = roll_to_midi(roll, str(tmp_path / "out" / "sample.mid"))
    assert [i.name for i in pm.instruments] == list(TRACKS)
    assert pm.instruments[0].is_drum
    assert np.array_equal(midi_to_roll(str(tmp_path / "out" / "sample.mid")), roll)


def test_groove_source_uses_real_drums_when_present(tmp_path):
    (tmp_path / "drummer1").mkdir()
    _write_song(tmp_path / "drummer1" / "1_funk_80_beat_4-4.mid")
    data = build_dataset("groove", 4, 2, groove_dir=str(tmp_path))
    assert data.shape == (1, 4, 2, 16, 84)
    assert data[0, 0, 1, 15, KICK] == 1 and data[0, 0].sum() == 6   # drums come from the file
    assert data[0, 1:].sum() > 0                                     # pitched tracks are synthetic
    with pytest.raises(ValueError):
        build_dataset("nope")
