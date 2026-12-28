"""Round-trip tests for the event tokenizer used by the Music Transformer."""
import pretty_midi
import pytest

from deepTechno.data.tokenizer import RANGE_NOTE_ON, RANGE_TIME_SHIFT, START_IDX, Event, decode_midi, encode_midi
from deepTechno.model.constants import TOKEN_END

NOTES = [  # velocity, pitch, start, end
    (64, 60, 0.00, 0.50),
    (80, 64, 0.25, 0.75),
    (80, 67, 0.50, 2.00),
    (100, 36, 3.50, 3.60),   # after a rest longer than one time-shift token (1 s)
    (100, 60, 3.50, 4.00),   # same onset, repeated pitch
]


def _write(path, notes=NOTES):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(*n) for n in notes]
    pm.instruments.append(inst)
    pm.write(str(path))


def _as_tuples(pm):
    return sorted((n.velocity, n.pitch, round(n.start, 2), round(n.end, 2)) for n in pm.instruments[0].notes)


def test_event_int_round_trip_covers_the_vocab():
    for token in range(TOKEN_END):
        assert Event.from_int(token).to_int() == token
    assert Event.from_int(0).type == "note_on" and Event.from_int(RANGE_NOTE_ON).type == "note_off"
    assert Event.from_int(START_IDX["time_shift"]).type == "time_shift"
    assert Event.from_int(START_IDX["velocity"]).type == "velocity"


def test_midi_round_trip_preserves_notes(tmp_path):
    _write(tmp_path / "in.mid")
    tokens = encode_midi(str(tmp_path / "in.mid"))
    assert all(0 <= t < TOKEN_END for t in tokens)
    assert _as_tuples(decode_midi(tokens)) == sorted(NOTES)


def test_long_rest_is_split_into_max_time_shifts(tmp_path):
    _write(tmp_path / "in.mid")
    tokens = encode_midi(str(tmp_path / "in.mid"))
    assert START_IDX["time_shift"] + RANGE_TIME_SHIFT - 1 in tokens


def test_velocity_is_quantised_to_steps_of_four(tmp_path):
    _write(tmp_path / "in.mid", [(67, 60, 0.0, 0.5)])
    assert _as_tuples(decode_midi(encode_midi(str(tmp_path / "in.mid")))) == [(64, 60, 0.0, 0.5)]


def test_token_round_trip_is_stable(tmp_path):
    _write(tmp_path / "in.mid")
    tokens = encode_midi(str(tmp_path / "in.mid"))
    decode_midi(tokens, file_path=str(tmp_path / "out.mid"))
    assert encode_midi(str(tmp_path / "out.mid")) == tokens


def test_sustain_pedal_extends_notes(tmp_path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(80, 60, 0.0, 0.2), pretty_midi.Note(80, 64, 1.5, 1.7)]
    inst.control_changes = [pretty_midi.ControlChange(64, 127, 0.0), pretty_midi.ControlChange(64, 0, 1.0)]
    pm.instruments.append(inst)
    pm.write(str(tmp_path / "pedal.mid"))
    notes = _as_tuples(decode_midi(encode_midi(str(tmp_path / "pedal.mid"))))
    assert notes == [(80, 60, 0.0, 1.0), (80, 64, 1.5, 1.7)]
