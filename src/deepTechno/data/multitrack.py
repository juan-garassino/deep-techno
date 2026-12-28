"""4-track (drums, bass, lead, pad) pianoroll dataset on the 16-step 4/4 grid.

Rolls are binary onset grids shaped ``(4, n_bars, 16, 84)``; pitch index 0 is
MIDI note 24. The drum track only uses the nine lane pitches in
``DRUM_LANE_PITCHES``; every General MIDI drum note is folded onto one of them.

Sources:
- Groove MIDI (real drum performances, :func:`download_groove`, :func:`load_groove_drums`)
- a local directory of multi-instrument MIDI in Lakh layout (:func:`load_midi_dir`)
- the rule-based generator in :mod:`deepTechno.data.synthetic_techno`
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import urllib.request
import zipfile

import numpy as np
import pretty_midi

TRACKS = ("drums", "bass", "lead", "pad")
N_TRACKS = len(TRACKS)
N_STEPS_PER_BAR = 16
N_PITCHES = 84
PITCH_LOW = 24

GROOVE_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"

DRUM_LANES = ("kick", "snare", "closed_hat", "open_hat", "low_tom", "mid_tom", "high_tom", "crash", "ride")
DRUM_LANE_PITCHES = (36, 38, 42, 46, 45, 48, 50, 49, 51)
DRUM_LANE_INDEX = tuple(p - PITCH_LOW for p in DRUM_LANE_PITCHES)

# GM percussion (plus the Roland TD-11 notes Groove uses) folded onto the nine lanes.
_GM_DRUM_GROUPS = {
    "kick": (35, 36),
    "snare": (27, 28, 31, 32, 33, 34, 37, 38, 39, 40, 56, 65, 66, 75, 85),
    "closed_hat": (22, 42, 44, 54, 68, 69, 70, 71, 73, 78, 80),
    "open_hat": (26, 46, 67, 72, 74, 79, 81),
    "low_tom": (29, 41, 43, 45, 61, 64, 84),
    "mid_tom": (47, 48, 60, 63, 77, 86, 87),
    "high_tom": (30, 50, 62, 76, 83),
    "crash": (49, 52, 55, 57, 58),
    "ride": (51, 53, 59, 82),
}
GM_DRUM_TO_LANE = {
    note: DRUM_LANES.index(lane) for lane, notes in _GM_DRUM_GROUPS.items() for note in notes
}

# Playable MIDI range per pitched track; used by the qualified-note metric.
TRACK_REGISTER = {"bass": (24, 59), "lead": (48, 107), "pad": (36, 95)}


def assign_role(program: int, is_drum: bool, mean_pitch: float) -> str | None:
    """Map a MIDI instrument to drums/bass/lead/pad by GM program, then by register."""
    if is_drum:
        return "drums"
    if program >= 112:  # GM percussive and sound-effect families
        return None
    if 32 <= program <= 39:
        return "bass"
    if 16 <= program <= 23 or 48 <= program <= 55 or 88 <= program <= 95:  # organ, ensemble, synth pad
        return "pad"
    if 80 <= program <= 87:
        return "lead"
    return "bass" if mean_pitch < 48 else "lead"


def midi_to_roll(path: str) -> np.ndarray | None:
    """Quantise a MIDI file to ``(4, n_bars, 16, 84)``. Returns None unless it is 4/4."""
    pm = pretty_midi.PrettyMIDI(path)
    if any((ts.numerator, ts.denominator) != (4, 4) for ts in pm.time_signature_changes):
        return None
    beats = pm.get_beats()
    if len(beats) < 2:
        return None
    # one extra beat so onsets after the last beat are extrapolated instead of clamped
    beats = np.append(beats, 2 * beats[-1] - beats[-2])
    onsets = []  # (track, steps, pitch indices)
    for inst in pm.instruments:
        if not inst.notes:
            continue
        pitches = np.array([n.pitch for n in inst.notes])
        role = assign_role(inst.program, inst.is_drum, float(pitches.mean()))
        if role is None:
            continue
        starts = np.array([n.start for n in inst.notes])
        steps = np.rint(np.interp(starts, beats, np.arange(len(beats))) * 4).astype(int)
        if inst.is_drum:
            lanes = np.array([GM_DRUM_TO_LANE.get(p, -1) for p in pitches])
            keep = lanes >= 0
            cols = np.array(DRUM_LANE_INDEX)[lanes[keep]]
        else:
            keep = (pitches >= PITCH_LOW) & (pitches < PITCH_LOW + N_PITCHES)
            cols = pitches[keep] - PITCH_LOW
        if keep.any():
            onsets.append((TRACKS.index(role), steps[keep], cols))
    if not onsets:
        return None
    n_bars = max(steps.max() for _, steps, _ in onsets) // N_STEPS_PER_BAR + 1
    roll = np.zeros((N_TRACKS, n_bars * N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    for track, steps, cols in onsets:
        roll[track, steps, cols] = 1.0
    return roll.reshape(N_TRACKS, n_bars, N_STEPS_PER_BAR, N_PITCHES)


def roll_to_windows(roll: np.ndarray, n_bars: int, min_onsets: int = 8) -> np.ndarray:
    """Cut a song roll into non-overlapping ``n_bars`` windows, dropping near-empty ones."""
    n = roll.shape[1] // n_bars
    windows = roll[:, : n * n_bars].reshape(N_TRACKS, n, n_bars, N_STEPS_PER_BAR, N_PITCHES)
    windows = windows.transpose(1, 0, 2, 3, 4)
    return windows[windows.sum(axis=(1, 2, 3, 4)) >= min_onsets]


def find_midi(root: str) -> list[str]:
    paths = []
    for ext in ("mid", "midi", "MID"):
        paths += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    return sorted(set(paths))


def load_midi_dir(root: str, n_bars: int = 2, max_windows: int | None = None) -> np.ndarray:
    """Load every 4/4 MIDI under ``root`` (Lakh layout) into ``(N, 4, n_bars, 16, 84)`` windows."""
    windows, total = [], 0
    paths = find_midi(root)
    random.Random(0).shuffle(paths)  # so a max_windows cut is a sample, not the first folders
    for path in paths:
        try:
            roll = midi_to_roll(path)
        except Exception:  # Lakh contains many corrupt files; skip them
            continue
        if roll is None:
            continue
        w = roll_to_windows(roll, n_bars)
        windows.append(w)
        total += len(w)
        if max_windows is not None and total >= max_windows:
            break
    if not windows:
        return np.zeros((0, N_TRACKS, n_bars, N_STEPS_PER_BAR, N_PITCHES), dtype=np.float32)
    return np.concatenate(windows)[:max_windows]


def download_groove(data_dir: str = "dataset/groove") -> str:
    """Download and extract the MIDI-only Groove dataset (about 3 MB) unless already present."""
    if find_midi(data_dir):
        return data_dir
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "groove-v1.0.0-midionly.zip")
    urllib.request.urlretrieve(GROOVE_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return data_dir


def load_groove_drums(data_dir: str = "dataset/groove", n_bars: int = 2,
                      max_windows: int | None = None) -> np.ndarray:
    """Groove drum windows ``(N, n_bars, 16, 84)`` (drum track only)."""
    return load_midi_dir(data_dir, n_bars, max_windows)[:, 0]


def build_dataset(source: str = "synthetic", n_windows: int = 2048, n_bars: int = 2, seed: int = 0,
                  groove_dir: str = "dataset/groove", midi_dir: str | None = None) -> np.ndarray:
    """Return ``(N, 4, n_bars, 16, 84)`` windows.

    ``synthetic``: rule-based techno patterns. ``groove``: real Groove drums with
    synthetic bass/lead/pad (the pitched tracks do not react to the drums).
    ``midi_dir``: real multi-instrument MIDI from ``midi_dir``.
    """
    from deepTechno.data.synthetic_techno import synthetic_techno

    if source == "synthetic":
        return synthetic_techno(n_windows, n_bars, seed)
    if source == "groove":
        drums = load_groove_drums(groove_dir, n_bars, n_windows)
        data = synthetic_techno(len(drums), n_bars, seed)
        data[:, 0] = drums
        return data
    if source == "midi_dir":
        return load_midi_dir(midi_dir, n_bars, n_windows)
    raise ValueError(f"unknown source {source!r}")


_PROGRAMS = {"bass": 38, "lead": 81, "pad": 89}
_MAX_NOTE_STEPS = {"drums": 1, "bass": 2, "lead": 4, "pad": 16}


def roll_to_midi(roll: np.ndarray, path: str | None = None, bpm: float = 128.0) -> pretty_midi.PrettyMIDI:
    """Render one ``(4, n_bars, 16, 84)`` window to a 4-instrument MIDI file."""
    step_sec = 60.0 / bpm / 4
    flat = roll.reshape(N_TRACKS, -1, N_PITCHES)
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    for k, name in enumerate(TRACKS):
        inst = pretty_midi.Instrument(program=_PROGRAMS.get(name, 0), is_drum=name == "drums", name=name)
        onset_steps = np.flatnonzero(flat[k].any(axis=1))
        for i, step in enumerate(onset_steps):
            nxt = onset_steps[i + 1] if i + 1 < len(onset_steps) else flat.shape[1]
            length = min(nxt - step, _MAX_NOTE_STEPS[name])
            for p in np.flatnonzero(flat[k, step]):
                inst.notes.append(pretty_midi.Note(
                    velocity=100, pitch=int(p) + PITCH_LOW,
                    start=step * step_sec, end=(step + length) * step_sec))
        pm.instruments.append(inst)
    if path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        pm.write(path)
    return pm


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Groove MIDI dataset (MIDI only).")
    parser.add_argument("--data-dir", default="dataset/groove")
    args = parser.parse_args()
    path = download_groove(args.data_dir)
    print(f"{len(find_midi(path))} MIDI files in {path}")


if __name__ == "__main__":
    main()
