"""Numpy drum machine / synth: renders 4-track rolls or tokens to a waveform.

    python -m deepTechno.audio.render --source synthetic --bpm 128 --out outputs/audio/render.wav
    python -m deepTechno.audio.render --checkpoint results/multitrack/cross_track.pt --out loop.wav
    python -m deepTechno.audio.render --midi loop.mid --out loop.wav

Voices: kick (pitch-swept sine), snare (noise + tone), closed/open hat, crash
and ride (high-passed noise), toms (swept sine), bass (saw through a one-pole
low-pass, decaying), lead (square), pad (three detuned saws, slow attack).
Makes token loops listenable and gives the audio tests paired (grid, audio)
data offline. It is a SYNTH: its output is not a real recording.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from deepTechno.data.multitrack import (
    DRUM_LANE_INDEX, DRUM_LANES, N_PITCHES, N_STEPS_PER_BAR, N_TRACKS, PITCH_LOW, TRACKS,
)

GRID_CHANNELS = ("kick", "snare", "hat", "bass", "lead", "pad")
_SNARE_LANES = [DRUM_LANES.index(n) for n in ("snare", "low_tom", "mid_tom", "high_tom")]
_HAT_LANES = [DRUM_LANES.index(n) for n in ("closed_hat", "open_hat", "crash", "ride")]
_TRACK_GAIN = {"drums": 1.0, "bass": 0.5, "lead": 0.22, "pad": 0.12}
_NOTE_STEPS = {"bass": 1.6, "lead": 1.2, "pad": 16.0}  # note length in 16th steps


def step_samples(bpm: float, sample_rate: int) -> float:
    """Length of one 16th-note step in (fractional) samples."""
    return 60.0 / bpm / 4 * sample_rate


def roll_to_grid(roll: np.ndarray) -> np.ndarray:
    """``(..., 4, n_bars, 16, 84)`` roll -> ``(..., n_bars * 16, 6)`` onset grid in ``GRID_CHANNELS`` order."""
    r = np.asarray(roll).reshape(*roll.shape[:-4], N_TRACKS, -1, N_PITCHES) > 0.5
    lanes = r[..., 0, :, :][..., list(DRUM_LANE_INDEX)]
    channels = [lanes[..., 0], lanes[..., _SNARE_LANES].any(-1), lanes[..., _HAT_LANES].any(-1),
                r[..., 1, :, :].any(-1), r[..., 2, :, :].any(-1), r[..., 3, :, :].any(-1)]
    return np.stack(channels, axis=-1).astype(np.float32)


def _midi_hz(pitch_index: int) -> float:
    return 440.0 * 2 ** ((pitch_index + PITCH_LOW - 69) / 12)


def _sweep(n: int, sr: int, f_start: float, f_end: float, sweep_s: float, decay_s: float) -> np.ndarray:
    t = np.arange(n) / sr
    freq = f_end + (f_start - f_end) * np.exp(-t / sweep_s)
    return np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / decay_s)


def _noise(n: int, sr: int, decay_s: float, rng: np.random.Generator, highpass: int = 2) -> np.ndarray:
    x = rng.standard_normal(n + highpass)
    for _ in range(highpass):  # first differences: a crude high-pass
        x = np.diff(x)
    return x / (np.abs(x).max() + 1e-9) * np.exp(-np.arange(n) / sr / decay_s)


def _drum_voice(lane: str, sr: int, rng: np.random.Generator) -> np.ndarray:
    if lane == "kick":
        return _sweep(int(0.30 * sr), sr, 160.0, 48.0, 0.035, 0.09)
    if lane == "snare":
        n = int(0.18 * sr)
        return 0.6 * _noise(n, sr, 0.05, rng, highpass=1) + 0.4 * _sweep(n, sr, 240.0, 180.0, 0.02, 0.05)
    if lane == "closed_hat":
        return 0.35 * _noise(int(0.05 * sr), sr, 0.012, rng)
    if lane == "open_hat":
        return 0.35 * _noise(int(0.25 * sr), sr, 0.08, rng)
    if lane in ("crash", "ride"):
        return 0.3 * _noise(int(0.6 * sr), sr, 0.2 if lane == "crash" else 0.12, rng)
    f = {"low_tom": 90.0, "mid_tom": 130.0, "high_tom": 180.0}[lane]
    return 0.7 * _sweep(int(0.25 * sr), sr, 1.6 * f, f, 0.03, 0.08)


def _saw(phase: np.ndarray) -> np.ndarray:
    return 2 * (phase % 1.0) - 1


def _pitched_voice(track: str, pitch_index: int, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    f = _midi_hz(pitch_index)
    if track == "bass":
        x = _saw(f * t)
        alpha = min(1.0, 2 * np.pi * 6 * f / sr)  # one-pole low-pass about six harmonics up
        y = np.empty(n)
        acc = 0.0
        for i in range(n):
            acc += alpha * (x[i] - acc)
            y[i] = acc
        env = np.minimum(t / 0.004, 1.0) * np.exp(-t / 0.12)
    elif track == "lead":
        y = np.sign(np.sin(2 * np.pi * f * t))
        env = np.minimum(t / 0.003, 1.0) * np.exp(-t / 0.10)
    else:
        y = sum(_saw(f * d * t) for d in (0.994, 1.0, 1.006)) / 3
        env = np.minimum(t / 0.15, 1.0) * np.minimum((n - 1 - np.arange(n)) / (0.1 * sr), 1.0).clip(0)
    return y * env * np.minimum((n - np.arange(n)) / (0.005 * sr), 1.0)  # short fade-out against clicks


def render_roll(roll: np.ndarray, bpm: float = 128.0, sample_rate: int = 16000, n_samples: int | None = None,
                seed: int = 0) -> np.ndarray:
    """Render one ``(4, n_bars, 16, 84)`` roll to mono float32 in [-1, 1].

    Step ``s`` starts at sample ``round(s * step_samples(bpm, sample_rate))``.
    With ``n_samples`` longer than the roll, the pattern loops; shorter cuts it.
    """
    rng = np.random.default_rng(seed)
    grid = np.asarray(roll).reshape(N_TRACKS, -1, N_PITCHES) > 0.5
    n_steps, step = grid.shape[1], step_samples(bpm, sample_rate)
    if n_samples is None:
        n_samples = int(round(n_steps * step))
    total_steps = int(np.ceil(n_samples / step))
    out = np.zeros(n_samples + sample_rate, dtype=np.float64)  # one second of tail, cut below
    drum_voices = {lane: _drum_voice(lane, sample_rate, rng) for lane in DRUM_LANES}
    pitched_cache: dict[tuple[str, int], np.ndarray] = {}
    for s in range(total_steps):
        start = int(round(s * step))
        if start >= n_samples:
            break
        column = grid[:, s % n_steps]
        for lane, pitch in zip(DRUM_LANES, DRUM_LANE_INDEX):
            if column[0, pitch]:
                voice = drum_voices[lane]
                out[start:start + len(voice)] += _TRACK_GAIN["drums"] * voice[: len(out) - start]
        for k in (1, 2, 3):
            track = TRACKS[k]
            for pitch in np.flatnonzero(column[k]):
                key = (track, int(pitch))
                if key not in pitched_cache:
                    pitched_cache[key] = _pitched_voice(track, int(pitch), int(_NOTE_STEPS[track] * step), sample_rate)
                voice = pitched_cache[key]
                out[start:start + len(voice)] += _TRACK_GAIN[track] * voice[: len(out) - start]
    return np.tanh(0.9 * out[:n_samples]).astype(np.float32)  # soft clip


def render_tokens(tokens: np.ndarray, bpm: float = 128.0, sample_rate: int = 16000,
                  n_samples: int | None = None, seed: int = 0) -> np.ndarray:
    """Render one ``(4, T)`` token window from the cross-track vocabulary."""
    from deepTechno.data.track_tokens import tokens_to_roll

    return render_roll(tokens_to_roll(np.asarray(tokens)[None])[0], bpm, sample_rate, n_samples, seed)


def write_wav(path: str, wav: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, np.asarray(wav, dtype=np.float32).reshape(-1), sample_rate, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", help="cross-track Transformer checkpoint to sample a pattern from")
    group.add_argument("--midi", help="MIDI file to render (quantised to the 16-step grid)")
    group.add_argument("--source", default="synthetic", choices=("synthetic", "groove"))
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--loops", type=int, default=2, help="how many times the pattern repeats")
    parser.add_argument("--bpm", type=float, default=128.0)
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--out", default="outputs/audio/render.wav")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.checkpoint:
        import torch

        from deepTechno.data.track_tokens import tokens_to_roll
        from deepTechno.model.cross_track import load_cross_track

        torch.manual_seed(args.seed)
        model = load_cross_track(args.checkpoint).eval()
        roll = tokens_to_roll(model.generate(1, args.n_bars * N_STEPS_PER_BAR, top_p=0.95).numpy())[0]
    elif args.midi:
        from deepTechno.data.multitrack import midi_to_roll

        roll = midi_to_roll(args.midi)
        if roll is None:
            raise SystemExit(f"{args.midi}: not a usable 4/4 MIDI file")
    else:
        from deepTechno.data.multitrack import build_dataset

        roll = build_dataset(args.source, 1, args.n_bars, args.seed)[0]
    n_samples = int(round(roll.shape[1] * N_STEPS_PER_BAR * step_samples(args.bpm, args.sample_rate))) * args.loops
    write_wav(args.out, render_roll(roll, args.bpm, args.sample_rate, n_samples, args.seed), args.sample_rate)
    print(f"wrote {args.out} ({n_samples / args.sample_rate:.2f} s at {args.bpm:g} BPM)")


if __name__ == "__main__":
    main()
