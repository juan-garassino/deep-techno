"""Audio windows for the flow model: rendered loops or any folder of recordings.

A window is ``window_samples`` of mono audio that starts on a bar line (as far
as the tempo is known), its tempo in BPM, and a conditioning grid aligned to
the codec's latent frames (``GRID_CHANNELS`` from :mod:`deepTechno.audio.render`).

All windows of a dataset have the same length: ``n_bars`` at the slowest tempo
(``bpm_floor``), rounded up to a multiple of the codec hop. A faster track
therefore shows a little more than ``n_bars`` per window; the BPM conditioning
tells the model which.

Tempo for a recording comes from, in order: ``bpm.csv`` in the folder (rows
``file,bpm[,offset_seconds]``), a ``<name>.bpm`` text file next to the audio,
or :func:`estimate_tempo` (onset autocorrelation). The estimate finds the beat
phase but NOT the downbeat: estimated windows start on a beat and are one bar
multiple long, not necessarily on beat one.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
from dataclasses import dataclass

import numpy as np

from deepTechno.audio.render import GRID_CHANNELS, render_roll, roll_to_grid, step_samples

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff")
N_GRID = len(GRID_CHANNELS)


@dataclass
class AudioWindows:
    wav: np.ndarray        # (N, T) float32
    bpm: np.ndarray        # (N,) float32, NaN where the tempo is unknown
    cond: np.ndarray       # (N, T // hop, 6) float32 grid aligned to latent frames
    sample_rate: int
    hop: int
    names: list[str]       # source of each window (file name or "rendered/<i>")

    def __len__(self) -> int:
        return len(self.wav)

    def subset(self, index: np.ndarray) -> "AudioWindows":
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        return AudioWindows(self.wav[index], self.bpm[index], self.cond[index], self.sample_rate, self.hop,
                            [self.names[i] for i in index])


# --------------------------------------------------------------------------- loading

def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wav.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(sr_in, sr_out)
    return resample_poly(wav, sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path: str, sample_rate: int, max_seconds: float | None = None) -> np.ndarray:
    """Read wav/flac/mp3/ogg with ``soundfile``, mix to mono, resample. Returns float32 ``(T,)``."""
    import soundfile as sf

    with sf.SoundFile(path) as fh:
        frames = -1 if max_seconds is None else int(max_seconds * fh.samplerate)
        wav, sr = fh.read(frames, dtype="float32", always_2d=True), fh.samplerate
    return resample(wav.mean(axis=1), sr, sample_rate)


def find_audio(folder: str) -> list[str]:
    return sorted(os.path.join(root, f) for root, _, files in os.walk(folder) for f in files
                  if f.lower().endswith(AUDIO_EXTENSIONS))


def read_bpm_table(folder: str) -> dict[str, tuple[float, float]]:
    """``bpm.csv`` (``file,bpm[,offset_seconds]``, optional header) -> ``{file name: (bpm, offset)}``."""
    table = {}
    path = os.path.join(folder, "bpm.csv")
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for row in csv.reader(fh):
                try:
                    table[os.path.basename(row[0])] = (float(row[1]), float(row[2]) if len(row) > 2 and row[2] else 0.0)
                except (ValueError, IndexError):
                    continue  # header or malformed row
    return table


def known_tempo(path: str, table: dict[str, tuple[float, float]]) -> tuple[float, float] | None:
    if os.path.basename(path) in table:
        return table[os.path.basename(path)]
    sidecar = os.path.splitext(path)[0] + ".bpm"
    if os.path.exists(sidecar):
        with open(sidecar) as fh:
            return float(fh.read().split()[0]), 0.0
    return None


# --------------------------------------------------------------------------- tempo

def onset_envelope(wav: np.ndarray, sample_rate: int, hop_seconds: float = 0.008, n_fft: int | None = None,
                   band: tuple[float, float] | None = None, log: bool = True) -> tuple[np.ndarray, float]:
    """Positive spectral flux of the STFT, optionally inside ``band`` Hz. Returns (env, frames/s).

    ``log=True`` uses log-compressed magnitudes (every onset counts, loud or
    not: good for tempo); ``log=False`` uses the band's power, so the loudest
    onsets dominate (good for finding the kick). Frame ``i`` is centred on
    sample ``i * hop``.
    """
    hop = max(int(round(hop_seconds * sample_rate)), 1)
    n_fft = n_fft or 2 ** int(np.ceil(np.log2(0.064 * sample_rate)))
    padded = np.pad(np.asarray(wav, dtype=np.float32), n_fft // 2)
    n_frames = 1 + (len(padded) - n_fft) // hop
    index = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    mag = np.abs(np.fft.rfft(padded[index] * np.hanning(n_fft), axis=1))
    if band is not None:
        freqs = np.fft.rfftfreq(n_fft, 1 / sample_rate)
        mag = mag[:, (freqs >= band[0]) & (freqs <= band[1])]
    level = np.log1p(50 * mag) if log else (mag ** 2).sum(axis=1, keepdims=True)
    flux = np.maximum(np.diff(level, axis=0, prepend=0), 0).sum(axis=1)
    flux[0] = 0
    return flux.astype(np.float32), sample_rate / hop


def _interp(values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.interp(positions, np.arange(len(values)), values, left=0.0, right=0.0)


def estimate_tempo(wav: np.ndarray, sample_rate: int, bpm_range: tuple[float, float] = (100.0, 160.0),
                   bpm_step: float = 0.05) -> tuple[float, float]:
    """Tempo and beat phase by onset autocorrelation. Returns ``(bpm, offset_seconds)`` of the first beat.

    The autocorrelation of the onset envelope is summed at 1, 2, 4 and 8 beat
    periods for every candidate tempo in ``bpm_range`` (the long lags make the
    estimate fine-grained); the winner is the best local maximum, so a score
    that merely rises towards an edge of the range is not taken for a tempo. The phase maximises low-band (< 200 Hz) onset
    power on the beats, so it locks to the kick rather than to off-beat hats.
    Assumes a steady tempo; no downbeat detection.
    """
    env, rate = onset_envelope(wav, sample_rate)
    env = env - env.mean()
    spectrum = np.fft.rfft(env, 2 * len(env))
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum))[: len(env)]
    autocorr = autocorr / np.maximum(len(env) - np.arange(len(env)), 1)  # unbiased
    candidates = np.arange(bpm_range[0], bpm_range[1] + 1e-9, bpm_step)
    periods = 60.0 / candidates * rate
    usable = [k for k in (1, 2, 4, 8) if k * periods.max() < 0.5 * len(env)] or [1]
    score = sum(_interp(autocorr, k * periods) for k in usable)
    peaks = np.flatnonzero((score[1:-1] > score[:-2]) & (score[1:-1] >= score[2:])) + 1
    best = peaks[int(np.argmax(score[peaks]))] if len(peaks) else int(np.argmax(score))  # not a range edge
    bpm = float(candidates[best])

    low, _ = onset_envelope(wav, sample_rate, band=(0.0, 200.0), log=False)
    period = 60.0 / bpm * rate
    phases = np.arange(0, period, 0.5)
    beats = np.arange(0, len(low) - period, period)
    strength = [_interp(low, p + beats).sum() for p in phases]
    return bpm, float(phases[int(np.argmax(strength))] / rate)


# --------------------------------------------------------------------------- windows

def window_samples_for(n_bars: int, bpm_floor: float, sample_rate: int, hop: int) -> int:
    """Samples in ``n_bars`` at ``bpm_floor``, rounded up to a multiple of ``hop``."""
    return int(math.ceil(n_bars * 16 * step_samples(bpm_floor, sample_rate) / hop)) * hop


def bar_window_starts(n_total: int, sample_rate: int, bpm: float, offset_seconds: float, window_samples: int,
                      stride_bars: int) -> list[int]:
    """Start samples of windows that begin on bar lines: ``offset + k * stride_bars`` bars."""
    bar = 16 * step_samples(bpm, sample_rate)
    starts, k = [], 0
    while True:
        start = int(round(offset_seconds * sample_rate + k * stride_bars * bar))
        if start + window_samples > n_total:
            return starts
        starts.append(start)
        k += 1


def grid_to_frames(grid: np.ndarray, bpm: float, n_frames: int, frame_rate: float, loop: bool = True) -> np.ndarray:
    """Align a ``(n_steps, G)`` 16th-note grid to latent frames -> ``(n_frames, G)``.

    Frame ``f`` (centre ``(f + 0.5) / frame_rate`` seconds) takes the value of
    the step that is sounding then. Past the end of the grid the pattern loops
    (``loop=True``, matching :func:`render_roll`) or is zero.
    """
    grid = np.asarray(grid, dtype=np.float32)
    steps = np.floor((np.arange(n_frames) + 0.5) / frame_rate / (60.0 / bpm / 4)).astype(int)
    out = grid[steps % len(grid)].copy()
    if not loop:
        out[steps >= len(grid)] = 0
    return out


def estimate_grid(wav: np.ndarray, sample_rate: int, bpm: float) -> np.ndarray:
    """Rough drum grid from audio: onset strength per 16th step in three bands -> ``(n_steps, 6)`` in [0, 1].

    Channels kick (< 150 Hz), snare (200-2500 Hz) and hat (> 5 kHz, or the top
    third of the spectrum at low sample rates); bass, lead and pad stay 0. A
    heuristic so real recordings have a grid to condition on, not a transcription.
    """
    step_s = 60.0 / bpm / 4
    n_steps = int(len(wav) / sample_rate / step_s)
    grid = np.zeros((n_steps, N_GRID), dtype=np.float32)
    nyquist = sample_rate / 2
    for channel, band in enumerate(((0.0, 150.0), (200.0, 2500.0), (min(5000.0, nyquist * 2 / 3), nyquist))):
        env, rate = onset_envelope(wav, sample_rate, hop_seconds=0.004, band=band, log=False)
        for s in range(n_steps):
            lo, hi = int((s - 0.25) * step_s * rate), int((s + 0.5) * step_s * rate) + 1
            grid[s, channel] = env[max(lo, 0):hi].max(initial=0.0)
        grid[:, channel] /= grid[:, channel].max() + 1e-9
    return grid


def build_rendered(n_windows: int, n_bars: int = 2, sample_rate: int = 16000, hop: int = 256,
                   bpm_range: tuple[float, float] = (120.0, 140.0), seed: int = 0,
                   source: str = "synthetic") -> AudioWindows:
    """Synth-rendered loops of the token dataset with exact grids. SYNTHETIC audio, for tests and smoke runs."""
    from deepTechno.data.multitrack import build_dataset

    rng = np.random.default_rng(seed)
    rolls = build_dataset(source, n_windows, n_bars, seed)
    n_samples = window_samples_for(n_bars, bpm_range[0], sample_rate, hop)
    bpm = np.round(rng.uniform(*bpm_range, size=len(rolls))).astype(np.float32)
    wav = np.stack([render_roll(r, b, sample_rate, n_samples, seed + i) for i, (r, b) in enumerate(zip(rolls, bpm))])
    cond = np.stack([grid_to_frames(roll_to_grid(r), b, n_samples // hop, sample_rate / hop) for r, b in zip(rolls, bpm)])
    return AudioWindows(wav, bpm, cond, sample_rate, hop, [f"rendered/{i}" for i in range(len(rolls))])


def build_from_folder(folder: str, n_bars: int = 2, sample_rate: int = 16000, hop: int = 256,
                      bpm_range: tuple[float, float] = (100.0, 160.0), max_windows_per_file: int | None = None,
                      max_seconds_per_file: float | None = None, estimate: bool = True,
                      min_rms: float = 0.02, log=None) -> AudioWindows:
    """Cut every audio file under ``folder`` into windows of ``n_bars`` at ``bpm_range[0]``.

    With a known or estimated tempo the windows start on bar lines and do not
    overlap. With ``estimate=False`` and no sidecar tempo they are consecutive
    and their BPM is NaN (the model then sees the "no tempo" embedding).
    Each file is peak-normalised; near-silent windows are dropped.
    """
    n_samples = window_samples_for(n_bars, bpm_range[0], sample_rate, hop)
    table = read_bpm_table(folder)
    wavs, bpms, conds, names = [], [], [], []
    for path in find_audio(folder):
        try:
            audio = load_audio(path, sample_rate, max_seconds_per_file)
        except Exception as error:  # noqa: BLE001 - one unreadable file must not stop the dataset
            if log:
                log(f"skipping {path}: {error}")
            continue
        if len(audio) < n_samples:
            continue
        audio = 0.9 * audio / (np.abs(audio).max() + 1e-9)
        tempo = known_tempo(path, table)
        if tempo is None and estimate:
            tempo = estimate_tempo(audio, sample_rate, bpm_range)
        if tempo is None:
            bpm, starts = float("nan"), list(range(0, len(audio) - n_samples + 1, n_samples))
        else:
            bpm = tempo[0]
            stride = max(int(math.ceil(n_samples / (16 * step_samples(bpm, sample_rate)) - 1e-6)), 1)
            starts = bar_window_starts(len(audio), sample_rate, bpm, tempo[1], n_samples, stride)
        kept = 0
        for start in starts:
            window = audio[start:start + n_samples]
            if np.sqrt(np.mean(window ** 2)) < min_rms:
                continue
            wavs.append(window)
            bpms.append(bpm)
            grid = estimate_grid(window, sample_rate, bpm) if tempo is not None else np.zeros((1, N_GRID), np.float32)
            conds.append(grid_to_frames(grid, bpm if tempo is not None else 120.0, n_samples // hop,
                                        sample_rate / hop, loop=False))
            names.append(os.path.basename(path))
            kept += 1
            if max_windows_per_file and kept >= max_windows_per_file:
                break
        if log:
            log(f"{os.path.basename(path)}: {bpm:.1f} BPM, {kept} windows")
    if not wavs:
        raise ValueError(f"no usable audio windows under {folder!r}")
    return AudioWindows(np.stack(wavs), np.array(bpms, dtype=np.float32), np.stack(conds), sample_rate, hop, names)


def holdout_mask(names: list[str], fraction: float = 0.1) -> np.ndarray:
    """Boolean mask of held-out windows. Whole files are held out when there is more than one file."""
    unique = sorted(set(names))
    if len(unique) > 1:
        held = set(unique[-max(int(round(fraction * len(unique))), 1):])
        return np.array([n in held for n in names])
    mask = np.zeros(len(names), dtype=bool)
    mask[-max(int(round(fraction * len(names))), 1):] = True
    return mask


# --------------------------------------------------------------------------- latents

def codec_fingerprint(codec) -> str:
    digest = hashlib.sha1(type(codec).__name__.encode())
    for name, tensor in sorted(codec.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def encode_windows(codec, wav: np.ndarray, batch_size: int = 4, cache_dir: str | None = None) -> np.ndarray:
    """Encode ``(N, T)`` audio to ``(N, C, L)`` latents. With ``cache_dir`` the result is stored on disk,

    keyed by the codec weights and the audio bytes, and reused on the next call.
    """
    import torch

    path = None
    if cache_dir:
        key = hashlib.sha1((codec_fingerprint(codec) + hashlib.sha1(np.ascontiguousarray(wav).tobytes()).hexdigest()
                            + str(wav.shape)).encode()).hexdigest()[:20]
        path = os.path.join(cache_dir, f"latents_{key}.npy")
        if os.path.exists(path):
            return np.load(path)
    device = next(codec.parameters()).device
    codec.eval()
    with torch.no_grad():
        latents = np.concatenate([codec.encode(torch.from_numpy(wav[i:i + batch_size])[:, None].to(device)).cpu().numpy()
                                  for i in range(0, len(wav), batch_size)])
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, latents)
    return latents


def build_windows(audio_dir: str | None, n_windows: int, n_bars: int, sample_rate: int, hop: int, seed: int = 0,
                  log=None) -> AudioWindows:
    """The CLI's data switch: a folder of recordings when ``audio_dir`` is given, rendered loops otherwise."""
    if audio_dir:
        data = build_from_folder(audio_dir, n_bars, sample_rate, hop, log=log)
        if n_windows and len(data) > n_windows:  # keep every file represented
            data = data.subset(np.sort(np.random.default_rng(seed).choice(len(data), n_windows, replace=False)))
        return data
    return build_rendered(n_windows, n_bars, sample_rate, hop, seed=seed)
