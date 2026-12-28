"""Audio metrics: spectral distance to real clips (with baselines) and a beat-grid check.

- :func:`spectral_distance`: two numbers between two sets of clips, both on
  log-mel spectrogram frames (48 bands). ``ltas_db`` is the mean absolute
  difference of the long-term average spectra in dB. ``frechet`` is the Fréchet
  distance between diagonal Gaussians fitted to the frames of each set (a
  spectral stand-in for FAD: no pretrained embedding, so it sees timbre and
  dynamics, not musical structure).
- :func:`spectral_report`: generated vs held-out, with a floor (training clips
  vs held-out) and a ceiling (white noise at the same RMS vs held-out).
- :func:`beat_grid_score`: is there low-frequency onset energy on the quarter
  notes at the conditioned tempo?
"""
from __future__ import annotations

import numpy as np

from deepTechno.audio.data import onset_envelope

N_MELS = 48


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int = N_MELS, f_min: float = 30.0) -> np.ndarray:
    mel = lambda f: 2595.0 * np.log10(1 + f / 700.0)  # noqa: E731
    edges = 700.0 * (10 ** (np.linspace(mel(f_min), mel(sample_rate / 2), n_mels + 2) / 2595.0) - 1)
    freqs = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bank = np.minimum((freqs - lower) / (centre - lower), (upper - freqs) / (upper - centre)).clip(0)
    return bank / (bank.sum(axis=1, keepdims=True) + 1e-9)


def log_mel_frames(clips: np.ndarray, sample_rate: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """``(N, T)`` clips -> ``(total frames, 48)`` log-mel power in dB."""
    clips = np.atleast_2d(np.asarray(clips, dtype=np.float32))
    index = np.arange(n_fft)[None, :] + hop * np.arange(1 + (clips.shape[1] - n_fft) // hop)[:, None]
    bank = _mel_filterbank(sample_rate, n_fft)
    frames = [np.abs(np.fft.rfft(clip[index] * np.hanning(n_fft), axis=1)) ** 2 @ bank.T for clip in clips]
    return 10 * np.log10(np.concatenate(frames) + 1e-8)


def spectral_distance(a: np.ndarray, b: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Distances between clip sets ``a`` and ``b`` (``(N, T)`` each). 0 for identical sets; lower is closer."""
    fa, fb = log_mel_frames(a, sample_rate), log_mel_frames(b, sample_rate)
    mean_a, mean_b, std_a, std_b = fa.mean(0), fb.mean(0), fa.std(0), fb.std(0)
    return {"ltas_db": float(np.abs(mean_a - mean_b).mean()),
            "frechet": float(((mean_a - mean_b) ** 2).sum() + ((std_a - std_b) ** 2).sum())}


def noise_like(clips: np.ndarray, seed: int = 0) -> np.ndarray:
    """White noise with the same shape and per-clip RMS as ``clips``."""
    noise = np.random.default_rng(seed).standard_normal(clips.shape).astype(np.float32)
    rms = lambda x: np.sqrt((x ** 2).mean(axis=-1, keepdims=True))  # noqa: E731
    return noise * rms(clips) / rms(noise)


def spectral_report(generated: np.ndarray, held_out: np.ndarray, train: np.ndarray | None,
                    sample_rate: int, seed: int = 0) -> dict[str, dict[str, float]]:
    """Generated vs held-out real clips, next to the train-vs-held-out floor and a white-noise baseline."""
    report = {"generated_vs_held_out": spectral_distance(generated, held_out, sample_rate),
              "noise_vs_held_out": spectral_distance(noise_like(held_out, seed), held_out, sample_rate)}
    if train is not None and len(train):
        report["train_vs_held_out"] = spectral_distance(train, held_out, sample_rate)
    return report


def beat_grid_score(wav: np.ndarray, sample_rate: int, bpm: float, offset_seconds: float = 0.0) -> dict[str, float]:
    """Low-band (< 150 Hz) onset power on the beat grid of one clip that starts ``offset_seconds`` before a beat.

    Each beat is split into its four 16th positions and the peak onset strength
    within a quarter step of each position is taken.

    - ``on_beat_energy``: strength on the quarter notes / strength on all four
      positions. 0.25 for a flat signal, 1.0 when only the beats carry kicks.
    - ``beat_hit_ratio``: share of beats whose quarter-note position is the
      strongest of its four. Chance is 0.25.
    """
    env, rate = onset_envelope(wav, sample_rate, hop_seconds=0.004, band=(0.0, 150.0), log=False)
    step = 60.0 / bpm / 4 * rate
    n_steps = int((len(env) - offset_seconds * rate - step / 4) / step) // 4 * 4
    if n_steps < 4:
        return {"on_beat_energy": float("nan"), "beat_hit_ratio": float("nan")}
    peaks = np.empty(n_steps)
    for s in range(n_steps):
        centre = offset_seconds * rate + s * step
        peaks[s] = env[max(int(round(centre - step / 4)), 0):int(round(centre + step / 4)) + 1].max(initial=0.0)
    beats = peaks.reshape(-1, 4)
    return {"on_beat_energy": float(beats[:, 0].sum() / (beats.sum() + 1e-9)),
            "beat_hit_ratio": float((beats.argmax(axis=1) == 0).mean())}


def mean_beat_grid(clips: np.ndarray, sample_rate: int, bpm: np.ndarray) -> dict[str, float]:
    """:func:`beat_grid_score` averaged over clips (NaN tempi skipped)."""
    scores = [beat_grid_score(c, sample_rate, float(b)) for c, b in zip(clips, np.broadcast_to(bpm, len(clips)))
              if np.isfinite(b)]
    if not scores:
        return {"on_beat_energy": float("nan"), "beat_hit_ratio": float("nan")}
    return {key: float(np.nanmean([s[key] for s in scores])) for key in scores[0]}
