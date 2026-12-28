"""Audio codecs: waveform <-> continuous latents for the flow model.

``Codec`` is the interface: ``encode(wav[B, 1, T]) -> latents[B, C, L]`` and
``decode(latents) -> wav[B, 1, L * hop]`` with ``T`` a multiple of ``hop``.

- :class:`TinyCodec`: a small trainable 1-D conv autoencoder for CPU tests and
  smoke runs (:func:`train_codec`: multi-resolution STFT + L1). Low fidelity.
- :class:`PretrainedCodec`: EnCodec from ``transformers``, using the encoder
  output before quantisation as the latent and feeding the decoder directly.
  Needs the ``audio-pretrained`` extra; imported lazily.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Codec(nn.Module):
    """Interface. Subclasses set ``sample_rate``, ``latent_dim`` and ``hop`` (samples per latent frame)."""

    sample_rate: int
    latent_dim: int
    hop: int

    def encode(self, wav: Tensor) -> Tensor:
        raise NotImplementedError

    def decode(self, latents: Tensor) -> Tensor:
        raise NotImplementedError

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop

    def spec(self) -> dict:
        """Everything :func:`load_codec` needs to rebuild this codec."""
        raise NotImplementedError

    def forward(self, wav: Tensor) -> Tensor:
        return self.decode(self.encode(wav))


class _ResUnit(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation, padding=dilation)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mix(F.elu(self.conv(F.elu(x))))


class TinyCodec(Codec):
    """Strided conv autoencoder. ``hop`` is the product of ``strides`` (all even)."""

    def __init__(self, sample_rate: int = 16000, latent_dim: int = 16, channels: int = 16,
                 strides: tuple[int, ...] = (2, 4, 4, 8), max_channels: int = 128):
        super().__init__()
        if any(s % 2 for s in strides):
            raise ValueError("TinyCodec strides must be even")
        self.config = {"sample_rate": sample_rate, "latent_dim": latent_dim, "channels": channels,
                       "strides": tuple(strides), "max_channels": max_channels}
        self.sample_rate, self.latent_dim = sample_rate, latent_dim
        self.hop = 1
        for s in strides:
            self.hop *= s
        widths = [min(channels * 2 ** i, max_channels) for i in range(len(strides) + 1)]
        enc = [nn.Conv1d(1, widths[0], 7, padding=3)]
        for i, s in enumerate(strides):
            enc += [_ResUnit(widths[i], 1), _ResUnit(widths[i], 3), nn.ELU(),
                    nn.Conv1d(widths[i], widths[i + 1], 2 * s, stride=s, padding=s // 2)]
        enc += [nn.ELU(), nn.Conv1d(widths[-1], latent_dim, 3, padding=1)]
        dec = [nn.Conv1d(latent_dim, widths[-1], 3, padding=1)]
        for i, s in reversed(list(enumerate(strides))):
            dec += [nn.ELU(), nn.ConvTranspose1d(widths[i + 1], widths[i], 2 * s, stride=s, padding=s // 2),
                    _ResUnit(widths[i], 1), _ResUnit(widths[i], 3)]
        dec += [nn.ELU(), nn.Conv1d(widths[0], 1, 7, padding=3)]
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def encode(self, wav: Tensor) -> Tensor:
        if wav.shape[-1] % self.hop:
            raise ValueError(f"waveform length {wav.shape[-1]} is not a multiple of hop {self.hop}")
        return self.encoder(wav)

    def decode(self, latents: Tensor) -> Tensor:
        return self.decoder(latents)

    def spec(self) -> dict:
        return {"kind": "tiny", "config": self.config, "state_dict": self.state_dict()}


class PretrainedCodec(Codec):
    """EnCodec (``transformers.EncodecModel``) with continuous, pre-quantisation latents.

    ``encode`` is the EnCodec encoder output (128 channels; 75 frames/s for
    ``facebook/encodec_24khz``); ``decode`` runs the EnCodec decoder on it,
    skipping the residual vector quantiser. Only mono, unchunked checkpoints
    are supported (``encodec_24khz``, ``encodec_32khz``); the 48 kHz model is
    stereo and chunked. Weights are frozen. Pass ``local_files_only=True`` to
    forbid network access.
    """

    def __init__(self, name: str = "facebook/encodec_24khz", local_files_only: bool = False):
        super().__init__()
        try:
            from transformers import EncodecModel
        except ImportError as error:  # pragma: no cover - depends on the optional extra
            raise ImportError("PretrainedCodec needs the 'audio-pretrained' extra: "
                              "uv sync --extra audio --extra audio-pretrained") from error
        self.name = name
        self.model = EncodecModel.from_pretrained(name, local_files_only=local_files_only).eval()
        config = self.model.config
        if config.audio_channels != 1 or config.chunk_length_s is not None or config.normalize:
            raise ValueError(f"{name}: only mono, unchunked, unnormalised EnCodec checkpoints are supported")
        self.sample_rate, self.latent_dim, self.hop = config.sampling_rate, config.hidden_size, config.hop_length
        self.requires_grad_(False)

    @torch.no_grad()
    def encode(self, wav: Tensor) -> Tensor:
        if wav.shape[-1] % self.hop:
            raise ValueError(f"waveform length {wav.shape[-1]} is not a multiple of hop {self.hop}")
        return self.model.encoder(wav)

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        return self.model.decoder(latents)[..., : latents.shape[-1] * self.hop]

    def spec(self) -> dict:
        return {"kind": "encodec", "name": self.name}


def load_codec(spec: dict, local_files_only: bool = False) -> Codec:
    """Rebuild a codec from :meth:`Codec.spec` (stored inside flow checkpoints)."""
    if spec["kind"] == "tiny":
        codec = TinyCodec(**spec["config"])
        codec.load_state_dict(spec["state_dict"])
        return codec.eval()
    if spec["kind"] == "encodec":
        return PretrainedCodec(spec["name"], local_files_only=local_files_only)
    raise ValueError(f"unknown codec kind {spec['kind']!r}")


def save_codec(codec: Codec, path: str) -> None:
    torch.save(codec.spec(), path)


def load_codec_file(path: str) -> Codec:
    return load_codec(torch.load(path, map_location="cpu"))


def stft_loss(pred: Tensor, target: Tensor, fft_sizes: tuple[int, ...] = (128, 512, 2048)) -> Tensor:
    """Multi-resolution STFT loss on ``[B, 1, T]``: spectral convergence + L1 of log magnitudes."""
    loss = pred.new_zeros(())
    for n_fft in fft_sizes:
        window = torch.hann_window(n_fft, device=pred.device)
        a, b = (torch.stft(x.squeeze(1), n_fft, n_fft // 4, window=window, return_complex=True).abs()
                for x in (pred, target))
        convergence = torch.linalg.norm(a - b) / torch.linalg.norm(b).clamp_min(1e-5)
        loss = loss + convergence + F.l1_loss(torch.log(a + 1e-3), torch.log(b + 1e-3))
    return loss / len(fft_sizes)


def train_codec(codec: Codec, wav: Tensor, steps: int, batch_size: int = 8, crop: int = 8192, lr: float = 1e-3,
                seed: int = 0, log_every: int = 0) -> list[float]:
    """Autoencoder training on random crops of ``wav`` ``[N, T]``. Loss: STFT loss + L1. Returns the loss per step."""
    gen = torch.Generator().manual_seed(seed)
    device = next(codec.parameters()).device
    crop = min(crop, wav.shape[-1]) // codec.hop * codec.hop
    opt = torch.optim.AdamW(codec.parameters(), lr=lr, betas=(0.8, 0.99))
    losses = []
    codec.train()
    for step in range(steps):
        rows = torch.randint(len(wav), (batch_size,), generator=gen)
        starts = torch.randint(wav.shape[-1] - crop + 1, (batch_size,), generator=gen)
        batch = torch.stack([wav[r, s:s + crop] for r, s in zip(rows.tolist(), starts.tolist())])[:, None].to(device)
        out = codec(batch)
        loss = stft_loss(out, batch) + F.l1_loss(out, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"codec step {step}: loss {loss.item():.4f}")
    codec.eval()
    return losses
