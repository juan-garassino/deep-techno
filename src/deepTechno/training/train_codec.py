"""Train the TinyCodec autoencoder (CPU smoke-scale stand-in for a pretrained codec).

    python -m deepTechno.training.train_codec --steps 800                       # rendered loops
    python -m deepTechno.training.train_codec --audio-dir /path/to/my/tracks    # real recordings
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from deepTechno.audio.codec import TinyCodec, save_codec, train_codec
from deepTechno.audio.data import build_windows, holdout_mask
from deepTechno.audio.metrics import spectral_distance
from deepTechno.audio.render import write_wav


def reconstruct(codec, wav: np.ndarray, batch_size: int = 16) -> np.ndarray:
    """``(N, T)`` audio through encode + decode."""
    with torch.no_grad():
        return np.concatenate([codec(torch.from_numpy(wav[i:i + batch_size])[:, None])[:, 0].numpy()
                               for i in range(0, len(wav), batch_size)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-dir", help="folder of wav/flac/mp3; omit to train on synth-rendered loops")
    parser.add_argument("--n-windows", type=int, default=256)
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--strides", default="2,4,4,8", help="even factors; their product is the hop")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="results/audio/tiny_codec.pt")
    parser.add_argument("--sample-dir", default="outputs/audio")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    codec = TinyCodec(args.sample_rate, args.latent_dim, args.channels, tuple(int(s) for s in args.strides.split(",")))
    data = build_windows(args.audio_dir, args.n_windows, args.n_bars, codec.sample_rate, codec.hop, args.seed, print)
    held = holdout_mask(data.names)
    print(f"{len(data)} windows of {data.wav.shape[1] / codec.sample_rate:.2f} s ({held.sum()} held out); "
          f"hop {codec.hop}, {codec.frame_rate:.1f} latent frames/s")
    losses = train_codec(codec, torch.from_numpy(data.wav[~held]), args.steps, args.batch_size, args.crop, args.lr,
                         args.seed, log_every=max(args.steps // 20, 1))
    recon = reconstruct(codec, data.wav[held])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_codec(codec, args.out)
    stem = os.path.splitext(os.path.basename(args.out))[0]
    write_wav(os.path.join(args.sample_dir, f"{stem}_input.wav"), data.wav[held][0], codec.sample_rate)
    write_wav(os.path.join(args.sample_dir, f"{stem}_reconstruction.wav"), recon[0], codec.sample_rate)
    report = {"loss_first": float(np.mean(losses[:20])), "loss_last": float(np.mean(losses[-20:])),
              "reconstruction_vs_held_out": spectral_distance(recon, data.wav[held], codec.sample_rate),
              "n_train": int((~held).sum()), "n_held_out": int(held.sum())}
    with open(os.path.splitext(args.out)[0] + "_metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
