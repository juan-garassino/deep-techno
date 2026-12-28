"""Train the flow-matching Transformer on codec latents and write sample WAVs.

    python -m deepTechno.training.train_audio --cond grid --steps 2000                    # rendered loops
    python -m deepTechno.training.train_audio --audio-dir /path/to/my/tracks --cond tempo # real recordings
    python -m deepTechno.training.train_audio --audio-dir ... --codec encodec             # pretrained codec

``--cond none`` is unconditional, ``tempo`` conditions on BPM, ``grid`` on BPM
and the frame-aligned drum/bass grid. Without ``--codec-checkpoint`` the tiny
codec is trained first on the same windows.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from deepTechno.audio.codec import Codec, PretrainedCodec, TinyCodec, load_codec_file, train_codec
from deepTechno.audio.data import build_windows, encode_windows, holdout_mask
from deepTechno.audio.metrics import mean_beat_grid, noise_like, spectral_distance, spectral_report
from deepTechno.audio.model import FlowTransformer, flow_loss, save_flow
from deepTechno.audio.render import write_wav

CONDITIONS = ("none", "tempo", "grid")


def train_flow(model: FlowTransformer, latents: torch.Tensor, bpm: torch.Tensor | None = None,
               cond: torch.Tensor | None = None, steps: int = 1000, batch_size: int = 16, lr: float = 1e-3,
               p_drop: float = 0.1, seed: int = 0, log_every: int = 0) -> list[float]:
    """Flow matching on ``(N, C, L)`` latents with optional ``bpm`` ``(N,)`` and ``cond`` ``(N, L, 6)``.

    Sets the model's latent statistics from ``latents``. Returns the loss per step.
    """
    gen = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    model.set_latent_stats(latents.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=min(0.1, 100 / steps))
    losses = []
    model.train()
    for step in range(steps):
        index = torch.randint(len(latents), (batch_size,), generator=gen)
        loss = flow_loss(model, latents[index].to(device), None if bpm is None else bpm[index].to(device),
                         None if cond is None else cond[index].to(device), p_drop, gen)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"flow step {step}: loss {loss.item():.4f}")
    model.eval()
    return losses


def decode_latents(codec: Codec, latents: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    """``(N, C, L)`` latents -> ``(N, L * hop)`` float32 audio, clipped to [-1, 1]."""
    with torch.no_grad():
        wav = torch.cat([codec.decode(latents[i:i + batch_size])[:, 0] for i in range(0, len(latents), batch_size)])
    return wav.clamp(-1, 1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-dir", help="folder of wav/flac/mp3; omit to train on synth-rendered loops")
    parser.add_argument("--cond", default="grid", choices=CONDITIONS)
    parser.add_argument("--codec", default="tiny", choices=("tiny", "encodec"))
    parser.add_argument("--codec-checkpoint", help="TinyCodec file from train_codec; trained here when omitted")
    parser.add_argument("--codec-steps", type=int, default=800)
    parser.add_argument("--encodec-name", default="facebook/encodec_24khz")
    parser.add_argument("--n-windows", type=int, default=256, help="rendered loops to make, or cap on real windows")
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=16000, help="tiny codec only; EnCodec fixes its own")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--p-drop", type=float, default=0.1, help="condition dropout for classifier-free guidance")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--n-wavs", type=int, default=4, help="how many samples to write as WAV")
    parser.add_argument("--tag", help="file prefix; default <rendered|real>_<cond>")
    parser.add_argument("--out-dir", default="results/audio")
    parser.add_argument("--sample-dir", default="outputs/audio")
    parser.add_argument("--cache-dir", default="dataset/audio/cache")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tag = args.tag or f"{'real' if args.audio_dir else 'rendered'}_{args.cond}"
    started = time.time()

    if args.codec == "encodec":
        codec: Codec = PretrainedCodec(args.encodec_name)
    elif args.codec_checkpoint:
        codec = load_codec_file(args.codec_checkpoint)
    else:
        codec = TinyCodec(args.sample_rate)
    data = build_windows(args.audio_dir, args.n_windows, args.n_bars, codec.sample_rate, codec.hop, args.seed, print)
    held = holdout_mask(data.names)
    train, test = data.subset(~held), data.subset(held)
    print(f"{len(train)} training windows, {len(test)} held out, {data.wav.shape[1] / codec.sample_rate:.2f} s each "
          f"at {codec.sample_rate} Hz; {codec.frame_rate:.1f} latent frames/s x {codec.latent_dim} channels")
    report: dict = {"tag": tag, "cond": args.cond, "codec": codec.spec()["kind"], "n_train": len(train),
                    "n_held_out": len(test), "sample_rate": codec.sample_rate}
    if args.codec == "tiny" and not args.codec_checkpoint:
        codec_losses = train_codec(codec, torch.from_numpy(train.wav), args.codec_steps, seed=args.seed,
                                   log_every=max(args.codec_steps // 10, 1))
        report["codec_loss_first"] = float(np.mean(codec_losses[:20]))
        report["codec_loss_last"] = float(np.mean(codec_losses[-20:]))

    latents = torch.from_numpy(encode_windows(codec, train.wav, cache_dir=args.cache_dir))
    bpm = torch.from_numpy(train.bpm) if args.cond != "none" else None
    cond = torch.from_numpy(train.cond) if args.cond == "grid" else None
    model = FlowTransformer(codec.latent_dim, args.d_model, args.n_heads, args.n_layers)
    losses = train_flow(model, latents, bpm, cond, args.steps, args.batch_size, args.lr, args.p_drop, args.seed,
                        log_every=max(args.steps // 20, 1))

    # sample with the held-out windows' tempi and grids, so the comparison is like for like
    pick = np.arange(args.n_samples) % len(test)
    sample_bpm = torch.from_numpy(test.bpm[pick]) if args.cond != "none" else None
    sample_cond = torch.from_numpy(test.cond[pick]) if args.cond == "grid" else None
    generator = torch.Generator().manual_seed(args.seed + 1)
    generated = decode_latents(codec, model.sample(len(pick), latents.shape[-1], sample_bpm, sample_cond,
                                                   args.sample_steps, args.cfg_scale, generator))
    reconstructed = decode_latents(codec, torch.from_numpy(encode_windows(codec, test.wav)))

    report.update({
        "parameters": sum(p.numel() for p in model.parameters()),
        "flow_loss_first": float(np.mean(losses[:20])), "flow_loss_last": float(np.mean(losses[-20:])),
        "spectral": {**spectral_report(generated, test.wav, train.wav, codec.sample_rate, args.seed),
                     "codec_reconstruction_vs_held_out": spectral_distance(reconstructed, test.wav, codec.sample_rate)},
        "beat_grid": {"generated": mean_beat_grid(generated, codec.sample_rate, test.bpm[pick]),
                      "held_out": mean_beat_grid(test.wav, codec.sample_rate, test.bpm),
                      "noise": mean_beat_grid(noise_like(test.wav, args.seed), codec.sample_rate, test.bpm)},
        "seconds": round(time.time() - started, 1),
    })
    os.makedirs(args.out_dir, exist_ok=True)
    save_flow(model, codec.spec(), os.path.join(args.out_dir, f"{tag}_flow.pt"),
              {"cond": args.cond, "n_bars": args.n_bars, "n_frames": latents.shape[-1]})
    for i in range(min(args.n_wavs, len(generated))):
        write_wav(os.path.join(args.sample_dir, f"{tag}_sample_{i}.wav"), generated[i], codec.sample_rate)
    write_wav(os.path.join(args.sample_dir, f"{tag}_held_out_input.wav"), test.wav[0], codec.sample_rate)
    write_wav(os.path.join(args.sample_dir, f"{tag}_held_out_codec.wav"), reconstructed[0], codec.sample_rate)
    with open(os.path.join(args.out_dir, f"{tag}_metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
