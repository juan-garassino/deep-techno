"""Train the cross-track Transformer on the 4-track techno dataset.

    python -m deepTechno.training.train_cross_track --source groove --steps 20000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from deepTechno.data.multitrack import build_dataset, roll_to_midi
from deepTechno.data.track_tokens import roll_to_tokens, tokens_to_roll
from deepTechno.metrics import compute_metrics
from deepTechno.model.cross_track import CrossTrackTransformer, save_model
from deepTechno.rl.groove_reward import groove_reward


def train_cross_track(model: CrossTrackTransformer, tokens: torch.Tensor, steps: int,
                      batch_size: int = 32, lr: float = 1e-3, seed: int = 0, log_every: int = 0) -> list[float]:
    """Teacher-forced cross-entropy on ``(N, tracks, T)`` tokens. Returns the loss per step."""
    gen = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.train()
    for step in range(steps):
        batch = tokens[torch.randint(len(tokens), (batch_size,), generator=gen)].to(device)
        loss = F.cross_entropy(model(batch).flatten(0, 2), batch.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step}: loss {loss.item():.4f}")
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="groove", choices=("synthetic", "groove", "midi_dir"))
    parser.add_argument("--midi-dir")
    parser.add_argument("--groove-dir", default="dataset/groove")
    parser.add_argument("--n-windows", type=int, default=4096)
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--out-dir", default="results/multitrack")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = build_dataset(args.source, args.n_windows, args.n_bars, args.seed, args.groove_dir, args.midi_dir)
    tokens = torch.from_numpy(roll_to_tokens(data))
    n_val = max(len(tokens) // 10, 1)
    print(f"{len(data)} windows from {args.source} ({n_val} held out)")
    model = CrossTrackTransformer(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                                  dim_ff=2 * args.d_model, max_steps=tokens.shape[-1]).to(device)
    losses = train_cross_track(model, tokens[n_val:], args.steps, args.batch_size, args.lr, args.seed,
                               log_every=max(args.steps // 20, 1))
    model.eval()
    with torch.no_grad():
        val = tokens[:n_val].to(device)
        val_loss = F.cross_entropy(model(val).flatten(0, 2), val.flatten()).item()

    samples = tokens_to_roll(
        model.generate(args.n_samples, tokens.shape[-1], args.temperature, args.top_p).cpu().numpy())
    os.makedirs(args.out_dir, exist_ok=True)
    save_model(model, os.path.join(args.out_dir, "cross_track.pt"))
    roll_to_midi(samples[0], os.path.join(args.out_dir, "cross_track_sample.mid"))
    report = {
        "train_loss_first": float(np.mean(losses[:20])), "train_loss_last": float(np.mean(losses[-20:])),
        "val_loss": val_loss,
        "data": compute_metrics(data), "data_groove_reward": float(groove_reward(data).mean()),
        "cross_track": compute_metrics(samples), "cross_track_groove_reward": float(groove_reward(samples).mean()),
    }
    with open(os.path.join(args.out_dir, "cross_track_metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
