"""Train MuseGAN (WGAN-GP) on the 4-track techno dataset.

    python -m deepTechno.training.train_musegan --source groove --epochs 50
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from deepTechno.data.multitrack import build_dataset, roll_to_midi
from deepTechno.metrics import compute_metrics
from deepTechno.musegan import BinaryNeuron, MuseCritic, MuseGanTrainer, MuseGenerator


@dataclass
class MuseGanConfig:
    n_bars: int = 2
    z_dimension: int = 32
    gen_hidden: int = 256
    critic_channels: int = 64
    critic_features: int = 256
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 50
    repeat: int = 5
    seed: int = 0
    device: str = "cpu"


def run_musegan_training(data: np.ndarray, cfg: MuseGanConfig) -> tuple[MuseGanTrainer, dict[str, list[float]]]:
    """``data``: ``(N, 4, cfg.n_bars, 16, 84)`` binary rolls."""
    torch.manual_seed(cfg.seed)
    n_tracks = data.shape[1]
    generator = MuseGenerator(z_dimension=cfg.z_dimension, hid_channels=cfg.gen_hidden,
                              hid_features=cfg.gen_hidden, n_tracks=n_tracks, n_bars=cfg.n_bars)
    critic = MuseCritic(hid_channels=cfg.critic_channels, hid_features=cfg.critic_features,
                        n_tracks=n_tracks, n_bars=cfg.n_bars)
    trainer = MuseGanTrainer(
        generator, critic,
        g_optimizer=torch.optim.Adam(generator.parameters(), lr=cfg.lr, betas=(0.5, 0.9)),
        c_optimizer=torch.optim.Adam(critic.parameters(), lr=cfg.lr, betas=(0.5, 0.9)),
        device=cfg.device,
        # the generator emits logits; without this the critic would compare logits to {0, 1} rolls
        binary_neuron=BinaryNeuron(),
    )
    # drop_last: the generator's BatchNorm cannot run on a trailing batch of one
    loader = DataLoader(torch.from_numpy(data), batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    history = trainer.train(loader, epochs=cfg.epochs, repeat=cfg.repeat, display_step=1)
    return trainer, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="groove", choices=("synthetic", "groove", "midi_dir"))
    parser.add_argument("--midi-dir")
    parser.add_argument("--groove-dir", default="dataset/groove")
    parser.add_argument("--n-windows", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--gen-hidden", type=int, default=256)
    parser.add_argument("--critic-channels", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--out-dir", default="results/multitrack")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = MuseGanConfig(epochs=args.epochs, batch_size=args.batch_size, repeat=args.repeat,
                        gen_hidden=args.gen_hidden, critic_channels=args.critic_channels, seed=args.seed,
                        device="cuda" if torch.cuda.is_available() else "cpu")
    data = build_dataset(args.source, args.n_windows, cfg.n_bars, args.seed, args.groove_dir, args.midi_dir)
    print(f"{len(data)} windows from {args.source}")
    trainer, history = run_musegan_training(data, cfg)
    for epoch, (g, c, gap) in enumerate(zip(history["gloss"], history["closs"], history["gap"])):
        print(f"epoch {epoch}: gloss {g:.3f} closs {c:.3f} gap {gap:.3f}")

    samples = trainer.sample(args.n_samples).cpu().numpy()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(trainer.generator.state_dict(), os.path.join(args.out_dir, "musegan_generator.pt"))
    roll_to_midi(samples[0], os.path.join(args.out_dir, "musegan_sample.mid"))
    report = {"data": compute_metrics(data), "musegan": compute_metrics(samples), "history": history}
    with open(os.path.join(args.out_dir, "musegan_metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: report[k] for k in ("data", "musegan")}, indent=2))


if __name__ == "__main__":
    main()
