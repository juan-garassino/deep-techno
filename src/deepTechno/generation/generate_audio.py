"""Sample audio from a trained flow checkpoint.

    python -m deepTechno.generation.generate_audio --checkpoint results/audio/rendered_grid_flow.pt --bpm 128
    python -m deepTechno.generation.generate_audio --checkpoint results/audio/rendered_grid_flow.pt \\
        --token-checkpoint results/multitrack/cross_track.pt        # token model writes the pattern

Without a pattern the model is conditioned on tempo only (or not at all if it
was trained with ``--cond none``). With ``--token-checkpoint``, ``--midi`` or
``--pattern synthetic`` the pattern's grid conditions the audio, and the
pattern is also written as ``.mid`` and as a synth render for comparison.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from deepTechno.audio.codec import Codec, load_codec
from deepTechno.audio.data import grid_to_frames
from deepTechno.audio.metrics import mean_beat_grid
from deepTechno.audio.model import FlowTransformer, load_flow
from deepTechno.audio.render import render_roll, roll_to_grid, step_samples, write_wav


def generate_audio(model: FlowTransformer, codec: Codec, n: int = 1, bpm: float | None = 128.0, n_bars: int = 2,
                   roll: np.ndarray | None = None, steps: int = 32, cfg_scale: float = 2.0,
                   seed: int = 0) -> np.ndarray:
    """Sample ``n`` clips of exactly ``n_bars`` at ``bpm`` -> ``(n, samples)`` float32.

    ``bpm=None`` samples without tempo conditioning (the length then assumes
    128 BPM). ``roll`` is one ``(4, bars, 16, 84)`` pattern whose grid, looped
    to ``n_bars``, conditions every clip.
    """
    length_bpm = bpm or 128.0
    n_samples = int(round(n_bars * 16 * step_samples(length_bpm, codec.sample_rate)))
    n_frames = math.ceil(n_samples / codec.hop)
    device = next(model.parameters()).device
    bpm_tensor = None if bpm is None else torch.full((n,), float(bpm), device=device)
    grid = None
    if roll is not None:
        frames = grid_to_frames(roll_to_grid(roll), length_bpm, n_frames, codec.frame_rate)
        grid = torch.from_numpy(frames).to(device).expand(n, -1, -1)
    latents = model.sample(n, n_frames, bpm_tensor, grid, steps, cfg_scale, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        wav = codec.decode(latents)[:, 0, :n_samples]
    return wav.clamp(-1, 1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="flow checkpoint from train_audio")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--token-checkpoint", help="cross-track Transformer checkpoint: it writes the pattern")
    group.add_argument("--midi", help="MIDI file whose pattern conditions the audio")
    group.add_argument("--pattern", choices=("synthetic",), help="use a rule-based pattern")
    parser.add_argument("--bpm", type=float, default=128.0)
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--out-dir", default="outputs/audio")
    parser.add_argument("--name", default="generated")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, ckpt = load_flow(args.checkpoint)
    codec = load_codec(ckpt["codec"])
    trained_cond = ckpt.get("cond", "grid")

    roll = None
    if args.token_checkpoint:
        from deepTechno.data.track_tokens import tokens_to_roll
        from deepTechno.model.cross_track import load_cross_track

        tokens = load_cross_track(args.token_checkpoint).eval().generate(1, args.n_bars * 16, top_p=0.95)
        roll = tokens_to_roll(tokens.numpy())[0]
    elif args.midi:
        from deepTechno.data.multitrack import midi_to_roll

        roll = midi_to_roll(args.midi)
        if roll is None:
            raise SystemExit(f"{args.midi}: not a usable 4/4 MIDI file")
    elif args.pattern:
        from deepTechno.data.synthetic_techno import synthetic_techno

        roll = synthetic_techno(1, args.n_bars, args.seed)[0]
    if roll is not None and trained_cond != "grid":
        print(f"warning: this checkpoint was trained with --cond {trained_cond}; the pattern will be ignored")
        roll = None

    wav = generate_audio(model, codec, args.n, None if trained_cond == "none" else args.bpm, args.n_bars, roll,
                         args.steps, args.cfg_scale, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for i, clip in enumerate(wav):
        write_wav(os.path.join(args.out_dir, f"{args.name}_{i}.wav"), clip, codec.sample_rate)
    if roll is not None:
        from deepTechno.data.multitrack import roll_to_midi

        roll_to_midi(roll, os.path.join(args.out_dir, f"{args.name}_pattern.mid"), bpm=args.bpm)
        write_wav(os.path.join(args.out_dir, f"{args.name}_pattern_synth.wav"),
                  render_roll(roll, args.bpm, codec.sample_rate, wav.shape[1], args.seed), codec.sample_rate)
    print(f"wrote {len(wav)} clips of {wav.shape[1] / codec.sample_rate:.2f} s to {args.out_dir}/{args.name}_*.wav")
    print("beat grid at the requested tempo:", mean_beat_grid(wav, codec.sample_rate, np.full(len(wav), args.bpm)))


if __name__ == "__main__":
    main()
