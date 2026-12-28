# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

**AUD-deep-techno** is the **multi-track techno** generation repo with two separable modes. **Token mode**: four tracks (drums, bass, lead, pad) on a 16-step 4/4 grid, modelled by MuseGAN and by a cross-track Transformer that can be fine-tuned with RL on a groove reward. **Audio mode** (`deepTechno.audio`): a flow-matching Transformer on neural-codec latents that generates waveforms, optionally conditioned on tempo and on the token model's pattern. Token code never imports the audio package; audio needs the `audio` extra. The older solo-piano code (Music Transformer on MAESTRO, TF/Keras LSTM baseline, text/vision conditioning) is still here but is no longer the focus; it is moving to a sibling repo.

| Multi-track techno | Status | Entry point |
|---|---|---|
| 4-track dataset (Groove drums, local Lakh-layout MIDI, synthetic patterns) | Working, unit-tested | `data/multitrack.py`, `data/synthetic_techno.py` |
| Metrics battery | Working, unit-tested | `metrics.py` |
| MuseGAN (multi-track WGAN-GP pianoroll) | Trains on CPU (mini test + one short run) — **NEEDS-GPU-VALIDATION** | `python -m deepTechno.training.train_musegan` |
| Cross-track Transformer | Trains on CPU (mini test + one short run) — **NEEDS-GPU-VALIDATION** | `python -m deepTechno.training.train_cross_track` |
| RL fine-tune on groove reward (REINFORCE + KL to pretrained) | Runs on CPU (mini test + one short run) — **NEEDS-GPU-VALIDATION** | `python -m deepTechno.rl.finetune` |

| Audio mode | Status | Entry point |
|---|---|---|
| Synth renderer (rolls/tokens → WAV) | Working, unit-tested | `python -m deepTechno.audio.render` |
| Audio loader, tempo estimate, bar-aligned windows, latent cache | Working, unit-tested (tempo estimate checked on synth loops only) | `audio/data.py` |
| CC techno fetcher (MTG-Jamendo, HTTP range requests) | Ran once for real (24 tracks); parsers unit-tested | `python -m deepTechno.audio.fetch_cc` |
| `TinyCodec` (trainable conv autoencoder) | Trains on CPU (mini test + one short run); low fidelity by design | `python -m deepTechno.training.train_codec` |
| `PretrainedCodec` (EnCodec 24 kHz, continuous latents) | Ran with real weights on CPU; test skips when weights are not cached | `audio/codec.py` |
| Flow-matching Transformer (none / tempo / grid conditioning, CFG) | Trains on CPU (mini test + short runs) — **NEEDS-GPU-VALIDATION** | `python -m deepTechno.training.train_audio`, `python -m deepTechno.generation.generate_audio` |
| Audio metrics (spectral distance with baselines, beat-grid check) | Working, unit-tested | `audio/metrics.py` |

Solo piano (legacy focus):

| Modality | Status | Notebook |
|---|---|---|
| Unconditional MIDI continuation | Working | `03_train_transformer.ipynb` |
| Text → MIDI (composer/style prefix) | Working | `04_train_text_conditioned.ipynb` |
| LSTM (pitch/step/duration heads) | Working | `02_train_lstm.ipynb` |
| Vision → MIDI (sheet music OMR) | Scaffolded | `05_vision_to_midi.ipynb` (Phase 2) |

## Package structure

```
src/deepTechno/
  data/
    preprocess.py          # midi_to_notes(), notes_to_midi();
                           #   notes_to_pianoroll(), csv_to_pianoroll_dataset() (MuseGAN bridge)
    dataset.py             # MaestroDataset (PyTorch), compute_epiano_accuracy()
    sourcing.py            # download_maestro(), find_midi_files(), split_csv(), create_sequences()
    tokenizer.py           # encode_midi(), decode_midi() — event-based MIDI vocab
    multitrack.py          # 4-track rolls: download_groove(), midi_to_roll(), load_midi_dir(),
                           #   build_dataset(), roll_to_midi(); GM drum -> 9 lanes, assign_role()
    synthetic_techno.py    # synthetic_techno() — seeded rule-based patterns (SYNTHETIC, not real data)
    track_tokens.py        # roll_to_tokens(), tokens_to_roll() — one token per (track, step)
  metrics.py               # compute_metrics() — the music-metrics battery
  audio/                   # AUDIO MODE (needs the `audio` extra); nothing outside audio/, training/train_audio.py,
                           #   training/train_codec.py and generation/generate_audio.py imports it
    codec.py               # Codec interface; TinyCodec + train_codec() (multi-res STFT + L1);
                           #   PretrainedCodec (EnCodec via transformers, lazy import); load_codec()
    data.py                # load_audio(), estimate_tempo(), bar_window_starts(), grid_to_frames(), estimate_grid(),
                           #   build_rendered(), build_from_folder(), encode_windows() (disk cache)
    render.py              # render_roll(), render_tokens(), roll_to_grid(), write_wav() + CLI (numpy drum machine/synth)
    model.py               # FlowTransformer (rectified flow, BPM + frame-aligned grid conditioning, CFG), flow_loss(),
                           #   Euler sample(), save_flow()/load_flow()
    metrics.py             # spectral_distance(), spectral_report() (noise baseline), beat_grid_score()
    fetch_cc.py            # fetch_cc_tracks() + CLI — a few CC techno tracks from MTG-Jamendo
  encoders/
    text_encoder.py        # TextVocab, TextEncoder, build_vocab_from_maestro()
    vision_encoder.py      # VisionEncoder (ViT-style patch encoder — Phase 2)
  model/
    transformer.py         # MusicTransformer, DummyDecoder
    cross_track.py         # CrossTrackTransformer (factorised time / track attention), generate()
    rpr.py                 # Relative Position Representation attention (Shaw et al. 2018)
    positional_encoding.py # Sinusoidal PE
    loss.py                # SmoothCrossEntropyLoss, mse_with_positive_pressure
    constants.py           # TOKEN_END, TOKEN_PAD, VOCAB_SIZE, RANGE_*, Adam params
  training/
    train_lstm.py          # LSTMConfig, build_lstm_model(), run_lstm_training()
    train_transformer.py   # TransformerConfig, train_epoch(), eval_model(), run_transformer_training()
    train_musegan.py       # MuseGanConfig, run_musegan_training() + CLI
    train_cross_track.py   # train_cross_track() + CLI
    train_codec.py         # TinyCodec training CLI (audio mode)
    train_audio.py         # train_flow(), decode_latents() + CLI (audio mode)
  rl/
    groove_reward.py       # groove_terms(), groove_reward() — six documented terms
    finetune.py            # rl_finetune() (REINFORCE + KL penalty), evaluate_policy() + CLI
  generation/
    generate_lstm.py       # predict_next_note(), generate_midi_lstm()
    generate_transformer.py # load_model(), generate_from_primer(), generate_from_file(), generate_from_dataset()
    generate_audio.py      # generate_audio() + CLI: flow checkpoint (+ token checkpoint / MIDI pattern) -> WAV
  musegan/                 # multi-track WGAN-GP — NEEDS-GPU-VALIDATION (CPU smoke-trained only)
    generator.py           # MuseGenerator (4-way latent), TemporalNetwork, BarGenerator, Reshape
    critic.py              # MuseCritic (3D-conv WGAN critic)
    binary_neuron.py       # BinaryNeuron STE output layer (salu133445 concept, PyTorch autograd.Function)
    training_loop.py       # MuseGanTrainer (WGAN-GP), WassersteinLoss, GradientPenalty
  utils/
    device.py              # get_device(), use_cuda()
    lr_scheduling.py       # LrStepTracker, get_lr()
    sampling.py            # sample_logits() — temperature + top-p, shared by both Transformers
_legacy/                   # original deeptechno/, deepTechno1/, pyproject.toml, poetry.lock
notebooks/                 # Colab-ready .ipynb files (00–04)
dataset/                   # gitignored: MAESTRO CSVs, dataset/groove/ (Groove MIDI), dataset/audio/ (CC tracks, latent cache)
results/                   # checkpoints, generated MIDI; results/multitrack/ holds the CPU-run samples and metrics;
                           #   results/audio/ holds audio metrics .json (checkpoints gitignored)
outputs/audio/             # gitignored: sample WAVs from the audio mode
```

## Commands (local dev)

```bash
# Install (setuptools, no poetry)
pip install -e .
pip install -e ".[vision]"   # include timm for Phase 2 vision encoder
uv sync --extra musegan --extra dev   # multi-track techno work: torch + pytest, no TensorFlow

# Multi-track techno (all CPU-runnable; add --threads N to cap torch threads)
python -m deepTechno.data.multitrack                      # download Groove MIDI into dataset/groove (3 MB zip)
python -m deepTechno.training.train_musegan --source groove --epochs 50
python -m deepTechno.training.train_cross_track --source groove --steps 20000
python -m deepTechno.rl.finetune --checkpoint results/multitrack/cross_track.pt --updates 500
pytest -q                                                  # includes a mini training test per model

# Audio mode (CPU-runnable at smoke scale; see README "Audio mode")
uv sync --extra musegan --extra dev --extra audio          # + --extra audio-pretrained for EnCodec
python -m deepTechno.audio.render --checkpoint results/multitrack/cross_track.pt --out outputs/audio/loop.wav
python -m deepTechno.audio.fetch_cc --n-tracks 24          # CC techno from MTG-Jamendo into dataset/audio/jamendo_techno
python -m deepTechno.training.train_codec --steps 1500     # TinyCodec on rendered loops (or --audio-dir DIR)
python -m deepTechno.training.train_audio --cond grid --codec-checkpoint results/audio/tiny_codec.pt
python -m deepTechno.training.train_audio --audio-dir dataset/audio/jamendo_techno --codec encodec --cond tempo
python -m deepTechno.generation.generate_audio --checkpoint results/audio/rendered_grid_flow.pt \
    --token-checkpoint results/multitrack/cross_track.pt --bpm 128
OMP_NUM_THREADS=1 pytest -q                                # on a loaded machine

# Smoke test imports
python -c "from deepTechno.model.transformer import MusicTransformer; print('ok')"
python -c "from deepTechno.encoders.text_encoder import TextEncoder; print('ok')"
python -c "from deepTechno.musegan import MuseGenerator, MuseCritic, MuseGanTrainer; print('ok')"

# MuseGAN shape tests (needs torch: pip install -e ".[musegan]"); mini training is in tests/test_musegan_training.py
pytest tests/test_musegan.py -q

# Run LSTM training locally
python -c "
from deepTechno.training.train_lstm import LSTMConfig, run_lstm_training
run_lstm_training(LSTMConfig(all_notes_csv='all_notes.csv', epochs=2))
"

# Run Transformer training locally
python -c "
from deepTechno.training.train_transformer import TransformerConfig, run_transformer_training
run_transformer_training(TransformerConfig(train_csv='dataset/train.csv', val_csv='dataset/val.csv', epochs=1, batch_size=1, no_tensorboard=True))
"
```

## Colab data strategy

Three options for getting `all_notes.csv` (953MB) into Colab — see `notebooks/00_setup_and_data.ipynb`:

| Option | How | Persistence |
|---|---|---|
| **A** — Upload from local machine | `google.colab.files.upload()` | Session only |
| **B** — Google Drive (recommended) | Upload once to `MyDrive/deep-techno-data/`, read in-place | Permanent |
| **C** — Re-parse from MAESTRO | Runs `midi_to_notes()` over all MIDIs (~15 min) | Ephemeral |

**MAESTRO MIDI** (57MB zip) is always re-downloaded from `storage.googleapis.com/magentadata` (~6 sec on Colab, Google infra). Split CSVs are regenerated each session via `sourcing.find_midi_files()` + `split_csv()` — the old ones in `dataset/` have hardcoded local paths and are unusable in Colab.

**Checkpoints** are written directly to `MyDrive/deep-techno-data/checkpoints/` (no copy needed).

## Key constants

The MIDI event vocabulary (in `model/constants.py`):
- `VOCAB_SIZE = 388` (128 NOTE_ON + 128 NOTE_OFF + 32 VEL + 100 TIME_SHIFT + 1 END + 1 PAD)
- `TOKEN_END = 388`, `TOKEN_PAD = 389`

## Architecture notes

- **MusicTransformer**: decoder-only via masked encoder stack + `DummyDecoder`. Set `rpr=True` for Relative Position Representations.
- **LSTM**: TF/Keras, multi-output (pitch softmax + step/duration regression with positive-pressure MSE loss).
- **Text conditioning**: `TextEncoder` embeds composer/title BPE tokens into `d_model`-dimensional prefix. Prepend to MIDI token embeddings before the transformer. Vocab built from MAESTRO metadata (~200 composers). No external LLM.
- **Vision conditioning** (Phase 2): `VisionEncoder` patch-projects sheet music images → encoder memory → cross-attention in decoder. Target dataset: PrIMuS (87k PNG + MIDI pairs).
- **MuseGAN** (`musegan/`, PyTorch): ported from akanametov/musegan (generator/critic + WGAN-GP) with the binary-neuron STE *concept* from salu133445/musegan reimplemented via `torch.autograd.Function`. The generator takes a **4-way latent** — `forward(chords, style, melody, groove)` — where chords/style are shared across tracks (chords time-varying via `TemporalNetwork`, style static) and melody/groove are per-track (melody time-varying, groove static). Output pianoroll shape `(batch, n_tracks, n_bars, n_steps_per_bar, n_pitches)`; techno default `4 × 2 × 16 × 84` (16-step 4/4 grid). `MuseGanTrainer` runs `repeat` critic steps per generator step with a gradient-penalty of weight 10.
  - **Sizing gotcha**: `BarGenerator` has a fixed tconv chain requiring `hid_features // hid_channels == 2`. Via `MuseGenerator` this means passing `hid_features == hid_channels`; a `ValueError` is raised otherwise. The chain also fixes the grid at 16 steps × 84 pitches.
  - **Output is logits.** The generator has no output non-linearity. Train with `binary_neuron=BinaryNeuron()` (as `train_musegan.py` does) so the critic sees {0, 1} rolls like the real data; sample with `MuseGanTrainer.sample(n)` (sigmoid, threshold 0.5).
  - **BatchNorm needs batch ≥ 2**: use `drop_last=True` in the DataLoader.
- **Multi-track rolls** (`data/multitrack.py`): binary onset grids `(4, n_bars, 16, 84)`, tracks `drums, bass, lead, pad`, pitch index 0 = MIDI 24. Drums use nine lane pitches (kick 36, snare 38, closed hat 42, open hat 46, toms 45/48/50, crash 49, ride 51); all GM percussion is folded onto them. Other instruments are assigned by `assign_role()` (GM program, then mean pitch). Onset-only: note lengths are not stored, `roll_to_midi()` uses a fixed maximum length per track.
- **CrossTrackTransformer** (`model/cross_track.py`): one token per (track, step) from `data/track_tokens.py` — drums a 9-bit lane mask (512), bass lowest note (85), lead highest note (85), pad root × {single, fifth, minor, major} (337). Lossy for polyphonic bass/lead and non-triad pads. Decoding order is step by step, tracks round-robin inside a step. Each block: causal relative-position attention along time within a track, then attention across tracks where track `k` at step `t` reads tracks `< k` at step `t` and tracks `>= k` at step `t - 1`. `generate()` caches earlier steps per layer and supports temperature + top-p. `tests/test_cross_track.py` checks causality position by position and that cached generation matches the uncached forward.
- **Groove reward + RL** (`rl/`): `groove_reward()` is a weighted mean of six terms in [0, 1] (kick-on-beat F1 0.25, off-beat-hat F1 0.20, bass in key 0.15, bass off the kick 0.10, bar-to-bar variation 0.15, non-empty 0.15; definitions in the module docstring). `rl_finetune()` is REINFORCE with a batch-mean baseline and `kl_weight × KL(policy ‖ frozen pretrained)`, the KL being exact per token on the sampled windows.
- **Metrics** (`metrics.py`): the MuseGAN-paper battery adapted to an onset grid. The paper's qualified-note definition (note ≥ a 32nd) is vacuous here, so "qualified" means on a drum lane / inside the track's register. `harmonic_consistency` is about 0.64 for uniform noise and 1.0 for one key.

## all_notes.csv → MuseGAN bridge (solo piano, legacy)

Superseded for techno work by `data/multitrack.py`; kept for the piano data.

The MuseGAN subsystem consumes multi-track pianoroll tensors, but `all_notes.csv` (14.2M rows, columns `pitch,start,end,step,duration`, seconds) is a flat note table. `data/preprocess.py` bridges the two:

- `notes_to_pianoroll(notes, ...)` — quantise one window of notes onto a straight 4/4 grid (default 128 BPM), returning a binary `(n_tracks, n_bars, n_steps_per_bar, n_pitches)` tensor. Since the CSV has no per-track channel, notes are **split into tracks by pitch register**.
- `csv_to_pianoroll_dataset(csv_path, max_windows=...)` — slice the CSV into consecutive `n_bars`-long windows, returning `(n_windows, n_tracks, n_bars, n_steps_per_bar, n_pitches)`.

## NEEDS-GPU-VALIDATION

Still open for **MuseGAN, the cross-track Transformer and the RL fine-tune**. A CPU smoke run does not clear it.

Validated so far (CPU only):

- Unit tests for the dataset loaders, tokens, metrics and reward; mini training tests on the synthetic corpus: MuseGAN (48 critic + 16 generator steps, finite losses, critic gap moves), cross-track Transformer (40 steps, loss falls by > 40%), RL (16 updates, mean reward rises, KL < 1).
- One short run per model on Groove drums + synthetic pitched tracks; numbers below, files in `results/multitrack/`.

CPU runs of 2026-12-23/24 (2 torch threads, seed 0, 2-bar windows, 256 samples per model):

```bash
python -m deepTechno.training.train_musegan --source groove --n-windows 1024 --epochs 3 --batch-size 32 --repeat 3 --gen-hidden 128 --critic-channels 32 --threads 2
python -m deepTechno.training.train_cross_track --source groove --n-windows 2048 --n-bars 2 --steps 400 --batch-size 32 --lr 2e-3 --d-model 64 --n-layers 2 --n-heads 4 --threads 2
python -m deepTechno.rl.finetune --checkpoint results/multitrack/cross_track.pt --updates 80 --batch-size 64 --n-bars 2 --lr 3e-4 --kl-weight 0.2 --threads 2
```


- **MuseGAN**: 1,024 windows, 3 epochs (288 critic + 96 generator steps), 75 s CPU. Losses finite; critic gap (real minus fake score) 58.2 → 6.7 → 2.7 per epoch. Samples are all different but far from the data (see table): this is a smoke run, not a trained model.
- **Cross-track Transformer** (d_model 64, 2 layers, 0.26 M parameters): 2,048 windows (204 held out), 400 steps, 100 s CPU. Train loss 2.81 → 0.74 (mean of first/last 20 steps), held-out loss 0.75.
- **RL fine-tune** of that checkpoint: 80 updates × 64 windows, lr 3e-4, KL weight 0.2, 57 s CPU. Mean groove reward 0.637 → 0.952, KL to the pretrained model 0 → 0.057 nats/token. Per term: kick_on_beat 0.50 → 0.96 · offbeat_hat 0.24 → 0.95 · bass_in_key 0.99 → 0.99 · bass_off_kick 0.82 → 0.98 · variation 0.56 → 0.83 · non_empty 1.00 → 1.00.

| Metric | Data (Groove drums + synthetic) | MuseGAN | Cross-track, top-p 0.95 | Cross-track, top-p 1 (RL "before") | RL-tuned, top-p 1 |
|---|---|---|---|---|---|
| `empty_bar_ratio_drums` | 0.000 | 0.000 | 0.006 | 0.008 | 0.000 |
| `empty_bar_ratio_bass` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `empty_bar_ratio_lead` | 0.000 | 0.000 | 0.004 | 0.000 | 0.000 |
| `empty_bar_ratio_pad` | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |
| `used_pitch_classes_bass` | 1.837 | 6.256 | 1.445 | 1.754 | 1.818 |
| `used_pitch_classes_lead` | 3.445 | 4.574 | 3.347 | 3.623 | 3.219 |
| `used_pitch_classes_pad` | 3.000 | 1.854 | 3.000 | 3.006 | 3.004 |
| `qualified_note_ratio_drums` | 1.000 | 0.819 | 1.000 | 1.000 | 1.000 |
| `qualified_note_ratio_bass` | 1.000 | 0.887 | 1.000 | 0.997 | 0.997 |
| `qualified_note_ratio_lead` | 1.000 | 0.905 | 0.995 | 0.991 | 0.990 |
| `qualified_note_ratio_pad` | 1.000 | 0.857 | 0.997 | 0.993 | 0.989 |
| `drum_on_grid_ratio` | 0.695 | 0.653 | 0.740 | 0.695 | 0.782 |
| `kick_on_beat_ratio` | 0.479 | 0.500 | 0.532 | 0.511 | 0.979 |
| `harmonic_consistency` | 1.000 | 0.707 | 0.926 | 0.911 | 0.924 |
| groove reward | 0.667 | n/a | 0.661 | 0.637 | 0.952 |
| KL to pretrained (nats/token) | n/a | n/a | n/a | 0.000 | 0.057 |

Reading the table: the data column is real Groove drumming (not techno: kick on 48% of beats) with synthetic pitched tracks, which is why the data itself scores only 0.67 on the groove reward and why RL moves the drums away from the data. The MuseGAN data subset (1,024 windows) differs slightly from this column (kick-on-beat 0.493).

Not validated: convergence, sample quality by ear, any run longer than a few minutes, any GPU run, anything on real multi-instrument data (`--source midi_dir` is only tested on tiny synthesised MIDI files).

To clear it, on a GPU (RunPod, `garassino-ml`):

```bash
python -m deepTechno.data.multitrack
python -m deepTechno.training.train_musegan --source groove --n-windows 20000 --epochs 200 --batch-size 64 --gen-hidden 1024 --critic-channels 128
python -m deepTechno.training.train_cross_track --source groove --n-windows 20000 --n-bars 4 --steps 50000 --batch-size 64 --d-model 256 --n-layers 6 --n-heads 8
python -m deepTechno.rl.finetune --checkpoint results/multitrack/cross_track.pt --n-bars 4 --updates 2000 --batch-size 128
# with real multi-instrument data: add  --source midi_dir --midi-dir /path/to/lmd_full
```

Then: (1) confirm MuseGAN losses stay finite and the critic gap settles instead of growing without bound; (2) compare the metrics battery of samples against the data; (3) listen to the `.mid` samples; (4) check the RL run does not trade musicality for reward (watch `kl_to_pretrained` and the metrics that the reward does not target); (5) get a real techno corpus — Groove is not techno and the pitched tracks are synthetic.

## Audio mode (`deepTechno.audio`)

Separable second mode: flow matching on codec latents. Full description, commands and the result
tables are in `README.md` under "Audio mode"; the essentials:

- **Codec interface** (`audio/codec.py`): `encode(wav[B,1,T]) -> latents[B,C,L]`, `decode`, `sample_rate`,
  `latent_dim`, `hop`; `T` must be a multiple of `hop`. `TinyCodec` strides must be even. `PretrainedCodec`
  wraps `transformers.EncodecModel` and uses `model.encoder(x)` / `model.decoder(z)` directly (continuous
  latents, quantiser skipped); only mono, unchunked checkpoints. `transformers` is imported inside the
  class, never at module import. A flow checkpoint stores `codec.spec()`, so one file rebuilds both.
- **Windows** (`audio/data.py`): every window of a dataset has the same length, `n_bars` at the slowest
  tempo (`bpm_range[0]`) rounded up to the hop; windows start on bar lines given a tempo (sidecar
  `bpm.csv` / `.bpm`, else `estimate_tempo()`); BPM is NaN when unknown, which the model maps to its
  "no tempo" embedding. Held-out data is whole files when there is more than one file.
- **Grid conditioning**: 6 channels (`GRID_CHANNELS`: kick, snare, hat, bass, lead, pad) per 16th step,
  spread onto latent frames by `grid_to_frames()` (looping, like `render_roll()`). Exact for rendered
  loops (`roll_to_grid()`); for recordings `estimate_grid()` is a three-band onset heuristic.
- **Flow model** (`audio/model.py`): velocity prediction on per-channel standardised latents
  (`set_latent_stats()`, called by `train_flow()`), logit-normal `t`, zero-initialised output layer
  (initial loss is 2.0), condition dropout `p_drop` for CFG, Euler sampler `sample(..., cfg_scale)`.
- **Tests** (`tests/test_audio.py`): offline, about 30 s; the EnCodec test skips unless the weights are
  already in the local HF cache (`local_files_only=True`).
- **Machine load**: encoding and training are memory- and CPU-hungry; on a loaded machine use
  `--threads 2`, small `--n-windows`, and expect EnCodec encoding to dominate.

Status (CPU smoke runs of 2026-12-24, details in README): rendered loops + TinyCodec, flow loss
1.99 → 1.07 (grid, 500 steps), beat-hit ratio none 0.43 / tempo 0.82 / grid 0.99 (data 0.99, noise
0.21); real CC techno (24 MTG-Jamendo tracks) + EnCodec, 300 steps, loss 1.96 → 1.36, **no beat
learned** (0.26, chance). Audio samples are rough. **NEEDS-GPU-VALIDATION** applies to the audio flow
model as well: a real run needs hours of audio, a GPU, and listening.

Open for audio: a real training run (GPU, full tracks, `encodec_32khz` or a 44.1 kHz stereo VAE);
grid conditioning on real recordings (needs a drum transcriber or stems instead of `estimate_grid()`);
downbeat detection; a learned-embedding metric (FAD); patterns that are not four-on-the-floor, without
which grid-following cannot be separated from tempo-following.

## Sibling audio repos

| Repo | Role |
|---|---|
| `AUD-partiture-to-midi` | Phase 2 entry point for sheet music OMR; actual model code lives here in `encoders/vision_encoder.py` |
| `AUD-audio-transformer` | Future: audio → MIDI transcription (placeholder) |
| `AUD-stereo-boost` | Separate product (music personalization); not merged here |

## Cross-track attention: built, and what is left

The "multi-sequence parallel attention" idea from an earlier design chat is now `model/cross_track.py`
(see Architecture notes). What was built against the original sketch:

- **Tokens per (track, step)** with a learned track embedding: done (`data/track_tokens.py`).
- **Factorised attention** (time within a track, then across tracks): done. Round-robin decoding, so
  later tracks condition on earlier ones at the same step.
- **Relative positions**: done with a small attention of its own, not `rpr.py`; the skew trick in
  `rpr.py` needs square query/key shapes and cannot serve cached step-by-step decoding.
- **KV caching**: done per step (time-attention keys/values and the last step's track memory).
- **Training script, generation (temperature + top-p), metrics battery, RL fine-tune**: done.

Still open:

- **Data.** A real multi-instrument techno corpus. Today the pitched tracks are synthetic, so
  cross-track results say little about real music.
- **Tokenisation is lossy** for polyphonic bass/lead and for pad chords outside four shapes; no note
  lengths or velocities.
- **Conditioning** (text prompt, tempo, key) and longer contexts than a few bars.
- **Reward.** The groove reward is hand-written and narrow; a learned critic (for example the MuseGAN
  critic) or human ratings would be the next step.

### Parked ideas (earlier chats)

- Joint cross-channel tokenisation, user studies and interactive demos.
- Audio generation is no longer parked: it lives in `deepTechno.audio` (continuous codec latents, not
  discrete audio tokens). Audio → MIDI transcription still belongs in `AUD-audio-transformer`.
