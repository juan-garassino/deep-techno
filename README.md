# deep-techno

Multi-track techno generation in two separable modes.

**Token mode** (MIDI): four tracks (drums, bass, lead, pad) on a 16-step 4/4 grid.

- **MuseGAN** — multi-track WGAN-GP on pianorolls.
- **Cross-track Transformer** — one token per (track, step), attention factorised along time and across tracks.
- **RL fine-tune** — policy gradient on a groove reward with a KL penalty to the pretrained model.

**Audio mode** (waveforms, `deepTechno.audio`, see [Audio mode](#audio-mode)):

- **Flow-matching Transformer on neural-codec latents**, conditioned on tempo and, optionally, on the
  token model's pattern ("the token model writes the pattern, the audio model produces the sound").
- A numpy synth that renders any token loop to a WAV.

The token mode does not import the audio package and runs without its dependencies.

Everything here has been trained only in short CPU runs. Nothing is validated at scale yet
(see "NEEDS-GPU-VALIDATION" in `CLAUDE.md`). The older solo-piano code (Music Transformer on
MAESTRO, LSTM baseline) is still in the package but is no longer the focus.

## Install

```bash
uv sync --extra musegan --extra dev     # torch + pytest into .venv, no TensorFlow
uv sync --extra musegan --extra dev --extra audio --extra audio-pretrained   # everything, incl. audio mode
```

## Dataset

A window is a binary onset grid shaped `(4 tracks, n_bars, 16 steps, 84 pitches)`; pitch index 0 is
MIDI note 24. Three sources, selected with `--source`:

| Source | What it is | How to get it |
|---|---|---|
| `groove` | **Real drums** from the [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove) (CC BY 4.0; 4/4 files only, 10,515 two-bar windows) with **synthetic** bass, lead and pad | `python -m deepTechno.data.multitrack` downloads a 3 MB zip into `dataset/groove/` (gitignored, 13 MB unpacked) |
| `midi_dir` | Real multi-instrument MIDI from a local directory in Lakh MIDI layout (any nesting of `.mid` files) | Download [Lakh MIDI](https://colinraffel.com/projects/lmd/) yourself (gigabytes; not fetched by this repo) and pass `--midi-dir` |
| `synthetic` | Rule-based patterns from `data/synthetic_techno.py` | Nothing to download |

Caveats:

- **`synthetic` is not real music.** It is a seeded rule generator (four-on-the-floor kick, off-beat
  hats, snare on 2 and 4, root-note bass, sparse lead motif, one triad per bar, one minor key per
  window). It exists for tests, mini training and as a fallback.
- **Groove is not techno.** It is human drumming in rock, funk, jazz, latin and other styles; only
  45% of its beats carry a kick. In the `groove` source the pitched tracks are synthetic and do not
  react to the drums. A real techno corpus is still missing.
- Drums: every General MIDI percussion note is folded onto nine lanes (kick, snare, closed hat, open
  hat, low/mid/high tom, crash, ride). Other instruments go to bass / lead / pad by GM program
  (bass 32-39; organ, ensemble and synth pad to pad; synth lead to lead), otherwise by register
  (mean pitch below C3 is bass, else lead).

## Usage

```bash
python -m deepTechno.data.multitrack                                   # fetch Groove
python -m deepTechno.training.train_musegan --source groove --epochs 50
python -m deepTechno.training.train_cross_track --source groove --steps 20000 --top-p 0.95
python -m deepTechno.rl.finetune --checkpoint results/multitrack/cross_track.pt --updates 500
```

Each command writes a sample `.mid`, a checkpoint and a metrics `.json` to `results/multitrack/`.
All take `--threads N` to cap CPU threads; `--source synthetic` needs no download;
`--source midi_dir --midi-dir /path/to/lmd_full` uses real multi-instrument MIDI.

From Python:

```python
from deepTechno.data.multitrack import build_dataset, roll_to_midi
from deepTechno.metrics import compute_metrics
from deepTechno.rl.groove_reward import groove_reward

rolls = build_dataset("synthetic", n_windows=64, n_bars=2, seed=0)
roll_to_midi(rolls[0], "loop.mid", bpm=128)
print(compute_metrics(rolls), groove_reward(rolls).mean())
```

### What has been run

Only short CPU runs (about one to two minutes of CPU each) on Groove drums + synthetic pitched
tracks; samples and metrics are in `results/multitrack/`, the full table and the exact commands in
`CLAUDE.md` under "NEEDS-GPU-VALIDATION".

| | Data | MuseGAN | Cross-track | RL-tuned |
|---|---|---|---|---|
| kick-on-beat ratio | 0.479 | 0.500 | 0.511 | 0.979 |
| drum on-grid ratio | 0.695 | 0.653 | 0.695 | 0.782 |
| harmonic consistency | 1.000 | 0.707 | 0.911 | 0.924 |
| groove reward | 0.667 | not computed | 0.637 | 0.952 |

Cross-track and RL-tuned are sampled at temperature 1 without top-p; KL from the RL-tuned model to
the pretrained one is 0.057 nats per token. The RL-tuned model scores above the data because the
reward asks for four-on-the-floor and Groove is not techno. None of this is a quality claim.

### Metrics battery (`deepTechno.metrics.compute_metrics`)

Empty-bar ratio per track, used pitch classes per bar, qualified-note ratio, drum on-grid ratio,
kick-on-beat ratio and inter-track harmonic consistency. Definitions are in the module docstring;
the qualified-note ratio is redefined for this onset-only grid (lane / register membership).

### Groove reward (`deepTechno.rl.groove_reward`)

Weighted mean of six terms in [0, 1]: kick on the beat (F1, weight 0.25), off-beat hats (F1, 0.20),
bass in key (0.15), bass off the kick step (0.10), bar-to-bar variation (0.15), non-empty tracks
(0.15). It encodes one narrow idea of techno; a model can score well and still be dull.

### Tests

```bash
pytest -q
```

Includes one mini training test per learning component (MuseGAN, cross-track Transformer, RL
fine-tune, and the audio codec + flow model on synth-rendered loops) on the synthetic corpus. All
tests are offline; the one test that touches EnCodec skips unless its weights are already cached.
On a loaded machine: `OMP_NUM_THREADS=1 pytest -q`.

## Audio mode

```bash
uv sync --extra musegan --extra dev --extra audio                # + soundfile, scipy
uv sync --extra musegan --extra dev --extra audio --extra audio-pretrained   # + transformers (EnCodec)
```

### Design

| Piece | File | What it does |
|---|---|---|
| Codec | `audio/codec.py` | `encode(wav[B,1,T]) -> latents[B,C,L]`, `decode(latents) -> wav`. `TinyCodec`: small trainable conv autoencoder (multi-resolution STFT + L1), for tests and CPU smoke runs. `PretrainedCodec`: [EnCodec](https://huggingface.co/docs/transformers/model_doc/encodec) 24 kHz from `transformers`, using the encoder output **before** quantisation (128 channels, 75 frames/s) and feeding the decoder directly |
| Flow model | `audio/model.py` | Transformer trained with rectified flow / flow matching: it sees `(1-t)·noise + t·latents` and predicts the velocity `latents - noise`. Conditioning: BPM embedding, and a 6-channel grid (kick, snare, hat, bass, lead, pad) aligned to the latent frames. Both are dropped at random in training; sampling is Euler steps with classifier-free guidance |
| Data | `audio/data.py` | Any folder of wav/flac/mp3/ogg → mono → resampled → windows of `n_bars` that start on a bar line → latents cached on disk |
| Renderer | `audio/render.py` | Numpy drum machine + synth: token loops → WAV. Also the offline source of paired (grid, audio) data |
| Metrics | `audio/metrics.py` | Spectral distance to held-out real clips with a noise baseline; beat-grid check |

This is the layout of current latent audio generators (continuous autoencoder latents + a
flow/diffusion Transformer), at toy size. Why EnCodec 24 kHz for the pretrained codec: it loads from
`transformers` with no gating, the code is MIT-licensed, it is mono, and its continuous latents decode
as well as its 24 kbps codes (measured here, see below). Alternatives looked at: `facebook/encodec_32khz`
(the music-trained MusicGen codec; same wrapper should load it, **not run here**), Descript DAC 44.1 kHz
(1024-channel encoder output, too wide for a small flow model) and the Stable Audio Open VAE (the
natural choice for 44.1 kHz stereo, but gated on the Hugging Face hub). Mono 24 kHz is a real limit
for techno: no stereo, nothing above 12 kHz.

### Data sources

| Source | What it is | How |
|---|---|---|
| Your own tracks | Any folder of audio | `--audio-dir /path/to/tracks` on `train_codec` / `train_audio` |
| MTG-Jamendo techno | **Real recordings**, Creative Commons (licence differs per track, dataset is for non-commercial research) | `python -m deepTechno.audio.fetch_cc --n-tracks 24` → `dataset/audio/jamendo_techno/` (gitignored; about 35 MB for 24 tracks at 1.2 MB each, tag table included) |
| Rendered loops | **Synthetic**: the token dataset played by `audio/render.py` | default when `--audio-dir` is omitted |

[MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) only serves audio as 100 TAR archives of
about 1.5 GB. `fetch_cc` never downloads one: it reads the genre tags from `autotagging_genre.tsv`,
walks an archive's 512-byte headers with HTTP range requests and pulls only tracks tagged `techno`
(`--tags` to change), by default the first 1.5 MB of each (about 100 s of mono MP3). libsndfile prints
a harmless "Xing stream size" warning for these truncated files. Failures are non-fatal.

Tempo: put a `bpm.csv` (`file,bpm[,offset_seconds]`) in the folder or a `<name>.bpm` file next to a
track; otherwise the tempo and beat phase are estimated by onset autocorrelation (100-160 BPM). The
estimate does not find the downbeat, so estimated windows start on *a* beat, not necessarily beat one.

### Commands

```bash
# listen to a token loop
python -m deepTechno.audio.render --checkpoint results/multitrack/cross_track.pt --bpm 128 --out outputs/audio/loop.wav

# offline, synthetic audio: tiny codec, then the flow model in each conditioning mode
python -m deepTechno.training.train_codec --steps 1500
python -m deepTechno.training.train_audio --cond grid  --codec-checkpoint results/audio/tiny_codec.pt
python -m deepTechno.training.train_audio --cond tempo --codec-checkpoint results/audio/tiny_codec.pt
python -m deepTechno.training.train_audio --cond none  --codec-checkpoint results/audio/tiny_codec.pt

# real recordings with the pretrained codec
python -m deepTechno.audio.fetch_cc --n-tracks 24
python -m deepTechno.training.train_audio --audio-dir dataset/audio/jamendo_techno --codec encodec --cond tempo

# sample: tempo only, or let the token model write the pattern
python -m deepTechno.generation.generate_audio --checkpoint results/audio/rendered_grid_flow.pt --bpm 128
python -m deepTechno.generation.generate_audio --checkpoint results/audio/rendered_grid_flow.pt \
    --token-checkpoint results/multitrack/cross_track.pt --bpm 128 --name token_to_audio
```

`train_audio` writes `<tag>_flow.pt` (flow model + codec in one file) and `<tag>_metrics.json` to
`results/audio/`, and sample WAVs plus one held-out input clip and its codec reconstruction to
`outputs/audio/` (gitignored). All commands take `--threads N`.

### Metrics (`deepTechno.audio.metrics`)

- **Spectral distance** between two sets of clips on 48-band log-mel frames: `ltas_db` (mean absolute
  difference of the long-term average spectra, dB) and `frechet` (Fréchet distance between diagonal
  Gaussians fitted to the frames). It measures timbre and dynamics, not musical structure; it is not
  FAD. Always reported with a floor (training clips vs held-out clips), the codec's own reconstruction
  and a ceiling (white noise at the same loudness).
- **Beat grid**: low-band (< 150 Hz) onset power at the four 16th positions of every beat at the
  conditioned tempo. `beat_hit_ratio` is the share of beats whose strongest position is the quarter
  note (chance 0.25); `on_beat_energy` the share of onset power on the quarter notes (flat signal 0.25).

### What has been run (CPU, 2026-12-24)

Smoke runs on a heavily loaded machine, 2 torch threads, seed 0. These are plumbing checks, not
trained models. **The samples sound rough**: the rendered-loop ones are a noisy, band-limited
imitation of the synth; the real-audio ones are techno-coloured noise with no beat.

```bash
python -m deepTechno.training.train_codec --n-windows 192 --steps 600 --crop 4096 --threads 2
python -m deepTechno.training.train_audio --cond grid  --steps 500 --codec-checkpoint results/audio/tiny_codec.pt --n-windows 192 --batch-size 16 --d-model 96 --n-layers 3 --n-samples 16 --sample-steps 24 --threads 2
python -m deepTechno.training.train_audio --cond tempo --steps 300 <same options>
python -m deepTechno.training.train_audio --cond none  --steps 300 <same options>
python -m deepTechno.audio.fetch_cc --n-tracks 24 --max-track-mb 1.2
python -m deepTechno.training.train_audio --audio-dir dataset/audio/jamendo_techno --codec encodec --cond tempo --n-windows 120 --steps 300 --batch-size 8 --d-model 96 --n-layers 3 --n-samples 8 --sample-steps 16 --threads 2 --tag real_encodec_tempo
```

**Rendered loops (synthetic audio), TinyCodec at 16 kHz** (hop 256, 16 latent channels; 173 training
windows of 4 s, 19 held out; flow model 0.49 M parameters, CFG scale 2). TinyCodec loss 2.18 → 1.28
after 600 steps.

| | none (300 steps) | tempo (300 steps) | grid (500 steps) | held-out input | codec reconstruction | white noise |
|---|---|---|---|---|---|---|
| flow loss, first → last 20 steps | 1.98 → 1.27 | 1.99 → 1.24 | 1.99 → 1.07 | | | |
| `ltas_db` vs held-out | 1.33 | 1.31 | 1.15 | 0.23 (training clips) | 0.87 | 12.99 |
| `frechet` vs held-out | 1114 | 1071 | 800 | 7 (training clips) | 675 | 11004 |
| `beat_hit_ratio` | 0.43 | 0.82 | 0.99 | 0.99 | | 0.21 |
| `on_beat_energy` | 0.34 | 0.57 | 0.78 | 0.82 | | 0.24 |

Reading it: the spectral distance of the samples is bounded by the tiny codec (its own reconstruction
is already 0.87 dB / 675 away from the input), and the samples sit a little above that. The beat-grid
numbers order as they should: unconditional < tempo < grid, with grid conditioning matching the data.
Token → audio (`generate_audio --token-checkpoint results/multitrack/cross_track_rl.pt --bpm 128`):
`beat_hit_ratio` 1.00 on 4 clips.

One negative result: given a grid shifted two 16ths late (kicks on the off-beat 8ths, which never
occurs in training), the model stops putting kicks on the beat (0.21-0.36) but does **not** move them
to the shifted positions (0.11-0.18). On this four-on-the-floor corpus, "follows the grid" is therefore
only shown in-distribution and cannot be told apart from "knows the tempo and the phase".

**Real recordings: 24 MTG-Jamendo tracks tagged `techno`, EnCodec 24 kHz continuous latents**
(120 windows of 4.8 s, of which 13 from 2 held-out tracks; tempo-conditioned; 300 steps; 0.51 M
parameters; 22 minutes on the loaded CPU, most of it EnCodec encoding).

| | generated | training clips | codec reconstruction | white noise |
|---|---|---|---|---|
| `ltas_db` vs held-out | 8.73 | 5.29 | 0.57 | 16.38 |
| `frechet` vs held-out | 5930 | 2073 | 29 | 20014 |
| `beat_hit_ratio` (held-out real: 0.44, noise: 0.21) | 0.26 | | | |

Flow loss 1.96 → 1.36. The samples are closer to techno than noise is in average spectrum and that is
all: **no beat was learned** (0.26 is chance). With two held-out tracks the "training clips" floor is
itself large (5.29 dB), so the spectral numbers are weak evidence. The held-out real clips score only
0.44 on the beat check because the estimated windows come from the first 85-105 s of each track
(intros, breaks) and the tempo estimate is unverified on real music.

EnCodec check (same day, 4 rendered + 6 real windows): decoding the continuous pre-quantisation
latents gives SNR 12.6 dB / 17.5 dB (rendered / real) against 12.4 dB / 17.3 dB for the standard
24 kbps quantised path, so skipping the quantiser costs nothing.

Sample WAVs are in `outputs/audio/` (gitignored): `rendered_{none,tempo,grid}_sample_{0-3}.wav`,
`token_to_audio_{0-3}.wav` with `token_to_audio_pattern.mid` and `token_to_audio_pattern_synth.wav`,
`tempo_only_136_{0,1}.wav`, `real_encodec_tempo_sample_{0-3}.wav`, `real_encodec_130_{0,1}.wav`, the
`*_held_out_input.wav` / `*_held_out_codec.wav` references and three synth renders (`render_*.wav`).
Metrics are in `results/audio/*_metrics.json`.

### What is and is not validated

Validated (CPU only): the unit tests (renderer, loader, tempo estimate on synth loops, bar-aligned
windows, grid-to-frame alignment, codec shapes, latent cache, flow model conditioning and sampler,
metrics, fetcher parsers); the mini training test (codec and flow losses fall, sampled WAV finite and
of the right length); `PretrainedCodec` with real EnCodec weights; the MTG-Jamendo download; the
smoke runs above.

Not validated:

- **Sample quality.** Nobody has listened critically; no run is long enough to produce music. No GPU run.
- **Grid conditioning on real audio.** `estimate_grid()` finds the kick on synth loops (tested) but its
  snare and hat channels are unreliable there and nothing was checked on real recordings; no
  grid-conditioned run on real audio was made. Grid-following is only shown in-distribution (see above).
- **Tempo estimate on real music.** Tested on synth loops only (within 0.3 BPM). On the 24 CC tracks it
  gives the same tempo at 16 kHz and 24 kHz, but there is no ground truth, and it never finds the downbeat.
- **`facebook/encodec_32khz`** and any codec other than `encodec_24khz`; stereo; 44.1 kHz.
- **TinyCodec on real audio**, `train_codec --audio-dir`: code path covered by tests on synth WAV files only.
- The spectral distance is a crude proxy; it was not compared with FAD or listening tests.
- Variable-length sampling beyond the training window length; long-form generation.

## Solo piano (legacy)

`MusicTransformer` (MAESTRO event tokens), the TF/Keras LSTM and the text/vision encoders are
unchanged apart from top-p sampling in `MusicTransformer.generate(..., temperature=, top_p=)` and a
tokenizer fix (notes outside sustain-pedal spans were dropped). See `CLAUDE.md` and `notebooks/`.
