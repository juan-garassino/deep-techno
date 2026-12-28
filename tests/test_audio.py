"""Audio mode: renderer, loader, windowing, codec, flow model, metrics and a mini training run (CPU, offline)."""
import io
import sys
import tarfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

from deepTechno.audio import fetch_cc
from deepTechno.audio.codec import TinyCodec, load_codec, stft_loss, train_codec
from deepTechno.audio.data import (
    bar_window_starts, build_from_folder, build_rendered, encode_windows, estimate_grid, estimate_tempo,
    grid_to_frames, holdout_mask, load_audio, window_samples_for,
)
from deepTechno.audio.metrics import beat_grid_score, mean_beat_grid, noise_like, spectral_distance, spectral_report
from deepTechno.audio.model import FlowTransformer, flow_loss, load_flow, save_flow
from deepTechno.audio.render import GRID_CHANNELS, render_roll, render_tokens, roll_to_grid, step_samples, write_wav
from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.data.track_tokens import roll_to_tokens
from deepTechno.generation.generate_audio import generate_audio
from deepTechno.training.train_audio import decode_latents, train_flow

SR = 8000


@pytest.fixture(autouse=True)
def _one_thread():
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def rolls():
    return synthetic_techno(4, n_bars=2, seed=0)


# ------------------------------------------------------------------ renderer

def test_render_length_range_and_loop(rolls):
    wav = render_roll(rolls[0], bpm=120, sample_rate=SR)
    assert wav.dtype == np.float32 and wav.shape == (2 * 4 * SR // 2,)  # 2 bars at 120 BPM = 4 s
    assert np.isfinite(wav).all() and 0.2 < np.abs(wav).max() <= 1.0
    looped = render_roll(rolls[0], bpm=120, sample_rate=SR, n_samples=3 * len(wav) // 2)
    assert looped.shape == (6 * SR,)
    # the third bar is the first bar again (the first pass has no tails ringing in from before)
    assert np.corrcoef(looped[4 * SR + 400:5 * SR], wav[400:SR])[0, 1] > 0.8
    assert np.array_equal(render_roll(rolls[0], 120, SR), wav)  # deterministic


def test_render_puts_kicks_on_the_beat(rolls):
    for bpm in (120, 133):
        score = beat_grid_score(render_roll(rolls[1], bpm, SR), SR, bpm)
        assert score["beat_hit_ratio"] == 1.0 and score["on_beat_energy"] > 0.6
    silent = render_roll(np.zeros_like(rolls[0]), 120, SR)
    assert not silent.any()


def test_render_tokens_matches_roll_and_grid_channels(rolls):
    tokens = roll_to_tokens(rolls)
    assert np.array_equal(render_tokens(tokens[0], 128, SR), render_roll(rolls[0], 128, SR))
    grid = roll_to_grid(rolls)
    assert grid.shape == (4, 32, len(GRID_CHANNELS))
    kick = GRID_CHANNELS.index("kick")
    assert np.array_equal(np.flatnonzero(grid[0, :16, kick])[:4], [0, 4, 8, 12])
    assert grid[..., GRID_CHANNELS.index("pad")][:, [0, 16]].all()


# ------------------------------------------------------------------ loader, tempo, windows

def test_load_audio_mono_resampled(tmp_path):
    t = np.arange(44100) / 44100
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.zeros_like(t)], axis=1).astype(np.float32)
    for ext in ("wav", "flac"):
        path = str(tmp_path / f"tone.{ext}")
        sf.write(path, stereo, 44100)
        wav = load_audio(path, SR)
        assert wav.dtype == np.float32 and wav.shape == (SR,)
        assert np.abs(wav).max() == pytest.approx(0.5, abs=0.05)  # mean of the two channels
        assert load_audio(path, SR, max_seconds=0.5).shape == (SR // 2,)


def test_estimate_tempo_on_rendered_loop(rolls):
    for bpm in (124.0, 137.0):
        wav = render_roll(rolls[2], bpm, SR, n_samples=16 * SR)
        estimate, offset = estimate_tempo(wav, SR)
        assert estimate == pytest.approx(bpm, abs=0.3)
        beat = 60.0 / bpm
        assert min(offset % beat, beat - offset % beat) < 0.03  # the loop starts on a kick


def test_bar_aligned_windows():
    hop = 64
    n = window_samples_for(2, 120.0, SR, hop)
    assert n % hop == 0 and 0 <= n - 4 * SR < hop
    starts = bar_window_starts(60 * SR, SR, bpm=125.0, offset_seconds=0.25, window_samples=n, stride_bars=3)
    bar = 4 * 60 / 125.0 * SR
    assert starts[0] == round(0.25 * SR) and len(starts) > 5
    for k, start in enumerate(starts):
        assert start == round(0.25 * SR + 3 * k * bar) and start + n <= 60 * SR
    assert bar_window_starts(n - 1, SR, 125.0, 0.0, n, 2) == []


def test_grid_to_frames_alignment():
    grid = np.zeros((16, 6), dtype=np.float32)
    grid[np.arange(16), np.arange(16) % 6] = np.arange(1, 17)
    bpm, frame_rate = 128.0, 125.0
    frames = grid_to_frames(grid, bpm, 500, frame_rate)
    step_s = 60 / bpm / 4
    for f in (0, 3, 57, 200, 233):
        step = int((f + 0.5) / frame_rate / step_s)
        assert np.array_equal(frames[f], grid[step % 16])
    assert frames.shape == (500, 6)
    one_bar = int(16 * step_s * frame_rate)
    assert np.array_equal(frames[one_bar + 2], grid[0])  # loops after one bar
    assert not grid_to_frames(grid, bpm, 500, frame_rate, loop=False)[one_bar + 2:].any()


def test_build_rendered_conditioning_follows_the_audio():
    data = build_rendered(6, n_bars=1, sample_rate=SR, hop=64, bpm_range=(120.0, 140.0), seed=1)
    assert data.wav.shape == (6, window_samples_for(1, 120.0, SR, 64)) and data.cond.shape == (6, 250, 6)
    assert ((data.bpm >= 120) & (data.bpm <= 140)).all()
    kick = data.cond[..., 0]
    for i in range(6):  # kick flag is up in the frames right after every beat of that window's tempo
        beat_frames = (np.arange(4) * 60 / data.bpm[i] * SR / 64 + 1).astype(int)
        assert kick[i, beat_frames].all() and 0.22 < kick[i].mean() < 0.33  # 4 kicks, sometimes a fifth
    assert mean_beat_grid(data.wav, SR, data.bpm)["beat_hit_ratio"] > 0.9


def test_build_from_folder_with_bpm_csv_and_estimate(tmp_path, rolls):
    for i, bpm in enumerate((126.0, 132.0)):
        sf.write(str(tmp_path / f"track{i}.wav"), render_roll(rolls[i], bpm, 22050, n_samples=22050 * 20), 22050)
    (tmp_path / "bpm.csv").write_text("file,bpm,offset\ntrack0.wav,126,0.0\n")
    logged = []
    data = build_from_folder(str(tmp_path), n_bars=2, sample_rate=SR, hop=64, log=logged.append)
    n = window_samples_for(2, 100.0, SR, 64)
    assert data.wav.shape[1] == n and data.cond.shape[1:] == (n // 64, 6) and len(logged) == 2
    assert set(data.names) == {"track0.wav", "track1.wav"}
    bpm0, bpm1 = (data.bpm[np.array(data.names) == name] for name in ("track0.wav", "track1.wav"))
    assert (bpm0 == 126.0).all() and bpm1[0] == pytest.approx(132.0, abs=0.3)  # sidecar, then estimate
    assert mean_beat_grid(data.wav, SR, data.bpm)["beat_hit_ratio"] > 0.9  # windows start on a beat
    kick_frames = data.cond[np.array(data.names) == "track0.wav"][0, :, 0]
    assert kick_frames[1] > 0.5 and kick_frames[1] > 3 * kick_frames[20]  # estimated grid: kick on step 0, not 1

    held = holdout_mask(data.names, 0.5)
    assert set(np.array(data.names)[held]) == {"track1.wav"}  # whole files are held out
    unknown = build_from_folder(str(tmp_path), 2, SR, 64, estimate=False)
    assert np.isnan(unknown.bpm[np.array(unknown.names) == "track1.wav"]).all()


def test_estimate_grid_finds_the_kick(rolls):
    grid = estimate_grid(render_roll(rolls[0], 128, SR), SR, 128)
    truth = roll_to_grid(rolls[0])[:, 0] > 0
    assert grid.shape == (32, 6) and grid[truth, 0].min() > grid[~truth, 0].max()


# ------------------------------------------------------------------ codec

def test_tiny_codec_shapes_and_spec_roundtrip():
    codec = TinyCodec(SR, latent_dim=8, channels=8, strides=(4, 4, 4))
    assert (codec.hop, codec.latent_dim, codec.sample_rate, codec.frame_rate) == (64, 8, SR, 125.0)
    wav = torch.randn(3, 1, 64 * 50)
    latents = codec.encode(wav)
    assert latents.shape == (3, 8, 50) and codec.decode(latents).shape == wav.shape
    with pytest.raises(ValueError):
        codec.encode(torch.randn(1, 1, 64 * 50 + 1))
    with pytest.raises(ValueError):
        TinyCodec(strides=(3, 4))
    clone = load_codec(codec.spec())
    assert torch.equal(clone.encode(wav), codec.eval().encode(wav))
    assert stft_loss(wav, wav).item() == pytest.approx(0.0, abs=1e-6) and stft_loss(wav, 0.5 * wav).item() > 0.1


def test_latent_cache(tmp_path):
    codec = TinyCodec(SR, latent_dim=4, channels=4, strides=(4, 4))
    wav = np.random.default_rng(0).standard_normal((3, 1600)).astype(np.float32)
    first = encode_windows(codec, wav, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert first.shape == (3, 4, 100) and len(files) == 1
    np.save(files[0], first + 1)  # prove the second call reads the file
    assert np.array_equal(encode_windows(codec, wav, cache_dir=str(tmp_path)), first + 1)
    encode_windows(codec, wav * 0.5, cache_dir=str(tmp_path))  # other audio -> other key
    assert len(list(tmp_path.iterdir())) == 2


def test_pretrained_codec_is_lazy_and_optional():
    """The transformers import happens only inside PretrainedCodec; real weights are used if already cached."""
    import subprocess

    code = "import sys, deepTechno.audio.codec, deepTechno.audio.model; assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": "src", "OMP_NUM_THREADS": "1"})
    pytest.importorskip("transformers")
    from deepTechno.audio.codec import PretrainedCodec

    try:
        codec = PretrainedCodec(local_files_only=True)  # never touches the network
    except Exception:  # noqa: BLE001 - weights not in the local cache
        pytest.skip("EnCodec weights are not in the local Hugging Face cache")
    wav = torch.from_numpy(render_roll(synthetic_techno(1, 1)[0], 128, codec.sample_rate)[: codec.hop * 60])[None, None]
    latents = codec.encode(wav)
    assert latents.shape == (1, codec.latent_dim, 60) and codec.decode(latents).shape == wav.shape
    assert not any(p.requires_grad for p in codec.parameters())


# ------------------------------------------------------------------ flow model

def test_flow_model_conditioning_and_sampler():
    torch.manual_seed(0)
    model = FlowTransformer(latent_dim=8, d_model=32, n_heads=2, n_layers=2).eval()
    for p in model.parameters():  # the zero-initialised layers would hide the conditioning
        torch.nn.init.normal_(p, std=0.1)
    x, t = torch.randn(3, 8, 40), torch.rand(3)
    bpm, grid = torch.tensor([120.0, 128.0, float("nan")]), torch.rand(3, 40, 6)
    full, none = model(x, t, bpm, grid), model(x, t)
    assert full.shape == x.shape and not torch.allclose(full[:2], none[:2], atol=1e-4)
    everyone = torch.ones(3, dtype=torch.bool)
    assert torch.allclose(model(x, t, bpm, grid, everyone, everyone), none, atol=1e-5)  # dropped == unconditional
    assert torch.allclose(model(x, t, bpm)[2], none[2], atol=1e-5)  # NaN tempo == no tempo
    shifted = grid.clone()
    shifted[:, 20:] = 0  # the grid acts frame by frame: changing late frames must change the output
    assert not torch.allclose(model(x, t, bpm, shifted), full, atol=1e-4)

    gen = lambda: torch.Generator().manual_seed(3)  # noqa: E731
    plain = model.sample(2, 24, bpm[:2], grid[:2, :24], steps=4, cfg_scale=1.0, generator=gen())
    guided = model.sample(2, 24, bpm[:2], grid[:2, :24], steps=4, cfg_scale=3.0, generator=gen())
    assert plain.shape == (2, 8, 24) and torch.isfinite(guided).all() and not torch.allclose(plain, guided)
    assert torch.allclose(model.sample(2, 24, steps=4, cfg_scale=3.0, generator=gen()),
                          model.sample(2, 24, steps=4, cfg_scale=1.0, generator=gen()))  # nothing to guide


def test_flow_loss_at_init_and_latent_stats(tmp_path):
    torch.manual_seed(0)
    model = FlowTransformer(latent_dim=4, d_model=16, n_heads=2, n_layers=1)
    latents = 5 + 3 * torch.randn(64, 4, 20)
    model.set_latent_stats(latents)
    assert model.normalise(latents).std().item() == pytest.approx(1.0, abs=0.02)
    assert torch.allclose(model.denormalise(model.normalise(latents)), latents, atol=1e-4)
    # zero-initialised output: the loss is E|x1 - x0|^2 = 2 for unit-variance latents
    assert flow_loss(model, latents).item() == pytest.approx(2.0, abs=0.25)
    save_flow(model, {"kind": "tiny"}, str(tmp_path / "flow.pt"), {"cond": "grid"})
    loaded, ckpt = load_flow(str(tmp_path / "flow.pt"))
    assert ckpt["cond"] == "grid" and torch.equal(loaded.latent_mean, model.latent_mean)


# ------------------------------------------------------------------ metrics

def test_spectral_distance_and_baselines():
    data = build_rendered(12, 1, SR, 64, seed=3)
    a, b = data.wav[:6], data.wav[6:]
    same = spectral_distance(a, a, SR)
    assert same == {"ltas_db": 0.0, "frechet": 0.0}
    report = spectral_report(a, b, None, SR)
    real, noise = report["generated_vs_held_out"], report["noise_vs_held_out"]
    assert 0 < real["ltas_db"] < noise["ltas_db"] / 2 and 0 < real["frechet"] < noise["frechet"] / 4
    assert "train_vs_held_out" in spectral_report(a, b, a, SR)
    noise_clip = noise_like(a)
    assert np.sqrt((noise_clip ** 2).mean(1)) == pytest.approx(np.sqrt((a ** 2).mean(1)), rel=1e-4)


def test_beat_grid_score_needs_the_right_tempo(rolls):
    wav = render_roll(rolls[0], 128, SR)
    assert beat_grid_score(wav, SR, 128)["beat_hit_ratio"] == 1.0
    assert beat_grid_score(wav, SR, 128, offset_seconds=60 / 128 / 2)["beat_hit_ratio"] < 0.3  # half a beat late
    assert beat_grid_score(wav, SR, 111)["beat_hit_ratio"] < 0.7
    noise = mean_beat_grid(noise_like(np.stack([wav] * 4)), SR, np.full(4, 128.0))
    assert noise["beat_hit_ratio"] < 0.6 and noise["on_beat_energy"] == pytest.approx(0.25, abs=0.1)
    assert np.isnan(beat_grid_score(wav[:100], SR, 128)["beat_hit_ratio"])


# ------------------------------------------------------------------ CC fetcher (offline parts)

def test_fetch_cc_parsers(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, size in (("17/1234517.low.mp3", 700), ("17/99917.low.mp3", 1024)):
            info = tarfile.TarInfo(name)
            info.size = size
            tar.addfile(info, io.BytesIO(b"x" * size))
    raw = buffer.getvalue()
    name, size, is_file = fetch_cc.parse_tar_header(raw[:512])
    assert (name, size, is_file) == ("17/1234517.low.mp3", 700, True)
    second = fetch_cc.next_header_offset(0, size)
    assert second == 512 + 1024 and fetch_cc.parse_tar_header(raw[second:second + 512])[0] == "17/99917.low.mp3"
    assert fetch_cc.parse_tar_header(raw[fetch_cc.next_header_offset(second, 1024):][:512]) is None  # end marker

    tsv = tmp_path / "genre.tsv"
    tsv.write_text("TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
                   "track_0003516\tartist_000530\talbum_000552\t16/3516.mp3\t228.5\tgenre---minimal\tgenre---techno\n"
                   "track_0000214\tartist_000014\talbum_000031\t14/214.mp3\t124.6\tgenre---punkrock\n"
                   "track_00002")  # a truncated download must not crash the parser
    tracks = fetch_cc.parse_genre_tsv(str(tsv))
    assert tracks[3516]["tags"] == ("minimal", "techno") and len(tracks) == 2
    assert list(fetch_cc.select_tracks(tracks, ("techno", "house"))) == [3516]


# ------------------------------------------------------------------ mini training

def test_mini_audio_training_codec_then_flow(tmp_path):
    """Tiny codec + tiny flow model on synth-rendered loops: both losses fall, a sampled WAV is sane."""
    torch.manual_seed(0)
    data = build_rendered(24, n_bars=1, sample_rate=SR, hop=64, seed=0)
    codec = TinyCodec(SR, latent_dim=8, channels=8, strides=(4, 4, 4))
    codec_losses = train_codec(codec, torch.from_numpy(data.wav), steps=60, batch_size=8, crop=4096, lr=2e-3)
    assert np.isfinite(codec_losses).all()
    assert np.mean(codec_losses[-10:]) < 0.8 * np.mean(codec_losses[:10])

    latents = torch.from_numpy(encode_windows(codec, data.wav, cache_dir=str(tmp_path / "cache")))
    assert latents.shape == (24, 8, data.wav.shape[1] // 64)
    model = FlowTransformer(latent_dim=8, d_model=48, n_heads=2, n_layers=2)
    losses = train_flow(model, latents, torch.from_numpy(data.bpm), torch.from_numpy(data.cond),
                        steps=80, batch_size=16, lr=3e-3)
    assert np.isfinite(losses).all()
    assert np.mean(losses[-10:]) < 0.8 * np.mean(losses[:10])

    # grid-conditioned sampling: the token-side pattern decides the length and the conditioning
    roll = synthetic_techno(1, n_bars=1, seed=5)[0]
    wav = generate_audio(model, codec, n=2, bpm=125.0, n_bars=1, roll=roll, steps=6, cfg_scale=2.0, seed=0)
    expected = round(16 * step_samples(125.0, SR))
    assert wav.shape == (2, expected) and np.isfinite(wav).all() and np.abs(wav).max() <= 1.0
    assert not np.array_equal(wav[0], wav[1])
    path = str(tmp_path / "sample.wav")
    write_wav(path, wav[0], SR)
    back, sr = sf.read(path, dtype="float32")
    assert sr == SR and back.shape == (expected,) and np.isfinite(back).all() and np.abs(back).max() > 0

    # tempo-only and unconditional sampling use the same model
    assert generate_audio(model, codec, 1, bpm=130.0, n_bars=1, steps=2).shape == (1, round(16 * step_samples(130.0, SR)))
    assert generate_audio(model, codec, 1, bpm=None, n_bars=1, steps=2).shape == (1, round(16 * step_samples(128.0, SR)))
    assert decode_latents(codec, latents[:3]).shape == (3, data.wav.shape[1])
