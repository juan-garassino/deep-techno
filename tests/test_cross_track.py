import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.data.track_tokens import TRACK_VOCAB, roll_to_tokens
from deepTechno.model.cross_track import CrossTrackTransformer, load_cross_track, save_model
from deepTechno.model.transformer import MusicTransformer
from deepTechno.training.train_cross_track import train_cross_track
from deepTechno.utils.sampling import sample_logits

T = 16


def _tiny(**kw):
    torch.manual_seed(0)
    cfg = dict(d_model=32, n_heads=2, n_layers=2, dim_ff=64, dropout=0.0, max_steps=T)
    return CrossTrackTransformer(**{**cfg, **kw})


def _tokens(n=32):
    return torch.from_numpy(roll_to_tokens(synthetic_techno(n, 1, seed=0)))


def test_forward_shape_and_track_vocab_mask():
    logits = _tiny().eval()(_tokens(2))
    assert logits.shape == (2, 4, T, 512)
    probs = logits.softmax(-1)
    for k, size in enumerate(TRACK_VOCAB):
        assert probs[:, k, :, size:].sum() == 0


def test_attention_is_causal_in_round_robin_order():
    """Changing token (track k, step t) may only move logits at positions decoded after it."""
    model = _tiny().eval()
    x = _tokens(2)
    with torch.no_grad():
        base = model(x)
        for k in range(4):
            for t in (0, 7, T - 1):
                y = x.clone()
                y[:, k, t] = (y[:, k, t] + 1) % 80
                changed = (model(y) - base).abs().amax(dim=(0, 3)) > 1e-6
                later = torch.tensor([[(s, j) > (t, k) for s in range(T)] for j in range(4)])
                assert not (changed & ~later).any()
                if (t, k) != (T - 1, 3):
                    assert changed.any()
                # the next track at the same step and every track at the next step must see it
                if k < 3:
                    assert changed[k + 1, t]
                if t < T - 1:
                    assert changed[:, t + 1].all()


def test_mini_training_loss_falls():
    model = _tiny()
    losses = train_cross_track(model, _tokens(32), steps=40, batch_size=16, lr=3e-3)
    assert np.isfinite(losses).all()
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


def test_generate_respects_vocab_and_top_p():
    model = _tiny().eval()
    tokens = model.generate(3, T, temperature=0.8, top_p=0.9)
    assert tokens.shape == (3, 4, T)
    for k, size in enumerate(TRACK_VOCAB):
        assert tokens[:, k].max() < size
    torch.manual_seed(1)
    greedy = model.generate(2, 4, top_p=1e-6)   # nucleus of one token = argmax decoding
    assert torch.equal(greedy[0], greedy[1])
    assert greedy[0, 0, 0] == model(greedy[:, :, :1])[0, 0, 0].argmax()


def test_cached_generation_matches_full_forward():
    model = _tiny().eval()
    torch.manual_seed(0)
    tokens = model.generate(2, T, top_p=1e-6)   # greedy
    with torch.no_grad():
        logits = model(tokens)                  # teacher-forced, no cache
    assert torch.equal(logits.argmax(-1), tokens)


def test_checkpoint_round_trip(tmp_path):
    model = _tiny().eval()
    save_model(model, str(tmp_path / "m.pt"))
    loaded = load_cross_track(str(tmp_path / "m.pt")).eval()
    x = _tokens(1)
    assert torch.equal(model(x), loaded(x))


def test_sample_logits_top_p_and_temperature():
    torch.manual_seed(0)
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]])).repeat(2000, 1)
    assert set(sample_logits(logits, top_p=0.7).tolist()) == {0, 1}
    assert set(sample_logits(logits, top_p=0.4).tolist()) == {0}
    assert set(sample_logits(logits).tolist()) == {0, 1, 2, 3}
    assert set(sample_logits(logits, temperature=0.01).tolist()) == {0}


def test_music_transformer_generate_top_p():
    torch.manual_seed(0)
    model = MusicTransformer(n_layers=1, num_heads=2, d_model=16, dim_feedforward=32, max_sequence=16).eval()
    primer = torch.tensor([60, 64])
    a = model.generate(primer, target_seq_length=8, top_p=1e-6)
    b = model.generate(primer, target_seq_length=8, top_p=1e-6)
    assert a.shape == (1, 8) and torch.equal(a, b)
    assert model.generate(primer, target_seq_length=8, temperature=1.2, top_p=0.9).shape == (1, 8)
