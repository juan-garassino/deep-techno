"""Mini policy-gradient fine-tune of a tiny cross-track model (CPU)."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepTechno.model.cross_track import CrossTrackTransformer
from deepTechno.rl.finetune import evaluate_policy, rl_finetune, token_kl


def test_token_kl():
    a = torch.randn(2, 4, 3, 8)
    assert token_kl(a, a).item() == pytest.approx(0.0, abs=1e-6)
    assert token_kl(a, torch.randn(2, 4, 3, 8)).item() > 0
    masked = a.clone()
    masked[..., 4:] = -1e9
    assert torch.isfinite(token_kl(masked, masked))


def test_mini_rl_reward_rises_and_kl_stays_bounded():
    torch.manual_seed(0)
    model = CrossTrackTransformer(d_model=32, n_heads=2, n_layers=1, dim_ff=64, dropout=0.0, max_steps=16)
    reference = copy.deepcopy(model)
    history = rl_finetune(model, updates=16, n_steps=16, batch_size=128, lr=1e-2, kl_weight=0.1)
    reward, kl = history["reward"], history["kl"]
    assert np.isfinite(reward).all() and np.isfinite(kl).all()
    assert np.mean(reward[-4:]) > np.mean(reward[:4]) + 0.005
    assert kl[0] == pytest.approx(0.0, abs=1e-5) and 0 < max(kl) < 1.0

    report, rolls = evaluate_policy(model, reference, n_samples=8, n_steps=16)
    assert rolls.shape == (8, 4, 1, 16, 84)
    assert set(report) == {"groove_reward", "groove_terms", "kl_to_pretrained", "metrics"}
    assert report["kl_to_pretrained"] > 0
