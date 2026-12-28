"""Mini MuseGAN training on the synthetic corpus (CPU, seconds)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepTechno.data.synthetic_techno import synthetic_techno
from deepTechno.musegan import MuseCritic
from deepTechno.training.train_musegan import MuseGanConfig, run_musegan_training

CFG = MuseGanConfig(z_dimension=8, gen_hidden=32, critic_channels=16, critic_features=32,
                    batch_size=16, epochs=4, repeat=3, lr=1e-3)


def test_critic_accepts_more_than_two_bars():
    critic = MuseCritic(hid_channels=8, hid_features=16, n_bars=4)
    assert critic(torch.rand(2, 4, 4, 16, 84)).shape == (2, 1)


def test_mini_training_losses_finite_and_gap_moves():
    data = synthetic_techno(64, CFG.n_bars, seed=0)
    trainer, history = run_musegan_training(data, CFG)   # 4 epochs x 4 batches: 48 critic + 16 generator steps
    assert set(history) == {"gloss", "closs", "cfloss", "crloss", "cploss", "gap"}
    assert all(len(v) == CFG.epochs for v in history.values())
    assert all(np.isfinite(v).all() for v in history.values())
    gap = history["gap"]
    assert abs(gap[-1] - gap[0]) > 1e-3
    assert max(gap) > 0   # at some point the critic scores real above fake

    samples = trainer.sample(4)
    assert samples.shape == (4, 4, 2, 16, 84)
    assert set(samples.unique().tolist()) <= {0.0, 1.0}
    assert trainer.generator.training
