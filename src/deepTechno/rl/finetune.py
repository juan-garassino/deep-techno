"""Policy-gradient fine-tuning of the cross-track Transformer on the groove reward.

REINFORCE with a batch-mean baseline, plus a KL penalty that keeps the policy
close to the frozen pretrained model:

    loss = -mean(advantage * log pi(window)) / n_tokens + kl_weight * KL(pi || pi_pretrained)

KL is the exact per-token KL averaged over the tokens of the sampled windows.

    python -m deepTechno.rl.finetune --checkpoint results/multitrack/cross_track.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import torch

from deepTechno.data.multitrack import roll_to_midi
from deepTechno.data.track_tokens import tokens_to_roll
from deepTechno.metrics import compute_metrics
from deepTechno.model.cross_track import CrossTrackTransformer, load_cross_track, save_model
from deepTechno.rl.groove_reward import groove_reward, groove_terms


def token_kl(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """Mean over positions of KL(softmax(logits) || softmax(ref_logits))."""
    logp, ref_logp = logits.log_softmax(-1), ref_logits.log_softmax(-1)
    return (logp.exp() * (logp - ref_logp)).sum(-1).mean()


def rl_finetune(model: CrossTrackTransformer, updates: int, n_steps: int, batch_size: int = 32,
                lr: float = 1e-4, kl_weight: float = 0.5, seed: int = 0,
                log_every: int = 0) -> dict[str, list[float]]:
    """Fine-tune ``model`` in place. Returns per-update ``reward`` (batch mean) and ``kl``."""
    torch.manual_seed(seed)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    model.eval()  # sample and score without dropout so log-probs match the sampling policy
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: dict[str, list[float]] = {"reward": [], "kl": []}
    for update in range(updates):
        tokens = model.generate(batch_size, n_steps)
        reward = torch.as_tensor(groove_reward(tokens_to_roll(tokens.cpu().numpy())),
                                 dtype=torch.float32, device=tokens.device)
        logits = model(tokens)
        log_prob = logits.log_softmax(-1).gather(-1, tokens[..., None]).sum(dim=(1, 2, 3))
        advantage = (reward - reward.mean()) / (reward.std() + 1e-6)
        kl = token_kl(logits, reference(tokens))
        loss = -(advantage * log_prob).mean() / tokens[0].numel() + kl_weight * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history["reward"].append(reward.mean().item())
        history["kl"].append(kl.item())
        if log_every and update % log_every == 0:
            print(f"update {update}: reward {reward.mean().item():.4f} kl {kl.item():.4f}")
    return history


@torch.no_grad()
def evaluate_policy(model: CrossTrackTransformer, reference: CrossTrackTransformer, n_samples: int,
                    n_steps: int) -> tuple[dict, np.ndarray]:
    """Sample from ``model``; report groove reward (total and per term), KL to ``reference`` and the metrics."""
    model.eval()
    tokens = model.generate(n_samples, n_steps)
    rolls = tokens_to_roll(tokens.cpu().numpy())
    report = {
        "groove_reward": float(groove_reward(rolls).mean()),
        "groove_terms": {k: float(v.mean()) for k, v in groove_terms(rolls).items()},
        "kl_to_pretrained": token_kl(model(tokens), reference(tokens)).item(),
        "metrics": compute_metrics(rolls),
    }
    return report, rolls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="results/multitrack/cross_track.pt")
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--out-dir", default="results/multitrack")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_cross_track(args.checkpoint, device)
    reference = copy.deepcopy(model).eval()
    n_steps = args.n_bars * 16
    before, _ = evaluate_policy(model, reference, args.n_samples, n_steps)
    history = rl_finetune(model, args.updates, n_steps, args.batch_size, args.lr, args.kl_weight, args.seed,
                          log_every=max(args.updates // 20, 1))
    after, rolls = evaluate_policy(model, reference, args.n_samples, n_steps)

    os.makedirs(args.out_dir, exist_ok=True)
    save_model(model, os.path.join(args.out_dir, "cross_track_rl.pt"))
    roll_to_midi(rolls[0], os.path.join(args.out_dir, "cross_track_rl_sample.mid"))
    report = {"before": before, "after": after, "history": history}
    with open(os.path.join(args.out_dir, "rl_metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({"before": before, "after": after}, indent=2))


if __name__ == "__main__":
    main()
