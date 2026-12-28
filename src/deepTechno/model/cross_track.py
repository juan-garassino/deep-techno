"""Cross-track Transformer: one token per (track, step), factorised attention.

Autoregressive order is step by step and, inside a step, track by track
(drums, bass, lead, pad). Each block runs

1. causal self-attention along time within a track, with relative positions,
2. attention across tracks: track ``k`` at step ``t`` reads tracks ``j < k`` at the
   SAME step (already decoded in the round-robin) and tracks ``j >= k`` at step
   ``t - 1``; earlier steps reach it through each track's own time attention.

The per-position input is the track's previous token, so position ``(k, t)``
predicts token ``(k, t)``.

The time attention is a small relative-position attention of its own instead of
``rpr.py``: the skew trick there needs square query/key shapes, which rules out
the per-step key/value cache that generation uses.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from deepTechno.data.track_tokens import TRACK_VOCAB
from deepTechno.utils.sampling import sample_logits

MASKED_LOGIT = -1e9  # finite so KL between two masked distributions stays 0, not NaN


class CausalRelativeAttention(nn.Module):
    """Causal self-attention with a learned embedding per (query step - key step) distance."""

    def __init__(self, d_model: int, n_heads: int, max_steps: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.rel = nn.Parameter(torch.randn(max_steps, d_model // n_heads) * 0.02)

    def forward(self, x: Tensor, past: tuple[Tensor, Tensor] | None = None):
        """``x`` (n, new steps, d). ``past`` holds keys/values of the steps before ``x``."""
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        t_k = k.shape[2]
        distance = torch.arange(t_k - t, t_k, device=x.device)[:, None] - torch.arange(t_k, device=x.device)
        scores = q @ k.transpose(-1, -2) + torch.einsum("nhqd,qkd->nhqk", q, self.rel[distance.clamp(min=0)])
        scores = (scores / q.shape[-1] ** 0.5).masked_fill(distance < 0, float("-inf"))
        out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(n, t, d)
        return self.out(out), (k, v)


class CrossTrackBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float, max_steps: int) -> None:
        super().__init__()
        self.time_norm = nn.LayerNorm(d_model)
        self.time_attn = CausalRelativeAttention(d_model, n_heads, max_steps)
        self.track_norm = nn.LayerNorm(d_model)
        self.track_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(), nn.Linear(dim_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Tensor, current: Tensor, cache=None):
        """``h``, ``current``: (batch, tracks, steps, d_model). ``current`` embeds the token AT each position.

        ``cache`` is ``(time-attention keys/values, track-attention memory of the last step)`` for the
        steps before ``h``. Returns the new hidden state and ``(keys/values, track-attention query)``.
        """
        b, k, t, d = h.shape
        past_kv, last_full = cache if cache is not None else (None, torch.zeros_like(h[:, :, 0]))
        attn, kv = self.time_attn(self.time_norm(h).reshape(b * k, t, d), past_kv)
        h = h + self.dropout(attn.reshape(b, k, t, d))

        q = self.track_norm(h)
        full = q + current  # knows everything up to and including its own token
        previous = torch.cat([last_full[:, :, None], full[:, :, :-1]], dim=2)
        earlier_track = torch.ones(k, k, dtype=torch.bool, device=h.device).tril(-1)
        memory = torch.where(earlier_track[None, :, :, None, None], full[:, None], previous[:, None])
        memory = memory.permute(0, 1, 3, 2, 4).reshape(b * k * t, k, d)
        attn = self.track_attn(q.reshape(b * k * t, 1, d), memory, memory, need_weights=False)[0]
        h = h + self.dropout(attn.reshape(b, k, t, d))

        return h + self.dropout(self.ff(self.ff_norm(h))), (kv, q)


class CrossTrackTransformer(nn.Module):
    def __init__(self, track_vocab: tuple[int, ...] = TRACK_VOCAB, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 3, dim_ff: int = 256, dropout: float = 0.1, max_steps: int = 64) -> None:
        super().__init__()
        self.config = dict(track_vocab=tuple(track_vocab), d_model=d_model, n_heads=n_heads,
                           n_layers=n_layers, dim_ff=dim_ff, dropout=dropout, max_steps=max_steps)
        self.n_tracks = len(track_vocab)
        self.vocab = max(track_vocab)
        self.max_steps = max_steps
        # per-track token tables in one embedding; index self.vocab is the start token
        self.token_emb = nn.Embedding(self.n_tracks * (self.vocab + 1), d_model)
        self.track_emb = nn.Embedding(self.n_tracks, d_model)
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.blocks = nn.ModuleList(
            CrossTrackBlock(d_model, n_heads, dim_ff, dropout, max_steps) for _ in range(n_layers))
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab)
        valid = torch.arange(self.vocab)[None, :] < torch.tensor(track_vocab)[:, None]
        self.register_buffer("valid", valid[:, None, :], persistent=False)

    def _embed(self, tokens: Tensor) -> Tensor:
        tracks = torch.arange(self.n_tracks, device=tokens.device)
        return self.token_emb(tokens + (tracks * (self.vocab + 1))[:, None]) + self.track_emb(tracks)[:, None]

    def _decode(self, shifted: Tensor, tokens: Tensor, first_step: int = 0, cache=None):
        """Logits for ``tokens`` (batch, tracks, steps) given each track's previous token ``shifted``."""
        steps = torch.arange(first_step, first_step + tokens.shape[2], device=tokens.device)
        current = self._embed(tokens)
        h = self._embed(shifted) + self.step_emb(steps)
        states = []
        for i, block in enumerate(self.blocks):
            h, state = block(h, current, cache[i] if cache is not None else None)
            states.append(state)
        return self.head(self.out_norm(h)).masked_fill(~self.valid, MASKED_LOGIT), states

    def forward(self, tokens: Tensor) -> Tensor:
        """``tokens`` (batch, tracks, steps) -> logits (batch, tracks, steps, vocab)."""
        start = torch.full_like(tokens[:, :, :1], self.vocab)
        return self._decode(torch.cat([start, tokens[:, :, :-1]], dim=2), tokens)[0]

    @torch.no_grad()
    def generate(self, batch_size: int, n_steps: int, temperature: float = 1.0, top_p: float = 1.0) -> Tensor:
        """Sample ``(batch_size, tracks, n_steps)`` tokens, one step at a time with cached earlier steps."""
        device = self.head.weight.device
        previous = torch.full((batch_size, self.n_tracks, 1), self.vocab, dtype=torch.long, device=device)
        cache, columns = None, []
        for t in range(n_steps):
            column = torch.zeros_like(previous)
            for k in range(self.n_tracks):
                # tracks >= k still hold a placeholder; position (k, t) cannot see them
                logits, states = self._decode(previous, column, t, cache)
                column[:, k, 0] = sample_logits(logits[:, k, 0], temperature, top_p)
            current = self._embed(column)[:, :, 0]
            cache = [(kv, q[:, :, 0] + current) for kv, q in states]
            columns.append(column)
            previous = column
        return torch.cat(columns, dim=2)


def save_model(model: CrossTrackTransformer, path: str) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_cross_track(path: str, device: str = "cpu") -> CrossTrackTransformer:
    ckpt = torch.load(path, map_location=device)
    model = CrossTrackTransformer(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model
