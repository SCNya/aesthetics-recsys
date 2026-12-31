"""Encoder training (plan_part2 section 6.2).

Rung 1: 2-layer MLP projector on cached frozen embeddings, symmetric
InfoNCE. Rung 2 (full fine-tuning) is added in the training cell once the
survey picks the encoder; this module keeps the loss / false-negative
masking shared by both rungs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    def __init__(self, in_dim, out_dim=256, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def symmetric_infonce(q, k, temperature=0.05, mask=None):
    """Symmetric InfoNCE over batch. `mask` (bool, batch x batch) marks
    false negatives (same item, same canonical group, known positives)."""
    _sims = (q @ k.T) / temperature
    _sims = _sims.masked_fill(torch.eye(len(q), dtype=torch.bool, device=q.device), -1e9)
    if mask is not None:
        _sims = _sims.masked_fill(mask, -1e9)
    _loss_qk = F.cross_entropy(_sims, torch.arange(len(q), device=q.device))
    _loss_kq = F.cross_entropy(_sims.T, torch.arange(len(k), device=k.device))
    return 0.5 * (_loss_qk + _loss_kq)


def train_projector(emb, pair_a, pair_b, out_dim=256, temperature=0.05, epochs=20,
                    batch=256, lr=1e-3, seed=42, device="cuda", forbidden=()):
    """Train projector on cached embeddings. pair_a/pair_b are positions into
    `emb` rows. Returns (model, history). Smoke-testable on CPU."""
    torch.manual_seed(seed)
    _emb_t = torch.tensor(np.asarray(emb, dtype=np.float32), device=device)
    _a = torch.tensor(pair_a, device=device)
    _b = torch.tensor(pair_b, device=device)
    _model = Projector(_emb_t.shape[1], out_dim).to(device)
    _opt = torch.optim.AdamW(_model.parameters(), lr=lr, weight_decay=0.01)
    _history = []
    for _ep in range(epochs):
        _perm = torch.randperm(len(_a), device=device)
        _model.train()
        for _s in range(0, len(_a), batch):
            _idx = _perm[_s:_s + batch]
            _q = _model(_emb_t[_a[_idx]])
            _k = _model(_emb_t[_b[_idx]])
            _loss = symmetric_infonce(_q, _k, temperature=temperature)
            _opt.zero_grad(); _loss.backward(); _opt.step()
            _history.append(float(_loss.detach().cpu()))
    return _model, _history
