"""
optim_rmnp.py

Row-Momentum Normalized Preconditioning (arXiv:2603.20527): replace
Newton-Schulz with per-row L2 normalization. O(mn) instead of NS5's
O(mn * min(m,n)).
"""

import torch
from torch import Tensor

from nanochat.optim_common import BaseMuonAdamW, BaseDistMuonAdamW


@torch.no_grad()
def _rmnp(G: Tensor) -> Tensor:
    """Per-row L2 normalize, then rescale by sqrt(n_cols) to match the
    Frobenius scale Muon would produce after the Stiefel projection.
    Operate on the wider side (transpose for tall matrices)."""
    X = G.bfloat16()
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT
    X = X / (X.norm(dim=-1, keepdim=True) + 1e-7)
    X = X * (X.size(-1) ** 0.5)
    if transpose:
        X = X.mT
    return X


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    momentum = state['momentum_buffer']
    mu = group['momentum']
    momentum.lerp_(grad.float(), 1 - mu)
    M = grad.float().lerp(momentum, mu)
    return _rmnp(M).float()


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
