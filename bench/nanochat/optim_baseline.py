"""
optim_baseline.py

Vanilla Muon (textbook NS5, no Polar Express, no NorMuon variance reduction).
This is the bench control. Every other variant reports Δ vs this.

Drop-in for `nanochat.optim`:
    from bench.nanochat.optim_baseline import MuonAdamW, DistMuonAdamW
"""

import torch
from torch import Tensor

from nanochat.optim_common import BaseMuonAdamW, BaseDistMuonAdamW


@torch.no_grad()
def _ns5(G: Tensor, steps: int = 5) -> Tensor:
    """Standard 5-step Newton-Schulz with the (a=2, b=-1.5, c=0.5) schedule
    used by the original KellerJordan/Muon implementation."""
    X = G.bfloat16()
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2.0, -1.5, 0.5
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    momentum = state['momentum_buffer']
    mu = group['momentum']
    momentum.lerp_(grad.float(), 1 - mu)
    M = grad.float().lerp(momentum, mu)
    return _ns5(M, steps=group.get('ns_steps', 5)).float()


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
