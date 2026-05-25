"""
optim_muonsphere_lite.py

MuonSphere-lite (SSO sans bisection solver, arXiv:2601.08393): per-step
spectral-norm retraction of W onto a sphere of radius R = sqrt(n_out/n_in),
update direction = msign(normalized momentum) via 8-step Polar Express.

The Muon side carries per-param state (just a momentum buffer here), and
the weight is mutated in-place by the spectral retraction before the
decoupled-WD + update is applied.
"""

import math
import torch
from torch import Tensor

from nanochat.optim_common import BaseMuonAdamW, BaseDistMuonAdamW


_POLAR_EXPRESS_COEFFS = [
    (8.2051, -22.9019, 16.4607),
    (4.0664,  -2.8612,  0.5184),
    (3.9096,  -2.8234,  0.5250),
    (3.2856,  -2.4153,  0.4853),
    (2.2779,  -1.6198,  0.3985),
    (1.8726,  -1.2307,  0.3585),
    (1.8564,  -1.2132,  0.3568),
    (1.8750,  -1.2500,  0.3750),
]


@torch.no_grad()
def _msign(G: Tensor) -> Tensor:
    X = G.bfloat16()
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X.float()


@torch.no_grad()
def _power_iteration_2d(W: Tensor, steps: int = 5, eps: float = 1e-20):
    W32 = W.float()
    v = torch.ones(W32.size(1), 1, device=W32.device, dtype=torch.float32)
    for _ in range(steps):
        u = torch.nn.functional.normalize(W32 @ v, dim=0, eps=eps)
        v = torch.nn.functional.normalize(W32.T @ u, dim=0, eps=eps)
    sigma = (u.T @ W32 @ v).squeeze()
    return sigma


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    n_out, n_in = p.shape
    radius_scaler = group.get('radius_scaler', 1.0)
    R = radius_scaler * math.sqrt(n_out / n_in)
    # Hard spectral retraction (mutates p in place).
    sigma = float(_power_iteration_2d(p, steps=group.get('power_iter_steps', 5)))
    if sigma > 0:
        scale = R / (sigma + 1e-8)
        if abs(scale - 1.0) > 1e-8:
            p.mul_(scale)
    # Momentum + msign.
    momentum = state['momentum_buffer']
    mu = group['momentum']
    momentum.lerp_(grad.float(), 1 - mu)
    M = grad.float().lerp(momentum, mu)
    M_norm = M / M.norm().clamp_min(1e-7)
    Phi = _msign(M_norm)
    # Multiply by R so caller's lr-scaling acts like Muon's
    # (caller does `-lr * sqrt(max(1,m/n))`; we want effective `-lr * R`).
    # Cancel out the caller's tall-matrix scale and inject R instead.
    caller_scale = max(1.0, n_out / n_in) ** 0.5
    return Phi * (R / caller_scale)


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
