"""
optim_polar_express.py

8-step Polar Express NS schedule (arXiv:2505.16932) replacing the 5-step NS5
in the baseline. Same momentum + tall-matrix scale + AdamW grouping; only
the orthogonalization coefficients change.

Coefficients taken from Unakar/Spectral-Sphere-Optimizer/sso.py (matches the
Megatron-LM `spectral_ball_utils._small_msign` reference table).
"""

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
def _polar_msign(G: Tensor) -> Tensor:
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
    return X


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    momentum = state['momentum_buffer']
    mu = group['momentum']
    momentum.lerp_(grad.float(), 1 - mu)
    M = grad.float().lerp(momentum, mu)
    return _polar_msign(M).float()


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
