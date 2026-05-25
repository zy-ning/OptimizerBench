"""
optim_sso_full.py

Full SSO (arXiv:2601.08393): MuonSphere-lite + tangent-space lambda* solver.
After computing the leading singular triplet (sigma, u, v), we form
Theta = u @ v^T and solve for lambda* such that
    <Theta, msign(M_norm + lambda* Theta)> = 0
by adaptive bracket + bisection. The update direction is then
    Phi = msign(M_norm + lambda* Theta).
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
def _msign(G: Tensor, steps: int = 8) -> Tensor:
    X = G.bfloat16()
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for i in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X.float()


@torch.no_grad()
def _power_iteration(W: Tensor, steps: int = 5, eps: float = 1e-20):
    W32 = W.float()
    v = torch.ones(W32.size(1), 1, device=W32.device, dtype=torch.float32)
    for _ in range(steps):
        u = torch.nn.functional.normalize(W32 @ v, dim=0, eps=eps)
        v = torch.nn.functional.normalize(W32.T @ u, dim=0, eps=eps)
    sigma = (u.T @ W32 @ v).squeeze()
    return sigma, u, v


@torch.no_grad()
def _f_lambda(M_norm, Theta, lam, msign_steps):
    return float((Theta * _msign(M_norm + lam * Theta, steps=msign_steps)).sum())


@torch.no_grad()
def _solve_lambda(M_norm, Theta, init=0.0, init_step=1e-3, tol=1e-6,
                  max_iter=20, max_expand=10, msign_steps=8):
    f0 = _f_lambda(M_norm, Theta, init, msign_steps)
    if abs(f0) < tol:
        return init
    step = init_step if f0 < 0 else -init_step
    lam_a, f_a = init, f0
    lam_b, f_b = init, f0
    for _ in range(max_expand):
        lam_new = lam_a + step
        f_new = _f_lambda(M_norm, Theta, lam_new, msign_steps)
        if (f_a <= 0) != (f_new <= 0):
            lam_b, f_b = lam_new, f_new
            if f_a > 0:
                lam_a, f_a, lam_b, f_b = lam_b, f_b, lam_a, f_a
            break
        step *= 2.0
        lam_a, f_a = lam_new, f_new
    else:
        return init
    best_lam = lam_a if abs(f_a) <= abs(f_b) else lam_b
    best_f = min(abs(f_a), abs(f_b))
    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_a + lam_b)
        f_mid = _f_lambda(M_norm, Theta, lam_mid, msign_steps)
        if abs(f_mid) < best_f:
            best_lam, best_f = lam_mid, abs(f_mid)
        if abs(f_mid) <= tol:
            return lam_mid
        if f_mid < 0:
            lam_a, f_a = lam_mid, f_mid
        else:
            lam_b, f_b = lam_mid, f_mid
    return best_lam


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    n_out, n_in = p.shape
    radius_scaler = group.get('radius_scaler', 1.0)
    msign_steps = group.get('msign_steps', 8)
    R = radius_scaler * math.sqrt(n_out / n_in)
    # Hard spectral retraction.
    sigma, u, v = _power_iteration(p, steps=group.get('power_iter_steps', 5))
    sigma_val = float(sigma)
    if sigma_val > 0:
        scale = R / (sigma_val + 1e-8)
        if abs(scale - 1.0) > 1e-8:
            p.mul_(scale)
    # Momentum.
    momentum = state['momentum_buffer']
    mu = group['momentum']
    momentum.lerp_(grad.float(), 1 - mu)
    M = grad.float().lerp(momentum, mu)
    M_norm = M / M.norm().clamp_min(1e-7)
    # Tangent-space lambda solve, warm-started from previous step.
    if 'prev_lambda' not in state:
        state['prev_lambda'] = 0.0
    Theta = u @ v.T
    lam_star = _solve_lambda(
        M_norm, Theta,
        init=state['prev_lambda'],
        tol=group.get('solver_tol', 1e-6),
        max_iter=group.get('solver_max_iter', 20),
        msign_steps=msign_steps,
    )
    state['prev_lambda'] = lam_star
    Phi = _msign(M_norm + lam_star * Theta, steps=msign_steps)
    caller_scale = max(1.0, n_out / n_in) ** 0.5
    return Phi * (R / caller_scale)


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
