"""
optim_mousse.py

Mousse (arXiv:2603.09697): Shampoo-style left/right curvature preconditioners
applied to the momentum buffer, then NS5 on the whitened result, then
un-whitening and grafting back to the NS-whitened Frobenius scale.

Per-param state: momentum (fp32), L (m×m), R (n×n), and cached eigh of
both, refreshed every shampoo_update_freq steps.

This is a slim per-param distillation of
Anti-Entrophic/Mousse/dion/dion/mousse.py (the upstream is FSDP2/DTensor
+ Triton heavy; we keep the matrix math identical and let the DDP/ZeRO
layer come from BaseDistMuonAdamW).
"""

import math
import torch
from torch import Tensor

from nanochat.optim_common import BaseMuonAdamW, BaseDistMuonAdamW


@torch.no_grad()
def _ns5(G: Tensor, steps: int = 12) -> Tensor:
    """Standard NS5 with 12 iterations (matches modded Track 3 Mousse port)."""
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
    return X.float()


def _clean_eigenvalues(evals: Tensor, epsilon: float) -> Tensor:
    min_eig = evals.min()
    shift = torch.clamp(-min_eig, min=0.0) + epsilon
    return evals + shift


def _muon_update(p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
    G32 = grad.float()
    m_dim, n_dim = G32.shape

    # Init Shampoo state.
    if 'L' not in state:
        state['L'] = torch.zeros(m_dim, m_dim, device=p.device, dtype=torch.float32)
        state['R'] = torch.zeros(n_dim, n_dim, device=p.device, dtype=torch.float32)
        state['eig_L'] = None
        state['eig_R'] = None

    shampoo_beta = group.get('shampoo_beta', 0.95)
    shampoo_epsilon = group.get('shampoo_epsilon', 1e-4)
    shampoo_update_freq = group.get('shampoo_update_freq', 10)
    shampoo_alpha = group.get('shampoo_alpha', 0.125)
    LR_correction = group.get('LR_correction', True)
    apply_norm = group.get('apply_norm', True)
    nesterov = group.get('nesterov', False)
    mu = group['momentum']

    # Momentum.
    momentum = state['momentum_buffer']
    momentum.lerp_(G32, 1.0 - mu)
    M = G32.lerp(momentum, mu) if nesterov else momentum.clone()

    # Update covariances.
    state['L'].mul_(shampoo_beta).add_(G32 @ G32.T, alpha=1 - shampoo_beta)
    state['R'].mul_(shampoo_beta).add_(G32.T @ G32, alpha=1 - shampoo_beta)

    step = state['step']
    if state['eig_L'] is None or step % shampoo_update_freq == 1 or shampoo_update_freq == 1:
        if LR_correction:
            bc = 1.0 - shampoo_beta ** step
            L_c = state['L'] / bc
            R_c = state['R'] / bc
        else:
            L_c = state['L'].clone()
            R_c = state['R'].clone()
        # Trace normalization, guarded against zero-grad layers (modded/nanochat
        # zero-init "proj" weights -> step-1 covariance can be rank-deficient
        # with tiny trace; without clamp, m/trace blows up and eigh NaNs).
        tr_L = L_c.trace().clamp_min(1e-12)
        tr_R = R_c.trace().clamp_min(1e-12)
        L_c.mul_(m_dim / tr_L)
        R_c.mul_(n_dim / tr_R)
        # Force exact symmetry (matmuls introduce tiny asymmetry under fp32).
        L_c = 0.5 * (L_c + L_c.T)
        R_c = 0.5 * (R_c + R_c.T)
        eye_m = torch.eye(m_dim, device=p.device, dtype=torch.float32)
        eye_n = torch.eye(n_dim, device=p.device, dtype=torch.float32)
        L_pd = L_c + shampoo_epsilon * eye_m
        R_pd = R_c + shampoo_epsilon * eye_n
        try:
            eval_L, evec_L = torch.linalg.eigh(L_pd)
        except torch._C._LinAlgError:
            U, S, _ = torch.linalg.svd(L_pd)
            eval_L, evec_L = S, U
        try:
            eval_R, evec_R = torch.linalg.eigh(R_pd)
        except torch._C._LinAlgError:
            U, S, _ = torch.linalg.svd(R_pd)
            eval_R, evec_R = S, U
        eval_L = _clean_eigenvalues(eval_L, shampoo_epsilon)
        eval_R = _clean_eigenvalues(eval_R, shampoo_epsilon)
        state['eig_L'] = (eval_L, evec_L)
        state['eig_R'] = (eval_R, evec_R)

    eval_L, evec_L = state['eig_L']
    eval_R, evec_R = state['eig_R']
    eval_L_a = eval_L.abs().pow(shampoo_alpha)
    eval_R_a = eval_R.abs().pow(shampoo_alpha)

    # Whiten.
    M_w = evec_L.T @ M @ evec_R
    M_w = M_w / eval_L_a.unsqueeze(1)
    M_w = M_w / eval_R_a.unsqueeze(0)

    # NS5 spectral constraint on whitened momentum.
    M_ns = _ns5(M_w)
    ns_norm = M_ns.norm() if apply_norm else None

    # Un-whiten.
    M_out = M_ns / eval_L_a.unsqueeze(1)
    M_out = M_out / eval_R_a.unsqueeze(0)
    M_out = evec_L @ M_out @ evec_R.T

    # Grafting.
    if apply_norm and ns_norm is not None:
        M_out = (ns_norm / (M_out.norm() + 1e-12)) * M_out
    # The caller will multiply by max(1, m/n)^0.5; that scale is already
    # baked into the convention here (we leave it to the caller).
    return M_out


class MuonAdamW(BaseMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)


class DistMuonAdamW(BaseDistMuonAdamW):
    def muon_update(self, p, grad, state, group):
        return _muon_update(p, grad, state, group)
