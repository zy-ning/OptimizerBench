"""
optim_common.py

Shared AdamW + per-param DistMuonAdamW machinery used by every bench variant
(baseline / polar_express / rmnp / muonsphere_lite / sso_full / mousse).

Drops two pieces of upstream nanochat/optim.py:
  - The Polar-Express + NorMuon variance-reduction step (we want pure A/B on
    the orthogonalization, not the variance-reduction trick).
  - The fused stacked Muon step (stateful variants need per-param state).

What's kept:
  - adamw_step_fused (exact copy from upstream).
  - The 3-phase async comm pattern (reduce -> compute -> gather) for both
    AdamW and Muon groups.
  - The interface (MuonAdamW / DistMuonAdamW classes, same param_group
    schema as upstream).

Each variant file imports BaseMuonAdamW / BaseDistMuonAdamW from here and
provides a `muon_update(grad, state, group)` callback returning the update
matrix to subtract (post-LR-scaling done by caller).
"""

import torch
import torch.distributed as dist
from torch import Tensor

# ---------------------------------------------------------------------------
# AdamW (unchanged from upstream)
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor,
    step_t: Tensor, lr_t: Tensor, beta1_t: Tensor, beta2_t: Tensor,
    eps_t: Tensor, wd_t: Tensor,
) -> None:
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)


# ---------------------------------------------------------------------------
# Single-GPU MuonAdamW base
# ---------------------------------------------------------------------------

class BaseMuonAdamW(torch.optim.Optimizer):
    """Single-GPU combined optimizer. Subclass must define muon_update()."""

    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        self._step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._b1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._b2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def muon_update(self, p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
        """Return the matrix to subtract from the parameter (pre LR scaling).

        Caller multiplies by `group['lr'] * sqrt(max(1, m/n))`. The update
        should already include any radius / spectral-norm factors the
        variant needs *beyond* the standard tall-matrix LR scale. May
        mutate `p` in-place (e.g. spectral-sphere retraction) before
        returning the update — the caller's subsequent decoupled WD
        applies to the mutated value.
        """
        raise NotImplementedError

    def _step_adamw(self, group: dict) -> None:
        for p in group['params']:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._step_t.fill_(state['step'])
            self._lr_t.fill_(group['lr'])
            self._b1_t.fill_(group['betas'][0])
            self._b2_t.fill_(group['betas'][1])
            self._eps_t.fill_(group['eps'])
            self._wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p, p.grad, state['exp_avg'], state['exp_avg_sq'],
                             self._step_t, self._lr_t, self._b1_t,
                             self._b2_t, self._eps_t, self._wd_t)

    def _step_muon(self, group: dict) -> None:
        lr = group['lr']
        wd = group['weight_decay']
        for p in group['params']:
            if p.grad is None:
                continue
            state = self.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p, dtype=torch.float32)
                state['step'] = 0
            state['step'] += 1
            update = self.muon_update(p, p.grad, state, group)
            scale = max(1.0, p.shape[-2] / p.shape[-1]) ** 0.5
            p.mul_(1 - lr * wd)
            p.add_(update.to(p.dtype), alpha=-lr * scale)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)
            else:
                raise ValueError(f"Unknown kind: {group['kind']}")


# ---------------------------------------------------------------------------
# Distributed (ZeRO-2 AdamW + per-param Muon) base
# ---------------------------------------------------------------------------

class BaseDistMuonAdamW(torch.optim.Optimizer):
    """Multi-GPU base. Same AdamW behaviour as upstream (ZeRO-2 with
    reduce_scatter + all_gather). Muon side processes params unfused
    (each rank owns its share by index, like upstream chunking)."""

    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        self._step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._b1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._b2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def muon_update(self, p: Tensor, grad: Tensor, state: dict, group: dict) -> Tensor:
        raise NotImplementedError

    # ----- AdamW (ZeRO-2) -----
    def _reduce_adamw(self, group, world_size):
        infos = {}
        for p in group['params']:
            grad = p.grad
            if p.numel() < 1024:
                fut = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=fut, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0
                rank_size = grad.shape[0] // world_size
                gs = torch.empty_like(grad[:rank_size])
                fut = dist.reduce_scatter_tensor(gs, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=fut, grad_slice=gs, is_small=False)
        return dict(param_infos=infos)

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        for p in group['params']:
            pi = info['param_infos'][p]
            pi['future'].wait()
            grad_slice = pi['grad_slice']
            state = self.state[p]
            if pi['is_small']:
                p_slice = p
            else:
                rs = p.shape[0] // world_size
                p_slice = p[rank * rs:(rank + 1) * rs]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1
            self._step_t.fill_(state['step'])
            self._lr_t.fill_(group['lr'])
            self._b1_t.fill_(group['betas'][0])
            self._b2_t.fill_(group['betas'][1])
            self._eps_t.fill_(group['eps'])
            self._wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                             self._step_t, self._lr_t, self._b1_t,
                             self._b2_t, self._eps_t, self._wd_t)
            if not pi['is_small']:
                fut = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=fut, kind='adamw'))

    # ----- Muon (per-param, owned by rank index) -----
    def _reduce_muon(self, group, world_size):
        params = group['params']
        chunk_size = (len(params) + world_size - 1) // world_size
        padded = chunk_size * world_size
        p0 = params[0]
        shape, device, dtype = p0.shape, p0.device, p0.dtype
        # All-reduce the gradients (simple; upstream uses reduce_scatter for
        # the fused path, but our per-param update needs the full grad).
        grad_stack = torch.stack([p.grad for p in params])
        full = torch.empty(padded, *shape, dtype=dtype, device=device)
        full[:len(params)].copy_(grad_stack)
        if len(params) < padded:
            full[len(params):].zero_()
        fut = dist.all_reduce(full, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(future=fut, full_grads=full, chunk_size=chunk_size, padded=padded)

    def _compute_muon(self, group, info, gather_list, rank, world_size):
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        full_grads = info['full_grads']
        p0 = params[0]
        shape, device, dtype = p0.shape, p0.device, p0.dtype

        start = rank * chunk_size
        end = min(start + chunk_size, len(params))
        owned = list(range(start, end))

        out = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        out.zero_()

        lr = group['lr']
        wd = group['weight_decay']
        scale = max(1.0, shape[-2] / shape[-1]) ** 0.5

        for j, i in enumerate(owned):
            p = params[i]
            grad = full_grads[i]
            state = self.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p, dtype=torch.float32)
                state['step'] = 0
            state['step'] += 1
            update = self.muon_update(p, grad, state, group)
            new_p = p * (1 - lr * wd)
            new_p = new_p.add(update.to(p.dtype), alpha=-lr * scale)
            out[j].copy_(new_p)

        # Reuse the buffer: all_gather populates `gathered` which we then
        # copy back to `params`.
        gathered = torch.empty_like(full_grads)
        fut = dist.all_gather_into_tensor(gathered, out, async_op=True).get_future()
        gather_list.append(dict(future=fut, kind='muon',
                                gathered=gathered, params=params))

    def _finish_gathers(self, gather_list):
        for info in gather_list:
            info['future'].wait()
            if info['kind'] == 'muon':
                gathered = info['gathered']
                params = info['params']
                torch._foreach_copy_(params, list(gathered[:len(params)].unbind(0)))

    @torch.no_grad()
    def step(self):
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        reduce_infos = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown kind: {group['kind']}")

        gather_list = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank, world_size)

        self._finish_gathers(gather_list)
