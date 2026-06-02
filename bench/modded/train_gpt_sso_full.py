"""
train_gpt_sso_full.py

Track 3 baseline with the Muon class replaced by full SSO (arXiv:2601.08393):
hard spectral-norm retraction onto a sphere of radius R = sqrt(n_out/n_in)
PLUS a tangent-space lambda-bisection solver that constrains the update
direction to the manifold's tangent plane. Update direction msign uses
8-step Polar Express.

Inlined verbatim from Unakar/Spectral-Sphere-Optimizer/sso.py (commit at
clone time). The bisection runs on CPU through Python float ops, so per-step
wall-clock is ~11% higher than MuonSphere-lite (per paper Table 2).
"""

import math
import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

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
def _ns_step(X, a, b, c):
    A = X @ X.mT
    B = torch.addmm(A, A, A, alpha=c, beta=b)
    return torch.addmm(X, B, X, alpha=1.0, beta=a)

@torch.no_grad()
def _msign(G: Tensor, steps: int = 8, eps: float = 1e-7) -> Tensor:
    X = G.bfloat16()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    X = X / X.norm().clamp_min(eps)
    for i in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
        X = _ns_step(X, a, b, c)
    if transpose:
        X = X.T
    return X.to(G.dtype)

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    return _msign(G)

@torch.no_grad()
def _power_iteration(W, steps=5, eps=1e-20):
    W = W.float()
    v = torch.ones(W.shape[1], 1, device=W.device, dtype=torch.float32)
    for _ in range(steps):
        u = torch.nn.functional.normalize(W @ v, dim=0, eps=eps)
        v = torch.nn.functional.normalize(W.T @ u, dim=0, eps=eps)
    sigma = (u.T @ W @ v).squeeze()
    return sigma, u, v

@torch.no_grad()
def _f_lambda(G, Theta, lam, msign_steps):
    return float((Theta * _msign(G + lam * Theta, steps=msign_steps)).sum())

@torch.no_grad()
def _solve_lambda(G, Theta, init=0.0, init_step=1e-3, tol=1e-6,
                   max_iter=20, max_expand=10, msign_steps=8):
    f0 = _f_lambda(G, Theta, init, msign_steps)
    if abs(f0) < tol:
        return init
    step = init_step if f0 < 0 else -init_step
    lam_a, f_a = init, f0
    lam_b, f_b = init, f0
    for _ in range(max_expand):
        lam_new = lam_a + step
        f_new = _f_lambda(G, Theta, lam_new, msign_steps)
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
        f_mid = _f_lambda(G, Theta, lam_mid, msign_steps)
        if abs(f_mid) < best_f:
            best_lam, best_f = lam_mid, abs(f_mid)
        if abs(f_mid) <= tol:
            return lam_mid
        if f_mid < 0:
            lam_a, f_a = lam_mid, f_mid
        else:
            lam_b, f_b = lam_mid, f_mid
    return best_lam

class Muon(torch.optim.Optimizer):
    """Full SSO (Spectral Sphere Optimizer). 2-D params only.

    Per step: power iteration -> retract weight -> momentum -> compute Theta,
    solve lambda* by bisection -> Phi = msign(M + lambda* Theta) -> apply.
    """
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95,
                 radius_scaler=1.0, power_iter_steps=5, msign_steps=8,
                 solver_tol=1e-6, solver_max_iter=20, nesterov=True):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        for p in params:
            assert p.ndim == 2, f"SSO expects 2-D params, got {tuple(p.shape)}"
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu,
                        radius_scaler=radius_scaler,
                        power_iter_steps=power_iter_steps,
                        msign_steps=msign_steps,
                        solver_tol=solver_tol,
                        solver_max_iter=solver_max_iter,
                        nesterov=nesterov)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                        state["prev_lambda"] = 0.0
                    # Momentum (Nesterov or buffer-only).
                    buf = state["momentum"]
                    buf.lerp_(p.grad, 1 - group["mu"])
                    M = p.grad.lerp(buf, group["mu"]) if group["nesterov"] else buf.clone()
                    M32 = M.float()
                    M_norm = M32 / M32.norm().clamp_min(1e-7)
                    # Power iteration for sigma_max(W).
                    sigma, u, v = _power_iteration(p, steps=group["power_iter_steps"])
                    sigma_val = float(sigma)
                    n_out, n_in = p.shape
                    R = group["radius_scaler"] * math.sqrt(n_out / n_in)
                    # Hard retract.
                    if sigma_val > 0:
                        scale = R / (sigma_val + 1e-8)
                        if abs(scale - 1.0) > 1e-8:
                            p.mul_(scale)
                    # Solve tangent-space lambda*.
                    Theta = u @ v.T  # (n_out, n_in)
                    lam_star = _solve_lambda(
                        M_norm, Theta,
                        init=state["prev_lambda"],
                        tol=group["solver_tol"],
                        max_iter=group["solver_max_iter"],
                        msign_steps=group["msign_steps"],
                    )
                    state["prev_lambda"] = lam_star
                    Phi = _msign(M_norm + lam_star * Theta, steps=group["msign_steps"])
                    # Decoupled WD + update.
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(Phi.to(p.dtype), alpha=-group["lr"] * R)
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{uuid.uuid4()}.txt"
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3350

    # initialize model parameters
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # create the optimizer(s)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.3),
                        dict(params=[model.proj.weight], lr=1/320),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0, fused=True)
    _muon_lr = float(os.environ.get("MUON_LR", "0.01"))
    optimizer2 = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                      lr=_muon_lr, weight_decay=0.025)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=0.7):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta


    ########################################
    #        Training and Validation       #
    ########################################

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # start the clock
    training_time = 0
    last_val_step = 0
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == train_steps or step % val_step_freq == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = 0
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % mbs == 0
        for i in range(len(inputs) // mbs):
            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
