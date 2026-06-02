#!/usr/bin/env python3
"""make_blog_plots.py — loss-curve figures for the blog.

Parses nanochat bench logs and emits PNGs into figs/:
  1. climbmix_val_bpb.png   — d20 ClimbMix validation bpb (mousse/baseline/musl)
  2. dclm_val_bpb.png       — d20 DCLM validation bpb (transfer test)
  3. polar_blowup.png       — ClimbMix train loss: baseline stable vs polar NaN
"""
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/mnt/3fs/dots-pretrain/ningzhiyuan/local_exps/OptimizerBench"
LOGD = os.path.join(ROOT, "bench_results", "nanochat")
FIGD = os.path.join(ROOT, "figs")
os.makedirs(FIGD, exist_ok=True)

VAL_RE = re.compile(r"Step\s+(\d+)\s*\|\s*Validation bpb:\s*([0-9.]+|nan)", re.I)
TRAIN_RE = re.compile(r"step\s+(\d+)/\d+\s*\([0-9.]+%\)\s*\|\s*loss:\s*([0-9.]+|nan)", re.I)

def parse(path, regex):
    xs, ys = [], []
    if not os.path.exists(path):
        return xs, ys
    for line in open(path):
        m = regex.search(line)
        if m:
            v = m.group(2)
            xs.append(int(m.group(1)))
            ys.append(float("nan") if v.lower() == "nan" else float(v))
    return xs, ys

def logp(name):
    return os.path.join(LOGD, name)

COL = {"mousse": "#d1495b", "baseline": "#2e4057", "musl": "#3a86ff",
       "polar": "#e09f3e"}

# ---- Figure 1: ClimbMix validation bpb ----
fig, ax = plt.subplots(figsize=(8, 5))
series = [
    ("mousse (lr 0.01)",   "bench_mousse_climbmix_lr0.01.log",          COL["mousse"]),
    ("baseline Muon (lr 0.02)", "bench_baseline_climbmix_lr0.02.log",    COL["baseline"]),
    ("muonsphere-lite (lr 0.0025)", "bench_muonsphere_lite_climbmix_lr0.0025.log", COL["musl"]),
]
for label, fn, c in series:
    xs, ys = parse(logp(fn), VAL_RE)
    if xs:
        ax.plot(xs, ys, label=label, color=c, lw=2)
ax.set_xlabel("step"); ax.set_ylabel("validation bpb")
ax.set_title("nanochat d20 (~900M) · ClimbMix · validation bits-per-byte")
ax.set_ylim(0.72, 1.05); ax.grid(alpha=0.25); ax.legend(frameon=False, loc="lower left")
# inset zoom on the tail where the ordering is decided
axins = ax.inset_axes([0.45, 0.42, 0.5, 0.45])
for label, fn, c in series:
    xs, ys = parse(logp(fn), VAL_RE)
    if xs:
        axins.plot(xs, ys, color=c, lw=2)
axins.set_xlim(3000, 4400); axins.set_ylim(0.748, 0.812)
axins.grid(alpha=0.25); axins.set_title("tail (zoom)", fontsize=9)
ax.indicate_inset_zoom(axins, edgecolor="grey")
fig.tight_layout(); fig.savefig(os.path.join(FIGD, "climbmix_val_bpb.png"), dpi=130)
plt.close(fig)

# ---- Figure 2: DCLM validation bpb (transfer) ----
fig, ax = plt.subplots(figsize=(8, 5))
series = [
    ("mousse (lr 0.01)",   "bench_mousse_dclm_lr0.01.log",          COL["mousse"]),
    ("baseline Muon (lr 0.02)", "bench_baseline_dclm_lr0.02.log",   COL["baseline"]),
    ("muonsphere-lite (lr 0.0025)", "bench_muonsphere_lite_dclm_lr0.0025.log", COL["musl"]),
]
for label, fn, c in series:
    xs, ys = parse(logp(fn), VAL_RE)
    if xs:
        ax.plot(xs, ys, label=label, color=c, lw=2)
ax.set_xlabel("step"); ax.set_ylabel("validation bpb")
ax.set_title("nanochat d20 (~900M) · DCLM transfer · validation bits-per-byte")
ax.set_ylim(0.93, 1.20); ax.grid(alpha=0.25); ax.legend(frameon=False, loc="lower left")
axins = ax.inset_axes([0.45, 0.42, 0.5, 0.45])
for label, fn, c in series:
    xs, ys = parse(logp(fn), VAL_RE)
    if xs:
        axins.plot(xs, ys, color=c, lw=2)
axins.set_xlim(3000, 4400); axins.set_ylim(0.95, 1.0)
axins.grid(alpha=0.25); axins.set_title("tail (zoom)", fontsize=9)
ax.indicate_inset_zoom(axins, edgecolor="grey")
fig.tight_layout(); fig.savefig(os.path.join(FIGD, "dclm_val_bpb.png"), dpi=130)
plt.close(fig)

# ---- Figure 3: Polar Express blowup (train loss) ----
fig, ax = plt.subplots(figsize=(8, 5))
xb, yb = parse(logp("bench_baseline_climbmix_lr0.02.log"), TRAIN_RE)
xp, yp = parse(logp("bench_polar_express_climbmix_lr0.02.log"), TRAIN_RE)
# downsample for legibility
def ds(xs, ys, k=10):
    return xs[::k], ys[::k]
xb, yb = ds(xb, yb); xp, yp = ds(xp, yp)
ax.plot(xb, yb, label="baseline Muon (lr 0.02) — stable", color=COL["baseline"], lw=1.5)
# mark where polar goes NaN
nan_step = next((x for x, y in zip(xp, yp) if y != y), None)
ax.plot(xp, yp, label="Polar Express (lr 0.02) — NaN @ warmup", color=COL["polar"], lw=1.5)
if nan_step is not None:
    ax.axvline(nan_step, color=COL["polar"], ls="--", alpha=0.6)
    ax.annotate("loss → NaN", xy=(nan_step, 4.5), xytext=(nan_step+400, 6.5),
                color=COL["polar"], fontsize=10,
                arrowprops=dict(arrowstyle="->", color=COL["polar"]))
ax.set_xlabel("step"); ax.set_ylabel("train loss")
ax.set_title("nanochat d20 · ClimbMix · Polar Express diverges during warmup")
ax.set_xlim(0, 4357); ax.set_ylim(2.5, 11); ax.grid(alpha=0.25); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIGD, "polar_blowup.png"), dpi=130)
plt.close(fig)

print("wrote:")
for f in ("climbmix_val_bpb.png", "dclm_val_bpb.png", "polar_blowup.png"):
    p = os.path.join(FIGD, f)
    print(f"  {p}  ({os.path.getsize(p)//1024} KB)" if os.path.exists(p) else f"  MISSING {f}")
