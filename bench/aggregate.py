"""
aggregate.py — parse bench logs and write summary tables.

For modded Track 3 logs the key metric is steps-to-val-loss <= 3.28 and the
wall-clock time at that step.

For nanochat logs the key metric is val_bpb at the end of pretrain, plus
CORE score from base_eval, plus tok/sec.

Usage:
    python bench/aggregate.py --bench=modded
    python bench/aggregate.py --bench=nanochat
    python bench/aggregate.py --bench=all
"""

import argparse
import re
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench_results"

TARGET_LOSS = 3.28


def parse_modded_log(path: Path) -> dict:
    """Find the first step where val_loss <= TARGET_LOSS."""
    out = dict(path=str(path), steps_to_target=None, wall_clock_s=None,
               final_val_loss=None, final_step=None, final_step_avg_ms=None)
    pat = re.compile(
        r"step:(\d+)/\d+\s+val_loss:([\d.]+)\s+train_time:([\d.]+)s\s+step_avg:([\d.]+)ms"
    )
    last = None
    for line in path.read_text().splitlines():
        m = pat.search(line)
        if not m:
            continue
        step, vl, tt, sa = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        last = (step, vl, tt, sa)
        if out["steps_to_target"] is None and vl <= TARGET_LOSS:
            out["steps_to_target"] = step
            out["wall_clock_s"] = tt
    if last is not None:
        step, vl, tt, sa = last
        out["final_step"] = step
        out["final_val_loss"] = vl
        out["final_step_avg_ms"] = sa
    return out


def parse_nanochat_log(path: Path) -> dict:
    """Pull final val_bpb, CORE, and tok/sec from a nanochat run log.

    nanochat logs interleave training-step val_bpb (every 250 steps) with the
    base_eval-stage metrics. We want the eval-stage numbers (last occurrence
    of "val bpb: X" and "CORE metric: X" — the official downstream eval).
    NaN values are returned as float('nan') so failed runs are flagged.
    """
    out = dict(path=str(path), val_bpb=None, val_bpb_train_end=None,
               core=None, core_train_end=None, final_step=None,
               num_iters=None, total_tokens=None)
    text = path.read_text()

    # Final-step val_bpb during pretrain (e.g. "Step 04357 | Validation bpb: 0.747099").
    step_bpbs = re.findall(r"Step\s+(\d+)\s*\|\s*Validation bpb:\s*([\d.]+|nan)",
                           text, re.IGNORECASE)
    if step_bpbs:
        last_step, last_bpb = step_bpbs[-1]
        out["final_step"] = int(last_step)
        out["val_bpb_train_end"] = float(last_bpb)

    # base_eval-stage "val bpb: X" — the official eval number.
    eval_bpb = re.findall(r"^val bpb:\s*([\d.]+|nan)\s*$",
                          text, re.MULTILINE | re.IGNORECASE)
    if eval_bpb:
        out["val_bpb"] = float(eval_bpb[-1])
    elif step_bpbs:
        out["val_bpb"] = float(last_bpb)

    # base_eval-stage CORE — the LAST "CORE metric: X" in the log.
    core_matches = re.findall(r"CORE metric:\s*([\d.]+|nan)", text, re.IGNORECASE)
    if core_matches:
        out["core"] = float(core_matches[-1])
        # Also expose the pretrain-end CORE if it differs (one before the very last).
        if len(core_matches) >= 2:
            out["core_train_end"] = float(core_matches[-2])

    m = re.search(r"(\d+(?:\.\d+)?)\s*tok(?:ens)?[/ ]+s", text, re.IGNORECASE)
    if m:
        out["tok_per_sec"] = float(m.group(1))
    m = re.search(r"Total number of training tokens:\s*([\d,]+)", text)
    if m:
        out["total_tokens"] = int(m.group(1).replace(",", ""))
    m = re.search(r"number of iterations.*?:\s*([\d,]+)", text)
    if m:
        out["num_iters"] = int(m.group(1).replace(",", ""))
    return out


def fmt(x, spec=".4f", fallback="—"):
    return format(x, spec) if x is not None else fallback


def aggregate_modded() -> str:
    rows = []
    for log in sorted((RESULTS / "modded").glob("modded_*.log")):
        name = log.stem.replace("modded_", "")
        # split off "_seedN" suffix
        m = re.match(r"(.+)_seed(\d+)$", name)
        variant, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
        r = parse_modded_log(log)
        r["variant"] = variant
        r["seed"] = seed
        rows.append(r)
    if not rows:
        return "## Modded Track 3\n\n_no logs found_\n"
    # group by variant, average across seeds.
    by_var = defaultdict(list)
    for r in rows:
        by_var[r["variant"]].append(r)
    lines = [
        "## Modded Track 3 — steps to val_loss ≤ 3.28",
        "",
        "| Variant | Seeds | Steps (mean ± σ) | Wall-clock (s) | step_avg (ms) | Final val_loss |",
        "|---|---|---|---|---|---|",
    ]
    for variant in sorted(by_var):
        seeds = by_var[variant]
        steps = [r["steps_to_target"] for r in seeds if r["steps_to_target"] is not None]
        wc = [r["wall_clock_s"] for r in seeds if r["wall_clock_s"] is not None]
        sa = [r["final_step_avg_ms"] for r in seeds if r["final_step_avg_ms"] is not None]
        fl = [r["final_val_loss"] for r in seeds if r["final_val_loss"] is not None]
        if steps:
            mean = sum(steps) / len(steps)
            var = sum((s - mean) ** 2 for s in steps) / len(steps)
            sigma = var ** 0.5
            steps_str = f"{mean:.0f} ± {sigma:.0f}"
        else:
            steps_str = "did not reach"
        lines.append(
            f"| {variant} | {len(seeds)} | {steps_str} "
            f"| {fmt(sum(wc)/len(wc) if wc else None, '.1f')} "
            f"| {fmt(sum(sa)/len(sa) if sa else None, '.2f')} "
            f"| {fmt(sum(fl)/len(fl) if fl else None)} |"
        )
    return "\n".join(lines) + "\n"


def _is_nan(x):
    return x is not None and isinstance(x, float) and x != x


def aggregate_nanochat() -> str:
    rows = []
    for log in sorted((RESULTS / "nanochat").glob("bench_*.log")):
        name = log.stem.replace("bench_", "")
        # name format: <optim>_<dataset>_lr<lr>
        m = re.match(r"(.+?)_(climbmix|dclm)_lr([\d.]+)$", name)
        if not m:
            continue
        optim, dataset, lr = m.group(1), m.group(2), float(m.group(3))
        r = parse_nanochat_log(log)
        r.update(optim=optim, dataset=dataset, lr=lr)
        rows.append(r)
    if not rows:
        return "## nanochat\n\n_no logs found_\n"

    out = ["## nanochat pretrain — all runs", ""]
    out.append("| Optim | Dataset | LR | val_bpb (eval) | val_bpb (train-end) | CORE (eval) | Status |")
    out.append("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["optim"], r["dataset"], r["lr"])):
        bpb_eval = r["val_bpb"]
        bpb_end = r["val_bpb_train_end"]
        core = r["core"]
        status = "ok"
        if _is_nan(bpb_eval) or _is_nan(bpb_end):
            status = "**NaN**"
        elif bpb_eval is None:
            status = "incomplete"
        out.append(
            f"| {r['optim']} | {r['dataset']} | {r['lr']:.3f} "
            f"| {fmt(bpb_eval)} | {fmt(bpb_end)} | {fmt(core)} | {status} |"
        )

    out += ["", "## nanochat pretrain — best (non-NaN) LR per (optim, dataset)", ""]
    out.append("| Optim | Dataset | Best LR | val_bpb (eval) | CORE | num_iters |")
    out.append("|---|---|---|---|---|---|")
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["optim"], r["dataset"])].append(r)
    for (optim, dataset) in sorted(by_key):
        candidates = [r for r in by_key[(optim, dataset)]
                      if r["val_bpb"] is not None and not _is_nan(r["val_bpb"])]
        if not candidates:
            best = by_key[(optim, dataset)][0]
        else:
            best = min(candidates, key=lambda r: r["val_bpb"])
        out.append(
            f"| {optim} | {dataset} | {best['lr']:.3f} "
            f"| {fmt(best['val_bpb'])} | {fmt(best['core'])} "
            f"| {best.get('num_iters', '—')} |"
        )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["modded", "nanochat", "all"], default="all")
    args = ap.parse_args()

    if args.bench in ("modded", "all"):
        out = aggregate_modded()
        out_path = RESULTS / "modded_track3_summary.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out)
        print(f"wrote {out_path}")
        print(out)

    if args.bench in ("nanochat", "all"):
        out = aggregate_nanochat()
        out_path = RESULTS / "nanochat_summary.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out)
        print(f"wrote {out_path}")
        print(out)


if __name__ == "__main__":
    main()
