# Muon-Family Optimizer Bench

Head-to-head bench of the top rankers from `report.md` in two speedrun
environments:

* **modded-nanogpt Track 3** — steps-to-val-loss ≤ 3.28 on GPT-2 124M.
  Optimizer-only signal; everything else (arch, data, batch, schedule)
  is held fixed by Track 3 rules.
* **nanochat pretrain** — d20 model, two dataset variants (ClimbMix and
  DCLM), single-seed val_bpb + CORE eval. Tests whether the optimizer
  ranking transfers to a different code path and data distribution.

## Candidates

| Variant | Paper | Notes |
|---|---|---|
| `baseline_muon` / `baseline` | KellerJordan/Muon | NS5, 5 (modded uses 12) iters. **Control.** |
| `polar_express` | arXiv:2505.16932 | 8-step Polar Express NS coefficients |
| `rmnp` | arXiv:2603.20527 | Per-row L2 normalize, O(mn) |
| `muonsphere_lite` | arXiv:2601.08393 | Spectral-sphere retraction, no bisection |
| `sso_full` | arXiv:2601.08393 | Full SSO incl. tangent-space λ* solver |
| `mousse` | arXiv:2603.09697 | Shampoo whiten → NS → graft |

## Layout

```
bench/
├── README.md                  ← you are here
├── aggregate.py               ← parse logs → summary tables
├── modded/
│   ├── train_gpt_baseline_muon.py
│   ├── train_gpt_polar_express.py
│   ├── train_gpt_rmnp.py
│   ├── train_gpt_muonsphere_lite.py
│   ├── train_gpt_sso_full.py
│   ├── train_gpt_mousse.py
│   └── run_all.sh
└── nanochat/
    ├── optim_common.py        ← AdamW + DDP scaffolding shared by all variants
    ├── optim_baseline.py
    ├── optim_polar_express.py
    ├── optim_rmnp.py
    ├── optim_muonsphere_lite.py
    ├── optim_sso_full.py
    ├── optim_mousse.py
    ├── install_optim.sh       ← swap variant into nanochat/nanochat/optim.py
    ├── restore_optim.sh       ← restore upstream optim.py
    ├── prepare_dclm.sh        ← populate DCLM parquet dir
    ├── run_bench.sh           ← single (optim, dataset, lr) run
    └── run_all.sh             ← sweep matrix
```

## Hardware

Designed for **4× GB200** (single node). Edit `NPROC` in `run_all.sh`
to retarget.

## Running

### Prereqs

```bash
# In repos/modded-nanogpt:
pip install -r requirements.txt  # or whatever the repo's setup specifies
# Pull the FineWeb-10B val + train shards into data/fineweb10B/

# In repos/nanochat:
uv venv && uv sync --extra gpu
source .venv/bin/activate
```

### modded Track 3 — full sweep

```bash
cd /Users/ningzhiyuan/wksp/research/Optimizers
bash bench/modded/run_all.sh
```

Defaults: 6 variants × 2 seeds = 12 runs. Each run takes ~10–25 min on
4× GB200 → ~3–4 hours total. Override:

```bash
VARIANTS="baseline_muon polar_express" SEEDS=1 NPROC=4 bash bench/modded/run_all.sh
```

Logs land in `bench_results/modded/modded_<variant>_seed<N>.log`. Aggregator
writes `bench_results/modded_track3_summary.md`.

### nanochat — full sweep

```bash
# (Once) prepare DCLM data if you want to bench it
bash bench/nanochat/prepare_dclm.sh 170

# Full sweep: 6 optims × 2 datasets × 3 LRs = 36 runs.
cd /Users/ningzhiyuan/wksp/research/Optimizers
bash bench/nanochat/run_all.sh
```

Each d20 pretrain takes ~3–4 h on 4× GB200 → full sweep ≈ 5 days. To
shorten:

```bash
# One dataset, midpoint LR only:
OPTIMS="baseline polar_express muonsphere_lite" \
DATASETS=climbmix \
LRS=0.02 \
bash bench/nanochat/run_all.sh
```

Logs land in `bench_results/nanochat/bench_<optim>_<dataset>_lr<lr>.log`.
Aggregator writes `bench_results/nanochat_summary.md`.

### Single run

```bash
# modded
cd repos/modded-nanogpt
torchrun --standalone --nproc_per_node=4 ../../bench/modded/train_gpt_baseline_muon.py 1

# nanochat
OPTIM=mousse DATASET=climbmix MATRIX_LR=0.01 bash bench/nanochat/run_bench.sh
```

## What gets reported

```bash
python bench/aggregate.py --bench=all
```

Writes two markdown tables:

* `bench_results/modded_track3_summary.md` — per-variant: steps-to-3.28
  (mean ± σ over seeds), wall-clock, step_avg, final val_loss.
* `bench_results/nanochat_summary.md` — per (optim, dataset): best-LR
  row with val_bpb, CORE, tok/s.

## Notes / gotchas

* **Polar Express vs baseline on modded.** Modded Track 3's baseline
  (`train_gpt_simple.py`) already uses the 12-step `(2,-1.5,0.5)` NS5
  schedule. Our `polar_express` variant swaps in the 8-step coefficient
  schedule from arXiv:2505.16932. Should reproduce roughly the
  3.398 → 3.340 val-loss delta reported in the Polar Express paper.

* **Mousse memory.** Adds `(m×m) + (n×n)` covariance matrices + eigh
  caches per 2-D param. On d20 (model_dim=1280-ish) the 4d×4d block is
  ~100 MB fp32. Total optim state ≈ 4 GB on top of vanilla Muon — fits
  4× GB200 comfortably but may pinch with `device_batch_size=16`. Drop
  to 8 if OOM.

* **SSO solver cost.** The `_solve_lambda` bisection runs on CPU through
  Python float ops (max 30 `_msign` calls per step). The SSO paper
  measures ~11 % wall-clock overhead vs `muonsphere_lite`. Watch
  `step_avg` in the logs to confirm.

* **DCLM URL.** `prepare_dclm.sh` guesses one URL pattern under
  `mlfoundations/dclm-baseline-1.0-parquet`. If the first shard 404s,
  the script aborts — adjust the URL template at the top of the file.

* **Variant install is not concurrent-safe.** `install_optim.sh`
  overwrites `repos/nanochat/nanochat/optim.py`. Don't run two
  `run_bench.sh` instances on the same repo at once. `run_all.sh`
  serializes within a single sweep.

* **Optimizer state restoration.** Each `run_bench.sh` invocation
  installs the variant before training and restores upstream optim.py
  after. If a run is killed mid-training, restore manually with:

  ```bash
  bash bench/nanochat/restore_optim.sh
  ```

* **Why no Track 1/2 for modded.** Track 1 HEAD bundles NorMuon +
  Polar Express + Triton kernels + paired-head attention, which mixes
  the optimizer signal with kernel/comms tricks. Track 3 fixes
  everything except the optimizer — clean A/B.
