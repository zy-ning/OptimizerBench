#!/usr/bin/env bash
# run_v2_full.sh — full nanochat bench on pre-autoresearch nanochat (f8ff043).
#
# 5 optims × 3 LRs each = 15 runs on climbmix. Each d20 pretrain ~75-300 min.
# sso_full dropped from v2 — too expensive (~5h/run × 3 = 15h) and its thesis
# is 1.7B / 100B-token scale anyway (paper's own caveat).
#
# Why pre-autoresearch: the post-autoresearch HEAD (dc54a1a) adds smear+backout
# layers and retuned hyperparameters, all developed by Claude autoresearch
# against the default baseline_muon optimizer. Those changes are confounders
# for an optimizer A/B. f8ff043 is the last commit before round 1.
#
# LR brackets are 0.5×/1×/2× of each method's best from the post-autoresearch
# sweep (for baseline/polar/mousse) or modded v2 (for rmnp/musl/sso).
#
# Total wall-clock estimate: ~20h on 4×GB200. Cheap-first ordering.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

# Sanity: refuse to run if nanochat HEAD is not f8ff043.
NANOCHAT_HEAD="$(cd "$REPO_ROOT/repos/nanochat" && git rev-parse --short HEAD)"
EXPECTED="f8ff043"
if [ "$NANOCHAT_HEAD" != "$EXPECTED" ]; then
    echo "ERROR: nanochat HEAD is $NANOCHAT_HEAD, expected $EXPECTED (pre-autoresearch)"
    echo "Run: cd repos/nanochat && git checkout $EXPECTED"
    exit 1
fi
echo "nanochat HEAD = $NANOCHAT_HEAD (pre-autoresearch) — OK"

# All ~75-92 min/run. Cheap-first ordering.
declare -a JOBS=(
    "baseline         climbmix 0.01"
    "baseline         climbmix 0.02"
    "baseline         climbmix 0.04"
    "polar_express    climbmix 0.01"
    "polar_express    climbmix 0.02"
    "polar_express    climbmix 0.04"
    "rmnp             climbmix 0.0025"
    "rmnp             climbmix 0.005"
    "rmnp             climbmix 0.01"
    "muonsphere_lite  climbmix 0.0025"
    "muonsphere_lite  climbmix 0.005"
    "muonsphere_lite  climbmix 0.01"
    "mousse           climbmix 0.005"
    "mousse           climbmix 0.01"
    "mousse           climbmix 0.02"
)

for JOB in "${JOBS[@]}"; do
    read OPTIM DATASET LR <<<"$JOB"
    RUN="bench_${OPTIM}_${DATASET}_lr${LR}"
    LOG="$RESULTS_DIR/${RUN}.log"
    if [ -f "$LOG" ] && grep -q "Bench complete" "$LOG"; then
        echo ">> Skipping $RUN (already complete)"
        continue
    fi
    echo "########################################"
    echo "## $RUN"
    echo "########################################"
    OPTIM="$OPTIM" DATASET="$DATASET" MATRIX_LR="$LR" RUN="$RUN" \
        bash "$BENCH_DIR/run_bench.sh" || echo "[warn] $RUN failed"
done

echo "########################################"
echo "## v2_full sweep complete, aggregating..."
echo "########################################"
/usr/bin/python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
