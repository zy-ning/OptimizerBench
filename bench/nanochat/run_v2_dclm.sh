#!/usr/bin/env bash
# run_v2_dclm.sh — DCLM transfer test of the ClimbMix winners.
#
# Holds each non-degenerate method at its ClimbMix-best matrix LR and re-runs on
# DCLM-baseline. Answers: does mousse's ClimbMix win transfer to a different
# pretraining corpus? Polar (NaN×3) and rmnp (diverged×3) on ClimbMix are excluded.
#
#   mousse          @ 0.01    (ClimbMix best: 0.7528 bpb / CORE 0.2321)
#   baseline_muon   @ 0.02    (ClimbMix best: 0.7668 / 0.1993)
#   muonsphere_lite @ 0.0025  (ClimbMix best: 0.7673 / 0.2097)
#
# Standard transfer protocol: LR fixed at the ClimbMix optimum (not re-tuned).
# Requires DCLM data pre-staged at $CACHE_ROOT/dclm/base_data_climbmix
# (run bench/nanochat/prepare_dclm.sh first). Each run ~75-95 min on 4×GB200.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

NANOCHAT_HEAD="$(cd "$REPO_ROOT/repos/nanochat" && git rev-parse --short HEAD)"
EXPECTED="f8ff043"
if [ "$NANOCHAT_HEAD" != "$EXPECTED" ]; then
    echo "ERROR: nanochat HEAD is $NANOCHAT_HEAD, expected $EXPECTED (pre-autoresearch)"
    exit 1
fi
echo "nanochat HEAD = $NANOCHAT_HEAD (pre-autoresearch) — OK"

# Verify DCLM data is staged before burning GPU on tokenizer/train.
CACHE_ROOT="${NANOCHAT_BENCH_CACHE_ROOT:-/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench}"
DCLM_DIR="$CACHE_ROOT/dclm/base_data_climbmix"
NSHARDS="$(ls "$DCLM_DIR"/*.parquet 2>/dev/null | wc -l)"
if [ "$NSHARDS" -lt 40 ]; then
    echo "ERROR: only $NSHARDS DCLM shards at $DCLM_DIR — run prepare_dclm.sh first"
    exit 1
fi
echo "DCLM data = $NSHARDS shards at $DCLM_DIR — OK"

declare -a JOBS=(
    "mousse           dclm 0.01"
    "baseline         dclm 0.02"
    "muonsphere_lite  dclm 0.0025"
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
echo "## v2_dclm sweep complete, aggregating..."
echo "########################################"
/usr/bin/python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
