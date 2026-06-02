#!/usr/bin/env bash
# run_v2_mousse.sh — resume the v2 nanochat sweep with just the missing mousse runs.
#
# Context: the original v2 sweep (run_v2_full.sh) crashed mid-run when the
# container changed hosts (SWTN142 → IUJJ135) and /root/.cache was wiped.
# 9/12 real runs completed before the crash; mousse × 3 never started.
# This script reruns only mousse × 3 LRs on climbmix.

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

declare -a JOBS=(
    "mousse climbmix 0.005"
    "mousse climbmix 0.01"
    "mousse climbmix 0.02"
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
echo "## v2_mousse sweep complete, aggregating..."
echo "########################################"
/usr/bin/python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
