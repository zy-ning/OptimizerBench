#!/usr/bin/env bash
# run_v2_other.sh — climbmix sweep of the 3 nanochat-untested methods
#
# muonsphere_lite, sso_full, rmnp × 3 LRs each = 9 runs.
# LRs bracketed at 0.5×/1×/2× of each method's modded-v2 best (0.005).
#
# Per-run wall-clock (estimate, nanochat d20):
#   muonsphere_lite: ~80 min   → 4.0h × 3 LRs
#   rmnp:            ~75 min   → 3.8h × 3 LRs
#   sso_full:        ~5h       → 15h × 3 LRs (4× slower from CPU bisection)
# Total: ~23h. SSO dominates. Order cheap-first so we get signal early.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

declare -a JOBS=(
    "rmnp             climbmix 0.0025"
    "rmnp             climbmix 0.005"
    "rmnp             climbmix 0.01"
    "muonsphere_lite  climbmix 0.0025"
    "muonsphere_lite  climbmix 0.005"
    "muonsphere_lite  climbmix 0.01"
    "sso_full         climbmix 0.0025"
    "sso_full         climbmix 0.005"
    "sso_full         climbmix 0.01"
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
echo "## v2_other sweep complete, aggregating..."
echo "########################################"
/usr/bin/python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
