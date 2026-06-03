#!/usr/bin/env bash
# run_v1_subset.sh — focused nanochat sweep, climbmix only.
#
# 3 optims (winners from modded v2: baseline + polar_express + mousse_v2)
# × 3 LRs each (0.5x / 1x / 2x of paper midpoint)
# = 9 runs. Each d20 pretrain takes ~3-4h on 4×GB200.
#
# Mousse here is the v2-patched version (symmetrize + SVD-fallback +
# trace-clamp + eps=1e-4). See bench/nanochat/optim_mousse.py.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

# Optim → LR bracket (0.5x, 1x, 2x of midpoint).
# Order: cheap-first so we get the fastest signal earliest.
declare -a JOBS=(
    "baseline       climbmix 0.01"
    "baseline       climbmix 0.02"
    "baseline       climbmix 0.04"
    "polar_express  climbmix 0.01"
    "polar_express  climbmix 0.02"
    "polar_express  climbmix 0.04"
    "mousse         climbmix 0.005"
    "mousse         climbmix 0.01"
    "mousse         climbmix 0.02"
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
echo "## Subset sweep complete, aggregating..."
echo "########################################"
python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
