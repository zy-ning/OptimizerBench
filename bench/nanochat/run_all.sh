#!/usr/bin/env bash
# run_all.sh — sweep all (optim, dataset, lr) combinations on nanochat.
#
# Default sweep:
#   optims: baseline polar_express rmnp muonsphere_lite sso_full mousse
#   datasets: climbmix dclm
#   LRs: per-optim ±2x bracket around the paper-recommended value
#
# Override OPTIMS / DATASETS / LRS env vars to subset:
#     OPTIMS="baseline polar_express" DATASETS=climbmix bash run_all.sh
#
# Skip a config if its log already exists in bench_results/nanochat/.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

OPTIMS="${OPTIMS:-baseline polar_express rmnp muonsphere_lite sso_full mousse}"
DATASETS="${DATASETS:-climbmix dclm}"

# Paper-recommended LR midpoints, then ±2x bracket.
declare -A LR_MID=(
    [baseline]=0.02
    [polar_express]=0.02
    [rmnp]=0.02
    [muonsphere_lite]=0.02
    [sso_full]=0.02
    [mousse]=0.01
)

lr_bracket() {
    # Echoes 3 LRs: 0.5x, 1x, 2x of the midpoint.
    local mid="$1"
    python3 -c "m=$mid; print(f'{m*0.5:.5f} {m:.5f} {m*2:.5f}')"
}

for OPTIM in $OPTIMS; do
    if [ -z "${LR_MID[$OPTIM]:-}" ]; then
        echo "No LR midpoint configured for $OPTIM, skipping"
        continue
    fi
    LRS="${LRS:-$(lr_bracket "${LR_MID[$OPTIM]}")}"
    for DATASET in $DATASETS; do
        for LR in $LRS; do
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
                bash "$BENCH_DIR/run_bench.sh"
        done
    done
    unset LRS  # let the next optim use its own midpoint
done

echo "########################################"
echo "## Sweep complete, aggregating..."
echo "########################################"
python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat
