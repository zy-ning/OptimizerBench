#!/usr/bin/env bash
# run_all.sh — sweep all (variant, seed) for modded-nanogpt Track 3.
#
# For each variant we run `train_gpt_<variant>.py` from
# repos/modded-nanogpt/ with torchrun. The Track 3 trainer logs to a
# fresh logs/<uuid>.txt; we tee stdout into our own results dir for
# aggregation.
#
# Override VARIANTS / SEEDS env vars to subset:
#     VARIANTS="baseline_muon polar_express" SEEDS=1 bash run_all.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/modded"
MODDED_REPO="$REPO_ROOT/repos/modded-nanogpt"
RESULTS_DIR="$REPO_ROOT/bench_results/modded"
mkdir -p "$RESULTS_DIR"

VARIANTS="${VARIANTS:-baseline_muon polar_express rmnp muonsphere_lite sso_full mousse}"
SEEDS="${SEEDS:-1 2}"
NPROC="${NPROC:-4}"

pushd "$MODDED_REPO" >/dev/null

for VARIANT in $VARIANTS; do
    SRC="$BENCH_DIR/train_gpt_${VARIANT}.py"
    if [ ! -f "$SRC" ]; then
        echo "Missing: $SRC, skipping"
        continue
    fi
    # Stage the script into the modded repo so the Rule-4 in-file logging
    # captures the right source.
    cp "$SRC" "$MODDED_REPO/train_gpt_${VARIANT}.py"
    for SEED in $SEEDS; do
        RUN="modded_${VARIANT}_seed${SEED}"
        LOG="$RESULTS_DIR/${RUN}.log"
        if [ -f "$LOG" ] && grep -q "step:3350" "$LOG"; then
            echo ">> Skipping $RUN (already complete)"
            continue
        fi
        echo "########################################"
        echo "## $RUN"
        echo "########################################"
        # Track 3 reads num_trials from sys.argv[-1]; we pass 1 trial per
        # seed and stamp the seed via PYTHONHASHSEED for any RNG state
        # that escapes torch.manual_seed inside the script.
        PYTHONHASHSEED="$SEED" \
        torchrun --standalone --nproc_per_node="$NPROC" \
            "train_gpt_${VARIANT}.py" 1 2>&1 | tee "$LOG"
    done
done

popd >/dev/null

echo "########################################"
echo "## Sweep complete, aggregating..."
echo "########################################"
python3 "$BENCH_DIR/../aggregate.py" --bench=modded
