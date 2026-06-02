#!/usr/bin/env bash
# run_v2_phaseC.sh — after Phase A+B picks the best muonsphere LR, this:
#   1. Re-runs mousse (with the symmetrize + SVD-fallback eigh patch) at default LR.
#   2. Runs muonsphere_lite seed 2 at the best LR (env var BEST_LR).
#   3. Runs sso_full seeds 1 and 2 at the best LR.
#
# Usage: BEST_LR=0.02 bash run_v2_phaseC.sh

set -uo pipefail

export LD_LIBRARY_PATH="/opt/hpcx/ucx/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda/bin:${PATH}"
export TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas"
export TRITON_CUOBJDUMP_PATH="/usr/local/cuda/bin/cuobjdump"
export TRITON_NVDISASM_PATH="/usr/local/cuda/bin/nvdisasm"
export CPATH="/usr/local/cuda/include:${CPATH:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/modded"
MODDED_REPO="$REPO_ROOT/repos/modded-nanogpt"
RESULTS_DIR="$REPO_ROOT/bench_results/modded"
NPROC="${NPROC:-4}"
BEST_LR="${BEST_LR:?must pass BEST_LR (e.g. BEST_LR=0.02)}"

run_one() {
    local VARIANT_SRC="$1" LOG_NAME="$2" SEED="$3" MUON_LR="${4:-}"
    local SRC="$BENCH_DIR/train_gpt_${VARIANT_SRC}.py"
    cp "$SRC" "$MODDED_REPO/train_gpt_${VARIANT_SRC}.py"
    local LOG="$RESULTS_DIR/${LOG_NAME}.log"
    if [ -f "$LOG" ] && grep -q "step:3350" "$LOG"; then
        echo ">> Skipping $LOG_NAME (already complete)"
        return 0
    fi
    echo "########################################"
    echo "## $LOG_NAME  (seed=$SEED, MUON_LR=${MUON_LR:-default})"
    echo "########################################"
    pushd "$MODDED_REPO" >/dev/null
    if [ -n "$MUON_LR" ]; then
        env PYTHONHASHSEED="$SEED" MUON_LR="$MUON_LR" \
            torchrun --standalone --nproc_per_node="$NPROC" \
            "train_gpt_${VARIANT_SRC}.py" 1 2>&1 | tee "$LOG"
    else
        env PYTHONHASHSEED="$SEED" \
            torchrun --standalone --nproc_per_node="$NPROC" \
            "train_gpt_${VARIANT_SRC}.py" 1 2>&1 | tee "$LOG"
    fi
    local rc=${PIPESTATUS[0]}
    popd >/dev/null
    return $rc
}

# Mousse with the symmetrize + SVD-fallback patch — re-run both seeds.
rm -f "$RESULTS_DIR/modded_mousse_v2_seed1.log" "$RESULTS_DIR/modded_mousse_v2_seed2.log"
run_one mousse  modded_mousse_v2_seed1  1 || echo "[warn] mousse v2 seed1 failed"
run_one mousse  modded_mousse_v2_seed2  2 || echo "[warn] mousse v2 seed2 failed"

# muonsphere_lite seed 2 at BEST_LR (seed 1 already in the LR sweep dir).
LR_TAG=$(printf "lr%04d" "$(awk -v lr="$BEST_LR" 'BEGIN{printf "%d", lr*10000}')")
run_one muonsphere_lite  modded_muonsphere_lite_${LR_TAG}_seed2  2 "$BEST_LR" || echo "[warn] musl seed2 failed"

# sso_full at BEST_LR, 2 seeds.
run_one sso_full  modded_sso_full_${LR_TAG}_seed1  1 "$BEST_LR" || echo "[warn] sso seed1 failed"
run_one sso_full  modded_sso_full_${LR_TAG}_seed2  2 "$BEST_LR" || echo "[warn] sso seed2 failed"

echo "Phase C done."
