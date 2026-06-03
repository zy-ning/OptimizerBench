#!/usr/bin/env bash
# run_v2_fixes.sh — re-run the four problem variants with their fixes:
#   - rmnp_v2: dropped the spurious `* sqrt(cols)` Frobenius rescale.
#   - mousse_v2: bumped shampoo_epsilon 1e-10 -> 1e-4 for eigh stability.
#   - muonsphere_lite LR sweep at lr in {0.005, 0.01, 0.02}, seed 1 only,
#     then a 2-seed run at the best LR.
#   - sso_full at muonsphere_lite's best LR, 2 seeds.
#
# Run sequentially. set +e so one failure doesn't abort the rest.

set -uo pipefail

export LD_LIBRARY_PATH="/opt/hpcx/ucx/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda/bin:${PATH}"
export TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas"
export TRITON_CUOBJDUMP_PATH="/usr/local/cuda/bin/cuobjdump"
export TRITON_NVDISASM_PATH="/usr/local/cuda/bin/nvdisasm"
# Triton/inductor jits a tiny C wrapper that #includes cuda.h. The triton
# build command passes its own -I, but NOT -I/usr/local/cuda/include — so
# without CPATH gcc bails with "fatal error: cuda.h: No such file or
# directory". libcuda links fine through the default ld path.
export CPATH="/usr/local/cuda/include:${CPATH:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/modded"
MODDED_REPO="$REPO_ROOT/repos/modded-nanogpt"
RESULTS_DIR="$REPO_ROOT/bench_results/modded"
NPROC="${NPROC:-4}"

mkdir -p "$RESULTS_DIR"
pushd "$MODDED_REPO" >/dev/null

run_one() {
    local VARIANT_SRC="$1"   # which train_gpt_<...>.py to copy in
    local LOG_NAME="$2"      # results filename (without .log)
    local SEED="$3"
    local MUON_LR="${4:-}"   # empty = use script default

    local SRC="$BENCH_DIR/train_gpt_${VARIANT_SRC}.py"
    if [ ! -f "$SRC" ]; then
        echo "Missing $SRC, skipping $LOG_NAME"
        return 1
    fi
    cp "$SRC" "$MODDED_REPO/train_gpt_${VARIANT_SRC}.py"

    local LOG="$RESULTS_DIR/${LOG_NAME}.log"
    if [ -f "$LOG" ] && grep -q "step:3350" "$LOG"; then
        echo ">> Skipping $LOG_NAME (already complete)"
        return 0
    fi

    echo "########################################"
    echo "## $LOG_NAME  (seed=$SEED, MUON_LR=${MUON_LR:-default})"
    echo "########################################"
    if [ -n "$MUON_LR" ]; then
        env PYTHONHASHSEED="$SEED" MUON_LR="$MUON_LR" \
            torchrun --standalone --nproc_per_node="$NPROC" \
            "train_gpt_${VARIANT_SRC}.py" 1 2>&1 | tee "$LOG"
    else
        env PYTHONHASHSEED="$SEED" \
            torchrun --standalone --nproc_per_node="$NPROC" \
            "train_gpt_${VARIANT_SRC}.py" 1 2>&1 | tee "$LOG"
    fi
    return ${PIPESTATUS[0]}
}

# Phase A: cheap fixes (rmnp scale, mousse epsilon) — keep modded LR.
run_one rmnp           modded_rmnp_v2_seed1            1 || echo "[warn] rmnp_v2 seed1 failed"
run_one rmnp           modded_rmnp_v2_seed2            2 || echo "[warn] rmnp_v2 seed2 failed"

run_one mousse         modded_mousse_v2_seed1          1 || echo "[warn] mousse_v2 seed1 failed"
run_one mousse         modded_mousse_v2_seed2          2 || echo "[warn] mousse_v2 seed2 failed"

# Phase B: muonsphere_lite LR sweep, seed 1.
run_one muonsphere_lite  modded_muonsphere_lite_lr0050_seed1  1 0.005 || echo "[warn] musl lr0.005 failed"
run_one muonsphere_lite  modded_muonsphere_lite_lr0100_seed1  1 0.010 || echo "[warn] musl lr0.010 failed"
run_one muonsphere_lite  modded_muonsphere_lite_lr0200_seed1  1 0.020 || echo "[warn] musl lr0.020 failed"

popd >/dev/null
echo "Phase A+B done. Next: pick best LR for muonsphere_lite, then run Phase C (musl seed2 + sso_full × 2 seeds at best LR)."
