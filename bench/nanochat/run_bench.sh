#!/usr/bin/env bash
# run_bench.sh — single parameterized nanochat pretrain bench run
#
# Environment variables:
#     OPTIM    — required. One of: baseline | polar_express | rmnp
#                | muonsphere_lite | sso_full | mousse
#     DATASET  — required. One of: climbmix | dclm
#                  climbmix → karpathy/climbmix-400b-shuffle (current default)
#                  dclm     → mlfoundations/dclm-baseline-1.0-parquet
#     DEPTH    — model depth (default: 20)
#     DPR      — target data:param ratio (default: 10.5, Chinchilla)
#     DBS      — device batch size (default: 16)
#     MATRIX_LR — Muon LR (default: 0.02 — bench-tuned per-variant overrides below)
#     RUN      — wandb run name (default: bench_<OPTIM>_<DATASET>_<DEPTH>)
#     SHARDS   — number of data shards to download (default: 170 for d20 ≈ GPT-2 caps)
#
# Output:
#     - All artefacts under $NANOCHAT_BASE_DIR (set to a per-run dir so
#       runs do not stomp on each other).
#     - Log file: bench_results/nanochat/$RUN.log

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NANOCHAT_REPO="$REPO_ROOT/repos/nanochat"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

: "${OPTIM:?OPTIM must be set (baseline|polar_express|rmnp|muonsphere_lite|sso_full|mousse)}"
: "${DATASET:?DATASET must be set (climbmix|dclm)}"
DEPTH="${DEPTH:-20}"
DPR="${DPR:-10.5}"
DBS="${DBS:-16}"
MATRIX_LR="${MATRIX_LR:-0.02}"
RUN="${RUN:-bench_${OPTIM}_${DATASET}_d${DEPTH}}"
SHARDS="${SHARDS:-170}"

# -----------------------------------------------------------------------------
# Per-run NANOCHAT_BASE_DIR so each bench has isolated artefacts.
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat_bench/${DATASET}"
mkdir -p "$NANOCHAT_BASE_DIR"

LOG_FILE="$RESULTS_DIR/${RUN}.log"
echo "=== Bench config ===" | tee "$LOG_FILE"
echo "OPTIM=$OPTIM  DATASET=$DATASET  DEPTH=$DEPTH  DPR=$DPR  DBS=$DBS  MATRIX_LR=$MATRIX_LR" | tee -a "$LOG_FILE"
echo "RUN=$RUN  BASE_DIR=$NANOCHAT_BASE_DIR  LOG=$LOG_FILE" | tee -a "$LOG_FILE"
echo "===================" | tee -a "$LOG_FILE"

# -----------------------------------------------------------------------------
# Install optimizer variant into the nanochat package.
bash "$BENCH_DIR/install_optim.sh" "$OPTIM" | tee -a "$LOG_FILE"

# -----------------------------------------------------------------------------
# Dataset selection.
# nanochat's nanochat/dataset.py hard-codes the ClimbMix URL; for DCLM we
# point it at a different data dir prepared offline. The plumbing here:
#
#   - climbmix: download via `python -m nanochat.dataset -n $SHARDS` (default).
#   - dclm:     expect $NANOCHAT_BASE_DIR/base_data_climbmix to be a
#               pre-populated DCLM parquet dir (see
#               bench/nanochat/prepare_dclm.sh). Re-uses the same dir name
#               so we don't need to touch dataset.py.

pushd "$NANOCHAT_REPO" >/dev/null

if [ "$DATASET" = "climbmix" ]; then
    echo ">> Downloading ClimbMix shards (n=$SHARDS)..." | tee -a "$LOG_FILE"
    python -m nanochat.dataset -n "$SHARDS"
elif [ "$DATASET" = "dclm" ]; then
    DCLM_DIR="$NANOCHAT_BASE_DIR/base_data_climbmix"
    if [ ! -d "$DCLM_DIR" ] || [ -z "$(ls -A "$DCLM_DIR" 2>/dev/null)" ]; then
        echo ">> DCLM data not found at $DCLM_DIR" | tee -a "$LOG_FILE"
        echo ">> Run bench/nanochat/prepare_dclm.sh first" | tee -a "$LOG_FILE"
        exit 1
    fi
    echo ">> Using DCLM data at $DCLM_DIR" | tee -a "$LOG_FILE"
else
    echo "Unknown DATASET=$DATASET" | tee -a "$LOG_FILE"
    exit 1
fi

# -----------------------------------------------------------------------------
# Tokenizer (only needed once per dataset).
if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] && \
   [ ! -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
    echo ">> Training tokenizer on ${DATASET}..." | tee -a "$LOG_FILE"
    python -m scripts.tok_train 2>&1 | tee -a "$LOG_FILE"
    python -m scripts.tok_eval 2>&1 | tee -a "$LOG_FILE"
fi

# -----------------------------------------------------------------------------
# Pretrain.
echo ">> Pretraining (d$DEPTH, dpr=$DPR, optim=$OPTIM, matrix_lr=$MATRIX_LR)" \
    | tee -a "$LOG_FILE"
torchrun --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --depth="$DEPTH" \
    --target-param-data-ratio="$DPR" \
    --device-batch-size="$DBS" \
    --matrix-lr="$MATRIX_LR" \
    --run="$RUN" 2>&1 | tee -a "$LOG_FILE"

# -----------------------------------------------------------------------------
# Eval (val BPB + CORE).
echo ">> Evaluating..." | tee -a "$LOG_FILE"
torchrun --standalone --nproc_per_node=4 -m scripts.base_eval -- \
    --device-batch-size="$DBS" 2>&1 | tee -a "$LOG_FILE"

popd >/dev/null

# -----------------------------------------------------------------------------
# Restore upstream optim.py so subsequent runs start clean.
bash "$BENCH_DIR/restore_optim.sh" | tee -a "$LOG_FILE"

echo "=== Bench complete: $RUN ===" | tee -a "$LOG_FILE"
