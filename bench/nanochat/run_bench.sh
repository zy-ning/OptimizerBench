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

# NGC torch env quirks (see memory: reference-ngc-torch-env). Required before
# any torchrun or python -c "import torch".
export LD_LIBRARY_PATH="/opt/hpcx/ucx/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda/bin:${PATH}"
export TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas"
export TRITON_CUOBJDUMP_PATH="/usr/local/cuda/bin/cuobjdump"
export TRITON_NVDISASM_PATH="/usr/local/cuda/bin/nvdisasm"
export CPATH="/usr/local/cuda/include:${CPATH:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NANOCHAT_REPO="$REPO_ROOT/repos/nanochat"

# Use nanochat's uv venv (system-site-packages + rustbpe layered on top).
# Created on 2026-05-28 after node change wiped /root/.cache and lost the
# rustbpe pip install. .venv/bin/torchrun is a shim that calls venv python.
if [ -x "$NANOCHAT_REPO/.venv/bin/python" ]; then
    export PATH="$NANOCHAT_REPO/.venv/bin:$PATH"
fi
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
# Default to /mnt/3fs (shared filesystem, survives container/node changes)
# rather than $HOME/.cache (which is local to /root and wiped on container
# restart). Override with NANOCHAT_BENCH_CACHE_ROOT if needed.
CACHE_ROOT="${NANOCHAT_BENCH_CACHE_ROOT:-/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench}"
export NANOCHAT_BASE_DIR="$CACHE_ROOT/${DATASET}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Checkpoint / resume support (for node-migration resilience).
# MODEL_TAG gives each (optim,lr) its own checkpoint dir (default is just d$DEPTH,
# which would collide across optims). SAVE_EVERY / RESUME_FROM thread into base_train.
MODEL_TAG="${MODEL_TAG:-d${DEPTH}_${OPTIM}_lr${MATRIX_LR}}"
SAVE_EVERY="${SAVE_EVERY:--1}"
RESUME_FROM="${RESUME_FROM:--1}"
# If CKPT_PERSIST_DIR is set, symlink base_checkpoints there (e.g. /mnt/3fs) so
# checkpoints survive node migration even when NANOCHAT_BASE_DIR is on local /root.
if [ -n "${CKPT_PERSIST_DIR:-}" ]; then
    mkdir -p "$CKPT_PERSIST_DIR"
    LOCAL_CKPT="$NANOCHAT_BASE_DIR/base_checkpoints"
    if [ ! -L "$LOCAL_CKPT" ]; then
        rm -rf "$LOCAL_CKPT"
        ln -s "$CKPT_PERSIST_DIR" "$LOCAL_CKPT"
    fi
fi

LOG_FILE="$RESULTS_DIR/${RUN}.log"
echo "=== Bench config ===" | tee "$LOG_FILE"
echo "OPTIM=$OPTIM  DATASET=$DATASET  DEPTH=$DEPTH  DPR=$DPR  DBS=$DBS  MATRIX_LR=$MATRIX_LR" | tee -a "$LOG_FILE"
echo "RUN=$RUN  BASE_DIR=$NANOCHAT_BASE_DIR  LOG=$LOG_FILE" | tee -a "$LOG_FILE"
echo "MODEL_TAG=$MODEL_TAG  SAVE_EVERY=$SAVE_EVERY  RESUME_FROM=$RESUME_FROM  CKPT_PERSIST_DIR=${CKPT_PERSIST_DIR:-<none>}" | tee -a "$LOG_FILE"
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
    --model-tag="$MODEL_TAG" \
    --save-every="$SAVE_EVERY" \
    --resume-from-step="$RESUME_FROM" \
    --run=dummy 2>&1 | tee -a "$LOG_FILE"

# -----------------------------------------------------------------------------
# Eval (val BPB + CORE).
echo ">> Evaluating..." | tee -a "$LOG_FILE"
torchrun --standalone --nproc_per_node=4 -m scripts.base_eval -- \
    --model-tag="$MODEL_TAG" \
    --device-batch-size="$DBS" 2>&1 | tee -a "$LOG_FILE"

popd >/dev/null

# -----------------------------------------------------------------------------
# Restore upstream optim.py so subsequent runs start clean.
bash "$BENCH_DIR/restore_optim.sh" | tee -a "$LOG_FILE"

echo "=== Bench complete: $RUN ===" | tee -a "$LOG_FILE"
