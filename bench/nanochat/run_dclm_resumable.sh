#!/usr/bin/env bash
# run_dclm_resumable.sh — DCLM transfer sweep with checkpoint/resume that
# survives node migration (which wipes /root and kills all procs).
#
# Strategy:
#   - DATA: staged on local /root (hf3fs concurrent parquet-open deadlocks).
#     Re-staged from the /mnt/3fs master (already re-chunked) if missing.
#   - CHECKPOINTS: written to /mnt/3fs via a base_checkpoints symlink, so they
#     survive migration. --save-every 1000 (~17 min). On (re)launch, each job
#     resumes from its latest /mnt/3fs checkpoint via --resume-from-step.
#   - Idempotent: skips jobs whose log has "Bench complete".
#
# Pair with dclm_guard.sh (cron) for hands-off auto-resume.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
mkdir -p "$RESULTS_DIR"

MASTER=/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench/dclm
LOCAL=/root/.cache/nanochat_bench/dclm
CKPT_PERSIST_DIR="$MASTER/base_checkpoints"   # checkpoints live on /mnt/3fs

NANOCHAT_HEAD="$(cd "$REPO_ROOT/repos/nanochat" && git rev-parse --short HEAD)"
[ "$NANOCHAT_HEAD" = "f8ff043" ] || { echo "ERROR: nanochat HEAD=$NANOCHAT_HEAD != f8ff043"; exit 1; }

# --- Re-stage DCLM data + tokenizer to local /root if missing (post-migration) ---
need_stage=0
[ "$(ls "$LOCAL/base_data_climbmix"/*.parquet 2>/dev/null | wc -l)" -lt 40 ] && need_stage=1
[ -f "$LOCAL/tokenizer/tokenizer.pkl" ] || need_stage=1
if [ "$need_stage" = "1" ]; then
    echo ">> Re-staging DCLM data + tokenizer from master to $LOCAL"
    mkdir -p "$LOCAL"
    cp -a "$MASTER/base_data_climbmix" "$LOCAL/" 2>/dev/null
    cp -a "$MASTER/tokenizer" "$LOCAL/" 2>/dev/null
fi
NSHARDS="$(ls "$LOCAL/base_data_climbmix"/*.parquet 2>/dev/null | wc -l)"
echo ">> DCLM local data = $NSHARDS shards"
[ "$NSHARDS" -ge 40 ] || { echo "ERROR: not enough DCLM shards ($NSHARDS)"; exit 1; }

DEPTH=20
# Jobs: mousse already complete; baseline + musl remain. Listed all 3; complete ones skip.
declare -a JOBS=(
    "mousse           dclm 0.01"
    "baseline         dclm 0.02"
    "muonsphere_lite  dclm 0.0025"
)

latest_ckpt_step() {  # echo highest completed checkpoint step for a tag, or -1
    local tag="$1" d="$CKPT_PERSIST_DIR/$1" s=-1
    [ -d "$d" ] || { echo -1; return; }
    for m in "$d"/model_*.pt; do
        [ -e "$m" ] || continue
        local st; st=$(basename "$m" | sed 's/model_0*\([0-9]*\)\.pt/\1/')
        # require matching meta + rank0 optim so the checkpoint is complete
        [ -f "$d/meta_$(printf '%06d' "$st").json" ] || continue
        [ -f "$d/optim_$(printf '%06d' "$st")_rank0.pt" ] || continue
        [ "$st" -gt "$s" ] && s=$st
    done
    echo "$s"
}

prune_ckpts() {  # keep only the latest 2 checkpoint steps for a tag
    local tag="$1" d="$CKPT_PERSIST_DIR/$1"
    [ -d "$d" ] || return
    local steps; steps=$(ls "$d"/model_*.pt 2>/dev/null | sed 's/.*model_0*\([0-9]*\)\.pt/\1/' | sort -n | uniq)
    local n; n=$(echo "$steps" | grep -c .)
    [ "$n" -le 2 ] && return
    local drop; drop=$(echo "$steps" | head -n $((n - 2)))
    for st in $drop; do
        local p; p=$(printf '%06d' "$st")
        rm -f "$d"/model_$p.pt "$d"/meta_$p.json "$d"/optim_${p}_rank*.pt
    done
}

for JOB in "${JOBS[@]}"; do
    read OPTIM DATASET LR <<<"$JOB"
    RUN="bench_${OPTIM}_${DATASET}_lr${LR}"
    LOG="$RESULTS_DIR/${RUN}.log"
    TAG="d${DEPTH}_${OPTIM}_lr${LR}"
    if [ -f "$LOG" ] && grep -q "Bench complete" "$LOG"; then
        echo ">> Skipping $RUN (complete)"
        continue
    fi
    RESUME_FROM="$(latest_ckpt_step "$TAG")"
    echo "########################################"
    echo "## $RUN  (tag=$TAG, resume_from=$RESUME_FROM)"
    echo "########################################"
    OPTIM="$OPTIM" DATASET="$DATASET" MATRIX_LR="$LR" RUN="$RUN" \
        MODEL_TAG="$TAG" SAVE_EVERY=1000 RESUME_FROM="$RESUME_FROM" \
        NANOCHAT_BENCH_CACHE_ROOT=/root/.cache/nanochat_bench \
        CKPT_PERSIST_DIR="$CKPT_PERSIST_DIR" \
        bash "$BENCH_DIR/run_bench.sh" || echo "[warn] $RUN failed/interrupted"
    prune_ckpts "$TAG"
done

echo "########################################"
echo "## DCLM resumable sweep complete, aggregating..."
echo "########################################"
/usr/bin/python3 "$BENCH_DIR/../aggregate.py" --bench=nanochat || true
