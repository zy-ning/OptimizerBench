#!/usr/bin/env bash
# fetch_dclm_parallel.sh — parallel DCLM downloader against hf-mirror.com with
# HARD per-shard timeouts.
#
# Why: huggingface.co rate-limits this cluster into connection resets, and
# hf_hub_download against the mirror hangs indefinitely on throttled sockets
# (no aggressive socket timeout). wget --timeout kills a stalled connection
# deterministically, so we get retry-on-hang instead of a permanent stall.
#
# Runs $PAR downloads concurrently. Each shard: --timeout=45 (kills hung
# connections), --tries=2, then the outer loop re-sweeps missing shards up to
# $SWEEPS times. Idempotent: skips files already >1MB.
#
# Usage: fetch_dclm_parallel.sh [N] [PAR] [SWEEPS]   (defaults 64 4 8)

set -uo pipefail

N="${1:-64}"
PAR="${2:-4}"
SWEEPS="${3:-8}"
PER_LS=71
ENDPOINT="https://hf-mirror.com"
BASE="$ENDPOINT/datasets/mlfoundations/dclm-baseline-1.0-parquet/resolve/main/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/global-shard_01_of_10"

CACHE_ROOT="${NANOCHAT_BENCH_CACHE_ROOT:-/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench}"
DCLM_DIR="$CACHE_ROOT/dclm/base_data_climbmix"
mkdir -p "$DCLM_DIR"

fetch_one() {
    local i="$1"
    local out="$DCLM_DIR/shard_$(printf '%05d' "$i").parquet"
    if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null)" -gt 1000000 ]; then
        return 0
    fi
    local ls_id=$(( i / PER_LS ))
    local ls_pos=$(( i % PER_LS ))
    local url="$BASE/local-shard_${ls_id}_of_10/shard_$(printf '%08d' "$ls_pos")_processed.parquet"
    local tmp="$out.tmp"
    if wget -q --timeout=45 --tries=2 --waitretry=10 -O "$tmp" "$url"; then
        if [ "$(stat -c%s "$tmp" 2>/dev/null)" -gt 1000000 ]; then
            mv -f "$tmp" "$out"
            echo "  ok   shard_$(printf '%05d' "$i") ($(( $(stat -c%s "$out")/1024/1024 ))MB)"
            return 0
        fi
    fi
    rm -f "$tmp"
    return 1
}
export -f fetch_one
export DCLM_DIR PER_LS BASE

for sweep in $(seq 1 "$SWEEPS"); do
    have=$(ls "$DCLM_DIR"/*.parquet 2>/dev/null | wc -l)
    echo "==== sweep $sweep/$SWEEPS: $have shards present ===="
    if [ "$have" -ge "$N" ]; then echo "target $N reached"; break; fi
    # Launch this sweep's missing indices with bounded parallelism.
    pids=()
    for i in $(seq 0 $((N - 1))); do
        out="$DCLM_DIR/shard_$(printf '%05d' "$i").parquet"
        [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null)" -gt 1000000 ] && continue
        fetch_one "$i" &
        pids+=($!)
        # throttle to PAR concurrent
        while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n 2>/dev/null || sleep 1; done
    done
    wait
    sleep 5
done

final=$(ls "$DCLM_DIR"/*.parquet 2>/dev/null | wc -l)
echo "==== DONE: $final shards in $DCLM_DIR ===="
