#!/usr/bin/env bash
# prepare_dclm.sh — populate the DCLM parquet directory used by run_bench.sh
#
# The official DCLM-baseline 1.0 dataset is at:
#     https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet
#
# This script downloads the first N shards (default 170 ≈ matches the
# ClimbMix-170-shards spec used by speedrun.sh) into the directory
# nanochat's dataset.py expects (base_data_climbmix), so the same code
# path drives both datasets.
#
# Usage:
#     bash bench/nanochat/prepare_dclm.sh [N]

set -euo pipefail

N="${1:-170}"
# Default to /mnt/3fs (persistent across container restarts). Override with
# NANOCHAT_BENCH_CACHE_ROOT or NANOCHAT_BASE_DIR.
CACHE_ROOT="${NANOCHAT_BENCH_CACHE_ROOT:-/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench}"
DCLM_DIR="${NANOCHAT_BASE_DIR:-$CACHE_ROOT/dclm}/base_data_climbmix"
mkdir -p "$DCLM_DIR"

echo "Downloading $N DCLM shards into $DCLM_DIR"

# DCLM parquet hosting layout:
#   global-shard_01_of_10/local-shard_X_of_10/shard_YYYYY_processed.parquet
# We flatten into a single directory and rename to shard_NNNNN.parquet so
# nanochat's list_parquet_files() picks them up in order.

# DCLM layout: within global-shard_01_of_10/, there are 10 local-shards,
# each containing ~71 parquet files (each ~144 MB). Each local-shard's
# files are indexed independently starting at shard_00000000_processed.parquet.
# To get N=170 shards we cycle local-shard_0 (71) -> local-shard_1 (71)
# -> local-shard_2 (..28). We assume each local-shard has at least PER_LS
# files; an HTTP failure on any one is skipped, not fatal.
PER_LS=71  # conservative; actual count is ~71-100

for i in $(seq 1 "$N"); do
    idx=$(printf "%05d" "$((i - 1))")
    out="$DCLM_DIR/shard_${idx}.parquet"
    if [ -f "$out" ] && [ "$(stat -c%s "$out")" -gt 1000000 ]; then
        continue
    fi
    ls_id=$(( (i - 1) / PER_LS ))         # 0, 1, 2, ...
    ls_pos=$(( (i - 1) % PER_LS ))        # 0..PER_LS-1
    ls_str=$(printf "%08d" "$ls_pos")
    url="https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet/resolve/main/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/global-shard_01_of_10/local-shard_${ls_id}_of_10/shard_${ls_str}_processed.parquet"
    echo "[$i/$N] local-shard_${ls_id}/shard_${ls_str} -> $out"
    # 5 retries with backoff. Skip on persistent failure, don't exit.
    if ! wget -q --tries=5 --waitretry=20 --timeout=120 -O "$out" "$url"; then
        echo "[$i/$N] FAILED after retries; skipping. URL: $url"
        rm -f "$out"
        continue
    fi
done

echo "DCLM prep done. $(ls "$DCLM_DIR" | wc -l) shards in $DCLM_DIR"
