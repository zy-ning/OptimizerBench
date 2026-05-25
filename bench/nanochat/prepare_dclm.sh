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
DCLM_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat_bench/dclm}/base_data_climbmix"
mkdir -p "$DCLM_DIR"

echo "Downloading $N DCLM shards into $DCLM_DIR"

# DCLM parquet hosting layout:
#   global-shard_01_of_10/local-shard_X_of_10/shard_YYYYY_processed.parquet
# We flatten into a single directory and rename to shard_NNNNN.parquet so
# nanochat's list_parquet_files() picks them up in order.

for i in $(seq 1 "$N"); do
    idx=$(printf "%05d" "$((i - 1))")
    out="$DCLM_DIR/shard_${idx}.parquet"
    if [ -f "$out" ]; then
        continue
    fi
    # Cycle through global shards for variety; each contains thousands of
    # local shards, so we pick one local shard per global.
    gs=$(printf "%02d" $(((i - 1) % 10 + 1)))
    ls_idx=$(printf "%08d" "$((i - 1))")
    url="https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet/resolve/main/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/global-shard_${gs}_of_10/local-shard_0_of_10/shard_${ls_idx}_processed.parquet"
    echo "[$i/$N] $url -> $out"
    wget -q "$url" -O "$out" || { echo "FAILED: $url"; rm -f "$out"; exit 1; }
done

echo "DCLM prep done. $(ls "$DCLM_DIR" | wc -l) shards in $DCLM_DIR"
