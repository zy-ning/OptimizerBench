#!/usr/bin/env python3
"""fetch_dclm_hf.py — robust DCLM downloader via huggingface_hub + hf-mirror.

The wget approach against huggingface.co gets rate-limited into connection
resets (manifesting as SSL errors). The hf-mirror.com endpoint is reliable, and
hf_hub_download resumes partial files and retries transient failures.

Downloads the first N shards of the DCLM-baseline subset used by the bench,
flattening them into $DCLM_DIR/shard_NNNNN.parquet (the name nanochat's
list_parquet_files expects). Idempotent: skips files already present and >1MB.

Usage: python fetch_dclm_hf.py [N]   (default 170)
"""
import os
import shutil
import sys
import time

# Use the mirror endpoint + fast transfer BEFORE importing huggingface_hub.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import hf_hub_download  # noqa: E402
from huggingface_hub.utils import HfHubHTTPError  # noqa: E402

REPO = "mlfoundations/dclm-baseline-1.0-parquet"
PREFIX = ("filtered/OH_eli5_vs_rw_v2_bigram_200k_train/"
          "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/"
          "processed_data/global-shard_01_of_10")
PER_LS = 71  # files per local-shard (conservative)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 170
cache_root = os.environ.get(
    "NANOCHAT_BENCH_CACHE_ROOT",
    "/mnt/3fs/dots-pretrain/ningzhiyuan/.cache/nanochat_bench",
)
dclm_dir = os.path.join(cache_root, "dclm", "base_data_climbmix")
os.makedirs(dclm_dir, exist_ok=True)
hf_cache = os.path.join(cache_root, "hf_cache")
os.makedirs(hf_cache, exist_ok=True)

print(f"Target: {dclm_dir}  (N={N}, endpoint={os.environ['HF_ENDPOINT']})")

got = 0
for i in range(N):
    out = os.path.join(dclm_dir, f"shard_{i:05d}.parquet")
    if os.path.exists(out) and os.path.getsize(out) > 1_000_000:
        got += 1
        continue
    ls_id = i // PER_LS
    ls_pos = i % PER_LS
    repo_path = f"{PREFIX}/local-shard_{ls_id}_of_10/shard_{ls_pos:08d}_processed.parquet"
    for attempt in range(1, 6):
        try:
            src = hf_hub_download(
                repo_id=REPO, repo_type="dataset", filename=repo_path,
                cache_dir=hf_cache,
            )
            # Materialize a real copy under the bench name (cache is symlinks).
            tmp = out + ".tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, out)
            got += 1
            print(f"[{i+1}/{N}] ls{ls_id}/{ls_pos:08d} -> {os.path.basename(out)} "
                  f"({os.path.getsize(out)//(1024*1024)}MB)")
            break
        except (HfHubHTTPError, OSError, Exception) as e:  # noqa: BLE001
            wait = 5 * attempt
            print(f"[{i+1}/{N}] attempt {attempt} failed: {type(e).__name__}: "
                  f"{str(e)[:120]} — retrying in {wait}s")
            time.sleep(wait)
    else:
        print(f"[{i+1}/{N}] GAVE UP on {repo_path}")

print(f"DONE: {got}/{N} shards present in {dclm_dir}")
