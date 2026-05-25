#!/usr/bin/env bash
# install_optim.sh — copy a bench optim variant into nanochat package
#
# Usage:
#     bash bench/nanochat/install_optim.sh <variant>
#
# where <variant> is one of:
#     baseline | polar_express | rmnp | muonsphere_lite | sso_full | mousse
#
# This:
#   1. Backs up nanochat/optim.py -> nanochat/optim.py.orig (idempotent).
#   2. Copies bench/nanochat/optim_common.py -> nanochat/optim_common.py.
#   3. Copies bench/nanochat/optim_<variant>.py -> nanochat/optim.py.
#
# The bench module's MuonAdamW/DistMuonAdamW classes are now picked up
# by nanochat/gpt.py's `from nanochat.optim import MuonAdamW, ...`.

set -euo pipefail

VARIANT="${1:-}"
if [ -z "$VARIANT" ]; then
    echo "Usage: $0 <variant>"
    echo "Variants: baseline polar_express rmnp muonsphere_lite sso_full mousse"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/bench/nanochat"
NANOCHAT_DIR="$REPO_ROOT/repos/nanochat/nanochat"

SRC_VARIANT="$BENCH_DIR/optim_${VARIANT}.py"
SRC_COMMON="$BENCH_DIR/optim_common.py"
DST_OPTIM="$NANOCHAT_DIR/optim.py"
DST_COMMON="$NANOCHAT_DIR/optim_common.py"

if [ ! -f "$SRC_VARIANT" ]; then
    echo "Error: unknown variant '$VARIANT' (no file $SRC_VARIANT)"
    exit 1
fi
if [ ! -d "$NANOCHAT_DIR" ]; then
    echo "Error: nanochat repo not found at $NANOCHAT_DIR"
    exit 1
fi

# 1. Back up the original optim.py once.
if [ ! -f "$DST_OPTIM.orig" ]; then
    cp "$DST_OPTIM" "$DST_OPTIM.orig"
    echo "Backed up $DST_OPTIM -> $DST_OPTIM.orig"
fi

# 2. Install optim_common.py.
cp "$SRC_COMMON" "$DST_COMMON"
echo "Installed $DST_COMMON"

# 3. Install the variant as optim.py.
cp "$SRC_VARIANT" "$DST_OPTIM"
echo "Installed $DST_OPTIM (variant: $VARIANT)"
