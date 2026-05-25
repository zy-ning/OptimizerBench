#!/usr/bin/env bash
# restore_optim.sh — restore the original nanochat/optim.py from .orig backup.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NANOCHAT_DIR="$REPO_ROOT/repos/nanochat/nanochat"
DST_OPTIM="$NANOCHAT_DIR/optim.py"
DST_COMMON="$NANOCHAT_DIR/optim_common.py"

if [ ! -f "$DST_OPTIM.orig" ]; then
    echo "No backup at $DST_OPTIM.orig — nothing to restore"
    exit 0
fi
cp "$DST_OPTIM.orig" "$DST_OPTIM"
echo "Restored $DST_OPTIM"
[ -f "$DST_COMMON" ] && rm "$DST_COMMON" && echo "Removed $DST_COMMON"
