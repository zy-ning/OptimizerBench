#!/usr/bin/env bash
# dclm_guard.sh — idempotent watchdog for the DCLM resumable sweep.
# If the sweep is already running, or all DCLM jobs are complete, do nothing.
# Otherwise (re)launch run_dclm_resumable.sh in the background. Safe to call
# repeatedly (e.g. from cron) — used for hands-off auto-resume after node
# migrations wipe /root and kill the training procs.

set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS_DIR="$REPO_ROOT/bench_results/nanochat"
FRESH_SECS=300   # a log touched within this window == training is live

# All jobs complete?
incomplete=0
newest_mtime=0
for j in "mousse 0.01" "baseline 0.02" "muonsphere_lite 0.0025"; do
    set -- $j; o=$1; l=$2
    f="$RESULTS_DIR/bench_${o}_dclm_lr${l}.log"
    if [ ! -f "$f" ] || ! grep -q "Bench complete" "$f"; then
        incomplete=1
    fi
    if [ -f "$f" ]; then
        m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
        [ "$m" -gt "$newest_mtime" ] && newest_mtime=$m
    fi
done
if [ "$incomplete" = "0" ]; then
    echo "guard: all DCLM jobs complete — nothing to do"
    exit 0
fi

# Liveness via log freshness (robust vs zombie procs / pgrep self-match):
# if any DCLM log was written within FRESH_SECS, training is actively running.
now=$(date +%s)
if [ "$newest_mtime" -gt 0 ] && [ "$((now - newest_mtime))" -lt "$FRESH_SECS" ]; then
    echo "guard: DCLM log fresh ($((now - newest_mtime))s ago) — sweep active, nothing to do"
    exit 0
fi
# Belt-and-suspenders: also bail if the driver script itself is alive.
if pgrep -f "run_dclm_resumable.sh" >/dev/null 2>&1; then
    echo "guard: driver process alive — nothing to do"
    exit 0
fi

echo "guard: DCLM sweep not running and incomplete — relaunching"
cd "$REPO_ROOT"
nohup bash "$REPO_ROOT/bench/nanochat/run_dclm_resumable.sh" \
    > "$RESULTS_DIR/_sweep_v2_dclm.log" 2>&1 &
echo "guard: relaunched run_dclm_resumable.sh PID $!"
