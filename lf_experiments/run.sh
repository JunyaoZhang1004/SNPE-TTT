#!/bin/bash
set -euo pipefail
LF_WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
LF_PYTHON="${LF_PYTHON:-python}"
mkdir -p "$LF_WORKSPACE/outputs/lf-launch-logs"
LF_LOG="$LF_WORKSPACE/outputs/lf-launch-logs/$(date '+%Y%m%d-%H%M%S')-$$.log"
cd "$LF_WORKSPACE"
# Keep a Mac awake during long runs when caffeinate is available.
KEEP_AWAKE=""; command -v caffeinate >/dev/null 2>&1 && KEEP_AWAKE="caffeinate -i"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$LF_WORKSPACE/outputs/lf-launch-logs/matplotlib-cache"
mkdir -p "$MPLCONFIGDIR"
echo "Log: $LF_LOG"
# caffeinate remains active until Python exits. pipefail preserves Python failure.
$KEEP_AWAKE "$LF_PYTHON" -u -m lf_experiments.run "$@" 2>&1 | tee "$LF_LOG"
