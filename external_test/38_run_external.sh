#!/usr/bin/env bash
# Sec. 4.9 external test: retry missing originals, duplicate check, predictions with all fold models (2 GPUs).
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
X="$RES/external"; mkdir -p "$X"
echo "start $(date)" >> "$X/status.txt"
bash "$S/32_retry_orig.sh" > "$X/retry_orig.log" 2>&1; echo "retry done $(date)" >> "$X/status.txt"
$PY "$S/37_dup_check.py" > "$X/dup_check.log" 2>&1; echo "dup check done $(date)" >> "$X/status.txt"
$PY "$S/36_external_predict.py" 0 0 2 > "$X/pred_0.log" 2>&1 &
$PY "$S/36_external_predict.py" 1 1 2 > "$X/pred_1.log" 2>&1 &
wait; echo "ALL DONE $(date)" >> "$X/status.txt"
