#!/usr/bin/env bash
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/tiles/logs"
echo "confuser start $(date)" >> "$L/status4.txt"
$PY "$S/22_confuser_data.py" > "$L/confuser_data.txt" 2>&1 || { echo "confuser data FAILED" >> "$L/status4.txt"; exit 1; }
echo "data done $(date)" >> "$L/status4.txt"
job(){ echo "start $2 f$1 gpu$3 $(date)" >> "$L/status4.txt"; $PY "$S/23_confuser_train.py" $1 $2 $3 > "$L/train_$2_f$1.txt" 2>&1; echo "end $2 f$1 $(date)" >> "$L/status4.txt"; }
( for j in "conf6 1" "conf7 2" "conf6 3" "conf7 4" "conf6 5"; do set -- $j; job $2 $1 0; done ) &
( for j in "conf7 1" "conf6 2" "conf7 3" "conf6 4" "conf7 5"; do set -- $j; job $2 $1 1; done ) &
wait; echo "ALL DONE $(date)" >> "$L/status4.txt"
