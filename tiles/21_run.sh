#!/usr/bin/env bash
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/tiles/logs"
echo "c4c5 start $(date)" >> "$L/status3.txt"
$PY "$S/20_clean_sets.py" > "$L/clean_sets.txt" 2>&1 || { echo "clean_sets FAILED" >> "$L/status3.txt"; exit 1; }
job(){ echo "start $2 f$1 gpu$3 $(date)" >> "$L/status3.txt"; $PY "$S/14_tile_train.py" $1 $2 $3 > "$L/train_$2_f$1.txt" 2>&1; echo "end $2 f$1 $(date)" >> "$L/status3.txt"; }
( for j in "c4 1" "c5 2" "c4 3" "c5 4" "c4 5"; do set -- $j; job $2 $1 0; done ) &
( for j in "c5 1" "c4 2" "c5 3" "c4 4" "c5 5"; do set -- $j; job $2 $1 1; done ) &
wait; echo "ALL DONE $(date)" >> "$L/status3.txt"
