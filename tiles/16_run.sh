#!/usr/bin/env bash
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/tiles/logs"; mkdir -p "$L"
echo "start $(date)" >> "$L/status.txt"
for f in 1 2 3 4 5; do $PY "$S/13_tile_data.py" $f > "$L/data_f$f.txt" 2>&1 & done; wait
echo "data done $(date)" >> "$L/status.txt"
job(){ echo "start $2 f$1 gpu$3 $(date)" >> "$L/status.txt"; $PY "$S/14_tile_train.py" $1 $2 $3 > "$L/train_$2_f$1.txt" 2>&1; echo "end $2 f$1 $(date)" >> "$L/status.txt"; }
mine(){ echo "mine f$1 gpu$2 $(date)" >> "$L/status.txt"; $PY "$S/15_mine.py" $1 $2 > "$L/mine_f$1.txt" 2>&1; }
# GPU0: tile models then mining+hard for odd folds; GPU1: random-neg models then hard for even folds
( for f in 1 2 3 4 5; do job $f tile 0; done; for f in 1 3 5; do mine $f 0; job $f hard 0; done ) &
( for f in 1 2 3 4 5; do job $f rand 1; done; for f in 2 4; do until [ -f "$RES/tiles/tile_fold$f.json" ]; do sleep 60; done; mine $f 1; job $f hard 1; done ) &
wait
echo "ALL DONE $(date)" >> "$L/status.txt"
