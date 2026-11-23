#!/usr/bin/env bash
# waits for the pilot queue, then generates + trains condition calibS (scene-matched backgrounds) on 5 folds
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/pilot_logs"
for f in 1 2 3 4 5; do $PY "$S/05_pilot_gen.py" $f 1000 calibS > "$L/gen_calibS_f$f.txt" 2>&1 & done; wait
until grep -q "ALL DONE" "$L/status.txt"; do sleep 60; done
run(){ dev=$1; shift; for f in "$@"; do echo "start calibS f$f gpu$dev $(date)" >> "$L/status2.txt"; $PY "$S/06_pilot_train.py" $f calibS $dev > "$L/train_calibS_f$f.txt" 2>&1; echo "end calibS f$f $(date)" >> "$L/status2.txt"; done; }
run 0 1 3 5 & run 1 2 4 & wait
echo "ALL DONE $(date)" >> "$L/status2.txt"
