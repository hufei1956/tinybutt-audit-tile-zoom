#!/usr/bin/env bash
# Generates synthetic sets for 5 folds, then trains 20 runs split across 2 GPUs.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/pilot_logs"; mkdir -p "$L"
N=${N:-1000}
echo skip-gen
echo "gen done $(date)" >> "$L/status.txt"
q0="real:1 rand:1 calib:1 calibR:1 real:3 rand:3 calib:3 calibR:3 real:5 rand:5"
q1="real:2 rand:2 calib:2 calibR:2 real:4 rand:4 calib:4 calibR:4 calib:5 calibR:5"
run(){ dev=$1; shift; for job in "$@"; do c=${job%%:*}; f=${job##*:}; echo "start $c f$f gpu$dev $(date)" >> "$L/status.txt"
  $PY "$S/06_pilot_train.py" $f $c $dev > "$L/train_${c}_f$f.txt" 2>&1; echo "end $c f$f $(date)" >> "$L/status.txt"; done; }
run 0 $q0 & run 1 $q1 & wait
echo "ALL DONE $(date)" >> "$L/status.txt"
