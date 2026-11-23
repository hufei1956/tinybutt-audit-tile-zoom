#!/usr/bin/env bash
# Extra seeds (1,2) for C4 and C5 (20 runs), two GPUs, shared queue.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/tiles/logs"
Q="$L/queue6.txt"; : > "$Q"; echo "start $(date)" >> "$L/status6.txt"
for s in 1 2; do for c in c4 c5; do for f in 1 2 3 4 5; do echo "$f $c $s" >> "$Q"; done; done; done
worker(){ dev=$1; while true; do
  line=$(flock "$Q" -c "head -n1 '$Q'; sed -i '1d' '$Q'"); [ -z "$line" ] && break
  set -- $line; echo "start $2 s$3 f$1 gpu$dev $(date)" >> "$L/status6.txt"
  $PY "$S/28_train_any.py" $1 $2 $3 $dev > "$L/train_$2_s$3_f$1.txt" 2>&1; echo "end $2 s$3 f$1 $(date)" >> "$L/status6.txt"; done; }
worker 0 & worker 1 & wait
echo "ALL DONE $(date)" >> "$L/status6.txt"
