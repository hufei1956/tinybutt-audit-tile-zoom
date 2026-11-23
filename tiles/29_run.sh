#!/usr/bin/env bash
# C8 (ambiguity-aware labels) then extra seeds (1,2) for C2 rand, C8, C1 tile. Two GPUs, simple shared queue.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
L="$RES/tiles/logs"
echo "c8 start $(date)" >> "$L/status5.txt"
for f in 1 2 3 4 5; do $PY "$S/27_c8_data.py" $f > "$L/c8_data_f$f.txt" 2>&1 & done; wait
grep -L "fold" "$L"/c8_data_f*.txt && echo "c8 data check above" >> "$L/status5.txt"
echo "c8 data done $(date)" >> "$L/status5.txt"
Q="$L/queue5.txt"; : > "$Q"
for f in 1 2 3 4 5; do echo "$f c8 0" >> "$Q"; done
for s in 1 2; do for c in rand c8 tile; do for f in 1 2 3 4 5; do echo "$f $c $s" >> "$Q"; done; done; done
worker(){ dev=$1; while true; do
  line=$(flock "$Q" -c "head -n1 '$Q'; sed -i '1d' '$Q'"); [ -z "$line" ] && break
  set -- $line; echo "start $2 s$3 f$1 gpu$dev $(date)" >> "$L/status5.txt"
  $PY "$S/28_train_any.py" $1 $2 $3 $dev > "$L/train_$2_s$3_f$1.txt" 2>&1; echo "end $2 s$3 f$1 $(date)" >> "$L/status5.txt"; done; }
worker 0 & worker 1 & wait
echo "ALL DONE $(date)" >> "$L/status5.txt"
