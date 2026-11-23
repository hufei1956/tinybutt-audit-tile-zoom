#!/usr/bin/env bash
# Run board benchmarks over ssh and pull results to $BUTT_RESULTS_DIR/edge. Usage: bash 44_board_run.sh "<model> <fold> <core_mask>" ...
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"
B=${RK_BOARD:-pi@rk3588.local}   # ssh target of the RK3588 board (passwordless ssh key required)
M="${BUTT_WORK_DIR:-$REPO/work}/edge_models"; L="${BUTT_RESULTS_DIR:-$REPO/results}/edge"; mkdir -p "$L/board"
FOLDS="${BUTT_FOLDS_DIR:-${BUTT_WORK_DIR:-$REPO/work}/folds}"
PYB="source ${RK_CONDA:-~/miniconda3}/etc/profile.d/conda.sh && conda activate ${RK_ENV:-RK_Edge_AI} && cd ~/edge_test"
for job in "$@"; do set -- $job; m=$1; f=$2; c=$3; o=out/${m%.rknn}_val_f${f}_c${c}.json
  echo "start $m f$f c$c $(date)" >> "$L/board_status.txt"
  ssh $B "$PYB && python 42_board_bench.py models/$m val_f$f $o $c" >> "$L/board_run.log" 2>&1
  scp -q $B:~/edge_test/$o "$L/board/" && echo "end $m f$f c$c $(date)" >> "$L/board_status.txt"
done
echo "BATCH DONE $(date)" >> "$L/board_status.txt"
