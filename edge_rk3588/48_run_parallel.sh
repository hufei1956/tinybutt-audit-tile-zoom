#!/usr/bin/env bash
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"
B=${RK_BOARD:-pi@rk3588.local}   # ssh target of the RK3588 board (passwordless ssh key required)
M="${BUTT_WORK_DIR:-$REPO/work}/edge_models"; L="${BUTT_RESULTS_DIR:-$REPO/results}/edge"; mkdir -p "$L/board"
FOLDS="${BUTT_FOLDS_DIR:-${BUTT_WORK_DIR:-$REPO/work}/folds}"
PYB="source ${RK_CONDA:-~/miniconda3}/etc/profile.d/conda.sh && conda activate ${RK_ENV:-RK_Edge_AI} && cd ~/edge_test"
scp -q "$S/47_board_parallel.py" $B:~/edge_test/
ssh $B "$PYB && python 47_board_parallel.py models/rand_f1_int8.rknn val_f1 out/parallel_rand_f1_int8.json" >> "$L/board_run.log" 2>&1
scp -q $B:~/edge_test/out/parallel_rand_f1_int8.json "$L/board/" && echo "PARALLEL DONE $(date)" >> "$L/board_status.txt"
