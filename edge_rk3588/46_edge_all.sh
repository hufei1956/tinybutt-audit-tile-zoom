#!/usr/bin/env bash
# Wait for the last conversions, push models + script, then run all board jobs.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"
B=${RK_BOARD:-pi@rk3588.local}   # ssh target of the RK3588 board (passwordless ssh key required)
M="${BUTT_WORK_DIR:-$REPO/work}/edge_models"; L="${BUTT_RESULTS_DIR:-$REPO/results}/edge"; mkdir -p "$L/board"
FOLDS="${BUTT_FOLDS_DIR:-${BUTT_WORK_DIR:-$REPO/work}/folds}"
PYB="source ${RK_CONDA:-~/miniconda3}/etc/profile.d/conda.sh && conda activate ${RK_ENV:-RK_Edge_AI} && cd ~/edge_test"
until [ -f "$M"/real_f5_int8.rknn ] && [ -f "$M"/rand_f1_int8.rknn ]; do sleep 30; done
bash "$S/45_push_script.sh"
J=(); for f in 1 2 3 4 5; do J+=("real_f${f}_int8.rknn $f 0" "rand_f${f}_int8.rknn $f 0"); done
J+=("rand_f1_int8.rknn 1 1" "rand_f1_int8.rknn 1 7" "rand_f1_fp16.rknn 1 0")
bash "$S/44_board_run.sh" "${J[@]}"
