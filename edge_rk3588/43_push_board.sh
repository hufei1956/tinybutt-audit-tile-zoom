#!/usr/bin/env bash
# Copy validation images (5 folds), board script and converted models to the RK3588.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"
B=${RK_BOARD:-pi@rk3588.local}   # ssh target of the RK3588 board (passwordless ssh key required)
M="${BUTT_WORK_DIR:-$REPO/work}/edge_models"; L="${BUTT_RESULTS_DIR:-$REPO/results}/edge"; mkdir -p "$L/board"
FOLDS="${BUTT_FOLDS_DIR:-${BUTT_WORK_DIR:-$REPO/work}/folds}"
PYB="source ${RK_CONDA:-~/miniconda3}/etc/profile.d/conda.sh && conda activate ${RK_ENV:-RK_Edge_AI} && cd ~/edge_test"
ssh $B 'mkdir -p ~/edge_test/models ~/edge_test/out; for f in 1 2 3 4 5; do mkdir -p ~/edge_test/val_f$f; done'
for f in 1 2 3 4 5; do scp -q "$FOLDS"/datasets/cigarette/fold_$f/images/val/*.jpg $B:~/edge_test/val_f$f/; done
scp -q "$S/42_board_bench.py" $B:~/edge_test/
scp -q "$M"/*.rknn $B:~/edge_test/models/ 2>/dev/null
ssh $B 'for f in 1 2 3 4 5; do echo f$f $(ls ~/edge_test/val_f$f | wc -l); done; ls ~/edge_test/models'
