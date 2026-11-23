#!/usr/bin/env bash
# Power test on the RK3588: pushes 52, records clock offset board-PC and NPU/thermal state, runs the phases, pulls the log.
# Log the DC input power with an external meter (1 Hz, PC clock) during the run; analyse with 54_power_eval.py.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"
B=${RK_BOARD:-pi@rk3588.local}; L="${BUTT_RESULTS_DIR:-$REPO/results}/edge"; mkdir -p "$L/power"
PYB="source ${RK_CONDA:-~/miniconda3}/etc/profile.d/conda.sh && conda activate ${RK_ENV:-RK_Edge_AI} && cd ~/edge_test"
scp -q "$S/52_board_power.py" "$S/42_board_bench.py" "$S/val_sizes.json" $B:~/edge_test/
{ for i in 1 2 3; do a=$(date +%s.%N); b=$(ssh $B 'date +%s.%N'); c=$(date +%s.%N); echo "pc_before $a board $b pc_after $c"; done
  ssh $B 'echo kernel $(uname -r); for d in /sys/class/devfreq/*npu*; do echo $d gov $(cat $d/governor) cur $(cat $d/cur_freq) avail $(cat $d/available_frequencies); done; for z in /sys/class/thermal/thermal_zone*; do echo $(cat $z/type) $(cat $z/temp); done'
} > "$L/power/clock_and_state_before.txt" 2>&1
echo "POWER START $(date '+%F %T')" >> "$L/board_status.txt"
ssh $B "$PYB && python 52_board_power.py models/rand_f1_int8.rknn val_f1 out/power_rand_f1_int8.json 120 60 2" > "$L/power/power_run.log" 2>&1
ssh $B 'for z in /sys/class/thermal/thermal_zone*; do echo $(cat $z/type) $(cat $z/temp); done' > "$L/power/thermal_after.txt" 2>&1
scp -q $B:~/edge_test/out/power_rand_f1_int8.json "$L/power/" && echo "POWER DONE $(date '+%F %T')" >> "$L/board_status.txt"
