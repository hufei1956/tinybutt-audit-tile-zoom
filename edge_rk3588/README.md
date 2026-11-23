# Embedded deployment on the Rockchip RK3588 NPU (Section 3.11, Section 4.10, Tables 11–12)

Tested with: NanoPC-T6 LTS (RK3588, 16 GB, Ubuntu 20.04, kernel 6.1), RKNPU driver 0.9.8, librknnrt 2.3.0,
rknn-toolkit-lite2 2.3.0 (Python 3.8) on the board; rknn-toolkit2 2.3.0 (Python 3.10, `onnx==1.16.1`, `setuptools<70`) on the PC.

| Step | Where | Script |
|---|---|---|
| Export the fold models (baseline `real_f*`, C2 seed 0 `rand_f*`) to ONNX, 1280 × 1280, opset 12 | PC, Ultralytics env | `40_export_onnx.py` |
| Convert to RKNN; graph cut at the six head convolutions; INT8 (w8a8) with 100 training tiles of the fold, or FP16 | PC, rknn-toolkit2 env | `41_convert_rknn.py <tag> <fold> [fp16]` |
| Copy validation images, script and models to the board | PC → board (ssh) | `43_push_board.sh`, `45_push_script.sh` |
| Full image + 1.0× + 0.5× tiles on the NPU, DFL decoding and NMS on the CPU; predictions + per-stage timing | board | `42_board_bench.py model.rknn images_dir out.json [core_mask]` |
| Run all board jobs (5 folds × 2 models, core masks, FP16) | PC (ssh) | `46_edge_all.sh` → `44_board_run.sh` |
| Throughput with one runtime context per NPU core (3 threads) | board | `47_board_parallel.py`, launched by `48_run_parallel.sh` |
| Accuracy (P0, same metric code as the external test) and latency summary | PC | `49_eval_edge.py` |
| Power: fixed-length idle/workload phases with timestamps (board headless, external 1 Hz DC meter) | board, launched from PC | `52_board_power.py`, `53_run_power.sh` |
| Mean power and energy per image per pipeline | PC | `54_power_eval.py <power_folder>` |

Set `RK_BOARD=user@host` (passwordless ssh key), and optionally `RK_ENV` (conda env on the board, default `RK_Edge_AI`) and `RK_CONDA`.
`val_sizes.json` holds the annotated width/height of every validation image; `42_board_bench.py` uses it to undo EXIF rotation when the board's OpenCV build reads an image in the other orientation.

## Archived measurements

The [power archive](../data/experiment_outputs/edge/power) contains the original ATORCH D5P CSV, the board's phase timestamps and image counts, clock and thermal records, and the derived summary. The log records one INT8 model, `rand_f1_int8.rknn`, for all workload phases. The phases vary the tiling and the number of cores. Table 11 accuracy uses the separately evaluated detector weights documented above.

From the repository root, run `python edge_rk3588/54_power_eval.py results/edge/power` after copying the data into `results/` as described in the [repository README](../README.md). The script uses UTC+08:00, subtracts a 0.35-second board clock offset, and trims five seconds at each end of a workload phase. Energy per image is the product of the mean phase power and mean phase seconds per image, averaged separately across the two repeats. See [the data inventory](../data/README.md) for the verified values.
