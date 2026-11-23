# Research data archive

This inventory links the manuscript's analyses to the data available in this repository. The experimental files were copied from the saved working outputs of the study. The audit and external test manifests were derived from the saved annotation and prediction files.

## Inputs and audit records

| Files | Contents |
|---|---|
| `taco_annotations.json`, `annotations_unofficial.json` | Exact local TACO annotation snapshots for the official and community-annotated datasets. Keep these versions fixed when reproducing the study. See the [TACO project](https://github.com/pedropro/TACO) for source-image access. |
| `folds/fold_*_{train,val}.json` | Five train/validation partitions, with 227 distinct validation images and 667 cigarette annotations in total. The validation folds contain 45, 46, 46, 43, and 47 images. |
| `audit/background_*.json`, `audit/val_*.json` | Stage 1 includes 4,493 candidates, all rated by rater 1 and 700 also rated by rater 2. Stage 2 includes 667 original boxes and 350 reviewed C5 detections, each rated twice. |
| `audit/derived_annotations.json` | Stage 1 has 56 source-image positive candidates on 41 images before tiling. The 125 boxes in the clean-set summary count appearances in generated tiles. Stage 2 contains the rater decisions and consensus status for each location. |
| `annotations_synthe.json`, `selected_images_annoations.json` | Historical synthetic annotations for the diagnostic size comparison. The filename spelling follows the input expected by `analysis/t2_size.py`. |

## Files behind the reported results

All paths in this table are relative to [`experiment_outputs/`](experiment_outputs/).

| Manuscript results | Files |
|---|---|
| Diagnostic analyses and Fig. 5B–C | `t1d_prior.json`, `t1e_edge_prior.json`, `t3_appearance.json`, `t3b_context.json`, `t4_errors.json`, `t5_tiling.json`, `t6_inject_recovery.json`, `t6_rows.json`, and `pp/` |
| Synthetic-data pilot, Table 3 | `pilot/`, `pilot_pred/`, `pilot_all.json`, and `table3_strict_res.json` |
| Tiled models, audit and three-seed results, Tables 4–9 | `tiles/`, `review/`, `table7_strict_res.json`, and `analysis/c8_seeds_results.json`. Use `CG_tiny_strict` for the manuscript's consensus small-object subset. The `CG_tiny_old` field is a historical result. |
| Learned gate, Fig. 9 | `analysis/gate_curve.json` and the baseline prediction files in `pp/`. The archived curve is from the full-image baseline and the original gate cross-validation procedure. |
| External evaluation, Table 10 | `external/*_fold*.json`, `external/ext_res.json`, `external/ext_summary.json`, `external/dup_check.json`, and `external/test_set_manifest.json`. The fixed test set contains 205 images and 489 eligible boxes. The original upstream snapshot and some raw prediction files retain non-finite coordinates on two empty annotations. Some strict JSON readers require preprocessing these raw files. The manifest records both excluded annotation IDs. |
| RK3588 accuracy and latency, Tables 11–12 | `edge/board/` and `edge/edge_summary.json`. Use `edge/board/parallel_rand_f1_int8.json` for the separate single-image latency benchmark (full 0.213, SAHI 0.755, C2 one core 2.230, and C2 three cores 0.850 s/image). |
| ATORCH D5P power and energy, Table 12 | `edge/power/功耗数据.csv`, `edge/power/power_rand_f1_int8.json`, and `edge/power/power_summary.json`. Clock, thermal, and run logs are in the same folder. |

The ATORCH CSV contains 1,908 parseable samples. Re-running `edge_rk3588/54_power_eval.py` reproduced the saved summary. All four power workloads used the same fold-1 INT8 C2 weights, `rand_f1_int8.rknn`.

| Power workload | Board power (W) | Seconds per image in the power run | Energy (J/image) |
|---|---:|---:|---:|
| Full image, one core | 4.4927 | 0.2042 | 0.9173 |
| 1.0× tiled (SAHI-style), three cores | 6.4611 | 0.7622 | 4.9244 |
| C2 full pipeline, one core | 4.7543 | 2.3249 | 11.0534 |
| C2 full pipeline, three cores | 6.7970 | 0.8483 | 5.7659 |

Mean idle board power was 3.1932 W. The power-run timings and the separate latency benchmark above are distinct measurements.

## Source images and remaining reproduction inputs

The code uses TACO source images, derived crops, model weights and training work directories for image-dependent steps. Obtain the exact checkpoint versions, software environment, background-image manifest and preprocessing configuration used for the runs. The saved predictions let readers recompute many scores without those training artifacts. Rebuilding every figure still requires the licensed images or crops and some original plotting inputs, including the observation/fitting outputs for the spatial plot and the image-selection input for the qualitative figure. Refer to the source-image licensing information when distributing photos and crops. The annotation and result files in this archive do not include image pixels.
