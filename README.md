# Audit, Tile, and Zoom — tiny cigarette-butt detection under ambiguous annotations

Research code and archived data for the manuscript *“Audit, tile, and zoom: Detecting tiny cigarette butts in high-resolution litter images under ambiguous annotations.”*

The study uses the cigarette subset of [TACO](https://github.com/pedropro/TACO) (227 images, 667 butts) with five-fold cross-validation and YOLO11s. It contains:

1. **Diagnostics:** spatial point-pattern tests, scene priors, appearance probes, injection–recovery, and a synthetic-data pilot.
2. **A tile-based training recipe:** native-resolution tiles with random background negatives (C2, the reference model).
3. **A two-stage consensus label audit:** cross-fold mining plus blind double review, used for ambiguity-aware evaluation (CG) and consensus-label training (C8).
4. **A learned tile gate:** budgeted zoom.

## Repository layout

| Folder | Content | Paper |
|---|---|---|
| `data_prep/` | Extract the TACO cigarette subset, make the 5 folds (seed 42), build YOLO datasets | §3.1 |
| `diagnostics/` | `02` scene/edge priors, appearance probe, error anatomy · `03`/`04` controls · `05`–`09` synthetic pilot incl. the full-image **baseline** (`06_pilot_train.py`, condition `real`) · `10` injection–recovery and sliced inference · `11` per-fold predictions of the baseline (+SAHI tiles) · `12` tile embeddings · `evalap.py` | §3.2–3.3, §4.1–4.2 |
| `tiles/` | `tilelib.py` (tiling) · `13` tile datasets · `14` training C1–C5 · `15` hard-negative mining · `19` review crops (stage 1) · `20` cleaned negatives and recovered positives · `22`/`23` confuser class C6/C7 · `26` validation review crops (stage 2) · `27` consensus-label data C8 · `28` generic trainer (any condition, any seed) · `17`/`25` metrics · `*_run.sh` job queues (2 GPUs) | §3.4–3.8, §4.3–4.4, §4.7 |
| `analysis/` | `t1*`, `t2` point-pattern statistics and size statistics · `pp_lib.py`, `pp_analysis.py` post-detection tests · `gate_*.py` learned tile gate · `reeval*.py` consensus protocols (P0, CG = `P1G`, P1, P2) · `33`/`34` seed analysis | §4.1, §4.5–4.8 |
| `figures/` | Figure scripts with historical numbering. See the mapping below. | all |
| `review_tool/` | Stand-alone HTML review pages (one click per decision, keyboard 1/2/3, export JSON) | §3.6 |
| `external_test/` | Download TACO-unofficial images from Flickr originals; check completeness | §4.9 |
| `edge_rk3588/` | ONNX export, RKNN INT8/FP16 conversion, on-board benchmark (full image, SAHI, tile recipe), 3-core parallel throughput, accuracy/latency summary | §3.11, §4.10 |
| `legacy_synthetic_pipeline/` | Original copy-paste/point-process generator evaluated as a negative result (unmodified research code, not needed for the main results) | §4.2, Fig. 5a |
| `data/` | Annotation snapshots, exact fold splits, audit decisions, per-fold predictions, evaluation outputs and RK3588 measurements | Data Availability |

## Setup

```bash
pip install -r requirements.txt
export BUTT_WORK_DIR=/path/to/work          # large files: folds, models, tiles
export TACO_DATA_DIR=/path/to/TACO/data     # official TACO repo data folder
# optional: BUTT_RESULTS_DIR (default ./results), BUTT_FOLDS_DIR (default $BUTT_WORK_DIR/folds)
```

All paths are defined in `config.py`. Shell queues use `$PYTHON` (default `python`) and `$BUTT_RESULTS_DIR`.

## Using the archived results

See [the data inventory](data/README.md) for provenance, files behind Tables 3, 7 and 9–12, and remaining reproduction inputs. To work with the archived predictions without GPU retraining, run these commands from the repository root in Bash:

```bash
export BUTT_RESULTS_DIR="$PWD/results"
mkdir -p "$BUTT_RESULTS_DIR"
cp -R data/experiment_outputs/. "$BUTT_RESULTS_DIR/"
mkdir -p "$BUTT_RESULTS_DIR/valreview" "$BUTT_RESULTS_DIR/review"
cp data/audit/val_items.json data/audit/val_labels.json "$BUTT_RESULTS_DIR/valreview/"
cp data/audit/background_candidates.json "$BUTT_RESULTS_DIR/review/candidates.json"
cp data/audit/background_labels_r1.json "$BUTT_RESULTS_DIR/review/review_labels_r1.json"
cp data/audit/background_labels_r2.json "$BUTT_RESULTS_DIR/review/review_labels_r2.json"
python edge_rk3588/54_power_eval.py "$BUTT_RESULTS_DIR/edge/power"
```

To work with the exact TACO annotation snapshots, put `data/taco_annotations.json` at `$TACO_DATA_DIR/annotations.json` and `data/annotations_unofficial.json` at `$TACO_DATA_DIR/annotations_unofficial.json`. Obtain the corresponding images from their source links before running image-dependent steps.

## Reproducing the main results

1. **Data (`data_prep/`, run inside `$BUTT_FOLDS_DIR`).**
   - `dataset_split.py`: cigarette subset from TACO.
   - `k_fold.py`: 5 folds.
   - `build_ultralytics_kfold.py`: YOLO folders.

   The released `data/folds/fold_k_{train,val}.json` are the exact splits used in the paper; copy them to `$BUTT_FOLDS_DIR/output/` to skip the random split.
2. **Baseline and SAHI.**
   - `diagnostics/06_pilot_train.py <fold> real <gpu>`: full-image YOLO11s at 1280.
   - `diagnostics/11_pp_predict.py`: per-fold predictions incl. 1.0× tiles (SAHI).
3. **Tile recipe.**
   - `tiles/13_tile_data.py <fold>`.
   - `tiles/28_train_any.py <fold> <cond> <seed> <gpu>`, with `cond` ∈ `tile` (C1), `rand` (C2), `c4`, `c5`, `c8`.
   - See `tiles/16_run.sh`, `21_run.sh`, `29_run.sh` and `35_run.sh` for the queues used.
4. **Audit.**
   - Stage 1: `tiles/15_mine.py`, then `19_review_crops.py`, then label in `review_tool/background_review.html`, then `20_clean_sets.py`.
   - Stage 2: `tiles/26_val_review.py`, then label in `review_tool/validation_review.html`.

   To reuse the paper's labels instead of labelling again, copy them into place:
   - `data/audit/val_items.json` and `val_labels.json` → `results/valreview/`.
   - `background_candidates.json` → `results/review/candidates.json`.
   - `background_labels_r1.json` → `results/review/review_labels_r1.json`.
5. **Evaluation.**
   - `tiles/25_analyze_all.py`: P0, strict size bins.
   - `analysis/reeval.py` and `analysis/reeval_p1g.py`: consensus protocols.
   - `analysis/33_eval_c8_seeds.py` and `34_summ_c8_seeds.py`: three-seed tables.

   Run the `analysis/` scripts from inside `analysis/`; some use `exec(open('pp_lib.py'))`.
6. **Figures.** Manuscript Figs. 1–9 correspond to historical scripts `fig1.py`, `fig2.py`, `fig3.py`, `fig7.py`, `fig8.py`, `fig4.py`, `fig9.py`, `fig5.py`, and `fig6.py`, respectively. Running a script requires its licensed source photos or crops and the corresponding numerical inputs. The overview and plateau scripts also need to be reconciled with the final manuscript values before regenerating those figures.

## Released audit data (`data/audit/`)

| File | Content |
|---|---|
| `val_items.json` | 1017 validation locations (667 annotated butts `src=G`, 350 model false positives `src=P`); box in original pixels, fold, file, size at 1280 scale |
| `val_labels.json` | Blind labels of two raters: `{"r1": {id: "y"/"n"/"u"}, "r2": {...}}` — consensus butt = both `y` |
| `background_candidates.json` | 4493 candidate locations mined on butt-free TACO background tiles |
| `background_labels_r1.json`, `background_labels_r2.json` | Rater 1 (all candidates) and Rater 2 (blind subset of 700) |
| `derived_annotations.json` | Source-image boxes for Stage 1 positives and consensus decisions for all Stage 2 candidate locations |
| `folds/fold_k_{train,val}.json` | COCO-format five-fold split of the TACO cigarette subset |

Licensed under CC BY 4.0 (see `data/LICENSE`). Annotations derive from TACO (CC BY 4.0); please also cite TACO when using them.

## Citation

[[BibTeX after acceptance]]

## License

- **Code:** MIT License, see [`LICENSE`](LICENSE).
- **Study data:** See [`data/LICENSE`](data/LICENSE) for the CC BY 4.0 notice for study-authored annotations, fold assignments and experimental outputs. The copied TACO annotation snapshots retain their source terms and attribution. Cite both this work and TACO (Proença & Simões, 2020) when using the derived annotations.
