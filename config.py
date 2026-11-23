"""Central path configuration. Every script imports this file (it is found by walking up from the script).
Override any location with an environment variable; defaults keep everything inside the repository."""
import os

REPO = os.path.dirname(os.path.abspath(__file__))
_env = lambda k, d: os.path.abspath(os.path.expanduser(os.environ.get(k, d)))

# Large working data (not in git): five-fold YOLO datasets, trained models, generated tiles.
WORK_DIR = _env('BUTT_WORK_DIR', os.path.join(REPO, 'work'))
# Five-fold split of the TACO cigarette subset (COCO jsons in <FOLDS_DIR>/output, YOLO folders in
# <FOLDS_DIR>/datasets/cigarette/fold_k), produced by data_prep/.
FOLDS_DIR = _env('BUTT_FOLDS_DIR', os.path.join(WORK_DIR, 'folds'))
# Official TACO repository data folder (annotations.json, annotations_unofficial.json, batch_*/, unofficial/).
TACO_DATA_DIR = _env('TACO_DATA_DIR', os.path.join(WORK_DIR, 'TACO', 'data'))
# Small JSON results written by the scripts (predictions per fold, review crops, metrics).
RESULTS_DIR = _env('BUTT_RESULTS_DIR', os.path.join(REPO, 'results'))
ANALYSIS_DIR = os.path.join(RESULTS_DIR, 'analysis')
FIG_OUT_DIR = os.path.join(RESULTS_DIR, 'figures')
FIG_SRC_DIR = _env('BUTT_FIG_SRC_DIR', os.path.join(RESULTS_DIR, 'fig_src'))  # example images used in Figs. 2, 3, 6
# Released data of this paper (folds, audit labels) and extra inputs (e.g. taco_annotations.json).
DATA_DIR = _env('BUTT_DATA_DIR', os.path.join(REPO, 'data'))

for _d in [RESULTS_DIR, ANALYSIS_DIR, FIG_OUT_DIR] + [os.path.join(RESULTS_DIR, s) for s in
           ('tiles', 'tiles/logs', 'pp', 'pilot', 'pilot_logs', 'review', 'valreview')]:
    os.makedirs(_d, exist_ok=True)
