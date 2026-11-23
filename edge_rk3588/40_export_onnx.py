"""Export fold models to ONNX (1280x1280, opset 12) for RKNN conversion. Run in the ultralytics_yolo env.
Models: full-image baseline (real_f1..5) and the headline tile model C2 seed 0 (rand_f1..5)."""
import os, sys, shutil
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tiles')); from tilelib import *  # paths: config.py
from ultralytics import YOLO
OD = f'{TS}/edge_models'; os.makedirs(OD, exist_ok=True)
models = [(f'real_f{f}', f'{TS}/step1_pilot/runs/real_f{f}/weights/best.pt') for f in range(1, 6)] + \
         [(f'rand_f{f}', f'{R2}/runs/rand_f{f}/weights/best.pt') for f in range(1, 6)]
for tag, w in models:
    out = f'{OD}/{tag}.onnx'
    if os.path.exists(out): print('exists', out); continue
    p = YOLO(w).export(format='onnx', imgsz=1280, opset=12, simplify=True, dynamic=False, batch=1)
    shutil.move(p, out); print('exported', out, flush=True)
