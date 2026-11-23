"""Tile appearance embeddings for the learned gate (feature set B).
For every image of every fold (same tile order as out/pp/fold{f}.json) embed each 1.0x tile resized to 320 and 640
with the COCO-pretrained YOLO11s (never trained on our data -> no leakage). Output out/pp/tile_emb.npz"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, cv2, collections
from ultralytics import YOLO
SO=f'{FOLDS_DIR}'; TS=f'{WORK_DIR}'; PP=f'{RESULTS_DIR}/pp'
m=YOLO(f'{TS}/yolo11s.pt'); out={}
for f in range(1,6):
    recs=json.load(open(f'{PP}/fold{f}.json')); gt=json.load(open(f'{PP}/fold_{f}_val.json')); ims={i['id']:i for i in gt['images']}
    for r in recs:
        info=ims[r['id']]; p=f"{SO}/datasets/cigarette/fold_{f}/images/val/{info['file_name']}"
        img=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if img.shape[:2]!=(r['H'],r['W']):
            im2=cv2.imread(p); img=im2 if im2 is not None and im2.shape[:2]==(r['H'],r['W']) else cv2.resize(img,(r['W'],r['H']))
        crops=[img[t['tile'][1]:t['tile'][3],t['tile'][0]:t['tile'][2]] for t in r['tiles']]
        for sz in (320,640):
            small=[cv2.resize(c,(sz,sz),interpolation=cv2.INTER_AREA) for c in crops]
            e=m.embed(small,imgsz=sz,verbose=False,device=f%2)
            out[f'f{f}_i{r["id"]}_s{sz}']=np.stack([t.float().cpu().numpy().ravel() for t in e])
    print('fold',f,flush=True)
np.savez_compressed(f'{PP}/tile_emb.npz',**out); print('EMB DONE')
