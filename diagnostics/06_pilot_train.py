"""Train YOLO11s on real train fold (+ optional synthetic condition) and evaluate on the real val fold.
Usage: python 06_pilot_train.py FOLD COND DEVICE   (COND in real, rand, calib, calibR)"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, json, glob
sys.path.insert(0,os.path.join(REPO,'diagnostics')); from evalap import evaluate
SO=f'{FOLDS_DIR}'; TS=f'{WORK_DIR}'; ROOT=f'{TS}/step1_pilot'
fold,cond,dev=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
OUTJ=f'{RESULTS_DIR}/pilot/{cond}_fold{fold}.json'; os.makedirs(os.path.dirname(OUTJ),exist_ok=True)
if os.path.exists(OUTJ): print('exists',OUTJ); sys.exit()
d=f'{ROOT}/runs_cfg/{cond}_f{fold}'; os.makedirs(d,exist_ok=True)
train=sorted(glob.glob(f'{SO}/datasets/cigarette/fold_{fold}/images/train/*.jpg'))
if cond!='real': train+=sorted(glob.glob(f'{ROOT}/synth/{cond}/fold_{fold}/images/*.jpg'))
open(f'{d}/train.txt','w').write('\n'.join(train)+'\n')
open(f'{d}/data.yaml','w').write(f"path: {d}\ntrain: {d}/train.txt\nval: {SO}/datasets/cigarette/fold_{fold}/images/val\nnc: 1\nnames: ['cigarette_butt']\n")
from ultralytics import YOLO
m=YOLO(f'{TS}/yolo11s.pt')
m.train(data=f'{d}/data.yaml',epochs=100,imgsz=1280,batch=16,device=dev,workers=8,cache='ram',project=f'{ROOT}/runs',name=f'{cond}_f{fold}',
        exist_ok=True,seed=0,deterministic=False,mosaic=1.0,close_mosaic=10,scale=0.5,optimizer='SGD',cos_lr=True,plots=False,verbose=False)
w=f'{ROOT}/runs/{cond}_f{fold}/weights/best.pt'
res={'fold':fold,'cond':cond,'n_train_images':len(train),'eval':evaluate(w,fold,device=dev)}
json.dump(res,open(OUTJ,'w'),indent=1); print(json.dumps(res))
