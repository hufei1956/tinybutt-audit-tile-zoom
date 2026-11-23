"""Point-process tests - prediction dump (GPU, inference only, existing pilot real-only fold models).
For every val image of each fold saves: GT (orig px), full-image preds @1280 with standard NMS (iou .6) and
near-no-NMS (iou .95, max_det 1000), and per-tile preds at 1.0x native (1280 tiles, 20% overlap).
Also copies fold train/val GT jsons. Output: out/pp/fold{f}.json"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, json, collections, numpy as np, cv2, shutil
from ultralytics import YOLO
SO=f'{FOLDS_DIR}'; ROOT=f'{WORK_DIR}/step1_pilot'; OUT=f'{RESULTS_DIR}/pp'
def read_val(f,info):
    p=f"{SO}/datasets/cigarette/fold_{f}/images/val/{info['file_name']}"
    im=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is not None and im.shape[:2]!=(info['height'],info['width']):
        im2=cv2.imread(p); im=im2 if im2 is not None and im2.shape[:2]==(info['height'],info['width']) else cv2.resize(im,(info['width'],info['height']))
    return im
def tiles_of(W,H,tile=1280,ov=0.2):
    st=int(tile*(1-ov)); ys=list(range(0,max(1,H-tile)+1,st)); xs=list(range(0,max(1,W-tile)+1,st))
    if ys[-1]+tile<H: ys.append(H-tile)
    if xs[-1]+tile<W: xs.append(W-tile)
    return [(max(0,x),max(0,y),min(W,max(0,x)+tile),min(H,max(0,y)+tile)) for y in ys for x in xs]
def P(r):
    return [[*map(lambda v: round(float(v),1),b),round(float(c),4)] for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())]
for f in range(1,6):
    shutil.copy(f'{SO}/output/fold_{f}_train.json',f'{OUT}/fold_{f}_train.json'); shutil.copy(f'{SO}/output/fold_{f}_val.json',f'{OUT}/fold_{f}_val.json')
    m=YOLO(f'{ROOT}/runs/real_f{f}/weights/best.pt'); dev=(f+1)%2
    gt=json.load(open(f'{SO}/output/fold_{f}_val.json')); by=collections.defaultdict(list)
    for a in gt['annotations']: by[a['image_id']].append(a)
    recs=[]
    for info in gt['images']:
        img=read_val(f,info); H,W=img.shape[:2]
        r_std=m.predict(img,imgsz=1280,conf=0.001,iou=0.6,max_det=300,verbose=False,device=dev)[0]
        r_no=m.predict(img,imgsz=1280,conf=0.001,iou=0.95,max_det=1000,verbose=False,device=dev)[0]
        T=tiles_of(W,H); crops=[img[y0:y1,x0:x1] for x0,y0,x1,y1 in T]; tp=[]
        for i in range(0,len(crops),8):
            for t,r in zip(T[i:i+8],m.predict(crops[i:i+8],imgsz=1280,conf=0.01,iou=0.6,max_det=300,verbose=False,device=dev)):
                b=[[x[0]+t[0],x[1]+t[1],x[2]+t[0],x[3]+t[1],x[4]] for x in P(r)]; tp.append({'tile':list(t),'pred':b})
        recs.append({'id':info['id'],'W':W,'H':H,'gt':[a['bbox'] for a in by[info['id']]],'std':P(r_std),'nonms':P(r_no),'tiles':tp})
    json.dump(recs,open(f'{OUT}/fold{f}.json','w')); print('fold',f,'images',len(recs),flush=True)
print('PRED DONE')
