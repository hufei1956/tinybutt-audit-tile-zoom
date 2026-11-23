import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, os, glob, collections, numpy as np, cv2
SO=f'{FOLDS_DIR}'; TS=f'{WORK_DIR}'; R2=f'{TS}/step2_tiles'
OUTE=f'{RESULTS_DIR}/tiles'
SCALES=(1.0,0.5); TILE=1280; OV=0.2
def tiles_of(W,H,tile=TILE,ov=OV):
    st=int(tile*(1-ov)); ys=list(range(0,max(1,H-tile)+1,st)); xs=list(range(0,max(1,W-tile)+1,st))
    if ys[-1]+tile<H: ys.append(H-tile)
    if xs[-1]+tile<W: xs.append(W-tile)
    return [(max(0,x),max(0,y),min(W,max(0,x)+tile),min(H,max(0,y)+tile)) for y in ys for x in xs]
def read_img(p,W=None,H=None):
    im=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if W is not None and im is not None and im.shape[:2]!=(H,W):
        im2=cv2.imread(p); im=im2 if im2 is not None and im2.shape[:2]==(H,W) else cv2.resize(im,(W,H))
    return im
def scaled(im,s):
    return im if s==1.0 else cv2.resize(im,(round(im.shape[1]*s),round(im.shape[0]*s)),interpolation=cv2.INTER_AREA)
def fold_gt(f,split):
    d=json.load(open(f'{SO}/output/fold_{f}_{split}.json')); by=collections.defaultdict(list)
    for a in d['annotations']: by[a['image_id']].append(a['bbox'])
    return d['images'],by
