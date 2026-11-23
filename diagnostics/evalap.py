"""Shared evaluator: AP50 (VOC all-point) overall and by GT size bin at training scale (sqrt-area px, long side=1280).
COCO-style area-range rule: unmatched detections outside the bin are ignored."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, math, collections, numpy as np
SO=f'{FOLDS_DIR}'
def _iou(b,G):
    ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
    return I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)
def evaluate(weights, fold, device=0, imgsz=1280):
    from ultralytics import YOLO
    gt=json.load(open(f'{SO}/output/fold_{fold}_val.json')); model=YOLO(weights)
    gims={i['id']:i for i in gt['images']}; gby=collections.defaultdict(list)
    for a in gt['annotations']: gby[a['image_id']].append(a)
    dets=[]; gts={}
    for gid,info in gims.items():
        p=f"{SO}/datasets/cigarette/fold_{fold}/images/val/{info['file_name']}"
        r=model.predict(p,imgsz=imgsz,conf=0.001,iou=0.6,max_det=300,verbose=False,device=device)[0]
        s=1280/max(info['width'],info['height'])
        G=np.array([a['bbox'] for a in gby[gid]],float).reshape(-1,4); G[:,2:]+=G[:,:2]; gts[gid]=(G,s)
        for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()): dets.append((gid,float(c),b))
    ds=sorted(dets,key=lambda d:-d[1])
    def ap(lo,hi):
        used=collections.defaultdict(set); tp=[];fp=[]
        npos=0
        for G,s in gts.values():
            sz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; npos+=int(((sz>=lo)&(sz<hi)).sum())
        for gid,c,b in ds:
            G,s=gts[gid]; sz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; inb=(sz>=lo)&(sz<hi)
            if len(G):
                io=_iou(b,G); j=int(io.argmax())
                if io[j]>=0.5:
                    if not inb[j]: continue
                    if j in used[gid]: tp.append(0);fp.append(1); continue
                    used[gid].add(j); tp.append(1);fp.append(0); continue
            dsz=math.sqrt(max(0,(b[2]-b[0])*(b[3]-b[1])))*s
            if lo<=dsz<hi: tp.append(0);fp.append(1)
        if npos==0 or not tp: return 0.0,npos,0.0
        tp=np.cumsum(tp);fp=np.cumsum(fp); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
        mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
        for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
        i=np.where(mrec[1:]!=mrec[:-1])[0]
        return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum()),npos,float(rc[-1])
    out={}
    for name,(lo,hi) in {'all':(0,1e9),'tiny<16':(0,16),'small16-32':(16,32),'large>=32':(32,1e9)}.items():
        a,n,r=ap(lo,hi); out[name]={'AP50':a,'n_gt':n,'max_recall':r}
    return out
