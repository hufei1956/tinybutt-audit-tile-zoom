"""Hard-negative mining for one fold: run that fold's C1 tile model over ALL background tiles (no cigarettes),
take the 1000 tiles with the highest max detection score as hard negatives (C3)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, glob, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
from ultralytics import YOLO
f,dev=int(sys.argv[1]),int(sys.argv[2]); D=f'{R2}/fold_{f}'; m=YOLO(f'{R2}/runs/tile_f{f}/weights/best.pt')
scores=[]
for p in sorted(glob.glob(f'{TS}/2_backgroud/images/*')):
    img=cv2.imread(p)
    if img is None: continue
    for s in SCALES:
        im=scaled(img,s); T=tiles_of(im.shape[1],im.shape[0]); crops=[im[y0:y1,x0:x1] for x0,y0,x1,y1 in T]
        for i in range(0,len(crops),16):
            for k,r in zip(range(i,i+16),m.predict(crops[i:i+16],imgsz=TILE,conf=0.05,iou=0.6,verbose=False,device=dev)):
                c=r.boxes.conf.cpu().numpy(); scores.append((float(c.max()) if len(c) else 0.0,p,s,k,T[k]))
scores.sort(key=lambda t:-t[0]); hn=[]
for sc,p,s,k,(x0,y0,x1,y1) in scores[:1000]:
    im=scaled(cv2.imread(p),s); name=f"bgH_{os.path.splitext(os.path.basename(p))[0]}_s{int(s*100)}_t{k}"
    cv2.imwrite(f'{D}/images/{name}.jpg',im[y0:y1,x0:x1],[cv2.IMWRITE_JPEG_QUALITY,95]); open(f'{D}/labels/{name}.txt','w').write(''); hn.append(name)
open(f'{D}/list_hardneg.txt','w').write('\n'.join(f'{D}/images/{n}.jpg' for n in hn)+'\n')
os.makedirs(OUTE,exist_ok=True)
open(f'{OUTE}/mining_f{f}.txt','w').write(f'bg tiles scanned {len(scores)}; top1000 min score {scores[999][0]:.3f}; max {scores[0][0]:.3f}; tiles with any det>=0.05: {sum(1 for t in scores if t[0]>0)}\n')
print('mined',f,flush=True)
