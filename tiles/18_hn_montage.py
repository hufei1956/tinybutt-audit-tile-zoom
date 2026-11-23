import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import glob, cv2, numpy as np, os
R=f'{WORK_DIR}/step2_tiles'; O=f'{RESULTS_DIR}/tiles'
from ultralytics import YOLO
for f in [1,3]:
    m=YOLO(f'{R}/runs/tile_f{f}/weights/best.pt')
    names=open(f'{R}/fold_{f}/list_hardneg.txt').read().split()[:40]
    tiles=[]
    for p in names:
        im=cv2.imread(p); r=m.predict(im,imgsz=1280,conf=0.25,verbose=False,device=0)[0]
        b=r.boxes.xyxy.cpu().numpy(); c=r.boxes.conf.cpu().numpy()
        if len(c)==0: continue
        j=int(c.argmax()); x0,y0,x1,y1=b[j]; cx,cy=(x0+x1)/2,(y0+y1)/2; S=max(96,int(3*max(x1-x0,y1-y0)))
        pad=cv2.copyMakeBorder(im,S,S,S,S,cv2.BORDER_CONSTANT); cr=pad[int(cy):int(cy)+2*S,int(cx):int(cx)+2*S]
        cr=cv2.resize(cr,(160,160)); cv2.putText(cr,f'{c[j]:.2f}',(4,18),0,0.55,(0,255,255),2); tiles.append(cr)
    rows=[np.hstack(tiles[i:i+8]) for i in range(0,len(tiles)-7,8)]
    cv2.imwrite(f'{O}/hardneg_top_f{f}.jpg',np.vstack(rows)); print('ok',f,len(tiles))
