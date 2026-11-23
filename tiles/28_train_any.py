"""Generic tile trainer + val dump. Usage: FOLD COND SEED DEVICE
COND: tile | rand | c4 | c5 | c8   (lists identical to the original runs); SEED 0 writes the original name, else *_s{SEED}"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, json, glob
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
from ultralytics import YOLO
f,cond,seed,dev=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
tag=cond if seed==0 else f'{cond}_s{seed}'; OJ=f'{OUTE}/{tag}_fold{f}.json'
if os.path.exists(OJ): print('exists'); sys.exit()
D=f'{R2}/fold_{f}'; rd=lambda n: open(f'{D}/{n}').read().split()
if cond=='c8': lst=sorted(glob.glob(f'{R2}/c8_f{f}/images/*.jpg'))
else:
    lst=rd('list_base.txt')
    if cond=='rand': lst+=rd('list_randneg.txt')
    if cond in ('c4','c5'): lst+=rd('list_randclean.txt')+rd('list_hardclean500.txt')
    if cond=='c5': lst+=open(f'{R2}/list_recpos.txt').read().split()
cfg=f'{R2}/cfg/{tag}_f{f}'; os.makedirs(cfg,exist_ok=True); open(f'{cfg}/train.txt','w').write('\n'.join(lst)+'\n')
open(f'{cfg}/data.yaml','w').write(f"path: {cfg}\ntrain: {cfg}/train.txt\nval: {SO}/datasets/cigarette/fold_{f}/images/val\nnc: 1\nnames: ['cigarette_butt']\n")
m=YOLO(f'{TS}/yolo11s.pt')
m.train(data=f'{cfg}/data.yaml',epochs=100,imgsz=TILE,batch=16,device=dev,workers=8,cache='ram',project=f'{R2}/runs',name=f'{tag}_f{f}',exist_ok=True,
        seed=seed,deterministic=False,mosaic=1.0,close_mosaic=10,scale=0.5,optimizer='SGD',cos_lr=True,plots=False,verbose=False)
m=YOLO(f'{R2}/runs/{tag}_f{f}/weights/best.pt')
def P(rs,off,s):
    out=[]
    for r,(ox,oy) in zip(rs,off):
        for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
            out.append([round(float((b[0]+ox)/s),1),round(float((b[1]+oy)/s),1),round(float((b[2]+ox)/s),1),round(float((b[3]+oy)/s),1),round(float(c),4)])
    return out
ims,by=fold_gt(f,'val'); recs=[]
for info in ims:
    img=read_img(f"{SO}/datasets/cigarette/fold_{f}/images/val/{info['file_name']}",info['width'],info['height'])
    rec={'id':info['id'],'W':info['width'],'H':info['height'],'gt':by[info['id']],'n_train':len(lst)}
    rec['full']=P(m.predict(img,imgsz=1280,conf=0.001,iou=0.6,max_det=300,verbose=False,device=dev),[(0,0)],1.0)
    for s in SCALES:
        im=scaled(img,s); T=tiles_of(im.shape[1],im.shape[0]); crops=[im[y0:y1,x0:x1] for x0,y0,x1,y1 in T]; tl=[]
        for i in range(0,len(crops),8):
            rs=m.predict(crops[i:i+8],imgsz=TILE,conf=0.005,iou=0.6,max_det=300,verbose=False,device=dev)
            for t,r in zip(T[i:i+8],rs): tl.append({'tile':[round(v/s) for v in t],'pred':P([r],[(t[0],t[1])],s)})
        rec[f't{int(s*100)}']=tl
    recs.append(rec)
json.dump(recs,open(OJ,'w')); print('done',tag,f,flush=True)
