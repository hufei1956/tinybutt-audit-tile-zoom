"""External test (paper Sec. 4.9): run fold models on the TACO-unofficial cigarette images.
Usage: python 36_external_predict.py GPU SHARD NSHARD
Every model is stored with full-image (1280), 1.0x-tile and 0.5x-tile predictions, so the baseline can be scored
as full image or as SAHI (full + 1.0x), and tile models as full + 1.0x + 0.5x. Output: out/external/<tag>_fold<f>.json"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, json, glob, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
from ultralytics import YOLO
dev,shard,nsh=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
TD=f'{TACO_DATA_DIR}'; OX=f'{OUTE}/../external'; os.makedirs(OX,exist_ok=True)
ann=json.load(open(f'{TD}/annotations_unofficial.json'))
cig={c['id'] for c in ann['categories'] if c['name']=='Cigarette'}
gt=collections.defaultdict(list)
for a in ann['annotations']:
    if a['category_id'] in cig: gt[a['image_id']].append(a['bbox'])
ims=[i for i in ann['images'] if i['id'] in gt]
def load(info):
    p=f"{TD}/{info['file_name']}"; W,H=info['width'],info['height']
    if not os.path.exists(p): return None,'missing'
    im=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is not None and im.shape[:2]==(H,W): return im,'ok_raw'
    im2=cv2.imread(p)
    if im2 is not None and im2.shape[:2]==(H,W): return im2,'ok_exif'
    return None,f'size_mismatch {None if im is None else im.shape[:2]} vs {(H,W)}'
# image check (written once by shard 0)
if shard==0:
    chk={i['file_name']:load(i)[1] for i in ims}
    json.dump({'n_images':len(ims),'n_butts':sum(len(gt[i['id']]) for i in ims),'status':collections.Counter(chk.values()),'per_image':chk},open(f'{OX}/images_check.json','w'),indent=1,default=str)
models=[('real',f,f'{TS}/step1_pilot/runs/real_f{f}/weights/best.pt') for f in range(1,6)]
for cond in ['tile','rand','c4','c5','c8']:
    for s in [0,1,2]:
        tag=cond if s==0 else f'{cond}_s{s}'
        for f in range(1,6): models.append((tag,f,f'{R2}/runs/{tag}_f{f}/weights/best.pt'))
def P(rs,off,s):
    out=[]
    for r,(ox,oy) in zip(rs,off):
        for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
            out.append([round(float((b[0]+ox)/s),1),round(float((b[1]+oy)/s),1),round(float((b[2]+ox)/s),1),round(float((b[3]+oy)/s),1),round(float(c),4)])
    return out
for k,(tag,f,w) in enumerate(models):
    if k%nsh!=shard: continue
    OJ=f'{OX}/{tag}_fold{f}.json'
    if os.path.exists(OJ): continue
    if not os.path.exists(w): print('NO WEIGHTS',w,flush=True); continue
    m=YOLO(w); recs=[]
    for info in ims:
        img,st=load(info)
        if img is None: continue
        rec={'file':info['file_name'],'id':info['id'],'W':info['width'],'H':info['height'],'gt':gt[info['id']],'read':st}
        rec['full']=P(m.predict(img,imgsz=1280,conf=0.001,iou=0.6,max_det=300,verbose=False,device=dev),[(0,0)],1.0)
        for s in SCALES:
            im=scaled(img,s); T=tiles_of(im.shape[1],im.shape[0]); crops=[im[y0:y1,x0:x1] for x0,y0,x1,y1 in T]; tl=[]
            for i in range(0,len(crops),8):
                rs=m.predict(crops[i:i+8],imgsz=TILE,conf=0.005,iou=0.6,max_det=300,verbose=False,device=dev)
                for t,r in zip(T[i:i+8],rs): tl.append({'tile':[round(v/s) for v in t],'pred':P([r],[(t[0],t[1])],s)})
            rec[f't{int(s*100)}']=tl
        recs.append(rec)
    json.dump(recs,open(OJ,'w')); print('done',tag,f,len(recs),flush=True)
