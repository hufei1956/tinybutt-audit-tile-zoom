"""Method 1 data: same images as C4 (base + randclean + hardclean500), labels with a 2nd class 'confuser'.
 C6 (conf6): human-verified confusers = rater-1 'n' candidates inside the background tiles.
 C7 (conf7): auto-mined confusers = out-of-fold C1 tile-model detections (conf>=0.3) inside the fully annotated
             cigarette training tiles that do not touch any GT box; background tiles stay pure background.
Each condition gets its own images/ (symlinks) + labels/ so ultralytics pairs them."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, re, json, glob, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
from ultralytics import YOLO
RV=f'{RESULTS_DIR}/review'
L=json.load(open(f'{RV}/review_labels_r1.json')); C={c['id']:c for c in json.load(open(f'{RV}/candidates.json'))}; TJ=json.load(open(f'{RV}/tiles.json'))
pbg=re.compile(r'^bg([HR])_(.+)_s(\d+)_t(\d+)$'); ptr=re.compile(r'^(.+)_s(\d+)_t(\d+)$')
bgpath={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(f'{TS}/2_backgroud/images/*')}; bgd={}
def bgdims(stem):
    if stem not in bgd: im=cv2.imread(bgpath[stem]); bgd[stem]=(im.shape[1],im.shape[0])
    return bgd[stem]
valfold={}
for g in range(1,6):
    for im in json.load(open(f'{SO}/output/fold_{g}_val.json'))['images']: valfold[os.path.splitext(im['file_name'])[0]]=g
models={g:YOLO(f'{R2}/runs/tile_f{g}/weights/best.pt') for g in range(1,6)}
def to_line(b,tw,th,cls):
    x0,y0,x1,y1=max(0,b[0]),max(0,b[1]),min(tw,b[2]),min(th,b[3])
    if x1-x0<2 or y1-y0<2: return None
    return f"{cls} {(x0+x1)/2/tw:.6f} {(y0+y1)/2/th:.6f} {(x1-x0)/tw:.6f} {(y1-y0)/th:.6f}"
stats={}
for f in range(1,6):
    D=f'{R2}/fold_{f}'; lst=open(f'{D}/list_base.txt').read().split()+open(f'{D}/list_randclean.txt').read().split()+open(f'{D}/list_hardclean500.txt').read().split()
    trj=json.load(open(f'{SO}/output/fold_{f}_train.json')); tims={os.path.splitext(i['file_name'])[0]:i for i in trj['images']}; tby=collections.defaultdict(list)
    for a in trj['annotations']: tby[a['image_id']].append(a['bbox'])
    for cond in ('conf6','conf7'):
        for sub in ('images','labels'): os.makedirs(f'{R2}/{cond}_f{f}/{sub}',exist_ok=True)
    st=collections.Counter()
    for p in lst:
        name=os.path.splitext(os.path.basename(p))[0]; base=open(f'{D}/labels/{name}.txt').read().strip().splitlines()
        im=cv2.imread(p); th,tw=im.shape[:2]; l6=list(base); l7=list(base)
        g=pbg.match(name)
        if g:   # background tile: human confusers for C6 only
            stem,s,k=g.group(2),int(g.group(3))/100,int(g.group(4)); W,H=bgdims(stem); x0,y0=tiles_of(round(W*s),round(H*s))[k][:2]
            for cid in TJ.get(f'f{f}:{name}',[]):
                if L.get(cid)!='n': continue
                b=np.array(C[cid]['box'])*s-[x0,y0,x0,y0]; ln=to_line(b,tw,th,1)
                if ln: l6.append(ln); st['human_confusers']+=1
        else:   # cigarette training tile: auto confusers for C7 from the out-of-fold model
            m=ptr.match(name); stem,s,k=m.group(1),int(m.group(2))/100,int(m.group(3)); info=tims[stem]
            x0,y0=tiles_of(round(info['width']*s),round(info['height']*s))[k][:2]
            G=np.array(tby[info['id']],float).reshape(-1,4); G[:,2:]+=G[:,:2]; G=G*s-[x0,y0,x0,y0]
            r=models[valfold[stem]].predict(im,imgsz=TILE,conf=0.3,iou=0.6,verbose=False,device=f%2)[0]; n=0
            for b in r.boxes.xyxy.cpu().numpy():
                if len(G) and ((np.minimum(b[2],G[:,2])>np.maximum(b[0],G[:,0]))&(np.minimum(b[3],G[:,3])>np.maximum(b[1],G[:,1]))).any(): continue
                ln=to_line(b,tw,th,1)
                if ln and n<10: l7.append(ln); n+=1; st['auto_confusers']+=1
        for cond,lines in (('conf6',l6),('conf7',l7)):
            dst=f'{R2}/{cond}_f{f}/images/{name}.jpg'
            if not os.path.exists(dst): os.symlink(p,dst)
            open(f'{R2}/{cond}_f{f}/labels/{name}.txt','w').write('\n'.join(lines)+('\n' if lines else ''))
    st['images']=len(lst); stats[f]=dict(st); print('fold',f,dict(st),flush=True)
json.dump(stats,open(f'{RESULTS_DIR}/tiles/confuser_stats.json','w'),indent=1)
print('CONFUSER DATA DONE')
