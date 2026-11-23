"""Build review set: every detection (conf>=0.25) of each fold's C1 tile model inside the mined (hard) and random
background tiles, mapped to original background-image coordinates, de-duplicated across folds/scales/tiles.
Outputs (out/review/): sprite_XXX.jpg (10x10 grid of 192px crops, corner brackets mark the candidate),
candidates.json, tiles.json (tile -> candidate ids; tiles with no candidate are listed with [])."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, glob, json, re, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
from ultralytics import YOLO
OUTR=f'{RESULTS_DIR}/review'; os.makedirs(OUTR,exist_ok=True)
bgpath={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(f'{TS}/2_backgroud/images/*')}
dims={}
def bgdims(stem):
    if stem not in dims: im=cv2.imread(bgpath[stem]); dims[stem]=(im.shape[1],im.shape[0])
    return dims[stem]
pat=re.compile(r'^bg([HR])_(.+)_s(\d+)_t(\d+)$')
dets=[]; tiles={}
for f in range(1,6):
    m=YOLO(f'{R2}/runs/tile_f{f}/weights/best.pt'); dev=f%2
    paths=open(f'{R2}/fold_{f}/list_hardneg.txt').read().split()+open(f'{R2}/fold_{f}/list_randneg.txt').read().split()
    for i in range(0,len(paths),16):
        batch=paths[i:i+16]; rs=m.predict(batch,imgsz=TILE,conf=0.25,iou=0.6,verbose=False,device=dev)
        for p,r in zip(batch,rs):
            nm=os.path.splitext(os.path.basename(p))[0]; g=pat.match(nm); src,stem,s,k=g.group(1),g.group(2),int(g.group(3))/100,int(g.group(4))
            W,H=bgdims(stem); T=tiles_of(round(W*s),round(H*s)); x0,y0=T[k][0],T[k][1]
            key=f'f{f}:{nm}'; tiles[key]=[]
            for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
                dets.append(dict(stem=stem,box=[float(b[0]+x0)/s,(b[1]+y0)/s,(b[2]+x0)/s,(b[3]+y0)/s],score=float(c),tile=key,src=src,fold=f))
    print('fold',f,'dets so far',len(dets),flush=True)
# cluster per background image
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); I=ix*iy
    return I/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I+1e-9)
def inside(a,b):
    cx,cy=(a[0]+a[2])/2,(a[1]+a[3])/2; return b[0]<=cx<=b[2] and b[1]<=cy<=b[3]
by=collections.defaultdict(list)
for d in dets: by[d['stem']].append(d)
cands=[]
for stem,L in by.items():
    L.sort(key=lambda d:-d['score']); cl=[]
    for d in L:
        for c in cl:
            if iou(d['box'],c['box'])>0.3 or inside(d['box'],c['box']) or inside(c['box'],d['box']):
                c['tiles'].add(d['tile']); c['folds'].add(d['fold']); c['src'].add(d['src']); c['n']+=1; break
        else: cl.append(dict(stem=stem,box=d['box'],score=d['score'],tiles={d['tile']},folds={d['fold']},src={d['src']},n=1))
    cands+=cl
cands.sort(key=lambda c:-c['score'])
for i,c in enumerate(cands): c['id']=f'c{i:05d}'
for c in cands:
    for t in c['tiles']: tiles[t].append(c['id'])
# crops & sprites
S=192; G=10; sheet=None; imcache={}
def getimg(stem):
    if stem not in imcache:
        if len(imcache)>40: imcache.clear()
        imcache[stem]=cv2.imread(bgpath[stem])
    return imcache[stem]
out=[]
for i,c in enumerate(cands):
    if i%(G*G)==0:
        if sheet is not None: cv2.imwrite(f'{OUTR}/sprite_{(i//(G*G))-1:03d}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,82])
        sheet=np.zeros((G*S,G*S,3),np.uint8)
    im=getimg(c['stem']); x0,y0,x1,y1=c['box']; bw,bh=x1-x0,y1-y0; cx,cy=(x0+x1)/2,(y0+y1)/2
    side=int(max(5*max(bw,bh),220)); pad=side
    P=cv2.copyMakeBorder(im,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=(40,40,40))
    ax,ay=int(cx-side/2)+pad,int(cy-side/2)+pad; cr=cv2.resize(P[ay:ay+side,ax:ax+side],(S,S),interpolation=cv2.INTER_AREA)
    k=S/side; bx0,by0=(x0-(cx-side/2))*k-4,(y0-(cy-side/2))*k-4; bx1,by1=(x1-(cx-side/2))*k+4,(y1-(cy-side/2))*k+4
    L=max(6,int(0.25*min(bx1-bx0,by1-by0)))
    for (px,py,dx,dy) in [(bx0,by0,1,1),(bx1,by0,-1,1),(bx0,by1,1,-1),(bx1,by1,-1,-1)]:
        px,py=int(px),int(py); cv2.line(cr,(px,py),(px+dx*L,py),(0,215,255),2); cv2.line(cr,(px,py),(px,py+dy*L),(0,215,255),2)
    j=i%(G*G); sheet[(j//G)*S:(j//G+1)*S,(j%G)*S:(j%G+1)*S]=cr
    out.append(dict(id=c['id'],sheet=i//(G*G),idx=j,stem=c['stem'],box=[round(v,1) for v in c['box']],score=round(c['score'],3),
                    folds=sorted(c['folds']),src=''.join(sorted(c['src'])),n=c['n'],tiles=sorted(c['tiles'])))
if sheet is not None: cv2.imwrite(f'{OUTR}/sprite_{(len(cands)-1)//(G*G):03d}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,82])
json.dump(out,open(f'{OUTR}/candidates.json','w'),default=float); json.dump(tiles,open(f'{OUTR}/tiles.json','w'),default=float)
print('detections',len(dets),'candidates',len(cands),'sheets',(len(cands)+G*G-1)//(G*G),'tiles',len(tiles),'tiles_without_candidates',sum(1 for v in tiles.values() if not v),flush=True)
print('REVIEW DONE')
