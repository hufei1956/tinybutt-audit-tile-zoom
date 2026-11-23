"""Pilot synthetic generator (fold-aware, leakage-free, written at training scale: long side 1280, JPEG q95).
Materials, size/count/position statistics come ONLY from the fold's TRAIN images (small_od/output/fold_k_train.json).
Conditions:
  rand  : uniform positions, count~U{1..5} (mean 3 = real mean), size~real train dist, naive paste
  calib : count~real train count dist (heavy tail), positions from two-scale cluster model (T1c M3) with parents ~ train H_real,
          size~real train dist, naive paste
  calibR: calib + imaging-aware rendering (feathered alpha, local PSF blur, partial photometric match, sensor noise, JPEG)
Usage: python 05_pilot_gen.py FOLD N_IMAGES"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, json, glob, random, collections, numpy as np, cv2
SO=f'{FOLDS_DIR}'; TS=f'{WORK_DIR}'; ROOT=f'{TS}/step1_pilot'
fold=int(sys.argv[1]); N=int(sys.argv[2]); conds=sys.argv[3:] or ['rand','calib','calibR']
M3=dict(s1=0.01,s2=0.2,m=10,pi=0.3)   # fitted in T1c (fraction of long side)
tr=json.load(open(f'{SO}/output/fold_{fold}_train.json')); ims={i['id']:i for i in tr['images']}
by=collections.defaultdict(list)
for a in tr['annotations']: by[a['image_id']].append(a)
def read(info):
    p=f"{SO}/datasets/cigarette/fold_{fold}/images/train/{info['file_name']}"
    im=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is not None and im.shape[:2]!=(info['height'],info['width']):
        im2=cv2.imread(p); im=im2 if im2 is not None and im2.shape[:2]==(info['height'],info['width']) else cv2.resize(im,(info['width'],info['height']))
    return im
# ---- train-fold statistics + materials
mats=[]; sizes=[]; counts=[]; relpos=[]
for iid,info in ims.items():
    A=by[iid]; 
    if not A: continue
    counts.append(len(A)); L=max(info['width'],info['height'])
    img=read(info)
    for a in A:
        x,y,w,h=a['bbox']; sizes.append(max(w,h)*1280/L); relpos.append(((x+w/2)/info['width'],(y+h/2)/info['height']))
        if img is None or not a.get('segmentation'): continue
        m=np.zeros(img.shape[:2],np.uint8)
        for p in a['segmentation']:
            if len(p)>=6: cv2.fillPoly(m,[np.round(np.array(p).reshape(-1,2)).astype(np.int32)],255)
        ys,xs=np.where(m>0)
        if len(xs)<20: continue
        y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
        rgba=np.dstack([img[y0:y1,x0:x1],m[y0:y1,x0:x1]]); mats.append(rgba)
sizes=np.array(sizes); relpos=np.array(relpos)
bgs=sorted(glob.glob(f'{TS}/2_backgroud/images/*'))
bgs_scene=bgs
if 'calibS' in conds:   # per-fold, leakage-free: similarity of each background to THIS fold's train scenes (YOLO11s COCO embedding)
    from ultralytics import YOLO
    _m=YOLO(f'{TS}/yolo11s.pt')
    def _small(im): s_=640/max(im.shape[:2]); return cv2.resize(im,(round(im.shape[1]*s_),round(im.shape[0]*s_)),interpolation=cv2.INTER_AREA)
    def _emb(paths_or_imgs):
        fs=[]
        for i in range(0,len(paths_or_imgs),32):
            batch=[_small(x if isinstance(x,np.ndarray) else cv2.imread(x)) for x in paths_or_imgs[i:i+32]]
            fs+=[t.float().cpu().numpy().ravel() for t in _m.embed(batch,imgsz=640,verbose=False,device=fold%2)]
        f=np.stack(fs); return f/np.linalg.norm(f,axis=1,keepdims=True)
    _tr=[read(info) for info in ims.values()]; _tr=[x for x in _tr if x is not None]
    _R=_emb(_tr); _B=_emb(bgs); _sim=np.sort(_B@_R.T,1)[:,-5:].mean(1)
    bgs_scene=[p for p,v in zip(bgs,_sim) if v>=np.quantile(_sim,0.6)]
    print('scene-matched backgrounds',len(bgs_scene),flush=True)
print(f'fold {fold}: train imgs {len(counts)} objs {len(sizes)} materials {len(mats)} bgs {len(bgs)}',flush=True)
def place_rand(n,W,H,rng):
    return np.stack([rng.uniform(0.03,0.97,n)*W,rng.uniform(0.03,0.97,n)*H],1)
def place_calib(n,W,H,rng):
    L=max(W,H); k=min(n,1+rng.poisson(max(n-1,0)/M3['m']))
    par=relpos[rng.integers(0,len(relpos),k)]+rng.normal(0,0.03,(k,2)); par=np.clip(par,0.02,0.98)*[W,H]
    lab=np.concatenate([np.arange(k),rng.integers(0,k,n-k)]); sig=np.where(rng.random(n)<M3['pi'],M3['s1'],M3['s2'])[:,None]*L
    q=par[lab]+rng.normal(0,1,(n,2))*sig; return np.clip(q,[0.02*W,0.02*H],[0.98*W,0.98*H])
def prep_obj(rng,tgt,render):
    mat=mats[rng.integers(0,len(mats))]; hh,ww=mat.shape[:2]; ang=rng.uniform(0,360)
    M=cv2.getRotationMatrix2D((ww/2,hh/2),ang,1.0); cs,sn=abs(M[0,0]),abs(M[0,1]); nw,nh=int(hh*sn+ww*cs)+1,int(hh*cs+ww*sn)+1
    M[0,2]+=nw/2-ww/2; M[1,2]+=nh/2-hh/2; rot=cv2.warpAffine(mat,M,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0))
    ys,xs=np.where(rot[:,:,3]>127)
    if len(xs)==0: return None
    rot=rot[ys.min():ys.max()+1,xs.min():xs.max()+1]; sc=tgt/max(rot.shape[:2])
    ow,oh=max(2,round(rot.shape[1]*sc)),max(2,round(rot.shape[0]*sc)); obj=cv2.resize(rot,(ow,oh),interpolation=cv2.INTER_AREA).astype(np.float32)
    if render: obj[:,:,3]=cv2.GaussianBlur(obj[:,:,3],(0,0),0.7)
    else: obj[:,:,3]=(obj[:,:,3]>127)*255.0
    return obj
def gen(cond):
    rng=np.random.default_rng(1000*fold+{'rand':1,'calib':2,'calibR':3,'calibS':4}[cond]); pool=bgs_scene if cond=='calibS' else bgs
    od=f'{ROOT}/synth/{cond}/fold_{fold}'; os.makedirs(f'{od}/images',exist_ok=True); os.makedirs(f'{od}/labels',exist_ok=True)
    coco={'images':[],'annotations':[]}; k=0; aid=0
    while k<N:
        bg=cv2.imread(pool[rng.integers(0,len(pool))])
        if bg is None: continue
        s=1280/max(bg.shape[:2]); bg=cv2.resize(bg,(round(bg.shape[1]*s),round(bg.shape[0]*s)),interpolation=cv2.INTER_AREA)
        H,W=bg.shape[:2]; comp=bg.astype(np.float32)
        n=int(rng.integers(1,6)) if cond=='rand' else int(counts[rng.integers(0,len(counts))])
        P=place_rand(n,W,H,rng) if cond=='rand' else place_calib(n,W,H,rng)
        boxes=[]
        for (cx,cy) in P:
            obj=prep_obj(rng,float(sizes[rng.integers(0,len(sizes))]),cond=='calibR')
            if obj is None: continue
            oh,ow=obj.shape[:2]; x0=int(round(cx-ow/2)); y0=int(round(cy-oh/2))
            if x0<0 or y0<0 or x0+ow>W or y0+oh>H: continue
            b=np.array([x0,y0,x0+ow,y0+oh],float)
            if any((min(b[2],c[2])-max(b[0],c[0]))>0 and (min(b[3],c[3])-max(b[1],c[1]))>0 and
                   (min(b[2],c[2])-max(b[0],c[0]))*(min(b[3],c[3])-max(b[1],c[1]))>0.3*ow*oh for c in boxes): continue
            al=obj[:,:,3:4]/255.; rgb=obj[:,:,:3]
            if cond=='calibR':
                ctx=comp[max(0,y0-oh):y0+2*oh,max(0,x0-ow):x0+2*ow].reshape(-1,3).mean(0); om=(rgb*al).sum((0,1))/(al.sum()+1e-6)
                rgb=rgb*(1+rng.uniform(0.2,0.6)*(ctx/(om+1e-3)-1))
            comp[y0:y0+oh,x0:x0+ow]=comp[y0:y0+oh,x0:x0+ow]*(1-al)+rgb*al
            if cond=='calibR':
                pad=4; ya,yb,xa,xb=max(0,y0-pad),min(H,y0+oh+pad),max(0,x0-pad),min(W,x0+ow+pad)
                if rng.random()<0.5: comp[ya:yb,xa:xb]=cv2.GaussianBlur(comp[ya:yb,xa:xb],(0,0),float(rng.uniform(0.3,0.6)))
            boxes.append(b)
        if not boxes: continue
        if cond=='calibR':
            comp+=rng.normal(0,1.5,comp.shape); comp=np.clip(comp,0,255).astype(np.uint8)
            comp=cv2.imdecode(cv2.imencode('.jpg',comp,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(75,95))])[1],1)
        comp=np.clip(comp,0,255).astype(np.uint8); name=f'{cond}_f{fold}_{k:05d}'
        cv2.imwrite(f'{od}/images/{name}.jpg',comp,[cv2.IMWRITE_JPEG_QUALITY,95])
        with open(f'{od}/labels/{name}.txt','w') as f:
            for b in boxes: f.write(f'0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}\n')
        coco['images'].append({'id':k,'file_name':name+'.jpg','width':W,'height':H})
        for b in boxes: coco['annotations'].append({'id':aid,'image_id':k,'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'category_id':1}); aid+=1
        k+=1
    json.dump(coco,open(f'{od}/coco.json','w')); print(cond,fold,'images',k,'objects',aid,flush=True)
for c in conds: gen(c)
