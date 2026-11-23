"""Step-1b quick checks with EXISTING pilot real-only models (inference only, no training).
 A) Resolution check (SAHI-style): full image @1280  vs  tiled inference at 0.5x / 1.0x native resolution (1280 tiles, 20% overlap)
 B) Injection-recovery: inject train-fold butts into held-out val images (calibrated clustering, size grid) ->
    completeness p(size, crowding); compare with the model's REAL recall on real val butts (same conf threshold).
    If injected completeness tracks real recall, injection can calibrate detection probability (for counts / evaluation).
Usage: python 10_inject_tile.py [A] [B]"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, json, math, collections, numpy as np, cv2, torch, time
sys.path.insert(0,os.path.join(REPO,'diagnostics'))
from ultralytics import YOLO
from torchvision.ops import nms
SO=f'{FOLDS_DIR}'; TS=f'{WORK_DIR}'; ROOT=f'{TS}/step1_pilot'
OUT=f'{RESULTS_DIR}'; RNG=np.random.default_rng(99)
M3=dict(s1=0.01,s2=0.2,m=10,pi=0.3)
def iou(b,G):
    ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
    return I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)
def ap_bins(dets,gts):
    ds=sorted(dets,key=lambda d:-d[1]); out={}
    for name,(lo,hi) in {'all':(0,1e9),'tiny<16':(0,16),'small16-32':(16,32),'large>=32':(32,1e9)}.items():
        used=collections.defaultdict(set); tp=[];fp=[]; npos=0
        for G,s in gts.values():
            sz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; npos+=int(((sz>=lo)&(sz<hi)).sum())
        for gid,c,b in ds:
            G,s=gts[gid]; sz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; inb=(sz>=lo)&(sz<hi)
            if len(G):
                io=iou(b,G); j=int(io.argmax())
                if io[j]>=0.5:
                    if not inb[j]: continue
                    if j in used[gid]: tp.append(0);fp.append(1); continue
                    used[gid].add(j); tp.append(1);fp.append(0); continue
            dsz=math.sqrt(max(0,(b[2]-b[0])*(b[3]-b[1])))*s
            if lo<=dsz<hi: tp.append(0);fp.append(1)
        if not tp or npos==0: out[name]=0.0; continue
        tp=np.cumsum(tp);fp=np.cumsum(fp); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
        mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
        for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
        i=np.where(mrec[1:]!=mrec[:-1])[0]; out[name]=float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum())
    return out
def load_gt(f):
    gt=json.load(open(f'{SO}/output/fold_{f}_val.json')); ims={i['id']:i for i in gt['images']}; by=collections.defaultdict(list)
    for a in gt['annotations']: by[a['image_id']].append(a)
    return ims,by
def read_val(f,info):
    p=f"{SO}/datasets/cigarette/fold_{f}/images/val/{info['file_name']}"
    im=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is not None and im.shape[:2]!=(info['height'],info['width']):
        im2=cv2.imread(p); im=im2 if im2 is not None and im2.shape[:2]==(info['height'],info['width']) else cv2.resize(im,(info['width'],info['height']))
    return im
def predict_full(model,img,dev):
    r=model.predict(img,imgsz=1280,conf=0.001,iou=0.6,max_det=300,verbose=False,device=dev)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
def predict_tiled(model,img,scale,dev,tile=1280,ov=0.2):
    H0,W0=img.shape[:2]; im=cv2.resize(img,(round(W0*scale),round(H0*scale)),interpolation=cv2.INTER_AREA) if scale!=1 else img
    H,W=im.shape[:2]; st=int(tile*(1-ov)); B=[];C=[]
    ys=list(range(0,max(1,H-tile)+1,st)); xs=list(range(0,max(1,W-tile)+1,st))
    if ys[-1]+tile<H: ys.append(H-tile)
    if xs[-1]+tile<W: xs.append(W-tile)
    tiles=[]; offs=[]
    for y in ys:
        for x in xs: tiles.append(im[max(0,y):y+tile,max(0,x):x+tile]); offs.append((max(0,x),max(0,y)))
    for i in range(0,len(tiles),8):
        rs=model.predict(tiles[i:i+8],imgsz=tile,conf=0.001,iou=0.6,max_det=300,verbose=False,device=dev)
        for r,(ox,oy) in zip(rs,offs[i:i+8]):
            b=r.boxes.xyxy.cpu().numpy(); b[:,[0,2]]+=ox; b[:,[1,3]]+=oy; B.append(b); C.append(r.boxes.conf.cpu().numpy())
    # also full-image pass (SAHI standard) to keep large objects
    b,c=predict_full(model,im,dev); B.append(b); C.append(c)
    B=np.concatenate(B)/scale; C=np.concatenate(C)
    if len(B)==0: return B,C
    k=nms(torch.tensor(B).float(),torch.tensor(C).float(),0.5).numpy()[:300]; return B[k],C[k]
def partA():
    res={}
    for f in range(1,6):
        w=f'{ROOT}/runs/real_f{f}/weights/best.pt'; model=YOLO(w); dev=(f+1)%2
        ims,by=load_gt(f); gts={}; D={'full1280':[], 'tile_0.5x':[], 'tile_1.0x':[]}
        for gid,info in ims.items():
            img=read_val(f,info); s=1280/max(info['width'],info['height'])
            G=np.array([a['bbox'] for a in by[gid]],float).reshape(-1,4); G[:,2:]+=G[:,:2]; gts[gid]=(G,s)
            b,c=predict_full(model,img,dev); D['full1280']+=[(gid,float(cc),bb) for bb,cc in zip(b,c)]
            for sc,k in [(0.5,'tile_0.5x'),(1.0,'tile_1.0x')]:
                b,c=predict_tiled(model,img,sc,dev); D[k]+=[(gid,float(cc),bb) for bb,cc in zip(b,c)]
        res[f]={k:ap_bins(v,gts) for k,v in D.items()}; print('A fold',f,json.dumps(res[f]),flush=True)
    json.dump(res,open(f'{OUT}/t5_tiling.json','w'),indent=1)
def mats_for(f):
    tr=json.load(open(f'{SO}/output/fold_{f}_train.json')); ims={i['id']:i for i in tr['images']}; by=collections.defaultdict(list)
    for a in tr['annotations']: by[a['image_id']].append(a)
    mats=[]; relpos=[]
    for iid,info in ims.items():
        p=f"{SO}/datasets/cigarette/fold_{f}/images/train/{info['file_name']}"
        img=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None: continue
        if img.shape[:2]!=(info['height'],info['width']): img=cv2.imread(p)
        if img is None or img.shape[:2]!=(info['height'],info['width']): continue
        for a in by[iid]:
            x,y,w,h=a['bbox']; relpos.append(((x+w/2)/info['width'],(y+h/2)/info['height']))
            m=np.zeros(img.shape[:2],np.uint8)
            for pp in a.get('segmentation') or []:
                if len(pp)>=6: cv2.fillPoly(m,[np.round(np.array(pp).reshape(-1,2)).astype(np.int32)],255)
            ys,xs=np.where(m>0)
            if len(xs)<20: continue
            mats.append(np.dstack([img[ys.min():ys.max()+1,xs.min():xs.max()+1],m[ys.min():ys.max()+1,xs.min():xs.max()+1]]))
    return mats,np.array(relpos)
def obj(mat,tgt):
    hh,ww=mat.shape[:2]; M=cv2.getRotationMatrix2D((ww/2,hh/2),RNG.uniform(0,360),1.0); cs,sn=abs(M[0,0]),abs(M[0,1])
    nw,nh=int(hh*sn+ww*cs)+1,int(hh*cs+ww*sn)+1; M[0,2]+=nw/2-ww/2; M[1,2]+=nh/2-hh/2
    rot=cv2.warpAffine(mat,M,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0)); ys,xs=np.where(rot[:,:,3]>127)
    if len(xs)==0: return None
    rot=rot[ys.min():ys.max()+1,xs.min():xs.max()+1]; sc=tgt/max(rot.shape[:2])
    o=cv2.resize(rot,(max(2,round(rot.shape[1]*sc)),max(2,round(rot.shape[0]*sc))),interpolation=cv2.INTER_AREA).astype(np.float32)
    o[:,:,3]=(o[:,:,3]>127)*255.0; return o
def partB(rounds=12, conf=0.25):
    res={}; allrows=[]
    for f in range(1,6):
        model=YOLO(f'{ROOT}/runs/real_f{f}/weights/best.pt'); dev=(f+1)%2; mats,relpos=mats_for(f); ims,by=load_gt(f)
        real=[]; inj=[]
        for gid,info in ims.items():
            img0=read_val(f,info); s=1280/max(img0.shape[:2]); img=cv2.resize(img0,(round(img0.shape[1]*s),round(img0.shape[0]*s)),interpolation=cv2.INTER_AREA)
            H,W=img.shape[:2]; G=np.array([a['bbox'] for a in by[gid]],float).reshape(-1,4)*s; G[:,2:]+=G[:,:2]
            # real recall on the clean image (same scale, same model, same conf)
            r=model.predict(img,imgsz=1280,conf=conf,iou=0.6,verbose=False,device=dev)[0]; B=r.boxes.xyxy.cpu().numpy()
            gc=(G[:,:2]+G[:,2:])/2
            for j,g in enumerate(G):
                nb=int((np.sqrt(((gc-gc[j])**2).sum(1))<32).sum()-1)
                hit=bool(len(B) and iou(g,B).max()>=0.5); real.append((math.sqrt((g[2]-g[0])*(g[3]-g[1])),nb,hit))
            for rd in range(rounds):
                comp=img.astype(np.float32).copy(); n=int(RNG.integers(2,9)); L=max(W,H)
                k=min(n,1+RNG.poisson((n-1)/M3['m'])); par=np.clip(relpos[RNG.integers(0,len(relpos),k)]+RNG.normal(0,0.03,(k,2)),0.03,0.97)*[W,H]
                lab=np.concatenate([np.arange(k),RNG.integers(0,k,n-k)]); sig=np.where(RNG.random(n)<M3['pi'],M3['s1'],M3['s2'])[:,None]*L
                P=par[lab]+RNG.normal(0,1,(n,2))*sig; boxes=[]
                for (cx,cy) in P:
                    tgt=float(np.exp(RNG.uniform(np.log(6),np.log(60)))); o=obj(mats[RNG.integers(0,len(mats))],tgt)
                    if o is None: continue
                    oh,ow=o.shape[:2]; x0,y0=int(cx-ow/2),int(cy-oh/2)
                    if x0<0 or y0<0 or x0+ow>W or y0+oh>H: continue
                    b=np.array([x0,y0,x0+ow,y0+oh],float)
                    if len(G) and iou(b,G).max()>0: continue
                    if boxes and iou(b,np.array(boxes)).max()>0.1: continue
                    al=o[:,:,3:4]/255.; comp[y0:y0+oh,x0:x0+ow]=comp[y0:y0+oh,x0:x0+ow]*(1-al)+o[:,:,:3]*al; boxes.append(b)
                if not boxes: continue
                comp=np.clip(comp,0,255).astype(np.uint8); r=model.predict(comp,imgsz=1280,conf=conf,iou=0.6,verbose=False,device=dev)[0]; B=r.boxes.xyxy.cpu().numpy()
                Bx=np.array(boxes); allc=np.concatenate([(Bx[:,:2]+Bx[:,2:])/2,gc]) if len(G) else (Bx[:,:2]+Bx[:,2:])/2
                for j,b in enumerate(Bx):
                    c=(b[:2]+b[2:])/2; nb=int((np.sqrt(((allc-c)**2).sum(1))<32).sum()-1)
                    inj.append((math.sqrt((b[2]-b[0])*(b[3]-b[1])),nb,bool(len(B) and iou(b,B).max()>=0.5)))
        real=np.array(real,float); inj=np.array(inj,float); allrows.append((f,real,inj))
        print('B fold',f,'real',len(real),'inj',len(inj),flush=True)
    edges=[0,8,12,16,24,32,48,1e9]; out={'size_bins_px@1280':edges,'conf':conf,'per_fold':{}}
    def curve(X):
        return [ (float(X[(X[:,0]>=edges[i])&(X[:,0]<edges[i+1]),2].mean()) if ((X[:,0]>=edges[i])&(X[:,0]<edges[i+1])).sum()>=5 else None,
                  int(((X[:,0]>=edges[i])&(X[:,0]<edges[i+1])).sum())) for i in range(len(edges)-1)]
    R=np.concatenate([r for _,r,_ in allrows]); I=np.concatenate([i for _,_,i in allrows])
    out['pooled']={'real_recall_by_size':curve(R),'inject_completeness_by_size':curve(I),
        'real_recall_isolated_vs_crowded':[float(R[R[:,1]==0,2].mean()),float(R[R[:,1]>0,2].mean()),int((R[:,1]==0).sum()),int((R[:,1]>0).sum())],
        'inject_isolated_vs_crowded':[float(I[I[:,1]==0,2].mean()),float(I[I[:,1]>0,2].mean()),int((I[:,1]==0).sum()),int((I[:,1]>0).sum())]}
    # predicted real recall from injection completeness (size-matched) vs observed real recall, per fold
    for f,r,i in allrows:
        pc=[]
        for s_ in r[:,0]:
            k=np.searchsorted(edges,s_,side='right')-1; m=(i[:,0]>=edges[k])&(i[:,0]<edges[k+1]); pc.append(i[m,2].mean() if m.sum() else np.nan)
        out['per_fold'][f]={'observed_real_recall':float(r[:,2].mean()),'predicted_from_injection':float(np.nanmean(pc)),'n_real':len(r),'n_inj':len(i)}
    json.dump(out,open(f'{OUT}/t6_inject_recovery.json','w'),indent=1); print(json.dumps(out,indent=1))
    json.dump({str(f):{'real':r.tolist(),'inj':i.tolist()} for f,r,i in allrows},open(f'{OUT}/t6_rows.json','w'))
if __name__=='__main__':
    todo=sys.argv[1:] or ['B','A']
    for t in todo:
        t0=time.time(); {'A':partA,'B':partB}[t](); print('done',t,time.time()-t0,flush=True)
