"""Step-1 image tests (read-only on project data; outputs -> step1_tests/out)
 T1d  prior validity + clustering under a semantic-ground null (SegFormer on REAL cigarette images)
 T3   appearance/realism gap: real butt crops vs current synthetic vs re-rendered variants (linear probe AUC + edge stats)
 T4   baseline error anatomy (small_od real-only fold models): AP by size bin, FN/FP types, FP on other litter
Usage: python 02_image_tests.py [t1d] [t3] [t4]   (default: all)"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
import sys, json, glob, random, math, collections, time, traceback
import numpy as np, cv2, torch
TS=WORK_DIR; SO=FOLDS_DIR
OUT=f'{RESULTS_DIR}'; os.makedirs(OUT,exist_ok=True)
RNG=np.random.default_rng(2026); random.seed(2026)
LOG=open(f'{OUT}/02_log.txt','a')
def log(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); LOG.write(s+'\n'); LOG.flush()
TACO=json.load(open(f'{TS}/TACO/data/annotations.json'))
IM={i['id']:i for i in TACO['images']}
CIG=[a for a in TACO['annotations'] if a['category_id']==59]
BYIMG=collections.defaultdict(list)
for a in TACO['annotations']: BYIMG[a['image_id']].append(a)
CIGIMG=sorted({a['image_id'] for a in CIG})
def read_taco(iid):
    """read image so that its size matches annotation width/height (handles EXIF)."""
    info=IM[iid]; p=f"{TS}/TACO/data/{info['file_name']}"
    img=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None: return None,'missing'
    if img.shape[:2]==(info['height'],info['width']): return img,'raw'
    img2=cv2.imread(p,cv2.IMREAD_COLOR)
    if img2 is not None and img2.shape[:2]==(info['height'],info['width']): return img2,'exif'
    return cv2.resize(img,(info['width'],info['height'])),'resized!'
def to1280(img):
    h,w=img.shape[:2]; s=1280/max(h,w); return cv2.resize(img,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA),s
def poly_mask(seg,shape,s=1.0):
    m=np.zeros(shape[:2],np.uint8)
    if isinstance(seg,list):
        for p in seg:
            if len(p)>=6: cv2.fillPoly(m,[np.round(np.array(p,float).reshape(-1,2)*s).astype(np.int32)],255)
    return m
def crop(img,cx,cy,S=64):
    pad=S; im=cv2.copyMakeBorder(img,pad,pad,pad,pad,cv2.BORDER_REFLECT)
    x0=int(round(cx))-S//2+pad; y0=int(round(cy))-S//2+pad; return im[y0:y0+S,x0:x0+S].copy()

# ---------------------------------------------------------------- T1d
def t1d():
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    name="nvidia/segformer-b2-finetuned-ade-512-512"
    proc=SegformerImageProcessor.from_pretrained(name); model=SegformerForSemanticSegmentation.from_pretrained(name).cuda().eval()
    id2l=model.config.id2label
    code_ids=sorted(set([6,11,94,121,12,17,28,105,13,46,60]))
    log('T1d code allowed ids ->',{i:id2l[i] for i in code_ids}, '| code forbidden ->',{i:id2l[i] for i in [21,26,61,113]})
    ground_names={'floor','road','grass','sidewalk','earth','field','sand','path','dirt track','land','rug','stairs','step','stairway','runway','rock','plant','flower','mountain'}
    ground_ids=sorted(i for i,l in id2l.items() if any(g==t.strip() for t in l.split(';') for g in ground_names) or l in ground_names)
    log('T1d ground ids ->',{i:id2l[i] for i in ground_ids})
    rows=[]; per_img={}
    for k,iid in enumerate(CIGIMG):
        img,how=read_taco(iid)
        if img is None: continue
        im,s=to1280(img); H,W=im.shape[:2]
        inp=proc(images=cv2.cvtColor(im,cv2.COLOR_BGR2RGB),return_tensors='pt').to('cuda')
        with torch.inference_mode(): lg=model(**inp).logits.float()
        lse=torch.logsumexp(lg,1)
        Sc=torch.exp(torch.logsumexp(lg[:,code_ids],1)-lse); Sg=torch.exp(torch.logsumexp(lg[:,ground_ids],1)-lse)
        top=lg.argmax(1)
        up=lambda t:torch.nn.functional.interpolate(t[None].float(),size=(H,W),mode='bilinear' if t.dtype!=torch.long else 'nearest')[0,0].cpu().numpy()
        Sc=up(Sc); Sg=up(Sg); top=torch.nn.functional.interpolate(top[None].float(),size=(H,W),mode='nearest')[0,0].cpu().numpy().astype(int)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); E=cv2.Canny(gray,100,200)
        anns=[a for a in BYIMG[iid] if a['category_id']==59]
        for a in anns:   # remove each butt's own edges (dilated bbox) so edge prior is not trivially satisfied
            x,y,w,h=[v*s for v in a['bbox']]; m=6; E[max(0,int(y-m)):int(y+h+m),max(0,int(x-m)):int(x+w+m)]=0
        dist=cv2.distanceTransform(cv2.bitwise_not(E),cv2.DIST_L2,3)
        pts=[]
        for a in anns:
            x,y,w,h=[v*s for v in a['bbox']]; cx=min(W-1,max(0,int(x+w/2))); cy=min(H-1,max(0,int(y+h/2)))
            pts.append((cx,cy)); 
            ry=RNG.integers(0,H,20); rx=RNG.integers(0,W,20)
            rows.append(dict(img=iid,Sc=float(Sc[cy,cx]),Sg=float(Sg[cy,cx]),top=id2l[int(top[cy,cx])],dist=float(dist[cy,cx]),
                 Sc_rand=Sc[ry,rx].tolist(),Sg_rand=Sg[ry,rx].tolist(),dist_rand=dist[ry,rx].tolist()))
        if len(pts)>=2:
            small=lambda M:cv2.resize(M,(W//4,H//4),interpolation=cv2.INTER_AREA)
            per_img[iid]=dict(pts=np.array(pts,float),Sg=small(Sg),Sc=small(Sc),WH=(W,H))
        if k%40==0: log('T1d',k,len(CIGIMG),how)
    def auc(pos,neg):
        pos=np.asarray(pos); neg=np.asarray(neg); r=np.concatenate([pos,neg]).argsort().argsort()+1
        return float((r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))
    res={}
    for key in ['Sc','Sg']:
        pos=[r[key] for r in rows]; neg=sum([r[key+'_rand'] for r in rows],[])
        res[key]={'frac_butts_S>0.5':float(np.mean(np.array(pos)>0.5)),'frac_rand_S>0.5':float(np.mean(np.array(neg)>0.5)),'AUC_butt_vs_random_pixel':auc(pos,neg)}
    pos=[r['dist'] for r in rows]; neg=sum([r['dist_rand'] for r in rows],[])
    res['edge_dist']={'median_butt_px@1280':float(np.median(pos)),'median_rand':float(np.median(neg)),'AUC_closer_to_edge':auc(-np.array(pos),-np.array(neg))}
    res['top_class_at_butts']=collections.Counter(r['top'] for r in rows).most_common(15)
    # clustering under semantic null
    R=np.array([0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3])*1280
    def stat(Q):
        S=np.zeros(len(R))
        for p in Q:
            n=len(p); dd=np.sqrt(((p[:,None]-p[None])**2).sum(-1)); iu=np.triu_indices(n,1); S+=np.array([(dd[iu]<r).sum() for r in R])/(n*(n-1)/2)
        return S
    obs=stat([v['pts'] for v in per_img.values()])
    for key in ['Sg','Sc']:
        sims=[]
        for _ in range(299):
            Q=[]
            for v in per_img.values():
                M=v[key]+1e-3; pr=(M/M.sum()).ravel(); idx=RNG.choice(pr.size,len(v['pts']),p=pr)
                yy,xx=np.divmod(idx,M.shape[1]); Q.append(np.stack([(xx+RNG.random(len(idx)))*4,(yy+RNG.random(len(idx)))*4],1))
            sims.append(stat(Q))
        S=np.array(sims); mu=S.mean(0); sd=S.std(0)+1e-9; T=((obs-mu)/sd).max(); p=(1+(((S-mu)/sd).max(1)>=T).sum())/300
        res['cluster_vs_'+key+'_null']={'ratio':(obs/np.maximum(mu,1e-9)).round(2).tolist(),'p_global':p,'r_px':R.tolist()}
    res['n_butts']=len(rows); res['n_multi_imgs']=len(per_img)
    json.dump(res,open(f'{OUT}/t1d_prior.json','w'),indent=1,default=float); log('T1d',json.dumps(res,default=float)[:3000])

# ---------------------------------------------------------------- T3
def edge_stats(c,m):
    g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm=np.sqrt(cv2.Sobel(g,cv2.CV_32F,1,0)**2+cv2.Sobel(g,cv2.CV_32F,0,1)**2)
    k3=np.ones((3,3),np.uint8); ring=(cv2.dilate(m,k3)>0)&~(cv2.erode(m,k3)>0)
    outer=(cv2.dilate(m,k3,iterations=8)>0)&~(cv2.dilate(m,k3,iterations=3)>0); inner=cv2.erode(m,k3)>0
    if ring.sum()<4 or outer.sum()<4: return None
    lap=cv2.Laplacian(g,cv2.CV_32F)
    return dict(edge_ratio=float(gm[ring].mean()/(gm[outer].mean()+1e-3)),
                edge_vs_inner=float(gm[ring].mean()/(gm[inner].mean()+1e-3)) if inner.sum()>3 else float('nan'),
                lum_contrast=float(abs(g[m>0].mean()-g[outer].mean())/(g[outer].std()+1)),
                lap_var_obj=float(lap[m>0].var()), bg_noise=float(np.std(g[outer]-cv2.GaussianBlur(g,(3,3),0)[outer])))
def t3():
    S=64; crops={}; stats={}
    # real
    real_c=[]; real_s=[]; sizes=[]
    for iid in CIGIMG:
        img,how=read_taco(iid)
        if img is None: continue
        im,s=to1280(img)
        for a in BYIMG[iid]:
            if a['category_id']!=59: continue
            x,y,w,h=[v*s for v in a['bbox']]; m=poly_mask(a['segmentation'],im.shape,s)
            c=crop(im,x+w/2,y+h/2,S); mc=crop(m,x+w/2,y+h/2,S); real_c.append(c); sizes.append(max(w,h))
            e=edge_stats(c,mc); 
            if e: real_s.append(e)
    crops['real']=real_c; stats['real']=real_s; sizes=np.array(sizes); log('T3 real crops',len(real_c))
    # current synthetic (selected)
    J=json.load(open(f'{TS}/4_Selection/selected_images_annoations.json')); ims={i['id']:i for i in J['images']}
    by=collections.defaultdict(list)
    for a in J['annotations']: by[a['image_id']].append(a)
    sel=random.sample(sorted(by),min(450,len(by))); sc=[]; ss=[]
    for iid in sel:
        info=ims[iid]; p=f"{TS}/4_Selection/{info.get('relative_path','selected_images/'+info['file_name'])}"
        img=cv2.imread(p)
        if img is None: continue
        im,s=to1280(img)
        for a in by[iid]:
            x,y,w,h=[v*s for v in a['bbox']]; m=poly_mask(a['segmentation'],im.shape,s)
            c=crop(im,x+w/2,y+h/2,S); sc.append(c); e=edge_stats(c,crop(m,x+w/2,y+h/2,S))
            if e: ss.append(e)
        if len(sc)>=len(real_c): break
    crops['synth_current']=sc; stats['synth_current']=ss; log('T3 synth crops',len(sc))
    # re-rendered variants on backgrounds (same materials, sizes drawn from REAL size distribution)
    mats=[cv2.imread(p,cv2.IMREAD_UNCHANGED) for p in sorted(glob.glob(f'{TS}/1_cigarette_butt_png/cigar_butt_material/*.png'))]
    mats=[m for m in mats if m is not None and m.ndim==3 and m.shape[2]==4]
    bgs=sorted(glob.glob(f'{TS}/2_backgroud/images/*'))
    def render(variant,n):
        out=[]; st=[]
        while len(out)<n:
            bg=cv2.imread(random.choice(bgs))
            if bg is None: continue
            bg,_=to1280(bg); H,W=bg.shape[:2]
            phi=None
            for k in range(6):
                tgt=float(RNG.choice(sizes)); mat=random.choice(mats)
                ang=RNG.uniform(0,360); hh,ww=mat.shape[:2]; M=cv2.getRotationMatrix2D((ww/2,hh/2),ang,1.0)
                cs,sn=abs(M[0,0]),abs(M[0,1]); nw,nh=int(hh*sn+ww*cs),int(hh*cs+ww*sn); M[0,2]+=nw/2-ww/2; M[1,2]+=nh/2-hh/2
                rot=cv2.warpAffine(mat,M,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0))
                ys,xs=np.where(rot[:,:,3]>0)
                if len(xs)==0: continue
                rot=rot[ys.min():ys.max()+1,xs.min():xs.max()+1]; sc_=tgt/max(rot.shape[:2])
                ow,oh=max(2,round(rot.shape[1]*sc_)),max(2,round(rot.shape[0]*sc_))
                if variant=='naive':   # = current pipeline style: area-resize + binary-ish alpha
                    obj=cv2.resize(rot,(ow,oh),interpolation=cv2.INTER_AREA)
                else:                  # physics-style: soft alpha (feather), PSF blur matched to scene
                    obj=cv2.resize(rot,(ow,oh),interpolation=cv2.INTER_AREA).astype(np.float32)
                    obj[:,:,3]=cv2.GaussianBlur(obj[:,:,3],(0,0),0.7)
                if W-S-ow<=S+1 or H-S-oh<=int(H*0.35)+1: continue
                x0=int(RNG.integers(S,W-S-ow)); y0=int(RNG.integers(int(H*0.35),H-S-oh))
                roi=bg[y0:y0+oh,x0:x0+ow].astype(np.float32); al=(obj[:,:,3:4].astype(np.float32)/255.)
                rgb=obj[:,:,:3].astype(np.float32)
                if variant in('photo','full'):  # partial photometric match to local background
                    ctx=bg[max(0,y0-oh):y0+2*oh,max(0,x0-ow):x0+2*ow].reshape(-1,3).astype(np.float32).mean(0)
                    om=(rgb*al).sum((0,1))/(al.sum()+1e-6); rgb=rgb*(1+0.5*(ctx/(om+1e-3)-1))
                comp=bg.astype(np.float32); comp[y0:y0+oh,x0:x0+ow]=roi*(1-al)+rgb*al
                if variant in('blur','photo','full'):   # scene-matched defocus/PSF on the object region only
                    sig=float(RNG.uniform(0.4,1.0)); pad=4
                    ya,yb,xa,xb=max(0,y0-pad),y0+oh+pad,max(0,x0-pad),x0+ow+pad
                    comp[ya:yb,xa:xb]=cv2.GaussianBlur(comp[ya:yb,xa:xb],(0,0),sig)
                if variant=='full':     # sensor noise + JPEG round trip on the composite (as in real photos)
                    comp+=RNG.normal(0,2.0,comp.shape)
                comp=np.clip(comp,0,255).astype(np.uint8)
                if variant=='full':
                    comp=cv2.imdecode(cv2.imencode('.jpg',comp,[cv2.IMWRITE_JPEG_QUALITY,int(RNG.integers(80,95))])[1],1)
                m=np.zeros(comp.shape[:2],np.uint8); m[y0:y0+oh,x0:x0+ow]=(al[:,:,0]>0.5).astype(np.uint8)*255
                cx,cy=x0+ow/2,y0+oh/2; c=crop(comp,cx,cy,S); out.append(c)
                e=edge_stats(c,crop(m,cx,cy,S)); 
                if e: st.append(e)
                bg=comp
                if len(out)>=n: break
        return out,st
    for v in ['naive','blur','photo','full']:
        crops['render_'+v],stats['render_'+v]=render(v,len(real_c)); log('T3 render',v,len(crops['render_'+v]))
    # montage for visual check
    for k,v in crops.items():
        tiles=[cv2.resize(c,(96,96),interpolation=cv2.INTER_NEAREST) for c in v[:48]]
        rows_=[np.hstack(tiles[i:i+12]) for i in range(0,48,12) if len(tiles[i:i+12])==12]
        if rows_: cv2.imwrite(f'{OUT}/t3_montage_{k}.jpg',np.vstack(rows_))
    # linear probe AUC (real vs X)
    from ultralytics import YOLO
    probes={'yolo11s_coco':f'{TS}/yolo11s.pt','yolo11s_real_fold2':f'{SO}/runs/detect/runs/detect/fold_2_single_gpu1_img1280/weights/best.pt'}
    def embed_with(path,cl):
        m=YOLO(path); fs=[]
        for i in range(0,len(cl),64):
            e=m.embed([cv2.resize(c,(128,128),interpolation=cv2.INTER_CUBIC) for c in cl[i:i+64]],imgsz=128,verbose=False,device=0)
            fs+= [t.detach().float().cpu().numpy().ravel() for t in e]
        return np.stack(fs)
    net=True
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    res={'probe':{}, 'edge_stats':{}}
    for pname,ppath in probes.items():
      if not os.path.exists(ppath): continue
      F={k:embed_with(ppath,v) for k,v in crops.items()}
      for k in crops:
            if k=='real': continue
            n=min(len(F['real']),len(F[k])); X=np.concatenate([F['real'][:n],F[k][:n]]); y=np.r_[np.zeros(n),np.ones(n)]
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=3000))
            pr=cross_val_predict(clf,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
            res['probe'][pname+'|'+k]={'AUC_real_vs_this':float(roc_auc_score(y,pr)),'n_each':int(n)}
            log('T3 probe',pname,k,res['probe'][pname+'|'+k])
    for k,v in stats.items():
        res['edge_stats'][k]={m:{'median':float(np.nanmedian([e[m] for e in v])),'IQR':[float(np.nanpercentile([e[m] for e in v],25)),float(np.nanpercentile([e[m] for e in v],75))]} for m in v[0]}
    json.dump(res,open(f'{OUT}/t3_appearance.json','w'),indent=1,default=float); log('T3 done')

# ---------------------------------------------------------------- T4
def t4():
    from ultralytics import YOLO
    key=collections.defaultdict(list)
    for a in CIG: key[tuple(round(v) for v in a['bbox'])].append(a['image_id'])
    res={}; fp_crops=[]; fn_crops=[]
    for f in range(1,6):
        gt=json.load(open(f'{SO}/output/fold_{f}_val.json')); W=f'{SO}/runs/detect/runs/detect/fold_{f}_single_gpu1_img1280/weights/best.pt'
        if not os.path.exists(W): log('no weights',W); continue
        model=YOLO(W); gims={i['id']:i for i in gt['images']}; gby=collections.defaultdict(list)
        for a in gt['annotations']: gby[a['image_id']].append(a)
        dets=[]; gts=[]; mism=0
        for gid,info in gims.items():
            p=f"{SO}/datasets/cigarette/fold_{f}/images/val/{info['file_name']}"
            r=model.predict(p,imgsz=1280,conf=0.001,iou=0.6,max_det=300,verbose=False,device=0)[0]
            if tuple(r.orig_shape)!=(info['height'],info['width']): mism+=1
            L=max(info['width'],info['height']); s=1280/L
            # map to TACO image for other-object boxes
            tid=None
            for a in gby[gid]:
                c=key.get(tuple(round(v) for v in a['bbox']))
                if c: tid=c[0]; break
            others=[a['bbox'] for a in BYIMG.get(tid,[]) if a['category_id']!=59] if tid is not None else []
            G=np.array([a['bbox'] for a in gby[gid]],float).reshape(-1,4); G[:,2:]+=G[:,:2]
            gts.append((gid,G,s,others,p))
            for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()): dets.append((gid,float(c),b))
        def iou(b,G):
            ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
            return I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)
        Gd={g[0]:g for g in gts}
        def ap(lo,hi):
            ds=sorted(dets,key=lambda d:-d[1]); used=collections.defaultdict(set); tp=[];fp=[]
            npos=sum(((np.sqrt((g[1][:,2]-g[1][:,0])*(g[1][:,3]-g[1][:,1]))*g[2]>=lo)&(np.sqrt((g[1][:,2]-g[1][:,0])*(g[1][:,3]-g[1][:,1]))*g[2]<hi)).sum() for g in gts)
            for gid,c,b in ds:
                _,G,s,_,_=Gd[gid]; sz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; inb=(sz>=lo)&(sz<hi)
                if len(G): 
                    io=iou(b,G); j=int(io.argmax())
                    if io[j]>=0.5:
                        if not inb[j] or j in used[gid]:
                            if not inb[j]: continue
                            tp.append(0);fp.append(1); continue
                        used[gid].add(j); tp.append(1);fp.append(0); continue
                ds_=math.sqrt((b[2]-b[0])*(b[3]-b[1]))*s
                if lo<=ds_<hi: tp.append(0);fp.append(1)
            if npos==0: return None,0
            tp=np.cumsum(tp);fp=np.cumsum(fp); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
            mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
            for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
            i=np.where(mrec[1:]!=mrec[:-1])[0]; return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum()),int(npos)
        r_={'AP50_all':ap(0,1e9),'AP50_tiny<16':ap(0,16),'AP50_small16-32':ap(16,32),'AP50_>=32':ap(32,1e9),'exif_mismatch':mism}
        # error anatomy at conf>=0.25
        cnt=collections.Counter(); fnb=collections.Counter(); gtb=collections.Counter()
        for gid,G,s,others,p in gts:
            D=[d for d in dets if d[0]==gid and d[1]>=0.25]; D.sort(key=lambda d:-d[1]); used=set()
            O=np.array(others,float).reshape(-1,4); 
            if len(O): O[:,2:]+=O[:,:2]
            img=None
            for _,c,b in D:
                if len(G):
                    io=iou(b,G); j=int(io.argmax())
                    if io[j]>=0.5 and j not in used: used.add(j); cnt['TP']+=1; continue
                    if io[j]>=0.5: cnt['FP_duplicate']+=1; continue
                    if io[j]>=0.1: cnt['FP_localization']+=1; continue
                cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
                on=len(O) and np.any((O[:,0]<=cx)&(cx<=O[:,2])&(O[:,1]<=cy)&(cy<=O[:,3]))
                cnt['FP_on_other_litter' if on else 'FP_background']+=1
                if len(fp_crops)<96:
                    img=img if img is not None else cv2.imread(p)
                    if img is not None:
                        im,s2=to1280(img); fp_crops.append(cv2.resize(crop(im,cx*s2,cy*s2,64),(96,96)))
            for j,g in enumerate(G):
                sz=math.sqrt((g[2]-g[0])*(g[3]-g[1]))*s; bn='tiny' if sz<16 else ('small' if sz<32 else 'large')
                gtb[bn]+=1
                if j not in used:
                    fnb[bn]+=1
                    if len(fn_crops)<96:
                        img=img if img is not None else cv2.imread(p)
                        if img is not None:
                            im,s2=to1280(img); fn_crops.append(cv2.resize(crop(im,(g[0]+g[2])/2*s2,(g[1]+g[3])/2*s2,64),(96,96)))
        r_['conf0.25_counts']=dict(cnt); r_['GT_by_bin']=dict(gtb); r_['FN_by_bin']=dict(fnb)
        r_['recall_by_bin@0.25']={k:1-fnb[k]/gtb[k] for k in gtb}; r_['taco_mapped']=sum(1 for g in gts if g[3] is not None)
        res[f'fold{f}']=r_; log('T4 fold',f,json.dumps(r_,default=float))
    for name,cl in [('fp',fp_crops),('fn',fn_crops)]:
        rows_=[np.hstack(cl[i:i+12]) for i in range(0,len(cl),12) if len(cl[i:i+12])==12]
        if rows_: cv2.imwrite(f'{OUT}/t4_{name}_crops.jpg',np.vstack(rows_))
    json.dump(res,open(f'{OUT}/t4_errors.json','w'),indent=1,default=float)

if __name__=='__main__':
    todo=sys.argv[1:] or ['t4','t1d','t3']
    for t in todo:
        t0=time.time()
        try: globals()[t]()
        except Exception: log('FAILED',t,traceback.format_exc())
        log(f'== {t} finished in {time.time()-t0:.0f}s')
    log('ALL DONE')
