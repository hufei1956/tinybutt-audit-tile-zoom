"""Point-process tests (analysis, CPU). Inputs: out/pp/fold{f}.json + fold_{f}_train.json (from 11_pp_predict.py)
T1 NMS diagnostic  T2 pair-correlation rescoring  T3 detection-probability-corrected counts  T4 intensity-guided tiling
All tunable choices use leave-one-fold-out (choose on the other 4 folds, report on the held-out fold)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, sys, numpy as np, collections, itertools, math
D=f"{RESULTS_DIR}/pp"; OUT=ANALYSIS_DIR; FOLDS=[1,2,3,4,5]; RNG=np.random.default_rng(0); CROWD_R=32.0
def nms(B,S,thr=0.5):
    if len(B)==0: return np.zeros(0,int)
    o=np.argsort(-S); keep=[]
    x1,y1,x2,y2=B.T; ar=(x2-x1)*(y2-y1)
    while len(o):
        i=o[0]; keep.append(i)
        xx1=np.maximum(x1[i],x1[o[1:]]); yy1=np.maximum(y1[i],y1[o[1:]]); xx2=np.minimum(x2[i],x2[o[1:]]); yy2=np.minimum(y2[i],y2[o[1:]])
        I=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1); io=I/(ar[i]+ar[o[1:]]-I+1e-9); o=o[1:][io<thr]
    return np.array(keep,int)
def iou1(b,G):
    ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
    return I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)
# ------------------------------------------------------------- load
F={}
for f in FOLDS:
    recs=json.load(open(f'{D}/fold{f}.json'))
    for r in recs:
        s=1280/max(r['W'],r['H']); r['s']=s
        G=np.array(r['gt'],float).reshape(-1,4); G[:,2:]+=G[:,:2]; r['G']=G
        r['gsz']=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s
        c=(G[:,:2]+G[:,2:])/2*s; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,1e9)
        r['gk']=(d<CROWD_R).sum(1); r['gc']=c
        for k in ['std','nonms']:
            a=np.array(r[k],float).reshape(-1,5); r[k+'_B']=a[:,:4]; r[k+'_S']=a[:,4]
    F[f]={'val':recs,'train':json.load(open(f'{D}/fold_{f}_train.json'))}
# ------------------------------------------------------------- matching / AP with GT subsets
def match(B,S,G):
    o=np.argsort(-S); used=set(); tp=np.zeros(len(S),bool); hitidx=-np.ones(len(G),int); mg=-np.ones(len(S),int)
    for i in o:
        if len(G)==0: break
        io=iou1(B[i],G); j=int(io.argmax())
        if io[j]>=0.5 and j not in used: used.add(j); tp[i]=True; hitidx[j]=i; mg[i]=j
        elif io[j]>=0.5: mg[i]=-2   # duplicate
    return tp,hitidx,mg
def AP(items,gsel):
    """items: list of (B,S,G,gmask). GT outside gmask ignored; dets matched to ignored GT ignored; other unmatched dets = FP."""
    sc=[];tpl=[];npos=0
    for B,S,G,gm in items:
        tp,hit,mg=match(B,S,G); npos+=int(gm.sum())
        for i in range(len(S)):
            if mg[i]>=0 and not gm[mg[i]]: continue
            if mg[i]==-2: 
                sc.append(S[i]); tpl.append(0); continue
            sc.append(S[i]); tpl.append(1 if tp[i] else 0)
    if npos==0 or not sc: return float('nan')
    o=np.argsort(-np.array(sc)); t=np.array(tpl)[o]; tp=np.cumsum(t); fp=np.cumsum(1-t); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
    mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    i=np.where(mrec[1:]!=mrec[:-1])[0]; return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum())
SUBS={'all':lambda r:np.ones(len(r['G']),bool),'tiny<16':lambda r:r['gsz']<16,'crowded':lambda r:r['gk']>0,'isolated':lambda r:r['gk']==0,
      'crowded_tiny':lambda r:(r['gk']>0)&(r['gsz']<16)}
def eval_sets(recs,getBS):
    out={}
    for name,fn in SUBS.items():
        items=[]
        for r in recs:
            B,S=getBS(r); items.append((B,S,r['G'],fn(r)))
        out[name]=AP(items,None)
    return out
def recall(recs,getBS,thr,fn):
    h=n=0
    for r in recs:
        B,S=getBS(r); m=S>=thr; tp,hit,_=match(B[m],S[m],r['G']); g=fn(r); h+=int(((hit>=0)&g).sum()); n+=int(g.sum())
    return h/max(n,1),n

def combine(r,sel):
    B=[r['std_B']];S=[r['std_S']]
    for i in sel:
        a=np.array(r['tiles'][i]['pred'],float).reshape(-1,5); B.append(a[:,:4]); S.append(a[:,4])
    B=np.concatenate(B);S=np.concatenate(S); k=nms(B,S,0.5)[:300]; return B[k],S[k]
