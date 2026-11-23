"""Analyze step-2 tile training (C1 tile / C2 rand / C3 hard) + references from out/pp (full-image model, SAHI-style).
Run: python 17_analyze.py   (numpy/scipy only). Writes out/tiles/summary.json and prints tables."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, collections, numpy as np, os
from scipy import stats
O=f'{RESULTS_DIR}'; FOLDS=[1,2,3,4,5]; CR=32.0
def iou1(b,G):
    ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
    return I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)
def nms(B,S,thr=0.5):
    if len(B)==0: return np.zeros(0,int)
    o=np.argsort(-S); keep=[]; x1,y1,x2,y2=B.T; ar=(x2-x1)*(y2-y1)
    while len(o):
        i=o[0]; keep.append(i); xx1=np.maximum(x1[i],x1[o[1:]]); yy1=np.maximum(y1[i],y1[o[1:]]); xx2=np.minimum(x2[i],x2[o[1:]]); yy2=np.minimum(y2[i],y2[o[1:]])
        I=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1); o=o[1:][I/(ar[i]+ar[o[1:]]-I+1e-9)<thr]
    return np.array(keep,int)
def match(B,S,G):
    o=np.argsort(-S); used=set(); tp=np.zeros(len(S),bool); hit=-np.ones(len(G),int); mg=-np.ones(len(S),int)
    for i in o:
        if len(G)==0: break
        io=iou1(B[i],G); j=int(io.argmax())
        if io[j]>=0.5 and j not in used: used.add(j); tp[i]=True; hit[j]=i; mg[i]=j
        elif io[j]>=0.5: mg[i]=-2
    return tp,hit,mg
def prep(r):
    s=1280/max(r['W'],r['H']); G=np.array(r['gt'],float).reshape(-1,4); G[:,2:]+=G[:,:2]
    c=(G[:,:2]+G[:,2:])/2*s; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,1e9)
    r['G']=G; r['gsz']=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; r['gk']=(d<CR).sum(1); return r
SUBS={'all':lambda r:np.ones(len(r['G']),bool),'tiny<16':lambda r:r['gsz']<16,'small16-32':lambda r:(r['gsz']>=16)&(r['gsz']<32),
      'large>=32':lambda r:r['gsz']>=32,'crowded':lambda r:r['gk']>0,'isolated':lambda r:r['gk']==0}
def AP(recs,BS,fn):
    sc=[];tl=[];npos=0
    for r in recs:
        B,S=BS(r); tp,hit,mg=match(B,S,r['G']); gm=fn(r); npos+=int(gm.sum())
        for i in range(len(S)):
            if mg[i]>=0 and not gm[mg[i]]: continue
            sc.append(S[i]); tl.append(1 if tp[i] else 0)
    if npos==0 or not sc: return float('nan')
    o=np.argsort(-np.array(sc)); t=np.array(tl)[o]; tp=np.cumsum(t); fp=np.cumsum(1-t); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
    mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    i=np.where(mrec[1:]!=mrec[:-1])[0]; return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum())
def metrics(recs,BS):
    out={k:AP(recs,BS,fn) for k,fn in SUBS.items()}; h=n=fp=0
    for r in recs:
        B,S=BS(r); m=S>=0.25; tp,hit,_=match(B[m],S[m],r['G']); h+=int((hit>=0).sum()); n+=len(r['G']); fp+=int((~tp).sum())
    out['recall@.25']=h/max(n,1); out['FP/img@.25']=fp/len(recs); return out
def arr(L): a=np.array(L,float).reshape(-1,5); return a[:,:4],a[:,4]
def comb(parts):
    B=np.concatenate([p[0] for p in parts]); S=np.concatenate([p[1] for p in parts]); k=nms(B,S,0.5)[:300]; return B[k],S[k]
R=collections.defaultdict(dict)
for f in FOLDS:
    pp=[prep(r) for r in json.load(open(f'{O}/pp/fold{f}.json'))]
    R['ref_full_image_model|full'][f]=metrics(pp,lambda r:arr(r['std']))
    R['ref_full_image_model|full+tiles1.0x(SAHI)'][f]=metrics(pp,lambda r:comb([arr(r['std'])]+[arr(t['pred']) for t in r['tiles']]))
    for cond in ['tile','rand','hard']:
        p=f'{O}/tiles/{cond}_fold{f}.json'
        if not os.path.exists(p): continue
        recs=[prep(r) for r in json.load(open(p))]
        T=lambda r,k:[arr(t['pred']) for t in r[k]]
        R[f'{cond}|full']  [f]=metrics(recs,lambda r:arr(r['full']))
        R[f'{cond}|tiles1.0x'][f]=metrics(recs,lambda r:comb(T(r,'t100')))
        R[f'{cond}|full+tiles1.0x'][f]=metrics(recs,lambda r:comb([arr(r['full'])]+T(r,'t100')))
        R[f'{cond}|full+tiles1.0x+0.5x'][f]=metrics(recs,lambda r:comb([arr(r['full'])]+T(r,'t100')+T(r,'t50')))
cols=['all','tiny<16','small16-32','large>=32','crowded','recall@.25','FP/img@.25']
print(f"{'setting':42s} n "+''.join(f'{c:>12s}' for c in cols))
for k,d in R.items():
    ks=sorted(d); row=[]
    for c in cols:
        v=np.array([d[f][c] for f in ks]); row.append(f"{(100 if c not in ['FP/img@.25'] else 1)*np.nanmean(v):6.1f}±{(100 if c not in ['FP/img@.25'] else 1)*np.nanstd(v,ddof=1) if len(v)>1 else 0:4.1f}")
    print(f'{k:42s} {len(ks)} '+''.join(f'{x:>12s}' for x in row))
print('\npaired differences (pp, mean over common folds; wins; paired t p)')
pairs=[('tile|full+tiles1.0x+0.5x','ref_full_image_model|full+tiles1.0x(SAHI)'),('rand|full+tiles1.0x+0.5x','tile|full+tiles1.0x+0.5x'),
       ('hard|full+tiles1.0x+0.5x','tile|full+tiles1.0x+0.5x'),('hard|full+tiles1.0x+0.5x','rand|full+tiles1.0x+0.5x'),('hard|full+tiles1.0x+0.5x','ref_full_image_model|full')]
for a,b in pairs:
    if a not in R or b not in R: continue
    ks=sorted(set(R[a])&set(R[b]))
    for c in ['all','tiny<16','crowded','FP/img@.25']:
        x=np.array([R[a][f][c]-R[b][f][c] for f in ks])*(1 if c=='FP/img@.25' else 100)
        p=stats.ttest_1samp(x,0).pvalue if len(x)>2 else float('nan')
        print(f'{a:28s} - {b:40s} {c:11s} {x.mean():+6.2f} wins {int((x>0).sum())}/{len(x)} p={p:.3f}')
json.dump({k:{str(f):v for f,v in d.items()} for k,d in R.items()},open(f'{O}/tiles/summary.json','w'),indent=1)
