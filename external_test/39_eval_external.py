import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,glob,numpy as np,sys,collections
from scipy import stats
X=f"{RESULTS_DIR}/external"
def iou1(b,G):
    if len(G)==0: return np.zeros(0)
    x1=np.maximum(b[0],G[:,0]);y1=np.maximum(b[1],G[:,1]);x2=np.minimum(b[2],G[:,2]);y2=np.minimum(b[3],G[:,3])
    X_=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None); return X_/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-X_+1e-9)
def nms(B,S,t=0.5):
    o=list(np.argsort(-S));keep=[]
    while o:
        i=o.pop(0);keep.append(i)
        if o: o=[j for j,v in zip(o,iou1(B[i],B[o])) if v<t]
    return np.array(keep,int)
def arr(L): a=np.array(L,float).reshape(-1,5); return a[:,:4],a[:,4]
def comb(parts):
    B=np.concatenate([p[0] for p in parts]);S=np.concatenate([p[1] for p in parts]);k=nms(B,S)[:300];return B[k],S[k]
def match(B,S,G):
    o=np.argsort(-S); used=set(); tp=np.zeros(len(S),bool); hit=-np.ones(len(G),int); mg=-np.ones(len(S),int)
    for i in o:
        if len(G)==0: break
        io=iou1(B[i],G); j=int(io.argmax())
        if io[j]>=0.5 and j not in used: used.add(j); tp[i]=True; hit[j]=i; mg[i]=j
        elif io[j]>=0.5: mg[i]=-2
    return tp,hit,mg
def prep(r):
    r['gt']=[b for b in r['gt'] if np.all(np.isfinite(b)) and b[2]>1 and b[3]>1]
    s=1280/max(r['W'],r['H']); G=np.array(r['gt'],float).reshape(-1,4); G[:,2:]+=G[:,:2]
    c=(G[:,:2]+G[:,2:])/2*s; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,1e9)
    r['G']=G; r['gsz']=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s; r['gk']=(d<32).sum(1); return r
SUBS={'all':lambda r:np.ones(len(r['G']),bool),'tiny':lambda r:r['gsz']<16,'crowded':lambda r:r['gk']>0}
def AP(recs,BS,fn):
    sc=[];tl=[];npos=0
    for r in recs:
        B,S=BS(r); tp,hit,mg=match(B,S,r['G']); gm=fn(r); npos+=int(gm.sum())
        for i in range(len(S)):
            if mg[i]>=0 and not gm[mg[i]]: continue
            sc.append(S[i]); tl.append(1 if tp[i] else 0)
    o=np.argsort(-np.array(sc)); t=np.array(tl)[o]; tp=np.cumsum(t); fp=np.cumsum(1-t); rc=tp/npos; pr=tp/np.maximum(tp+fp,1e-9)
    mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    i=np.where(mrec[1:]!=mrec[:-1])[0]; return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum())
def metrics(recs,BS):
    out={k:100*AP(recs,BS,fn) for k,fn in SUBS.items()}; h=n=fp=0; cnt_err=[]
    for r in recs:
        B,S=BS(r); m=S>=0.25; tp,hit,_=match(B[m],S[m],r['G']); h+=int((hit>=0).sum()); n+=len(r['G']); fp+=int((~tp).sum()); cnt_err.append(int(m.sum())-len(r['G']))
    out['recall']=100*h/n; out['fpi']=fp/len(recs); out['count_mae']=float(np.mean(np.abs(cnt_err))); out['count_bias']=float(np.mean(cnt_err)); return out
BSF={'full':lambda r:arr(r['full']),'sahi':lambda r:comb([arr(r['full'])]+[arr(t['pred']) for t in r['t100']]),
     'tile':lambda r:comb([arr(r['full'])]+[arr(t['pred']) for t in r['t100']]+[arr(t['pred']) for t in r['t50']])}
RES={}
for fn in sorted(glob.glob(f'{X}/*_fold*.json')):
    tag=fn.split('/')[-1].rsplit('_fold',1)[0]; f=int(fn.split('_fold')[1][0]); recs=[prep(r) for r in json.load(open(fn))]
    modes=['full','sahi'] if tag=='real' else ['tile']
    for m in modes: RES[f'{tag}|{m}|{f}']=metrics(recs,BSF[m])
json.dump(RES,open('ext_res.json','w'),indent=0)
recs=[prep(r) for r in json.load(open(glob.glob(f'{X}/real_fold1.json')[0]))]
sz=np.concatenate([r['gsz'] for r in recs]); print('n img',len(recs),'butts',len(sz),'tiny%',round(100*(sz<16).mean(),1),'median sz',round(np.median(sz),1),'crowded%',round(100*np.mean(np.concatenate([r['gk'] for r in recs])>0),1))
