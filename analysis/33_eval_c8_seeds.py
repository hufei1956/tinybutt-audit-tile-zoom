import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,numpy as np,collections,sys
from scipy import stats
sys.argv=['x']
U=f"{RESULTS_DIR}"
src=open(f'{REPO}/analysis/reeval.py').read()
pre=src.split("MODELS=")[0]   # functions + items/labels loading
exec(pre)
PROTO0=protocol
def prot(fold,img,gt,proto,s):
    if proto=='P1G':
        G=np.array(gt,float).reshape(-1,4); G[:,2:]+=G[:,:2]; its=I[(fold,img)]; keepG=[];ign=[]
        for g in G:
            m=[it for it in its if it['src']=='G' and np.allclose(it['box'],g,atol=0.6)]
            c=m[0]['c'] if m else 'y'; (keepG if c=='y' else ign).append(g)
        return np.array(keepG).reshape(-1,4),np.array(ign).reshape(-1,4)
    return PROTO0(fold,img,gt,proto,s)
globals()['protocol_orig']=protocol
def evaluate2(recs,fold,BS,proto):
    global protocol
    old=protocol; protocol=lambda *a: prot(*a)
    try: return evaluate(recs,fold,BS,proto)
    finally: protocol=old
# strict-subset P0 metrics (25_analyze_all logic)
CR=32.0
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
SUBS={'all':lambda r:np.ones(len(r['G']),bool),'tiny':lambda r:r['gsz']<16,'crowded':lambda r:r['gk']>0}
def APs(recs,BS,fn):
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
def p0(recs,BS):
    out={k:APs(recs,BS,fn) for k,fn in SUBS.items()}; h=n=fp=0
    for r in recs:
        B,S=BS(r); m=S>=0.25; tp,hit,_=match(B[m],S[m],r['G']); h+=int((hit>=0).sum()); n+=len(r['G']); fp+=int((~tp).sum())
    out['recall']=h/max(n,1); out['fpi']=fp/len(recs); return out
BS=lambda r:comb([arr(r['full'])]+[arr(t['pred']) for t in r['t100']]+[arr(t['pred']) for t in r['t50']])
RES={}
names={'tile':'C1','rand':'C2','c4':'C4','c5':'C5','c8':'C8'}
for cond in ['tile','rand','c4','c5','c8']:
    for seed in [0,1,2]:
        for f in range(1,6):
            fn=f'{U}/tiles/{cond}_fold{f}.json' if seed==0 else f'{U}/tiles/{cond}_s{seed}_fold{f}.json'
            recs=[prep(r) for r in json.load(open(fn))]
            m=p0(recs,BS)
            for pr in ['P1G','P1','P2']:
                rows,npos,rec=evaluate2(recs,f,BS,pr); m[pr]=ap_from(rows,npos); m[pr+'_tiny']=ap_from(rows,npos,True)
            RES[f'{cond}|{seed}|{f}']={k:float(v) for k,v in m.items()}
    print(cond,'done',flush=True)
json.dump(RES,open('res.json','w'),indent=0)
