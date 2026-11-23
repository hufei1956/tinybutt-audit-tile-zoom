"""Re-evaluate all models under human-consensus protocols (validation double review).
P0 original GT.
P1 'consensus-clean': GT = annotated boxes both raters call butt; ignore = other annotated boxes + every model-FP item
   that any rater called butt/unsure. (No model-derived boxes are added -> no bias toward C5.)
P2 'consensus-added': P1 + model-FP items both raters call butt added as GT (C5 boxes; biased toward C5, reported for completeness).
Ignore rule: a detection matching an ignore box (IoU>=0.5, or IoU>=0.3 for ignore) is dropped; ignored GT not counted."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, collections, sys
from scipy import stats
U=f"{RESULTS_DIR}"
items=json.load(open(f"{U}/valreview/val_items.json")); VL=json.load(open(f'{RESULTS_DIR}/valreview/val_labels.json')); r1,r2=VL['r1'],VL['r2']
def cons(i): a,b=r1[i],r2[i]; return 'y' if a==b=='y' else ('n' if a==b=='n' else 'amb')
I=collections.defaultdict(list)   # (fold,img) -> items
for it in items: it['c']=cons(it['id']); I[(it['fold'],it['img'])].append(it)
def iou1(b,G):
    if len(G)==0: return np.zeros(0)
    ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); X=ix*iy
    return X/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-X+1e-9)
def nms(B,S,thr=0.5):
    if len(B)==0: return np.zeros(0,int)
    o=np.argsort(-S); keep=[]; x1,y1,x2,y2=B.T; ar=(x2-x1)*(y2-y1)
    while len(o):
        i=o[0]; keep.append(i); xx1=np.maximum(x1[i],x1[o[1:]]); yy1=np.maximum(y1[i],y1[o[1:]]); xx2=np.minimum(x2[i],x2[o[1:]]); yy2=np.minimum(y2[i],y2[o[1:]])
        X=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1); o=o[1:][X/(ar[i]+ar[o[1:]]-X+1e-9)<thr]
    return np.array(keep,int)
def arr(L): a=np.array(L,float).reshape(-1,5); return a[:,:4],a[:,4]
def comb(parts):
    B=np.concatenate([p[0] for p in parts]); S=np.concatenate([p[1] for p in parts]); k=nms(B,S,0.5)[:300]; return B[k],S[k]
def protocol(fold,img,gt,proto,s):
    """returns GT boxes, ignore boxes, gt sizes@1280"""
    G=np.array(gt,float).reshape(-1,4); G[:,2:]+=G[:,:2]
    if proto=='P0': return G,np.zeros((0,4))
    its=I[(fold,img)]; keepG=[];ign=[]
    for g in G:
        m=[it for it in its if it['src']=='G' and np.allclose(it['box'],g,atol=0.6)]
        c=m[0]['c'] if m else 'y'
        (keepG if c=='y' else ign).append(g)
    for it in its:
        if it['src']=='P':
            if proto=='P2' and it['c']=='y': keepG.append(np.array(it['box']))
            elif it['c']!='n': ign.append(np.array(it['box']))
    return np.array(keepG).reshape(-1,4),np.array(ign).reshape(-1,4)
def evaluate(recs,fold,BS,proto):
    sc=[];tl=[];npos={'all':0,'tiny':0};per=collections.defaultdict(list); h=n=fp=0
    rows=[]
    for r in recs:
        s=1280/max(r['W'],r['H']); G,IG=protocol(fold,r['id'],r['gt'],proto,s); B,S=BS(r)
        o=np.argsort(-S); used=set(); gsz=np.sqrt((G[:,2]-G[:,0])*(G[:,3]-G[:,1]))*s if len(G) else np.zeros(0)
        npos['all']+=len(G); npos['tiny']+=int((gsz<16).sum())
        for i in o:
            io=iou1(B[i],G); j=int(io.argmax()) if len(io) else -1
            if j>=0 and io[j]>=0.5:
                if j in used: rows.append((S[i],0,None)); continue
                used.add(j); rows.append((S[i],1,gsz[j])); continue
            if len(IG) and iou1(B[i],IG).max()>=0.3: continue
            rows.append((S[i],0,math_sz(B[i],s)))
        m=S>=0.25
        for j in range(len(G)):
            n+=1; h+= int(any(iou1(B[i],G[j:j+1])[0]>=0.5 for i in np.where(m)[0]))
    return rows,npos,h/max(n,1)
def math_sz(b,s): return float(np.sqrt(max(0,(b[2]-b[0])*(b[3]-b[1])))*s)
def ap_from(rows,npos,tiny=False):
    if tiny: rows=[r for r in rows if r[2] is None or r[2]<16]; N=npos['tiny']
    else: N=npos['all']
    rows=sorted(rows,key=lambda r:-r[0]); t=np.array([r[1] for r in rows]); 
    if N==0 or len(t)==0: return float('nan')
    tp=np.cumsum(t); fpc=np.cumsum(1-t); rc=tp/N; pr=tp/np.maximum(tp+fpc,1e-9)
    mrec=np.r_[0,rc,1]; mpre=np.r_[1,pr,0]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    i=np.where(mrec[1:]!=mrec[:-1])[0]; return float(((mrec[i+1]-mrec[i])*mpre[i+1]).sum())
MODELS={'ref_full':None,'SAHI':None,'C1_tile':'tile','C2_rand':'rand','C3_hard':'hard','C4_clean':'c4','C5_recpos':'c5','C6_conf_h':'conf6','C7_conf_a':'conf7'}
RES=collections.defaultdict(dict)
for f in range(1,6):
    pp=json.load(open(f'{U}/pp/fold{f}.json'))
    srcs={'ref_full':(pp,lambda r:arr(r['std'])),'SAHI':(pp,lambda r:comb([arr(r['std'])]+[arr(t['pred']) for t in r['tiles']]))}
    for name,c in MODELS.items():
        if c: 
            recs=json.load(open(f'{U}/tiles/{c}_fold{f}.json'))
            srcs[name]=(recs,lambda r:comb([arr(r['full'])]+[arr(t['pred']) for t in r['t100']]+[arr(t['pred']) for t in r['t50']]))
    for name,(recs,BS) in srcs.items():
        for proto in ['P0','P1','P2']:
            rows,npos,rec=evaluate(recs,f,BS,proto)
            RES[(name,proto)][f]=(ap_from(rows,npos),ap_from(rows,npos,True),rec)
print(f"{'model':12s}"+''.join(f'{p+" all":>13s}{p+" tiny":>11s}' for p in ['P0','P1','P2']))
for name in MODELS:
    line=f'{name:12s}'
    for p in ['P0','P1','P2']:
        v=np.array([RES[(name,p)][f] for f in range(1,6)])
        line+=f"{100*v[:,0].mean():8.1f}±{100*v[:,0].std(ddof=1):3.1f}{100*v[:,1].mean():8.1f}  "
    print(line)
print()
for a,b in [('C5_recpos','C2_rand'),('C4_clean','C2_rand'),('C2_rand','C1_tile'),('C5_recpos','SAHI'),('C7_conf_a','C4_clean'),('C6_conf_h','C4_clean')]:
    for p in ['P0','P1']:
        d=np.array([RES[(a,p)][f][0]-RES[(b,p)][f][0] for f in range(1,6)])*100
        print(f'{a}-{b} {p}: {d.mean():+.2f} wins {(d>0).sum()}/5 p={stats.ttest_1samp(d,0).pvalue:.3f}')
json.dump({f'{k[0]}|{k[1]}':{str(f):v for f,v in d.items()} for k,d in RES.items()},open(f'{ANALYSIS_DIR}/reeval.json','w'),indent=1)
