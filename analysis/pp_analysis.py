"""Point-process tests (analysis, CPU). Inputs: out/pp/fold{f}.json + fold_{f}_train.json (from 11_pp_predict.py)
T1 NMS diagnostic  T2 pair-correlation rescoring  T3 detection-probability-corrected counts  T4 intensity-guided tiling
All tunable choices use leave-one-fold-out (choose on the other 4 folds, report on the held-out fold)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, sys, numpy as np, collections, itertools, math
D=sys.argv[1]; OUT=sys.argv[2]; FOLDS=[1,2,3,4,5]; RNG=np.random.default_rng(0); CROWD_R=32.0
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
RES={}
# ------------------------------------------------------------- T1 NMS diagnostic
t1={}
for name,fn in [('isolated',SUBS['isolated']),('crowded',SUBS['crowded']),('crowded_tiny',SUBS['crowded_tiny']),('isolated_tiny',lambda r:(r['gk']==0)&(r['gsz']<16))]:
    row={}
    for k in ['std','nonms']:
        for thr in [0.25,0.1,0.001]:
            rr=[];nn=0
            for f in FOLDS:
                v,n=recall(F[f]['val'],lambda r:(r[k+'_B'],r[k+'_S']),thr,fn); rr.append(v); nn+=n
            row[f'{k}@{thr}']=round(float(np.mean(rr)),3)
    row['n_gt']=nn; t1[name]=row
RES['T1_nms_diagnostic(recall, mean over folds)']=t1
# ------------------------------------------------------------- T2 pair-correlation rescoring
EDGES=np.array([0,8,16,24,32,48,64,96,128,192,256,1e9])
def fit_g(train):
    ims={i['id']:i for i in train['images']}; by=collections.defaultdict(list)
    for a in train['annotations']: by[a['image_id']].append(a)
    obs=np.zeros(len(EDGES)-1); exp=np.zeros(len(EDGES)-1)
    for iid,A in by.items():
        if len(A)<2: continue
        W,H=ims[iid]['width'],ims[iid]['height']; s=1280/max(W,H)
        c=np.array([[(a['bbox'][0]+a['bbox'][2]/2)*s,(a['bbox'][1]+a['bbox'][3]/2)*s] for a in A])
        iu=np.triu_indices(len(c),1); d=np.sqrt(((c[:,None]-c[None])**2).sum(-1))[iu]; obs+=np.histogram(d,EDGES)[0]
        for _ in range(20):
            q=RNG.random((len(c),2))*[W*s,H*s]; dq=np.sqrt(((q[:,None]-q[None])**2).sum(-1))[iu]; exp+=np.histogram(dq,EDGES)[0]/20
    return (obs+1)/(exp+1)
G_={f:fit_g(F[f]['train']) for f in FOLDS}
def rescore(r,g,beta,a):
    B,S=r['std_B'],r['std_S']
    if beta==0 or len(S)==0: return B,S
    c=(B[:,:2]+B[:,2:])/2*r['s']; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); gi=np.clip(np.digitize(d,EDGES)-1,0,len(g)-1); gv=np.maximum(g[gi]-1,0)
    anc=S>=a
    # exclude near-duplicates of the same object: IoU>0.3
    x1,y1,x2,y2=B.T; ix=np.maximum(0,np.minimum(x2[:,None],x2[None])-np.maximum(x1[:,None],x1[None])); iy=np.maximum(0,np.minimum(y2[:,None],y2[None])-np.maximum(y1[:,None],y1[None]))
    ar=(x2-x1)*(y2-y1); I=ix*iy; io=I/(ar[:,None]+ar[None]-I+1e-9)
    W_=gv*(S[None,:]*anc[None,:]); W_[io>0.3]=0; np.fill_diagonal(W_,0)
    E=W_.sum(1); lg=np.log(S/(1-S+1e-9)+1e-9)+beta*np.log1p(E/ max(g.max()-1,1))
    return B,1/(1+np.exp(-lg))
grid=[(b,a) for b in [0,0.25,0.5,1,2,4] for a in [0.25,0.5]]
perf={f:{p:eval_sets(F[f]['val'],lambda r,p=p,f=f:rescore(r,G_[f],*p))['all'] for p in grid} for f in FOLDS}
t2={'g(r)_fold1':dict(zip([f'{EDGES[i]:.0f}-{EDGES[i+1]:.0f}' for i in range(len(EDGES)-1)],np.round(G_[1],2).tolist())),'per_fold':{}}
agg=collections.defaultdict(list)
for f in FOLDS:
    best=max(grid,key=lambda p:np.mean([perf[o][p] for o in FOLDS if o!=f]))
    base=eval_sets(F[f]['val'],lambda r:(r['std_B'],r['std_S'])); new=eval_sets(F[f]['val'],lambda r,f=f,best=best:rescore(r,G_[f],*best))
    t2['per_fold'][f]={'chosen(beta,anchor)':best,'base':{k:round(v,3) for k,v in base.items()},'rescored':{k:round(v,3) for k,v in new.items()}}
    for k in base: agg[k].append(new[k]-base[k])
t2['mean_delta_pp']={k:(round(100*float(np.nanmean(v)),2),f'{sum(1 for x in v if x>0)}/5 folds up') for k,v in agg.items()}
RES['T2_rescoring']=t2
# ------------------------------------------------------------- T3 corrected counts
TAU=0.25
def logit_fit(X,y,l2=1.0,it=300):
    X=np.c_[np.ones(len(X)),X]; w=np.zeros(X.shape[1])
    for _ in range(it):
        p=1/(1+np.exp(-X@w)); g=X.T@(p-y)+l2*np.r_[0,w[1:]]; Hm=X.T@(X*(p*(1-p))[:,None])+l2*np.diag(np.r_[0,np.ones(len(w)-1)]); w-=np.linalg.solve(Hm+1e-6*np.eye(len(w)),g)
    return w
def lp(w,X): return 1/(1+np.exp(-(np.c_[np.ones(len(X)),X]@w)))
def det_feats(r):
    m=r['std_S']>=TAU; B=r['std_B'][m]; S=r['std_S'][m]; c=(B[:,:2]+B[:,2:])/2*r['s']
    sz=np.sqrt(np.maximum(1,(B[:,2]-B[:,0])*(B[:,3]-B[:,1])))*r['s']; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,1e9)
    return B,S,sz,(d<CROWD_R).sum(1),c
def calib(folds):
    Xp=[];yp=[];Xd=[];yd=[];P=0;Rr=0;ND=0;NG=0
    for f in folds:
        for r in F[f]['val']:
            B,S,sz,k,c=det_feats(r); tp,hit,_=match(B,S,r['G'])
            Xp+= list(zip(np.log(S/(1-S)),np.log(sz))); yp+=list(tp.astype(float))
            for j in range(len(r['G'])):   # detection function on GT with det-based crowding (consistent with application)
                kd=int(((np.sqrt(((c-r['gc'][j])**2).sum(1))<CROWD_R)&(np.arange(len(c))!=hit[j])).sum()) if len(c) else 0
                Xd.append((math.log(max(r['gsz'][j],1)),min(kd,5))); yd.append(float(hit[j]>=0))
            ND+=len(S); NG+=len(r['G']); P+=tp.sum(); Rr+=(hit>=0).sum()
    wp=logit_fit(np.array(Xp),np.array(yp)); wd=logit_fit(np.array(Xd),np.array(yd)); wd_s=logit_fit(np.array(Xd)[:,:1],np.array(yd))
    return wp,wd,wd_s,(P/ND)/(Rr/NG)
t3={'per_fold':{}}; allrows=[]
for f in FOLDS:
    wp,wd,wd_s,ratio=calib([o for o in FOLDS if o!=f])
    for r in F[f]['val']:
        B,S,sz,k,c=det_feats(r); N=len(r['G'])
        if len(S)==0: est=dict(raw=0,const=0,size_only=0,size_crowd=0)
        else:
            pi=lp(wp,np.c_[np.log(S/(1-S)),np.log(sz)]); pd=np.clip(lp(wd,np.c_[np.log(sz),np.minimum(k,5)]),0.05,1); ps=np.clip(lp(wd_s,np.log(sz)[:,None]),0.05,1)
            est=dict(raw=len(S),const=len(S)*ratio,size_only=float((pi/ps).sum()),size_crowd=float((pi/pd).sum()))
        allrows.append((f,N,est))
for name in ['raw','const','size_only','size_crowd']:
    e=np.array([x[2][name] for x in allrows]); n=np.array([x[1] for x in allrows]); big=n>=5
    t3[name]={'total_rel_err_%':round(100*(e.sum()-n.sum())/n.sum(),1),'MAE_per_img':round(float(np.abs(e-n).mean()),2),
              'bias_imgs_N>=5':round(float((e[big]-n[big]).mean()),2),'bias_imgs_N<5':round(float((e[~big]-n[~big]).mean()),2),
              'per_fold_total_rel_err_%':[round(100*(e[[x[0]==f for x in allrows]].sum()-n[[x[0]==f for x in allrows]].sum())/n[[x[0]==f for x in allrows]].sum(),1) for f in FOLDS]}
t3['n_images']=len(allrows); t3['n_imgs_N>=5']=int(sum(1 for x in allrows if x[1]>=5)); t3['true_total']=int(sum(x[1] for x in allrows))
RES['T3_counts(tau=0.25, leave-one-fold-out calibration)']=t3
# ------------------------------------------------------------- T4 intensity-guided tiling
def kde_prior(train):
    ims={i['id']:i for i in train['images']}; pts=np.array([((a['bbox'][0]+a['bbox'][2]/2)/ims[a['image_id']]['width'],(a['bbox'][1]+a['bbox'][3]/2)/ims[a['image_id']]['height']) for a in train['annotations']])
    def score(t,W,H):
        gx,gy=np.meshgrid(np.linspace(t[0],t[2],8)/W,np.linspace(t[1],t[3],8)/H); q=np.c_[gx.ravel(),gy.ravel()]
        return float(np.exp(-((q[:,None]-pts[None])**2).sum(-1)/(2*0.05**2)).sum())
    return score
def combine(r,sel):
    B=[r['std_B']];S=[r['std_S']]
    for i in sel:
        a=np.array(r['tiles'][i]['pred'],float).reshape(-1,5); B.append(a[:,:4]); S.append(a[:,4])
    B=np.concatenate(B);S=np.concatenate(S); k=nms(B,S,0.5)[:300]; return B[k],S[k]
t4=collections.defaultdict(lambda: collections.defaultdict(list)); ntiles=[]
for f in FOLDS:
    prior=kde_prior(F[f]['train'])
    for r in F[f]['val']:
        T=[t['tile'] for t in r['tiles']]; ntiles.append(len(T))
        c=(r['std_B'][:,:2]+r['std_B'][:,2:])/2; m=r['std_S']>=0.01
        r['_det']=[float(r['std_S'][m][(c[m,0]>=t[0])&(c[m,0]<t[2])&(c[m,1]>=t[1])&(c[m,1]<t[3])].sum()) for t in T]
        r['_pri']=[prior(t,r['W'],r['H']) for t in T]
        gc=(r['G'][:,:2]+r['G'][:,2:])/2; r['_orc']=[float(((gc[:,0]>=t[0])&(gc[:,0]<t[2])&(gc[:,1]>=t[1])&(gc[:,1]<t[3])).sum()) for t in T]
    for K in [0,1,2,3,4,99]:
        for strat in ['det_guided','pos_prior','random','oracle_gt']:
            reps=5 if strat=='random' else 1; vals=collections.defaultdict(list)
            for rep in range(reps):
                def sel(r):
                    n=len(r['tiles']); k=min(K,n)
                    if k==0: return []
                    if strat=='random': return list(RNG.choice(n,k,replace=False))
                    sc={'det_guided':r['_det'],'pos_prior':r['_pri'],'oracle_gt':r['_orc']}[strat]; return list(np.argsort(-np.array(sc))[:k])
                e=eval_sets(F[f]['val'],lambda r:combine(r,sel(r)))
                for kk,v in e.items(): vals[kk].append(v)
            for kk,v in vals.items(): t4[f'K={K}|{strat}'][kk].append(float(np.mean(v)))
RES['T4_tiling(AP50 mean over folds; K=tiles per image at 1.0x native, + full image)']={k:{kk:round(100*float(np.nanmean(v)),1) for kk,v in d.items()} for k,d in t4.items()}
RES['T4_tiles_per_image']={'mean':float(np.mean(ntiles)),'min':int(np.min(ntiles)),'max':int(np.max(ntiles))}
json.dump(RES,open(f'{OUT}/pp_results.json','w'),indent=1,default=lambda o: o.tolist() if hasattr(o,'tolist') else str(o))
print(json.dumps(RES,indent=1,default=lambda o: o.tolist() if hasattr(o,'tolist') else str(o)))
