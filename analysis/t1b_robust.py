"""T1b robustness: (a) drop crowded images (n>10, n>5); (b) image-balanced weighting; (c) duplicate-box check;
(d) simulation-based Thomas fit conditioned on per-image counts (cluster scale sigma, mean cluster size)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, sys, collections
rng=np.random.default_rng(7)
D=sys.argv[1]; OUT=sys.argv[2]
d=json.load(open(f'{D}/taco_annotations.json'))
imgs={i['id']:i for i in d['images']}
pts=collections.defaultdict(list); boxes=collections.defaultdict(list)
for a in d['annotations']:
    if a['category_id']!=59: continue
    im=imgs[a['image_id']]; L=max(im['width'],im['height'])
    x,y,w,h=a['bbox']; pts[a['image_id']].append(((x+w/2)/L,(y+h/2)/L)); boxes[a['image_id']].append((x,y,x+w,y+h))
ids=sorted(pts); P={i:np.array(pts[i]) for i in ids}
dims={i:np.array((imgs[i]['width'],imgs[i]['height']))/max(imgs[i]['width'],imgs[i]['height']) for i in ids}
rel={i:P[i]/dims[i] for i in ids}
# (c) duplicates
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); I=ix*iy
    return I/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I+1e-9)
dup=sum(1 for i in ids for j in range(len(boxes[i])) for k in range(j+1,len(boxes[i])) if iou(boxes[i][j],boxes[i][k])>0.5)
touch=sum(1 for i in ids for j in range(len(boxes[i])) for k in range(j+1,len(boxes[i])) if iou(boxes[i][j],boxes[i][k])>0)
R=np.array([0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3])
allrel=np.concatenate([rel[i] for i in ids]); owner=np.concatenate([[i]*len(rel[i]) for i in ids])
def S_of(Q,sel,balanced):
    S=np.zeros(len(R))
    for i in sel:
        p=Q[i]; n=len(p); dd=np.sqrt(((p[:,None]-p[None])**2).sum(-1)); iu=np.triu_indices(n,1)
        c=np.array([(dd[iu]<r).sum() for r in R],float)
        S+= c/(n*(n-1)/2) if balanced else c
    return S
def null(sel,kind):
    Q={}
    for i in sel:
        n=len(P[i])
        if kind=='CSR': q=rng.random((n,2))
        else:
            pool=allrel[owner!=i]; q=np.clip(pool[rng.integers(0,len(pool),n)]+rng.normal(0,0.03,(n,2)),0,1)
        Q[i]=q*dims[i]
    return Q
res={'dup_pairs_IoU>0.5':dup,'overlapping_pairs_IoU>0':touch}
for name,cap,bal in [('all_balanced',99,True),('n<=10',10,False),('n<=10_balanced',10,True),('n<=5',5,False),('n==2..3',3,False)]:
    sel=[i for i in ids if 2<=len(P[i])<=cap]
    obs=S_of(P,sel,bal); S=np.array([S_of(null(sel,'IPP'),sel,bal) for _ in range(499)])
    mu=S.mean(0); sd=S.std(0)+1e-9; T=((obs-mu)/sd).max(); p=(1+(((S-mu)/sd).max(1)>=T).sum())/500
    res[name]={'n_img':len(sel),'ratio_vs_IPP':(obs/np.maximum(mu,1e-9)).round(2).tolist(),'p_global':p}
# (d) Thomas fit conditioned on counts: parents uniform over IPP pool positions; points assigned to k clusters,
# k = 1+Poisson((n-1)/m) capped n, offsets N(0,sigma^2) (units long side). Grid search min contrast on log S(r) (all images, balanced)
sel=[i for i in ids if len(P[i])>=2]; obs=S_of(P,sel,True)
def thomas(sigma,m):
    Q={}
    for i in sel:
        n=len(P[i]); k=min(n,1+rng.poisson((n-1)/m)); 
        pool=allrel[owner!=i]; par=np.clip(pool[rng.integers(0,len(pool),k)]+rng.normal(0,0.03,(k,2)),0,1)*dims[i]
        lab=np.concatenate([np.arange(k),rng.integers(0,k,n-k)])
        q=par[lab]+rng.normal(0,sigma,(n,2)); q=np.clip(q,0,dims[i]); Q[i]=q
    return Q
best=[]
for sigma in [0.01,0.02,0.03,0.05,0.075,0.1,0.15]:
    for m in [1.5,2,3,5,8,15]:
        E=np.mean([S_of(thomas(sigma,m),sel,True) for _ in range(40)],0)
        loss=float(np.sum((np.log(obs+1e-3)-np.log(E+1e-3))**2))
        best.append((loss,sigma,m,E.round(3).tolist()))
best.sort(key=lambda t:t[0])
res['thomas_fit_top5']=[{'loss':b[0],'sigma_long_side':b[1],'sigma_px@1280':b[1]*1280,'mean_cluster_size':b[2]} for b in best[:5]]
res['obs_balanced']=obs.round(3).tolist(); res['best_fit_curve']=best[0][3]; res['R']=R.tolist()
json.dump(res,open(f'{OUT}/t1b_robust.json','w'),indent=1,default=float)
for k,v in res.items(): print(k,v)
