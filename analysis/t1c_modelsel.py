"""T1c: which point-process model fits? Candidates (all conditioned on per-image counts, parents from IPP):
 M0 IPP (no clustering); M1 Thomas(sigma,m); M2 Thomas+background (fraction pi of points in clusters);
 M3 two-scale Thomas (tight sigma1 for share pi, wide sigma2 for rest).
Fit: min contrast on log balanced pair-count S(r) + NN-distance quantiles. Report best params & loss."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, sys, collections, itertools
rng=np.random.default_rng(11)
D=sys.argv[1]; OUT=sys.argv[2]
d=json.load(open(f'{D}/taco_annotations.json')); imgs={i['id']:i for i in d['images']}
pts=collections.defaultdict(list)
for a in d['annotations']:
    if a['category_id']!=59: continue
    im=imgs[a['image_id']]; L=max(im['width'],im['height']); x,y,w,h=a['bbox']; pts[a['image_id']].append(((x+w/2)/L,(y+h/2)/L))
ids=sorted(pts); P={i:np.array(pts[i]) for i in ids}
dims={i:np.array((imgs[i]['width'],imgs[i]['height']))/max(imgs[i]['width'],imgs[i]['height']) for i in ids}
allrel=np.concatenate([P[i]/dims[i] for i in ids]); owner=np.concatenate([[i]*len(P[i]) for i in ids])
sel=[i for i in ids if len(P[i])>=2]
R=np.array([0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3]); Qs=[0.1,0.25,0.5,0.75,0.9]
def summ(Q):
    S=np.zeros(len(R)); nn=[]
    for i in sel:
        p=Q[i]; n=len(p); dd=np.sqrt(((p[:,None]-p[None])**2).sum(-1)); iu=np.triu_indices(n,1)
        S+=np.array([(dd[iu]<r).sum() for r in R])/(n*(n-1)/2); np.fill_diagonal(dd,np.inf); nn+=list(dd.min(1))
    return S,np.quantile(nn,Qs)
def ipp(i,k):
    pool=allrel[owner!=i]; return np.clip(pool[rng.integers(0,len(pool),k)]+rng.normal(0,0.03,(k,2)),0,1)*dims[i]
def gen(model,th):
    Q={}
    for i in sel:
        n=len(P[i])
        if model=='M0': Q[i]=ipp(i,n); continue
        if model in('M1','M3'): ncl=n
        else: ncl=rng.binomial(n,th['pi'])
        pts_=[]
        if ncl>0:
            m=th['m']; k=min(ncl,1+rng.poisson(max(ncl-1,0)/m)); par=ipp(i,k)
            lab=np.concatenate([np.arange(k),rng.integers(0,k,ncl-k)])
            if model=='M3':
                s=np.where(rng.random(ncl)<th['pi'],th['s1'],th['s2'])[:,None]
            else: s=th['s']
            pts_.append(par[lab]+rng.normal(0,1,(ncl,2))*s)
        if n-ncl>0: pts_.append(ipp(i,n-ncl))
        Q[i]=np.clip(np.concatenate(pts_),0,dims[i])
    return Q
So,No=summ(P)
def loss(model,th,reps=30):
    sims=[summ(gen(model,th)) for _ in range(reps)]
    S=np.mean([s[0] for s in sims],0); N=np.mean([s[1] for s in sims],0)
    return float(np.sum((np.log(So+1e-3)-np.log(S+1e-3))**2)+np.sum((np.log(No)-np.log(N))**2)),S,N
grids={'M0':[{}],
 'M1':[{'s':s,'m':m} for s in[0.01,0.02,0.03,0.05,0.08] for m in[1.5,2,3,5,10]],
 'M2':[{'s':s,'m':m,'pi':p} for s in[0.005,0.01,0.02,0.03,0.05] for m in[1.5,2,3,5,10] for p in[0.3,0.5,0.7,0.9]],
 'M3':[{'s1':a,'s2':b,'m':m,'pi':p} for a in[0.005,0.01,0.02] for b in[0.05,0.1,0.2] for m in[1.5,3,10] for p in[0.3,0.5,0.7]]}
out={'obs_S':So.round(3).tolist(),'obs_NNq':No.round(4).tolist(),'R':R.tolist(),'NN_quantiles':Qs}
for M,g in grids.items():
    r=sorted([(loss(M,th)[0],th) for th in g],key=lambda t:t[0])[:3]
    l,S,N=loss(M,r[0][1],reps=100)
    out[M]={'best':r[0][1],'loss_refit':l,'top3':[(round(a,3),b) for a,b in r],'fit_S':S.round(3).tolist(),'fit_NNq':N.round(4).tolist()}
    print(M,out[M]['best'],round(l,3)); print('   S fit',out[M]['fit_S']); print('   NN fit',out[M]['fit_NNq'])
print('obs S',out['obs_S']); print('obs NN',out['obs_NNq'])
json.dump(out,open(f'{OUT}/t1c_modelsel.json','w'),indent=1,default=float)
