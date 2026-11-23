"""T1: Are cigarette butts spatially clustered within images (beyond inhomogeneous placement)?
Pooled pair-count function S(r) and mean NN distance vs Monte Carlo nulls:
  CSR  : uniform in the image rectangle
  IPP  : iid from pooled positions of OTHER images (leave-one-image-out, KDE jitter) -> "where butts usually are" (H_real)
Units: fraction of the image long side (x1280 = px at training scale)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, sys, collections
rng=np.random.default_rng(2026)
D=sys.argv[1]; OUT=sys.argv[2]
d=json.load(open(f'{D}/taco_annotations.json'))
imgs={i['id']:i for i in d['images']}
pts=collections.defaultdict(list)
for a in d['annotations']:
    if a['category_id']!=59: continue
    im=imgs[a['image_id']]; W,H=im['width'],im['height']; L=max(W,H)
    x,y,w,h=a['bbox']; pts[a['image_id']].append(((x+w/2)/L,(y+h/2)/L))
ids=sorted(pts); P={i:np.array(pts[i]) for i in ids}
dims={i:(imgs[i]['width']/max(imgs[i]['width'],imgs[i]['height']),imgs[i]['height']/max(imgs[i]['width'],imgs[i]['height'])) for i in ids}
rel={i:P[i]/np.array(dims[i]) for i in ids}            # relative coords in [0,1]^2
multi=[i for i in ids if len(P[i])>=2]
R=np.array([0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.4])
def stats(Pdict):
    S=np.zeros(len(R)); nn=[]
    for i in multi:
        p=Pdict[i]; dd=np.sqrt(((p[:,None]-p[None])**2).sum(-1)); iu=np.triu_indices(len(p),1)
        S+=np.array([(dd[iu]<r).sum() for r in R])
        np.fill_diagonal(dd,np.inf); nn+=list(dd.min(1))
    return S,np.mean(nn),np.median(nn)
obs=stats(P)
allrel=np.concatenate([rel[i] for i in ids]); owner=np.concatenate([[i]*len(rel[i]) for i in ids])
def sim(kind,bw=0.03):
    Q={}
    for i in multi:
        n=len(P[i]); wd=np.array(dims[i])
        if kind=='CSR': q=rng.random((n,2))
        else:
            pool=allrel[owner!=i]; q=pool[rng.integers(0,len(pool),n)]+rng.normal(0,bw,(n,2)); q=np.clip(q,0,1)
        Q[i]=q*wd
    return stats(Q)
res={'n_images':len(ids),'n_points':int(sum(len(P[i]) for i in ids)),'n_multi_images':len(multi),
     'points_in_multi':int(sum(len(P[i]) for i in multi)),'r_long_side':R.tolist(),'r_px_at_1280':(R*1280).round(1).tolist(),
     'obs_pairs':obs[0].tolist(),'obs_meanNN':obs[1],'obs_medianNN':obs[2]}
cnt=np.array([len(P[i]) for i in ids]); res['count_mean']=cnt.mean(); res['count_var']=cnt.var(); res['count_hist']=np.bincount(cnt).tolist()
for kind in ['CSR','IPP']:
    sims=[sim(kind) for _ in range(999)]
    S=np.array([s[0] for s in sims]); NN=np.array([s[1] for s in sims])
    mu=S.mean(0); sd=S.std(0)+1e-9
    # global envelope (max standardized deviation) test for clustering (excess pairs)
    T_obs=((obs[0]-mu)/sd).max(); T_sim=((S-mu)/sd).max(1); p_glob=(1+(T_sim>=T_obs).sum())/1000
    p_nn=(1+(NN<=obs[1]).sum())/1000
    res[kind]={'exp_pairs':mu.round(2).tolist(),'ratio_obs_over_exp(g-like)':(obs[0]/np.maximum(mu,1e-9)).round(2).tolist(),
               'env_lo_2.5':np.percentile(S,2.5,0).tolist(),'env_hi_97.5':np.percentile(S,97.5,0).tolist(),
               'p_global_envelope_clustering':p_glob,'sim_meanNN':NN.mean(),'p_meanNN_smaller':p_nn,
               'ClarkEvans_like_ratio':obs[1]/NN.mean()}
json.dump(res,open(f'{OUT}/t1_spatial.json','w'),indent=1,default=float)
for k,v in res.items():
    print(k, v if not isinstance(v,dict) else '')
    if isinstance(v,dict):
        for kk,vv in v.items(): print('   ',kk,vv)
