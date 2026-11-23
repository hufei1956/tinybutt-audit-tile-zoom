"""Learned tile gate, feature set A (free: out-of-fold full-image low-res detections + geometry). Leave-one-fold-out."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys; sys.argv=['x']; exec(open('pp_lib.py').read())
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
THR=[0.001,0.01,0.05,0.1,0.25]
def tile_feats(r):
    c=(r['std_B'][:,:2]+r['std_B'][:,2:])/2; S=r['std_S']; sz=np.sqrt(np.maximum(1,(r['std_B'][:,2]-r['std_B'][:,0])*(r['std_B'][:,3]-r['std_B'][:,1])))*r['s']
    X=[];y=[];cnt=[]
    gc=(r['G'][:,:2]+r['G'][:,2:])/2
    img_tot=[float(S[S>=t].sum()) for t in [0.01,0.1]]; img_max=float(S.max()) if len(S) else 0
    for t in r['tiles']:
        x0,y0,x1,y1=t['tile']; m=(c[:,0]>=x0)&(c[:,0]<x1)&(c[:,1]>=y0)&(c[:,1]<y1)
        f=[]
        for th in THR:
            mm=m&(S>=th); f+=[mm.sum(),S[mm].sum(),S[mm].max() if mm.any() else 0, (mm&(sz<16)).sum()]
        f+=[(x0+x1)/2/r['W'],(y0+y1)/2/r['H'],(x1-x0)*(y1-y0)/(r['W']*r['H'])]+img_tot+[img_max, len(r['tiles'])]
        X.append(f); n=int(((gc[:,0]>=x0)&(gc[:,0]<x1)&(gc[:,1]>=y0)&(gc[:,1]<y1)).sum()); y.append(int(n>0)); cnt.append(n)
    return np.array(X,float),np.array(y),np.array(cnt)
for f in FOLDS:
    for r in F[f]['val']: r['_X'],r['_y'],r['_n']=tile_feats(r)
res=collections.defaultdict(lambda: collections.defaultdict(list)); aucs=[]
from sklearn.metrics import roc_auc_score
for f in FOLDS:
    tr=[r for o in FOLDS if o!=f for r in F[o]['val']]
    X=np.concatenate([r['_X'] for r in tr]); y=np.concatenate([r['_y'] for r in tr]); n=np.concatenate([r['_n'] for r in tr])
    clf=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(X,y)
    reg=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(X,np.log1p(n))
    Xv=np.concatenate([r['_X'] for r in F[f]['val']]); yv=np.concatenate([r['_y'] for r in F[f]['val']]); aucs.append(roc_auc_score(yv,clf.predict_proba(Xv)[:,1]))
    for r in F[f]['val']: r['_pc']=clf.predict_proba(r['_X'])[:,1]; r['_pr']=reg.predict(r['_X'])
    for K in [1,2,3]:
        for name,key in [('gateA_cls','_pc'),('gateA_cnt','_pr'),('oracle','_n')]:
            e=eval_sets(F[f]['val'],lambda r:combine(r,list(np.argsort(-np.array(r[key]))[:min(K,len(r['tiles']))])))
            for kk,v in e.items(): res[f'K={K}|{name}'][kk].append(v)
    # adaptive budget: process tiles with gate prob >= t
    for t in [0.2,0.3,0.4,0.5,0.6,0.7]:
        sel=lambda r: list(np.where(r['_pc']>=t)[0]); e=eval_sets(F[f]['val'],lambda r:combine(r,sel(r)))
        for kk,v in e.items(): res[f'adapt p>={t}|gateA_cls'][kk].append(v)
        res[f'adapt p>={t}|gateA_cls']['tiles/img'].append(float(np.mean([len(sel(r)) for r in F[f]['val']])))
    for name,K in [('full_only',0),('all_tiles',99)]:
        e=eval_sets(F[f]['val'],lambda r:combine(r,list(range(min(K,len(r['tiles']))))))
        for kk,v in e.items(): res[name][kk].append(v)
print('tile-gate AUC per fold',np.round(aucs,3),'mean',round(float(np.mean(aucs)),3))
print(f"{'setting':28s}"+''.join(f'{k:>14s}' for k in ['all','tiny<16','crowded','isolated','tiles/img']))
for k,d in res.items():
    print(f'{k:28s}'+''.join(f"{(100*np.nanmean(d[kk]) if kk!='tiles/img' else np.mean(d[kk])) if kk in d else float('nan'):14.1f}" for kk in ['all','tiny<16','crowded','isolated','tiles/img']))
json.dump({k:{kk:list(map(float,v)) for kk,v in d.items()} for k,d in res.items()},open(f'{ANALYSIS_DIR}/gateA.json','w'),indent=1)
