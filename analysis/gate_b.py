"""Learned tile gate with appearance features (B) and A+B. Leave-one-fold-out. Embeddings: COCO YOLO11s on 320/640 tile thumbnails."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys; sys.argv=['x']; exec(open('pp_lib.py').read()); exec(open('gate_a.py').read().split("res=collections.defaultdict")[0].split('exec(open(')[0])
exec("\n".join(l for l in open('gate_a.py').read().split("res=collections.defaultdict")[0].splitlines() if not l.startswith('import sys') ))
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
E=np.load(f'{RESULTS_DIR}/pp/tile_emb.npz')
for f in FOLDS:
    for r in F[f]['val']:
        r['_e320']=E[f'f{f}_i{r["id"]}_s320']; r['_e640']=E[f'f{f}_i{r["id"]}_s640']
res=collections.defaultdict(lambda: collections.defaultdict(list)); aucs=collections.defaultdict(list)
for f in FOLDS:
    tr=[r for o in FOLDS if o!=f for r in F[o]['val']]; te=F[f]['val']
    y=np.concatenate([r['_y'] for r in tr]); yv=np.concatenate([r['_y'] for r in te])
    XA=np.concatenate([r['_X'] for r in tr]); XAv=np.concatenate([r['_X'] for r in te])
    for sz in ['_e320','_e640']:
        XB=np.concatenate([r[sz] for r in tr]); sc=StandardScaler().fit(XB); pca=PCA(32,random_state=0).fit(sc.transform(XB))
        tb=lambda Z: pca.transform(sc.transform(Z))
        models={
          'B'+sz: (LogisticRegression(C=0.05,max_iter=4000).fit(tb(XB),y), lambda r: tb(r[sz])),
          'AB'+sz: (HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(np.c_[XA,tb(XB)],y), lambda r: np.c_[r['_X'],tb(r[sz])]),
        }
        for name,(mdl,fx) in models.items():
            pv=np.concatenate([mdl.predict_proba(fx(r))[:,1] for r in te]); aucs[name].append(roc_auc_score(yv,pv))
            for r in te: r['_p_'+name]=mdl.predict_proba(fx(r))[:,1]
            for K in [1,2]:
                e=eval_sets(te,lambda r:combine(r,list(np.argsort(-r['_p_'+name])[:min(K,len(r['tiles']))])))
                for kk,v in e.items(): res[f'K={K}|{name}'][kk].append(v)
            for t in [0.2,0.3,0.5]:
                sel=lambda r: list(np.where(r['_p_'+name]>=t)[0]); e=eval_sets(te,lambda r:combine(r,sel(r)))
                for kk,v in e.items(): res[f'adapt p>={t}|{name}'][kk].append(v)
                res[f'adapt p>={t}|{name}']['tiles/img'].append(float(np.mean([len(sel(r)) for r in te])))
print('AUC',{k:round(float(np.mean(v)),3) for k,v in aucs.items()})
print(f"{'setting':30s}"+''.join(f'{k:>12s}' for k in ['all','tiny<16','crowded','isolated','tiles/img']))
for k,d in sorted(res.items()):
    print(f'{k:30s}'+''.join(f"{(100*np.nanmean(d[kk]) if kk!='tiles/img' else np.mean(d[kk])) if kk in d else float('nan'):12.1f}" for kk in ['all','tiny<16','crowded','isolated','tiles/img']))
json.dump({'auc':{k:list(map(float,v)) for k,v in aucs.items()},'res':{k:{kk:list(map(float,v)) for kk,v in d.items()} for k,d in res.items()}},open(f'{ANALYSIS_DIR}/gateB.json','w'),indent=1)
