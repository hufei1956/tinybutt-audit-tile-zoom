import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys; sys.argv=['x']; exec(open('pp_lib.py').read())
exec("\n".join(l for l in open('gate_a.py').read().split("res=collections.defaultdict")[0].splitlines() if not l.startswith('import sys')))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
def hr_feats(r):   # high-res tile-pass statistics (available after running the tile)
    out=[]
    for t in r['tiles']:
        a=np.array(t['pred'],float).reshape(-1,5); S=a[:,4]; sz=np.sqrt(np.maximum(1,(a[:,2]-a[:,0])*(a[:,3]-a[:,1])))
        f=[]
        for th in [0.05,0.1,0.25,0.5]:
            m=S>=th; f+=[m.sum(),S[m].sum()]
        f+=[S.max() if len(S) else 0, np.sort(S)[-2] if len(S)>1 else 0, np.median(sz[S>=0.1]) if (S>=0.1).any() else 0]
        # spatial clustering of confident tile detections: mean NN distance (px native)
        c=(a[S>=0.1,:2]+a[S>=0.1,2:4])/2
        if len(c)>=2:
            d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,1e9); f+=[float(np.log1p(d.min(1).mean()))]
        else: f+=[-1]
        out.append(f)
    return np.array(out,float)
for f in FOLDS:
    for r in F[f]['val']: r['_H']=hr_feats(r)
res=collections.defaultdict(lambda: collections.defaultdict(list)); aucs=[]
for f in FOLDS:
    tr=[r for o in FOLDS if o!=f for r in F[o]['val']]; te=F[f]['val']
    X=np.concatenate([np.c_[r['_X'],r['_H']] for r in tr]); y=np.concatenate([r['_y'] for r in tr])
    clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(X,y)
    for r in te: r['_pv']=clf.predict_proba(np.c_[r['_X'],r['_H']])[:,1]
    aucs.append(roc_auc_score(np.concatenate([r['_y'] for r in te]),np.concatenate([r['_pv'] for r in te])))
    for t in [0.05,0.1,0.2,0.3,0.5]:
        sel=lambda r: list(np.where(r['_pv']>=t)[0])
        e=eval_sets(te,lambda r:combine(r,sel(r)))
        for kk,v in e.items(): res[f'verify p>={t}'][kk].append(v)
        rc,_=recall(te,lambda r:combine(r,sel(r)),0.25,SUBS['all']); res[f'verify p>={t}']['recall@.25'].append(rc)
        fp=sum(int((~match(*(lambda BS:(BS[0][BS[1]>=.25],BS[1][BS[1]>=.25]))(combine(r,sel(r))),r['G'])[0]).sum()) for r in te)
        res[f'verify p>={t}']['FP/img@.25'].append(fp/len(te)); res[f'verify p>={t}']['tiles/img'].append(float(np.mean([len(sel(r)) for r in te])))
print('verifier AUC per fold',np.round(aucs,3),'mean',round(float(np.mean(aucs)),3))
cols=['all','tiny<16','crowded','recall@.25','FP/img@.25','tiles/img']
print(f"{'setting':20s}"+''.join(f'{k:>12s}' for k in cols))
for k,d in res.items():
    print(f'{k:20s}'+''.join(f"{(100*np.nanmean(d[c]) if c in ['all','tiny<16','crowded','recall@.25'] else np.mean(d[c])):12.1f}" for c in cols))
print('per-fold AP all for p>=0.1:',[round(100*x,1) for x in res['verify p>=0.1']['all']])
