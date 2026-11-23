import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys; sys.argv=['x']; exec(open('pp_lib.py').read())
exec("\n".join(l for l in open('gate_a.py').read().split("res=collections.defaultdict")[0].splitlines() if not l.startswith('import sys')))
from sklearn.ensemble import HistGradientBoostingClassifier
res=collections.defaultdict(lambda: collections.defaultdict(list))
def comb_filter(r,keep_tiles,maxk=None):
    return combine(r,keep_tiles)
for f in FOLDS:
    tr=[r for o in FOLDS if o!=f for r in F[o]['val']]; te=F[f]['val']
    clf=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(np.concatenate([r['_X'] for r in tr]),np.concatenate([r['_y'] for r in tr]))
    for r in te: r['_pc']=clf.predict_proba(r['_X'])[:,1]
    sets={'all_tiles':lambda r: list(range(len(r['tiles']))),
          'oracle_all_GT_tiles':lambda r: list(np.where(r['_n']>0)[0]),          # every tile containing GT (perfect gate, variable budget)
          'oracle_top1':lambda r: list(np.argsort(-r['_n'])[:1]),
          'gate_p>=0.3':lambda r: list(np.where(r['_pc']>=0.3)[0])}
    for name,sel in sets.items():
        e=eval_sets(te,lambda r:combine(r,sel(r)))
        for kk,v in e.items(): res[name][kk].append(v)
        res[name]['tiles/img'].append(float(np.mean([len(sel(r)) for r in te])))
        # recall at conf 0.25 (all GT)
        rc,_=recall(te,lambda r:combine(r,sel(r)),0.25,SUBS['all']); res[name]['recall@.25'].append(rc)
        # FP per image at conf .25
        fp=0
        for r in te:
            B,S=combine(r,sel(r)); m=S>=0.25; tp,_,_=match(B[m],S[m],r['G']); fp+=int((~tp).sum())
        res[name]['FP/img@.25'].append(fp/len(te))
cols=['all','tiny<16','crowded','recall@.25','FP/img@.25','tiles/img']
print(f"{'setting':24s}"+''.join(f'{k:>12s}' for k in cols))
for k,d in res.items():
    print(f'{k:24s}'+''.join(f"{(100*np.nanmean(d[c]) if c in ['all','tiny<16','crowded','recall@.25'] else np.mean(d[c])):12.1f}" for c in cols))
