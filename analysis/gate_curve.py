import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys; sys.argv=['x']; exec(open('pp_lib.py').read())
exec("\n".join(l for l in open('gate_a.py').read().split("res=collections.defaultdict")[0].splitlines() if not l.startswith('import sys')))
from sklearn.ensemble import HistGradientBoostingClassifier
for f in FOLDS:
    tr=[r for o in FOLDS if o!=f for r in F[o]['val']]; te=F[f]['val']
    clf=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(np.concatenate([r['_X'] for r in tr]),np.concatenate([r['_y'] for r in tr]))
    for r in te:
        r['_pc']=clf.predict_proba(r['_X'])[:,1]
        r['_dg']=r['_X'][:,2*0+2] if False else r['_X'][:,2]   # max low-res score in tile at lowest threshold
        r['_rnd']=np.random.default_rng(r['id']).random(len(r['tiles']))
def run(sel):
    ap=[];fr=[];fp=[]
    for f in FOLDS:
        te=F[f]['val']; e=eval_sets(te,lambda r:combine(r,sel(r))); ap.append(e['all'])
        n=sum(len(sel(r)) for r in te); N=sum(len(r['tiles']) for r in te); fr.append(n/N)
        c=0
        for r in te:
            B,S=combine(r,sel(r)); m=S>=0.25; tp,_,_=match(B[m],S[m],r['G']); c+=int((~tp).sum())
        fp.append(c/len(te))
    return float(np.mean(fr)),100*float(np.mean(ap)),float(np.mean(fp))
out={}
qs=[0,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0]
def frac_sel(key,q): return lambda r: list(np.argsort(-r[key])[:int(round(q*len(r['tiles'])))])
for name,key in [('learned','_pc'),('detection-guided','_dg'),('random','_rnd')]:
    out[name]=[run(frac_sel(key,q)) for q in qs]
out['learned_thr']=[run(lambda r,t=t: list(np.where(r['_pc']>=t)[0])) for t in [0.05,0.1,0.2,0.3,0.5,0.7]]
out['oracle']=[run(lambda r: list(np.where(r['_n']>0)[0]))]
json.dump(out,open(f'{ANALYSIS_DIR}/gate_curve.json','w'),indent=1)
for k,v in out.items(): print(k,[tuple(round(x,2) for x in t) for t in v])
