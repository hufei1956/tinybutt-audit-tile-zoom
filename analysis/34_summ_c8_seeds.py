import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,numpy as np
from scipy import stats
R=json.load(open('res.json'))
def V(c,s,k): return np.array([R[f'{c}|{s}|{f}'][k] for f in range(1,6)])*(1 if k=='fpi' else 100)
keys=['all','tiny','crowded','recall','fpi','P1G','P1G_tiny','P1','P2']
print('seed0 check:')
for c in ['tile','rand','c4','c5','c8']: print(c,[round(V(c,0,k).mean(),1) for k in keys])
print('\nper seed and 3-seed mean (all / CG):')
for c in ['tile','rand','c8']:
    for s in [0,1,2]: print(c,s,[round(V(c,s,k).mean(),1) for k in keys])
    M={k:np.mean([V(c,s,k) for s in [0,1,2]],0) for k in keys}
    sm=[np.mean([V(c,s,'all').mean() for s in [0,1,2]]),np.std([V(c,s,'all').mean() for s in [0,1,2]],ddof=1)]
    sg=[np.mean([V(c,s,'P1G').mean() for s in [0,1,2]]),np.std([V(c,s,'P1G').mean() for s in [0,1,2]],ddof=1)]
    print('  3seed',c,{k:round(M[k].mean(),1) for k in keys},'seed-sd all %.1f CG %.1f'%(sm[1],sg[1]))
print('\npaired tests (fold-level, seed-averaged where 3 seeds):')
def avg(c,k): return np.mean([V(c,s,k) for s in [0,1,2]],0) if c in ['tile','rand','c8'] else V(c,0,k)
for a,b in [('c8','rand'),('c8','c5'),('c8','c4'),('rand','tile'),('c8','tile')]:
    for k in ['all','P1G','tiny','P1G_tiny','fpi','recall']:
        x,y=avg(a,k),avg(b,k); d=x-y; print(f'{a}-{b} {k}: {d.mean():+.2f}  wins {(d>0).sum()}/5  p={stats.ttest_rel(x,y).pvalue:.3f}')
print('\nseed0-only tests:')
for a,b in [('c8','c5'),('c8','rand')]:
    for k in ['all','P1G']:
        x,y=V(a,0,k),V(b,0,k); d=x-y; print(f'{a}-{b} {k}: {d.mean():+.2f} wins {(d>0).sum()}/5 p={stats.ttest_rel(x,y).pvalue:.3f}')
print('\nper-fold c8 vs rand (3-seed mean) all / CG:'); print(avg('c8','all').round(1),avg('rand','all').round(1)); print(avg('c8','P1G').round(1),avg('rand','P1G').round(1))
