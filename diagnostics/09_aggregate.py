import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,glob,collections,numpy as np,sys
from scipy import stats
R=collections.defaultdict(dict)
for f in glob.glob(f'{RESULTS_DIR}/pilot/*.json'):
    d=json.load(open(f)); R[d['cond']][d['fold']]=d['eval']
bins=['all','tiny<16','small16-32','large>=32']; order=[c for c in ['real','rand','calib','calibR','calibS'] if c in R]
print('cond     folds  '+'  '.join(f'{b:>16}' for b in bins))
for c in order:
    row=[]
    for b in bins:
        v=np.array([R[c][k][b]['AP50'] for k in sorted(R[c])]); row.append(f'{100*v.mean():6.1f}±{100*v.std(ddof=1) if len(v)>1 else 0:4.1f}')
    print(f'{c:8s} {len(R[c]):3d}   '+'  '.join(f'{x:>16}' for x in row))
print('\npaired differences (pp), mean [min,max] over common folds, paired t p-value')
for a,b in [('rand','real'),('calib','real'),('calibR','real'),('calibS','real'),('calib','rand'),('calibR','calib'),('calibS','calib')]:
    if a not in R or b not in R: continue
    ks=sorted(set(R[a])&set(R[b]))
    if len(ks)<2: continue
    for bn in ['all','tiny<16']:
        d=np.array([R[a][k][bn]['AP50']-R[b][k][bn]['AP50'] for k in ks])*100
        p=stats.ttest_1samp(d,0).pvalue if len(d)>2 else float('nan')
        print(f'{a:>7} - {b:<7} {bn:8s} n={len(ks)}  {d.mean():+6.2f} [{d.min():+.1f},{d.max():+.1f}]  p={p:.3f}')
