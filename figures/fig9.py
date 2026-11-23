import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
a=json.load(open(f'{ANALYSIS_DIR}/reeval.json')); a.update(json.load(open(f'{ANALYSIS_DIR}/reeval_p1g.json')))
R=json.load(open(f'{ANALYSIS_DIR}/c8_seeds_results.json'))
for cond,m in [('tile','C1_tile'),('rand','C2_rand'),('c8','C8_amb')]:
    for p,k in [('P0','all'),('P1G','P1G')]:
        a[f'{m}|{p}']={str(f):[float(np.mean([R[f'{cond}|{sd}|{f}'][k] for sd in [0,1,2]]))] for f in range(1,6)}
M=[('ref_full','Baseline (full image)'),('SAHI','SAHI'),('C1_tile','C1 tiles (3 seeds)'),('C2_rand','C2 + random neg. (3 seeds)'),('C3_hard','C3 + mined hard neg.'),('C4_clean','C4 + cleaned neg.'),('C5_recpos','C5 + recovered pos.'),('C6_conf_h','C6 confuser (human)'),('C7_conf_a','C7 confuser (auto)'),('C8_amb','C8 consensus labels (3 seeds)')]
fig,axs=plt.subplots(1,2,figsize=(FULL,3.25),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,(p,title) in zip(axs,[('P0','Original annotations (P0)'),('P1G','Consensus ground truth (CG)')]):
    y=np.arange(len(M))
    tile=[v for k,v in [(m,np.mean([a[f'{m}|{p}'][str(f)][0] for f in range(1,6)])*100) for m,_ in M[2:]]]
    ax.axvspan(min(tile),max(tile),color=C['blue'],alpha=0.08,lw=0)
    for i,(m,lab) in enumerate(M):
        v=np.array([a[f'{m}|{p}'][str(f)][0] for f in range(1,6)])*100
        ax.plot(v,[i]*5,'o',ms=3.2,color=C['gray'],alpha=0.75,mec='none')
        col=C['blue'] if i>=2 else C['ink']
        ax.plot(v.mean(),i,'D',ms=5.5,color=col,mec='white',mew=0.6,zorder=4)
        ax.text(81,i,f'{v.mean():.1f}',ha='right',va='center',fontsize=7,color=C['ink'])
    ax.set_yticks(y,[l for _,l in M]); ax.set_title(title,fontsize=8); ax.set_xlabel('AP50 (%)'); ax.set_xlim(25,83); ax.text(81,-0.9,'mean',ha='right',fontsize=6.5,color=C['muted']); ax.grid(axis='y',visible=False)
axs[0].invert_yaxis(); pass
panel(axs[0],'(a)',x=-0.02,y=1.03); panel(axs[1],'(b)',x=-0.02,y=1.03)
save(fig,'Fig9_plateau')
