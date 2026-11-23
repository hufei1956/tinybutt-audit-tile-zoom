import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
t=json.load(open(f'{ANALYSIS_DIR}/t1_spatial.json')); m=json.load(open(f'{ANALYSIS_DIR}/t1c_modelsel.json')); d1=json.load(open(f'{ANALYSIS_DIR}/t1d_prior.json')) if False else None
d=json.load(open(f'{U}/../out/t1d_prior.json')) if False else None
r=np.array(t['r_long_side'])*1280; obs=np.array(t['obs_pairs'])
fig,axs=plt.subplots(1,2,figsize=(FULL,2.75),gridspec_kw=dict(wspace=0.32))
ax=axs[0]
for key,lab,col in [('CSR','vs. complete spatial randomness',C['blue']),('IPP','vs. inhomogeneous Poisson (pooled intensity)',C['orange'])]:
    e=np.array(t[key]['exp_pairs']); lo=np.array(t[key]['env_lo_2.5'])/e; hi=np.array(t[key]['env_hi_97.5'])/e
    ax.fill_between(r,lo,hi,color=col,alpha=0.16,lw=0)
    ax.plot(r,obs/e,color=col,marker='o',label=lab)
ax.axhline(1,color=C['muted'],lw=0.8,ls=':')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([12.8,25.6,64,128,256,512],['12.8','25.6','64','128','256','512']); ax.minorticks_off()
ax.set_yticks([0.5,1,2,5,10,20],['0.5','1','2','5','10','20']); ax.set_xticks([12.8,25.6,64,128,256,512],['12.8','25.6','64','128','256','512'])
ax.set_xlabel('Radius r at 1280-px scale (px)'); ax.set_ylabel('Observed / expected pairs within r')
ax.set_ylim(0.2,60); ax.legend(loc='upper right',fontsize=6.8); ax.text(0.03,0.04,'shaded: 95% envelope of 999 simulations\nglobal envelope test p = 0.001',transform=ax.transAxes,fontsize=6.5,color=C['muted'])
panel(ax,'(a)',x=-0.13)
ax=axs[1]; R=np.array(m['R'])*1280; S=np.array(m['obs_S'])
for k,lab,col,ls in [('M0','M0 Poisson',C['gray'],':'),('M1','M1 Thomas',C['orange'],'-'),('M2','M2 Thomas + background',C['magenta'],'-'),('M3','M3 two-scale Thomas + background',C['blue'],'-')]:
    ax.plot(R,m[k]['fit_S'],color=col,ls=ls,lw=1.6,label=f"{lab} (loss {m[k]['loss_refit']:.2f})")
ax.plot(R,S,'o',color=C['ink'],ms=4.5,label='Observed',zorder=5)
ax.set_xscale('log'); ax.set_xticks([12.8,25.6,64,128,256,384],['12.8','25.6','64','128','256','384']); ax.minorticks_off()
ax.set_xlabel('Radius r at 1280-px scale (px)'); ax.set_ylabel('Balanced pair statistic S(r)')
ax.set_ylim(0,92); ax.legend(loc='upper left',fontsize=6.5)
panel(ax,'(b)',x=-0.13)
save(fig,'Fig7_clustering')
