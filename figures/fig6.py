import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
g=json.load(open(f'{ANALYSIS_DIR}/gate_curve.json'))
fig,axs=plt.subplots(1,2,figsize=(FULL,2.7),gridspec_kw=dict(wspace=0.3))
ser=[('learned_thr','Learned gate (probability threshold)',C['blue'],'o','-'),('learned','Learned gate (fixed fraction)',C['blue'],'o',(0,(3,2))),('detection-guided','Low-res detection score',C['orange'],'s','-'),('random','Random tiles',C['gray'],'^','-')]
for j,(ax,yi,yl) in enumerate([(axs[0],1,'AP50 (%)'),(axs[1],2,'False positives per image (conf 0.25)')]):
    for key,lab,col,mk,ls in ser:
        pts=sorted(g[key]); x=[100*p[0] for p in pts]; y=[p[yi] for p in pts]
        if key=='learned_thr': pts=[(0,)+tuple(g['learned'][0][1:])]+pts+[(1.0,)+tuple(g['learned'][-1][1:])]; x=[100*p[0] for p in pts]; y=[p[yi] for p in pts]
        ax.plot(x,y,color=col,marker=mk,ls=ls,lw=1.5,ms=4,label=lab,mfc=col if ls=='-' else 'white')
    o=g['oracle'][0]; ax.plot(100*o[0],o[yi],marker='*',ms=10,color=C['aqua'],ls='none',label='Oracle (tiles with butts only)',mec='white',mew=0.6)
    ax.set_xlabel('Tiles processed at 1.0× (% of all tiles)'); ax.set_ylabel(yl); ax.set_xlim(-3,103)
axs[0].axhline(g['learned'][-1][1],color=C['muted'],lw=0.8,ls=':'); axs[0].text(2,g['learned'][-1][1]+0.25,'SAHI, all tiles: 46.5',fontsize=6.8,color=C['muted'])
axs[0].axhline(g['learned'][0][1],color=C['muted'],lw=0.8,ls=':'); axs[0].text(60,g['learned'][0][1]+0.25,'full image only: 42.1',fontsize=6.8,color=C['muted'])
axs[0].annotate('54.4',(100*g['oracle'][0][0],g['oracle'][0][1]),xytext=(8,-3),textcoords='offset points',fontsize=7,color=C['ink'])
panel(axs[0],'(a)',x=-0.12); panel(axs[1],'(b)',x=-0.12)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(0.5,-0.2),fontsize=7)
save(fig,'Fig6_budget')
