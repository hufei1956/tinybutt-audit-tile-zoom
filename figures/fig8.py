import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
from PIL import Image
t=json.load(open(f'{U}/t6_inject_recovery.json'))['pooled']
fig=plt.figure(figsize=(FULL,3.9)); gs=fig.add_gridspec(2,3,height_ratios=[0.62,1.05],hspace=0.3,wspace=0.42)
for k,(f,lab) in enumerate([('t3_montage_real.jpg','Real butt crops (TACO)'),('t3_montage_synth_current.jpg','Synthetic butt crops (original pipeline)')]):
    ax=fig.add_subplot(gs[0,:]) if False else None
sub=gs[0,:].subgridspec(1,2,wspace=0.04)
for k,(f,lab) in enumerate([('t3_montage_real.jpg','Real butt crops (TACO)'),('t3_montage_synth_current.jpg','Synthetic butts pasted by the original pipeline')]):
    ax=fig.add_subplot(sub[0,k]); ax.imshow(Image.open(f'{U}/{f}')); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(lab,fontsize=7.5,pad=3)
    if k==0: panel(ax,'(a)',x=-0.01,y=1.04)
ax=fig.add_subplot(gs[1,0:2])
labs=['<8','8–12','12–16','16–24','24–32','32–48','≥48']; x=np.arange(len(labs))
rr=[a for a,n in t['real_recall_by_size']]; ii=[a for a,n in t['inject_completeness_by_size']]
ax.plot(x,np.array(rr)*100,color=C['blue'],marker='o',label='Real butts (recall, baseline)')
ax.plot(x,np.array(ii)*100,color=C['orange'],marker='s',label='Injected real crops (completeness)')
for xi,(a,n) in enumerate(t['real_recall_by_size']): ax.text(xi,-13,f'n={n}',ha='center',fontsize=6,color=C['muted'])
ax.set_xticks(x,labs); ax.set_ylim(-18,100); ax.set_yticks([0,20,40,60,80,100])
ax.set_xlabel('Butt size at 1280-px scale (√area, px)',labelpad=10); ax.set_ylabel('Detected at conf 0.25 (%)')
ax.legend(loc='upper left',fontsize=6.8); panel(ax,'(b)',x=-0.08)
ax=fig.add_subplot(gs[1,2])
ri=t['real_recall_isolated_vs_crowded']; ji=t['inject_isolated_vs_crowded']
w=0.36; xs=np.arange(2)
ax.bar(xs-w/2-0.01,[100*ri[0],100*ri[1]],w,color=C['blue'],label='Real')
ax.bar(xs+w/2+0.01,[100*ji[0],100*ji[1]],w,color=C['orange'],label='Injected')
for xx,v in zip(list(xs-w/2-0.01)+list(xs+w/2+0.01),[ri[0],ri[1],ji[0],ji[1]]): ax.text(xx,100*v+1.5,f'{100*v:.0f}',ha='center',fontsize=6.8)
ax.set_xticks(xs,[f'Isolated',f'Crowded']); ax.set_ylabel('Detected at conf 0.25 (%)'); ax.set_ylim(0,65); ax.legend(fontsize=6.8,loc='upper right')
ax.text(0.5,-0.3,'crowded: another butt within 32 px',transform=ax.transAxes,ha='center',fontsize=6.3,color=C['muted'])
panel(ax,'(c)',x=-0.2)
save(fig,'Fig8_synthetic_size')
print(rr,ii,ri,ji)
