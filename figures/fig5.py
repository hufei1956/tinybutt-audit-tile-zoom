import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np,random
from PIL import Image
items=json.load(open(f'{U}/valreview/val_items.json')); L=json.load(open(f'{RESULTS_DIR}/valreview/val_labels.json')); r1,r2=L['r1'],L['r2']
def cons(i): a,b=r1[i],r2[i]; return 'y' if a==b=='y' else ('n' if a==b=='n' else 'amb')
for it in items: it['c']=cons(it['id'])
SP={}
def crop(it):
    s=it['sheet']
    if s not in SP: SP[s]=Image.open(f'{RESULTS_DIR}/valreview/sprite_{s:03d}.jpg')
    j=it['idx']; return SP[s].crop(((j%10)*192,(j//10)*192,(j%10+1)*192,(j//10+1)*192))
groups=[('G','y','Annotated — both raters: butt'),('G','amb','Annotated — raters disagree'),('G','n','Annotated — both raters: not a butt'),('P','y','Model “false positive” — both raters: butt')]
rng=random.Random(11); N=7
fig=plt.figure(figsize=(FULL,6.3)); gs=fig.add_gridspec(2,1,height_ratios=[4*1.0,2.0],hspace=0.22)
sub=gs[0].subgridspec(4,N,wspace=0.03,hspace=0.25)
for r,(src,c,lab) in enumerate(groups):
    pool=[it for it in items if it['src']==src and it['c']==c]; pool.sort(key=lambda t:t['sz1280'])
    pick=[pool[int(q*(len(pool)-1))] for q in np.linspace(0.08,0.92,N)]
    for k,it in enumerate(pick):
        ax=fig.add_subplot(sub[r,k]); ax.imshow(crop(it)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.text(0.03,0.04,f"{it['sz1280']:.0f} px",transform=ax.transAxes,fontsize=6,color='white',bbox=dict(fc='black',alpha=0.55,pad=1,lw=0))
        if k==0: ax.text(0,1.06,lab+f'  (n = {len(pool)})',transform=ax.transAxes,fontsize=7.5,va='bottom')
        if r==0 and k==0: panel(ax,'(a)',x=-0.06,y=1.06)
ax=fig.add_subplot(gs[1])
G=[it for it in items if it['src']=='G']; edges=[0,8,12,16,24,32,1e9]; labs=['<8','8–12','12–16','16–24','24–32','≥32']
sh=[];ns=[]
for a,b in zip(edges[:-1],edges[1:]):
    s=[it for it in G if a<=it['sz1280']<b]; ns.append(len(s)); sh.append([100*np.mean([it['c']==k for it in s]) for k in ['y','amb','n']])
sh=np.array(sh); x=np.arange(len(labs)); left=np.zeros(len(labs))
cols=[(C['blue'],'Both: butt'),('#c9c8c2','Disagree'),(C['orange'],'Both: not a butt')]
for j,(col,name) in enumerate(cols):
    ax.barh(x,sh[:,j],left=left,color=col,height=0.7,edgecolor='white',linewidth=1.0,label=name)
    for xi in range(len(labs)):
        if sh[xi,j]>=7: ax.text(left[xi]+sh[xi,j]/2,xi,f'{sh[xi,j]:.0f}%',ha='center',va='center',fontsize=6.8,color='white' if j!=1 else C['ink'])
    left+=sh[:,j]
ax.set_yticks(x,[f'{l} px  (n = {n})' for l,n in zip(labs,ns)]); ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_xlabel('Share of annotated butts (%)'); ax.grid(axis='y',visible=False)
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=7.2)
ax.set_title('Consensus outcome by object size (1280-px scale)',fontsize=8,loc='left',pad=16)
panel(ax,'(b)',x=-0.17,y=1.09)
save(fig,'Fig5_review')
print(sh.round(0),ns)
