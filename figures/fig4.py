import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
exec(open('sel.py').read().split("out=[]")[0])
P={o['file']:o for o in json.load(open('perimg.json'))}
rows=[('cigarette093.jpg','Crowded scene, 34 butts'),('cigarette132.jpg','Textured ground, 15 butts'),('cigarette226.jpg','Tiny butts, 6 butts'),('cigarette055.jpg','Failure case, 6 butts')]
cols=['Baseline (full image)','SAHI','Ours (C2)']
fig,axs=plt.subplots(len(rows),3,figsize=(FULL,8.6),gridspec_kw=dict(wspace=0.04,hspace=0.16))
for r,(fn,lab) in enumerate(rows):
    o=P[fn]; f=o['fold']; i=o['id']
    pp={x['id']:x for x in json.load(open(f'{U}/pp/fold{f}.json'))}[i]; c=[x for x in json.load(open(f'{U}/tiles/rand_fold{f}.json')) if x['id']==i][0]
    G=np.array(pp['gt'],float).reshape(-1,4); G[:,2:]+=G[:,:2]
    preds=[arr(pp['std']), comb([arr(pp['std'])]+[arr(t['pred']) for t in pp['tiles']]), comb([arr(c['full'])]+[arr(t['pred']) for t in c['t100']]+[arr(t['pred']) for t in c['t50']])]
    img=Image.open(f'{SRC}/{fn}'); W,H=img.size
    cx,cy=(G[:,0].min()+G[:,2].max())/2,(G[:,1].min()+G[:,3].max())/2
    side=min(max(1500,1.25*max(G[:,2].max()-G[:,0].min(),G[:,3].max()-G[:,1].min())),W,H)
    x0=int(np.clip(cx-side/2,0,W-side)); y0=int(np.clip(cy-side/2,0,H-side)); x1,y1=x0+int(side),y0+int(side)
    crop=img.crop((x0,y0,x1,y1)); disp=1000; sc=disp/side; crop=crop.resize((disp,disp))
    for k,(B,S) in enumerate(preds):
        ax=axs[r,k]; ax.imshow(crop); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
        tp,fp,fnb=ev(B,S,G)
        pad=7
        for b,col,ls in [(x,C['aqua'],'-') for x in tp]+[(x,C['orange'],'-') for x in fp]+[(x,C['magenta'],(0,(2,1.2))) for x in fnb]:
            bx=(b[0]-x0)*sc; by=(b[1]-y0)*sc; bw=(b[2]-b[0])*sc; bh=(b[3]-b[1])*sc
            if bx+bw<0 or by+bh<0 or bx>disp or by>disp: continue
            ax.add_patch(Rectangle((bx-pad,by-pad),bw+2*pad,bh+2*pad,fill=False,ec=col,lw=1.1,ls=ls))
        ax.set_xlim(0,disp); ax.set_ylim(disp,0)
        ax.text(0.5,-0.015,f'TP {len(tp)}   FP {len(fp)}   FN {len(fnb)}',transform=ax.transAxes,ha='center',va='top',fontsize=7,color=C['ink'])
        if r==0: ax.set_title(cols[k],fontsize=8.5,pad=4)
        if k==0: ax.set_ylabel(f'{lab}\n({fn[:-4]}, fold {f})',fontsize=7.2,labelpad=4)
h=[Line2D([0],[0],color=C['aqua'],lw=1.6,label='True positive'),Line2D([0],[0],color=C['orange'],lw=1.6,label='False positive'),Line2D([0],[0],color=C['magenta'],lw=1.6,ls=(0,(2,1.2)),label='Missed annotation (FN)')]
fig.legend(handles=h,loc='lower center',ncol=3,bbox_to_anchor=(0.5,0.045),fontsize=7.5)
save(fig,'Fig4_qualitative_c2')
