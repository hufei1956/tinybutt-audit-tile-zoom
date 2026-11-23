import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
from PIL import Image
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
def tiles_of(W,H,tile=1280,ov=0.2):
    st=int(tile*(1-ov)); ys=list(range(0,max(1,H-tile)+1,st)); xs=list(range(0,max(1,W-tile)+1,st))
    if ys[-1]+tile<H: ys.append(H-tile)
    if xs[-1]+tile<W: xs.append(W-tile)
    return [(max(0,x),max(0,y),min(W,max(0,x)+tile),min(H,max(0,y)+tile)) for y in ys for x in xs]
fn='cigarette093.jpg'; img=Image.open(f'{SRC}/{fn}'); W,H=img.size
GT={}
for f in range(1,6):
    v=json.load(open(f'{U}/pp/fold_{f}_val.json')); ii={i['id']:i['file_name'] for i in v['images']}
    for a in v['annotations']: GT.setdefault(ii[a['image_id']],[]).append(a['bbox'])
G=np.array(GT[fn]); cen=G[:,:2]+G[:,2:]/2
fig=plt.figure(figsize=(FULL,5.4)); gs=fig.add_gridspec(2,3,height_ratios=[3.1,1.9],width_ratios=[1,1,0.75],wspace=0.08,hspace=0.12)
pal=[C['blue'],C['orange'],C['aqua'],C['magenta'],C['yellow']]
def show(ax,scale,title):
    w,h=int(W*scale),int(H*scale); s=600/max(W,H)
    ax.imshow(img.resize((int(W*s),int(H*s)))); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    T=tiles_of(w,h)
    for k,(x0,y0,x1,y1) in enumerate(T):
        has=((cen[:,0]*scale>=x0)&(cen[:,0]*scale<x1)&(cen[:,1]*scale>=y0)&(cen[:,1]*scale<y1)).any()
        col=pal[k%len(pal)]; inset=k*0.8
        ax.add_patch(Rectangle((x0/scale*s+inset,y0/scale*s+inset),(x1-x0)/scale*s-2*inset,(y1-y0)/scale*s-2*inset,fill=False,ec=col,lw=1.3,ls='-' if has else (0,(3,2))))
    ax.set_title(title+f': {w}×{h} px\n→ {len(T)} tiles of 1280 px (20% overlap)',fontsize=7.2,pad=3)
    return T
ax=fig.add_subplot(gs[0,0]); T1=show(ax,1.0,'1.0× (native)'); panel(ax,'(a)',x=0.0,y=1.06)
ax=fig.add_subplot(gs[0,1]); T5=show(ax,0.5,'0.5×')
ax=fig.add_subplot(gs[0,2]); s=600/max(W,H); ax.imshow(img.resize((int(W*s),int(H*s)))); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for sp in ax.spines.values(): sp.set_edgecolor(C['ink']); sp.set_linewidth(1.0)
ax.set_title('Full image\nresized to 1280 px',fontsize=7.2,pad=3)
ax.text(0.5,-0.05,'solid: tile contains a butt\ndashed: background only',transform=ax.transAxes,ha='center',va='top',fontsize=6.5,color=C['muted'])
ax=fig.add_subplot(gs[1,:]); ax.set_xlim(0,21); ax.set_ylim(0,6); ax.axis('off'); panel(ax,'(b)',x=0.0,y=0.98)
def box(x,y,w,h,txt,fc,ec,fs=6.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.2',fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=C['ink'],linespacing=1.25)
def arrow(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=8,lw=0.9,color=C['ink']))
ax.text(0.6,5.7,'Training',fontsize=7.8,fontweight='bold',va='top'); ax.text(11.2,5.7,'Inference',fontsize=7.8,fontweight='bold',va='top')
box(0.3,3.0,4.9,2.0,'Positive tiles\n(≥1 butt centre),\n1.0× and 0.5×','#e8f0fb',C['blue'])
box(0.3,0.3,4.9,2.2,'Background tiles:\nrandom (C2) or audited\nhard negatives (C4, C5)','#fdeee7',C['orange'])
box(6.2,1.6,3.6,2.2,'YOLO11s\n1280 input\n100 epochs','#f3f3f1',C['gray'])
arrow(5.2,4.0,6.2,3.2); arrow(5.2,1.4,6.2,2.2)
box(11.2,4.0,2.6,1.1,'Full image','#f3f3f1',C['gray']); box(11.2,2.45,2.6,1.1,'1.0× tiles','#e8f0fb',C['blue']); box(11.2,0.9,2.6,1.1,'0.5× tiles','#e8f0fb',C['blue'])
box(15.0,1.6,5.4,2.2,'Map boxes to image\ncoordinates → union →\nclass-wise NMS (IoU 0.5)','#e7f6ef',C['aqua'])
for y in [4.55,3.0,1.45]: arrow(13.8,y,15.0,2.7)
arrow(9.8,2.7,11.2,2.7); ax.text(10.5,3.0,'same\nmodel',fontsize=6.2,color=C['muted'],ha='center',va='bottom')
save(fig,'Fig3_tiling')
