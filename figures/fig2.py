import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
import json,numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
o=json.load(open(f'{DATA_DIR}/taco_annotations.json'))
cid=[c['id'] for c in o['categories'] if c['name']=='Cigarette'][0]; im={i['id']:i for i in o['images']}
A=[a for a in o['annotations'] if a['category_id']==cid]
sz=np.array([np.sqrt(a['bbox'][2]*a['bbox'][3])*1280/max(im[a['image_id']]['width'],im[a['image_id']]['height']) for a in A])
import collections; per=collections.Counter(a['image_id'] for a in A)
# fold val gt for examples
GT={}
for f in range(1,6):
    v=json.load(open(f'{U}/pp/fold_{f}_val.json')); ii={i['id']:i['file_name'] for i in v['images']}
    for a in v['annotations']: GT.setdefault(ii[a['image_id']],[]).append(a['bbox'])
ex=[('cigarette155.jpg','1 butt'),('cigarette014.jpg','6 butts'),('cigarette093.jpg','34 butts')]
fig=plt.figure(figsize=(FULL,4.5))
gs=fig.add_gridspec(2,3,height_ratios=[1.15,1],hspace=0.32,wspace=0.28)
for k,(fn,lab) in enumerate(ex):
    ax=fig.add_subplot(gs[0,k]); img=Image.open(f'{SRC}/{fn}'); W,H=img.size; s=900/max(W,H)
    ax.imshow(img.resize((int(W*s),int(H*s)))); ax.set_axis_off(); ax.grid(False)
    for x,y,w,h in GT[fn]:
        ax.add_patch(Rectangle((x*s-6,y*s-6),w*s+12,h*s+12,fill=False,ec='#ffd23f',lw=1.0))
    ax.set_title(f'{lab} ({W}×{H})',fontsize=7.5,color=C['ink'],pad=3)
    panel(ax,'(a)' if k==0 else '',x=0.0)
    if k==0:  # zoom inset of the single tiny butt
        x,y,w,h=GT[fn][0]; cx,cy=x+w/2,y+h/2; r=max(w,h)*3
        ins=ax.inset_axes([0.55,0.02,0.43,0.43]); ins.imshow(img.crop((int(cx-r),int(cy-r),int(cx+r),int(cy+r)))); ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values(): sp.set_edgecolor('#ffd23f'); sp.set_linewidth(1.2)
ax=fig.add_subplot(gs[1,0:2])
bins=np.arange(0,max(64,sz.max())+2,2); bins=np.r_[np.arange(0,64,2),[sz.max()+1]]
ax.hist(np.clip(sz,0,63.9),bins=np.arange(0,66,2),color=C['blue'],edgecolor='white',linewidth=0.6)
ax.set_ylim(0,100); ax.axvline(16,color=C['ink'],lw=0.9,ls='--'); ax.axvline(8,color=C['muted'],lw=0.8,ls=':')
ax.text(16.6,95,'56.1% < 16 px',fontsize=7,color=C['ink'])
ax.text(7.5,84,'10.5%\n< 8 px',fontsize=7,color=C['muted'],ha='right')
ax.set_xlabel('Butt size at 1280-px input (√area, px; last bin ≥ 64)'); ax.set_ylabel('Instances'); ax.set_xlim(0,66)
panel(ax,'(b)',x=-0.05)
ax=fig.add_subplot(gs[1,2])
n=np.array(list(per.values())); edges=[1,2,3,4,6,11,21,35]; labs=['1','2','3','4–5','6–10','11–20','21–34']
cnt=[((n>=a)&(n<b)).sum() for a,b in zip(edges[:-1],edges[1:])]; inst=[n[(n>=a)&(n<b)].sum() for a,b in zip(edges[:-1],edges[1:])]
xs=np.arange(len(labs)); ax.bar(xs,inst,color=C['blue'],width=0.75,edgecolor='white',linewidth=0.6)
for x,c_,v in zip(xs,cnt,inst): ax.text(x,v+3,f'{c_}',ha='center',fontsize=6.5,color=C['muted'])
ax.set_xticks(xs,labs,rotation=40,fontsize=6.5,ha='right',rotation_mode='anchor'); ax.set_xlabel('Butts per image'); ax.set_ylabel('Instances in such images')
ax.set_ylim(0,195)
panel(ax,'(c)',x=-0.12)
save(fig,'Fig2_dataset')
