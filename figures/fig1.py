import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
from style import *
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
fig,ax=plt.subplots(figsize=(FULL,3.7)); ax.set_xlim(0,24); ax.set_ylim(0,12.2); ax.axis('off')
def box(x,y,w,h,fc,ec,lw=0.9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.25',fc=fc,ec=ec,lw=lw))
def arrow(x0,y0,x1,y1,col=C['ink']): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=9,lw=1.0,color=col))
stages=[('1  Diagnose',C['gray'],'#f3f3f1',['Spatial point-\npattern statistics','Scene-prior and\nappearance probes','Injection–recovery\nby object size','Synthetic-data pilot\n(copy-paste)'],'Size and label ambiguity\ndominate; synthetic\ndata does not help'),
        ('2  Audit',C['orange'],'#fdeee7',['Cross-fold mining of\nbackground candidates','Blind double review\nof 1017 locations','Consensus labels,\nignore regions'],'30% of annotations\nambiguous (κ = 0.39);\n17% of FPs are butts'),
        ('3  Tile',C['blue'],'#e8f0fb',['Native-resolution tiles\n(1.0× and 0.5×)','Random or audited\nbackground negatives','Full image + tiles,\nmerged by NMS'],'AP50 42.0 → 55.7 (C2, 3 seeds)\n43.3 → 58.2 (consensus)\nFP/img 8.2 (SAHI) → 1.8'),
        ('4  Zoom',C['aqua'],'#e7f6ef',['Low-resolution pass\non the full image','Learned tile gate\n(gradient boosting)','Process selected\ntiles only'],'Within 1 AP50 of SAHI\nwith ~1/3 of the tiles')]
W=5.2; gap=0.75; x=0.3
for k,(t,ec,fc,steps,res) in enumerate(stages):
    box(x,3.0,W,8.0,fc,ec,1.1)
    ax.text(x+0.35,10.55,t,fontsize=8.5,fontweight='bold',va='center',color=C['ink'])
    yy=9.75
    for s in steps:
        n=s.count('\n')+1; h=0.42+0.45*n
        box(x+0.35,yy-h,W-0.7,h,'white',ec,0.7); ax.text(x+W/2,yy-h/2,s,ha='center',va='center',fontsize=6.3,linespacing=1.15)
        yy-=h+0.22
    box(x,0.15,W,2.45,'white',C['ink'],0.8); ax.text(x+W/2,1.375,res,ha='center',va='center',fontsize=6.4,linespacing=1.2,color=C['ink'])
    if k<3: arrow(x+W+0.05,7.0,x+W+gap-0.05,7.0)
    x+=W+gap
ax.text(11.85,12.0,'TACO cigarette subset: 227 images, 667 butts, 56% smaller than 16 px at 1280 input; five-fold cross-validation',ha='center',va='top',fontsize=7.2,color=C['ink'])
save(fig,'Fig1_overview')
