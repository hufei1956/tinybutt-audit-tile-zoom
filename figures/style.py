import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf'): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'TeX Gyre Heros','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555555','axes.linewidth':0.7,
 'xtick.color':'#555555','ytick.color':'#555555','axes.labelcolor':'#222222','text.color':'#222222',
 'axes.grid':True,'grid.color':'#e3e3e0','grid.linewidth':0.6,'axes.axisbelow':True,'legend.frameon':False,
 'savefig.dpi':400,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.6,'lines.markersize':4.5})
C={'blue':'#2a78d6','orange':'#eb6834','aqua':'#1baf7a','yellow':'#eda100','magenta':'#e87ba4','green':'#008300','gray':'#8a8a85','ink':'#222222','muted':'#6b6b66'}
FULL=6.7; HALF=3.3
U=f"{RESULTS_DIR}"; SRC=f"{FIG_SRC_DIR}"
OUT=f"{FIG_OUT_DIR}"
import os; os.makedirs(OUT,exist_ok=True)
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.png',bbox_inches='tight',pad_inches=0.03); fig.savefig(f'{OUT}/{name}.pdf',bbox_inches='tight',pad_inches=0.03); plt.close(fig)
def panel(ax,s,x=-0.02,y=1.02):
    ax.text(x,y,s,transform=ax.transAxes,fontsize=9.5,fontweight='bold',va='bottom',ha='right')
