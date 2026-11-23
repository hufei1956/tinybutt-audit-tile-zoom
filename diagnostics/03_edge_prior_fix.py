"""T1e: unbiased edge-prior test. For each real butt and for 20 random points in the same image, the SAME-size window
around the point is blanked (so the object's own contour can't count), then we measure distance to nearest Canny edge
and edge density in an annulus [r_in, r_in+32] px (1280 scale). Also: brightness/texture 'background type' at butt vs random."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os,sys,json,numpy as np,cv2,collections
sys.argv=[sys.argv[0]]
exec(open(f'{REPO}/diagnostics/02_image_tests.py').read().split('# ---------------------------------------------------------------- T1d')[0])
def auc(pos,neg):
    pos=np.asarray(pos); neg=np.asarray(neg); r=np.concatenate([pos,neg]).argsort().argsort()+1
    return float((r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))
P={'dist':[],'dens':[],'gstd':[]}; N={'dist':[],'dens':[],'gstd':[]}
for iid in CIGIMG:
    img,_=read_taco(iid); im,s=to1280(img); H,W=im.shape[:2]; g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    E0=cv2.Canny(g,100,200)
    for a in BYIMG[iid]:
        if a['category_id']!=59: continue
        x,y,w,h=[v*s for v in a['bbox']]; cx,cy=x+w/2,y+h/2
        pts=[(cx,cy,'P')]+[(float(RNG.uniform(w,W-w)),float(RNG.uniform(h,H-h)),'N') for _ in range(20)]
        for px,py,t in pts:
            E=E0.copy(); m=6
            E[max(0,int(py-h/2-m)):int(py+h/2+m),max(0,int(px-w/2-m)):int(px+w/2+m)]=0
            # also blank all OTHER butts' own boxes (they are objects, not context)
            for b in BYIMG[iid]:
                if b['category_id']==59:
                    bx,by,bw,bh=[v*s for v in b['bbox']]; E[max(0,int(by-m)):int(by+bh+m),max(0,int(bx-m)):int(bx+bw+m)]=0
            r_in=0.5*max(w,h)+m; yy,xx=np.ogrid[:H,:W]; d=np.sqrt((xx-px)**2+(yy-py)**2)
            ring=(d>=r_in)&(d<r_in+32)
            dist=d[E>0].min()-r_in if (E>0).any() else 999
            D=P if t=='P' else N
            D['dist'].append(max(0,dist)); D['dens'].append(float((E[ring]>0).mean()) if ring.any() else 0)
            D['gstd'].append(float(g[ring].std()) if ring.any() else 0)
res={k:{'median_butt':float(np.median(P[k])),'median_random':float(np.median(N[k])),'AUC(butt>random)':auc(P[k],N[k])} for k in P}
res['interpretation']='AUC<0.5 for dist and >0.5 for dens => butts sit closer to edges/clutter than random points'
json.dump(res,open(f'{OUT}/t1e_edge_prior.json','w'),indent=1); print(json.dumps(res,indent=1))
