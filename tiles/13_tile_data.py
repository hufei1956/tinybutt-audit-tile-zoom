"""Build tile training data for one fold: positive tiles (+25% random empty tiles from train images) and a pool of
1000 random background (no-cigarette TACO) negative tiles. Labels: boxes clipped to tile, kept if >=50% visible;
tiles containing only partially visible (<50%) boxes are dropped (ambiguous)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, random, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
f=int(sys.argv[1]); rng=random.Random(100+f); D=f'{R2}/fold_{f}'
os.makedirs(f'{D}/images',exist_ok=True); os.makedirs(f'{D}/labels',exist_ok=True)
ims,by=fold_gt(f,'train'); pos=[]; emp=[]
for info in ims:
    p=f"{SO}/datasets/cigarette/fold_{f}/images/train/{info['file_name']}"; img=read_img(p,info['width'],info['height'])
    if img is None: continue
    G=np.array(by[info['id']],float).reshape(-1,4); G[:,2:]+=G[:,:2]
    for s in SCALES:
        im=scaled(img,s); H,W=im.shape[:2]; Gs=G*s
        for k,(x0,y0,x1,y1) in enumerate(tiles_of(W,H)):
            ix0=np.maximum(Gs[:,0],x0); iy0=np.maximum(Gs[:,1],y0); ix1=np.minimum(Gs[:,2],x1); iy1=np.minimum(Gs[:,3],y1)
            inter=np.maximum(0,ix1-ix0)*np.maximum(0,iy1-iy0); area=(Gs[:,2]-Gs[:,0])*(Gs[:,3]-Gs[:,1]); vis=inter/np.maximum(area,1e-6)
            keep=vis>=0.5; partial=(inter>0)&~keep
            name=f"{os.path.splitext(info['file_name'])[0]}_s{int(s*100)}_t{k}"; tw,th=x1-x0,y1-y0
            if keep.any():
                lines=[f"0 {((ix0[i]+ix1[i])/2-x0)/tw:.6f} {((iy0[i]+iy1[i])/2-y0)/th:.6f} {(ix1[i]-ix0[i])/tw:.6f} {(iy1[i]-iy0[i])/th:.6f}" for i in np.where(keep)[0]]
                pos.append((name,im[y0:y1,x0:x1],lines))
            elif not partial.any(): emp.append((name,(p,info['width'],info['height'],s,(x0,y0,x1,y1))))
def save(name,crop,lines):
    cv2.imwrite(f'{D}/images/{name}.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,95]); open(f'{D}/labels/{name}.txt','w').write('\n'.join(lines)+('\n' if lines else ''))
for name,crop,lines in pos: save(name,crop,lines)
rng.shuffle(emp); nE=int(0.25*len(pos)); base=[n for n,_,_ in pos]
for name,(p,W,H,s,(x0,y0,x1,y1)) in emp[:nE]:
    im=scaled(read_img(p,W,H),s); save(name,im[y0:y1,x0:x1],[]); base.append(name)
open(f'{D}/list_base.txt','w').write('\n'.join(f'{D}/images/{n}.jpg' for n in base)+'\n')
# random background negatives (C2)
bgs=sorted(glob.glob(f'{TS}/2_backgroud/images/*')); cand=[]
for p in bgs:
    im=cv2.imread(p)
    if im is None: continue
    for s in SCALES:
        H,W=round(im.shape[0]*s),round(im.shape[1]*s)
        for k,t in enumerate(tiles_of(W,H)): cand.append((p,s,k,t))
sel=rng.sample(cand,1000); rn=[]
for p,s,k,(x0,y0,x1,y1) in sel:
    im=scaled(cv2.imread(p),s); name=f"bgR_{os.path.splitext(os.path.basename(p))[0]}_s{int(s*100)}_t{k}"; save(name,im[y0:y1,x0:x1],[]); rn.append(name)
open(f'{D}/list_randneg.txt','w').write('\n'.join(f'{D}/images/{n}.jpg' for n in rn)+'\n')
print(f'fold {f}: pos tiles {len(pos)}, base empty {nE}, bg candidates {len(cand)}, random neg {len(rn)}',flush=True)
