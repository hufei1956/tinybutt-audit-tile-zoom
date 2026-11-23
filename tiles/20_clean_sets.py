"""Build cleaned negative lists and recovered positives from the human review (rater 1).
 - list_randclean.txt : random background negative tiles without any 'y'/'u' candidate
 - list_hardclean500.txt : top-500 (by mining rank) hard negative tiles without any 'y'/'u' candidate
 - R2/recovered/: tiles (1.0x & 0.5x) around confirmed unannotated butts ('y'), labelled; tiles touching a 'u' candidate are skipped
 - list_recpos.txt (shared by all folds; background images never appear in any val fold)"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, json, re, glob, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
RV=f'{RESULTS_DIR}/review'
L=json.load(open(f'{RV}/review_labels_r1.json')); C={c['id']:c for c in json.load(open(f'{RV}/candidates.json'))}; T=json.load(open(f'{RV}/tiles.json'))
bad=lambda key: any(L.get(c) in ('y','u') for c in T.get(key,[]))
stats={}
for f in range(1,6):
    D=f'{R2}/fold_{f}'
    rn=open(f'{D}/list_randneg.txt').read().split(); hn=open(f'{D}/list_hardneg.txt').read().split()
    key=lambda p: f'f{f}:'+os.path.splitext(os.path.basename(p))[0]
    rc=[p for p in rn if not bad(key(p))]; hc=[p for p in hn if not bad(key(p))][:500]
    open(f'{D}/list_randclean.txt','w').write('\n'.join(rc)+'\n'); open(f'{D}/list_hardclean500.txt','w').write('\n'.join(hc)+'\n')
    stats[f]=dict(rand_kept=len(rc),rand_removed=len(rn)-len(rc),hard_removed_in_all=sum(1 for p in hn if bad(key(p))),hard_kept=len(hc))
# recovered positives
bgpath={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(f'{TS}/2_backgroud/images/*')}
by=collections.defaultdict(lambda: {'y':[],'u':[]})
for cid,v in L.items():
    if v in ('y','u'): by[C[cid]['stem']][v].append(C[cid]['box'])
OD=f'{R2}/recovered'; os.makedirs(f'{OD}/images',exist_ok=True); os.makedirs(f'{OD}/labels',exist_ok=True); lst=[]; nbox=0
for stem,d in by.items():
    if not d['y']: continue
    img=cv2.imread(bgpath[stem]); Y=np.array(d['y'],float); U=np.array(d['u'],float).reshape(-1,4)
    for s in SCALES:
        im=scaled(img,s); H,W=im.shape[:2]; Ys=Y*s; Us=U*s
        for k,(x0,y0,x1,y1) in enumerate(tiles_of(W,H)):
            def vis(B):
                ix0=np.maximum(B[:,0],x0); iy0=np.maximum(B[:,1],y0); ix1=np.minimum(B[:,2],x1); iy1=np.minimum(B[:,3],y1)
                inter=np.maximum(0,ix1-ix0)*np.maximum(0,iy1-iy0); return inter/np.maximum((B[:,2]-B[:,0])*(B[:,3]-B[:,1]),1e-6),(ix0,iy0,ix1,iy1)
            vy,(ix0,iy0,ix1,iy1)=vis(Ys); keep=vy>=0.5
            if not keep.any() or ((vy>0)&~keep).any(): continue
            if len(Us) and (vis(Us)[0]>0).any(): continue
            tw,th=x1-x0,y1-y0; name=f'rec_{stem}_s{int(s*100)}_t{k}'
            cv2.imwrite(f'{OD}/images/{name}.jpg',im[y0:y1,x0:x1],[cv2.IMWRITE_JPEG_QUALITY,95])
            open(f'{OD}/labels/{name}.txt','w').write('\n'.join(f"0 {((ix0[i]+ix1[i])/2-x0)/tw:.6f} {((iy0[i]+iy1[i])/2-y0)/th:.6f} {(ix1[i]-ix0[i])/tw:.6f} {(iy1[i]-iy0[i])/th:.6f}" for i in np.where(keep)[0])+'\n')
            lst.append(f'{OD}/images/{name}.jpg'); nbox+=int(keep.sum())
open(f'{R2}/list_recpos.txt','w').write('\n'.join(lst)+'\n')
stats['recovered']=dict(images=sum(1 for d in by.values() if d['y']),tiles=len(lst),boxes_in_tiles=nbox)
json.dump(stats,open(f'{RV}/clean_sets_stats.json','w'),indent=1); print(json.dumps(stats,indent=1))
