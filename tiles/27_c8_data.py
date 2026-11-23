"""C8 data (ambiguity-aware labels from the validation double review), one fold.
For every TRAIN image of fold f (each was reviewed when it was a val image of another fold):
  keep  = annotated boxes both raters call butt + model-FP boxes both raters call butt (recovered butts)
  paint = annotated boxes NOT unanimously butt + model-FP boxes with any butt/unsure vote  -> inpainted (ignore)
Positive tiles rebuilt exactly as in 13_tile_data (1.0x/0.5x, 1280 tiles, >=50% visible); negatives = C4 lists."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, json, random, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
f=int(sys.argv[1]); rng=random.Random(800+f); D=f'{R2}/c8_f{f}'
os.makedirs(f'{D}/images',exist_ok=True); os.makedirs(f'{D}/labels',exist_ok=True)
VR=f'{RESULTS_DIR}/valreview'
items=json.load(open(f'{VR}/val_items.json')); VL=json.load(open(f'{VR}/val_labels.json')); r1,r2=VL['r1'],VL['r2']
byfile=collections.defaultdict(list)
for it in items: byfile[it['file']].append(it)
ims,by=fold_gt(f,'train'); st=collections.Counter(); pos=[]; emp=[]
for info in ims:
    p=f"{SO}/datasets/cigarette/fold_{f}/images/train/{info['file_name']}"; img=read_img(p,info['width'],info['height'])
    G=np.array(by[info['id']],float).reshape(-1,4); G[:,2:]+=G[:,:2]; keep=[]; paint=[]
    its=byfile[info['file_name']]
    for g in G:
        m=[it for it in its if it['src']=='G' and np.allclose(it['box'],g,atol=0.6)]
        if m and not (r1[m[0]['id']]=='y' and r2[m[0]['id']]=='y'): paint.append(g); st['gt_ignored']+=1
        else: keep.append(g); st['gt_kept']+=1; st['gt_unmatched']+= (0 if m else 1)
    for it in its:
        if it['src']!='P': continue
        a,b=r1[it['id']],r2[it['id']]
        if a=='y' and b=='y': keep.append(np.array(it['box'])); st['recovered']+=1
        elif a!='n' or b!='n': paint.append(np.array(it['box'])); st['p_ignored']+=1
    img=img.copy()
    if paint:
        mask=np.zeros(img.shape[:2],np.uint8)
        for b in paint:
            x0,y0,x1,y1=[int(round(v)) for v in b]; pad=max(3,int(0.15*max(x1-x0,y1-y0)))
            cv2.rectangle(mask,(max(0,x0-pad),max(0,y0-pad)),(min(img.shape[1]-1,x1+pad),min(img.shape[0]-1,y1+pad)),255,-1)
        img=cv2.inpaint(img,mask,5,cv2.INPAINT_TELEA)
    K=np.array(keep,float).reshape(-1,4)
    for s in SCALES:
        im=scaled(img,s); H,W=im.shape[:2]; Gs=K*s
        for k,(x0,y0,x1,y1) in enumerate(tiles_of(W,H)):
            ix0=np.maximum(Gs[:,0],x0); iy0=np.maximum(Gs[:,1],y0); ix1=np.minimum(Gs[:,2],x1); iy1=np.minimum(Gs[:,3],y1)
            inter=np.maximum(0,ix1-ix0)*np.maximum(0,iy1-iy0); area=(Gs[:,2]-Gs[:,0])*(Gs[:,3]-Gs[:,1]); vis=inter/np.maximum(area,1e-6)
            kp=vis>=0.5; partial=(inter>0)&~kp; name=f"{os.path.splitext(info['file_name'])[0]}_s{int(s*100)}_t{k}"; tw,th=x1-x0,y1-y0
            if kp.any():
                lines=[f"0 {((ix0[i]+ix1[i])/2-x0)/tw:.6f} {((iy0[i]+iy1[i])/2-y0)/th:.6f} {(ix1[i]-ix0[i])/tw:.6f} {(iy1[i]-iy0[i])/th:.6f}" for i in np.where(kp)[0]]
                pos.append(name); cv2.imwrite(f'{D}/images/{name}.jpg',im[y0:y1,x0:x1],[cv2.IMWRITE_JPEG_QUALITY,95]); open(f'{D}/labels/{name}.txt','w').write('\n'.join(lines)+'\n')
            elif not partial.any(): emp.append((name,im[y0:y1,x0:x1].copy()) if rng.random()<0.35 else (name,None))
nE=int(0.25*len(pos)); emp=[e for e in emp if e[1] is not None]; rng.shuffle(emp)
for name,crop in emp[:nE]: cv2.imwrite(f'{D}/images/{name}.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,95]); open(f'{D}/labels/{name}.txt','w').write('')
FD=f'{R2}/fold_{f}'
for p in open(f'{FD}/list_randclean.txt').read().split()+open(f'{FD}/list_hardclean500.txt').read().split():
    n=os.path.splitext(os.path.basename(p))[0]; dst=f'{D}/images/{n}.jpg'
    if not os.path.exists(dst): os.symlink(p,dst)
    open(f'{D}/labels/{n}.txt','w').write('')
st['pos_tiles']=len(pos); st['empty_tiles']=min(nE,len(emp)); print('fold',f,dict(st),flush=True)
json.dump(dict(st),open(f'{OUTE}/c8_data_f{f}.json','w'))
