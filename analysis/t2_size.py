"""T2: object size & count realism. Real (TACO cig) vs synthetic pool vs selected subset, at training scale (long side=1280).
Also: does real size depend on vertical position (perspective) -> justifies depth-aware scale?"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, numpy as np, sys, collections
from scipy import stats
D=sys.argv[1]; OUT=sys.argv[2]
def load(path,cat=None):
    d=json.load(open(path)); im={i['id']:i for i in d['images']}
    rows=[]
    for a in d['annotations']:
        if cat is not None and a['category_id']!=cat: continue
        i=im.get(a['image_id']); 
        if i is None: continue
        W,H=i['width'],i['height']; L=max(W,H); x,y,w,h=a['bbox']; s=1280/L
        rows.append((a['image_id'],max(w,h)*s,np.sqrt(w*h)*s,(y+h/2)/H,W,H))
    return np.array(rows,float)
real=load(f'{D}/taco_annotations.json',59); pool=load(f'{D}/annotations_synthe.json'); sel=load(f'{D}/selected_images_annoations.json')
res={}
def desc(x): return {'n':len(x),'P5':np.percentile(x,5),'P25':np.percentile(x,25),'median':np.median(x),'P75':np.percentile(x,75),'P95':np.percentile(x,95)}
for name,X in [('real',real),('synth_pool',pool),('synth_selected',sel)]:
    sq=X[:,2]; cnt=np.array(list(collections.Counter(X[:,0]).values()))
    res[name]={'maxside_px@1280':desc(X[:,1]),'sqrt_area_px@1280':desc(sq),
      'COCO_bins@1280(tiny<16,small<32,med<96,large)':[float(np.mean(sq<16)),float(np.mean((sq>=16)&(sq<32))),float(np.mean((sq>=32)&(sq<96))),float(np.mean(sq>=96))],
      'objs_per_image':{'mean':cnt.mean(),'max':int(cnt.max()),'hist':np.bincount(cnt).tolist()[:12]},
      'spearman_size_vs_y':stats.spearmanr(X[:,3],X[:,1])}
for name in ['synth_pool','synth_selected']:
    X={'synth_pool':pool,'synth_selected':sel}[name]
    res[name]['KS_vs_real_maxside']=stats.ks_2samp(real[:,1],X[:,1]); res[name]['W1_vs_real_px']=stats.wasserstein_distance(real[:,1],X[:,1])
# within-image size-vs-y for real images with >=3 objects (perspective inside an image)
rho=[]
for i in np.unique(real[:,0]):
    Z=real[real[:,0]==i]
    if len(Z)>=4: rho.append(stats.spearmanr(Z[:,3],Z[:,1])[0])
res['real_within_image_rho_size_y']={'n_img':len(rho),'mean':float(np.nanmean(rho)),'median':float(np.nanmedian(rho)),'frac_positive':float(np.mean(np.array(rho)>0))}
res['real_img_sizes']=collections.Counter(zip(real[:,4].astype(int),real[:,5].astype(int))).most_common(5)
res['synth_img_sizes']=collections.Counter(zip(pool[:,4].astype(int),pool[:,5].astype(int))).most_common(5)
json.dump(res,open(f'{OUT}/t2_size.json','w'),indent=1,default=lambda o: o.tolist() if hasattr(o,'tolist') else (list(o) if isinstance(o,tuple) else float(o)))
for k,v in res.items():
    print('##',k)
    if isinstance(v,dict):
        for kk,vv in v.items(): print('  ',kk,vv)
    else: print('  ',v)
