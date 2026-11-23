"""Near-duplicate check between TACO-unofficial cigarette images and the 227 official images (difference hash, 16x16)."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import sys, os, json, glob, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
TD=f'{TACO_DATA_DIR}'; OX=f'{OUTE}/../external'; os.makedirs(OX,exist_ok=True)
def dh(p):
    im=cv2.imread(p,cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None: return None
    out=[]
    for rot in range(4):
        r=cv2.resize(np.rot90(im,rot),(17,16),interpolation=cv2.INTER_AREA); out.append((r[:,1:]>r[:,:-1]).flatten())
    return out
ann=json.load(open(f'{TD}/annotations_unofficial.json')); cig={c['id'] for c in ann['categories'] if c['name']=='Cigarette'}
ids={a['image_id'] for a in ann['annotations'] if a['category_id'] in cig}
U={i['file_name']:dh(f"{TD}/{i['file_name']}") for i in ann['images'] if i['id'] in ids}
O={os.path.basename(p):dh(p) for p in glob.glob(f'{SO}/datasets/cigarette/fold_*/images/val/*.jpg')}
res={}
for u,hu in U.items():
    if hu is None: continue
    best=min((int((hu[0]!=ho[r]).sum()),o) for o,ho in O.items() if ho for r in range(4))
    res[u]=best
d=sorted(res.items(),key=lambda x:x[1][0])
json.dump({'n_unofficial':len(res),'n_official':len(O),'closest':d[:30],'n_hamming_le_20':sum(1 for _,(h,_) in d if h<=20)},open(f'{OX}/dup_check.json','w'),indent=1)
print('dup check: closest',d[:5],flush=True)
