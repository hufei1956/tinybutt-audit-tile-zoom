import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,os,sys
from PIL import Image
data=f'{TACO_DATA_DIR}'; d=json.load(open(f'{data}/annotations_unofficial.json'))
cig={c['id'] for c in d['categories'] if c['name']=='Cigarette'}
na={}; [na.__setitem__(a['image_id'],na.get(a['image_id'],0)+1) for a in d['annotations'] if a['category_id'] in cig]
ok=mis=0; nb=0; bad=[]
for im in d['images']:
    if im['id'] not in na: continue
    p=f"{data}/{im['file_name']}"
    if not os.path.exists(p): continue
    w,h=Image.open(p).size
    if (w,h)==(im['width'],im['height']) or (h,w)==(im['width'],im['height']): ok+=1; nb+=na[im['id']]
    else: mis+=1; bad.append((im['file_name'],w,h,im['width'],im['height']))
print('present+size ok',ok,'butts',nb,'size mismatch',mis, bad[:5])
miss=[im['file_name'] for im in d['images'] if im['id'] in na and not os.path.exists(f"{data}/{im['file_name']}")]
json.dump({'ok_images':ok,'ok_butts':nb,'size_mismatch':bad,'missing':miss},open(f'{RESULTS_DIR}/unofficial_check.json','w'),indent=1)
print('missing',len(miss))
