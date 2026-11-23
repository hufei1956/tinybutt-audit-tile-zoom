"""Download TACO-unofficial images from Flickr originals into <TACO>/data/unofficial/.
Usage: python 30_dl_unofficial.py [cig|all] [TACO_data_dir]
  cig = only the 205 images that contain Cigarette (default); all = all 3831 images.
Skips files that already exist; failures are written to unofficial_failed.txt."""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, os, sys, io, time, subprocess, urllib.request, concurrent.futures as cf
from PIL import Image
mode = sys.argv[1] if len(sys.argv) > 1 else 'cig'
data = sys.argv[2] if len(sys.argv) > 2 else f'{TACO_DATA_DIR}'
ann = os.path.join(data, 'annotations_unofficial.json')
if not os.path.exists(ann): ann = f'{DATA_DIR}/annotations_unofficial.json'
d = json.load(open(ann))
cig = {c['id'] for c in d['categories'] if c['name'] == 'Cigarette'}
want = {a['image_id'] for a in d['annotations'] if a['category_id'] in cig}
imgs = [i for i in d['images'] if mode == 'all' or i['id'] in want]
print(f'annotations: {ann}\nmode={mode}: {len(imgs)} images -> {data}/unofficial', flush=True)
os.makedirs(os.path.join(data, 'unofficial'), exist_ok=True)
def get(im):
    out = os.path.join(data, im['file_name'])
    if os.path.exists(out) and os.path.getsize(out) > 0: return 'skip', im
    for url in [im['flickr_url'], im.get('flickr_640_url')]:
        if not url: continue
        for k in range(3):
            try:
                tmp = out + '.part'
                r = subprocess.run(['curl', '-sSfL', '--max-time', '120', '-o', tmp, url], capture_output=True, text=True)
                if r.returncode != 0: raise RuntimeError(r.stderr.strip()[:120])
                img = Image.open(tmp)
                if img.format == 'JPEG': os.replace(tmp, out)
                else:
                    ex = img.info.get('exif'); img = img.convert('RGB')
                    img.save(out, quality=95, **({'exif': ex} if ex else {})); os.remove(tmp)
                return ('ok' if url == im['flickr_url'] else 'ok640'), im
            except Exception as e:
                err = repr(e); time.sleep(6 * (k + 1))
    return 'fail:' + err, im
cnt = {}; failed = []; t0 = time.time()
with cf.ThreadPoolExecutor(int(os.environ.get('DL_THREADS', '2'))) as ex:
    for n, (st, im) in enumerate(ex.map(get, imgs), 1):
        key = st.split(':')[0]; cnt[key] = cnt.get(key, 0) + 1
        if key == 'fail': failed.append(f"{im['file_name']}\t{im['flickr_url']}\t{st}")
        if key == 'ok640': failed.append(f"{im['file_name']}\t{im['flickr_url']}\tonly 640px version")
        if n % 20 == 0 or n == len(imgs): print(f'{n}/{len(imgs)} {cnt} {time.time()-t0:.0f}s', flush=True)
open(os.path.join(data, 'unofficial_failed.txt'), 'w').write('\n'.join(failed))
print('DONE', cnt, 'failed list:', os.path.join(data, 'unofficial_failed.txt'))
