"""Runs ON THE RK3588. Power protocol for Section 4.10: idle and workload phases of fixed length, with
wall-clock timestamps, so that an external per-second power log (meter between supply and board) can be
cut into phases afterwards. Images are decoded once and kept in memory (as in Table 12).
Phases: idle | full image, 1 core | SAHI, 3 cores | recipe, 1 core | recipe, 3 cores | idle  (repeated R times)
Usage: python 52_board_power.py model.rknn images_dir out.json [phase_s=120] [idle_s=60] [repeats=2]"""
import sys, os, json, time, glob, threading, queue, numpy as np, cv2
from rknnlite.api import RKNNLite
import importlib.util
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('bb', os.path.join(here, '42_board_bench.py'))
src = open(spec.origin).read().split('rk = RKNNLite()')[0]
argv = sys.argv; sys.argv = argv[:4]; ns = {'__file__': spec.origin, '__name__': 'bb'}; exec(src, ns); sys.argv = argv
tiles_of, letterbox, decode = ns['tiles_of'], ns['letterbox'], ns['decode']
mpath, idir, out = sys.argv[1], sys.argv[2], sys.argv[3]
PH = float(sys.argv[4]) if len(sys.argv) > 4 else 120.; ID = float(sys.argv[5]) if len(sys.argv) > 5 else 60.; REP = int(sys.argv[6]) if len(sys.argv) > 6 else 2
ctx = []
for c in [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2]:
    r = RKNNLite(); assert r.load_rknn(mpath) == 0; assert r.init_runtime(core_mask=c) == 0; ctx.append(r)
def infer(r, img, conf):
    lb, s, l, t = letterbox(img); o = r.inference(inputs=[cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)[None]]); decode(o, conf)
def run(jobs, cs):
    q = queue.Queue(); [q.put(j) for j in jobs]
    def w(r):
        while True:
            try: img, conf = q.get_nowait()
            except queue.Empty: return
            infer(r, img, conf)
    th = [threading.Thread(target=w, args=(r,)) for r in cs]; [t.start() for t in th]; [t.join() for t in th]
# images decoded once; tiles prepared once
IM = []
for p in sorted(glob.glob(f'{idir}/*.jpg')):
    img = cv2.imread(p, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION); H, W = img.shape[:2]
    t100 = [(img[y0:y1, x0:x1], 0.005) for x0, y0, x1, y1 in tiles_of(W, H)]
    im5 = cv2.resize(img, (round(W * .5), round(H * .5)), interpolation=cv2.INTER_AREA)
    t50 = [(im5[y0:y1, x0:x1], 0.005) for x0, y0, x1, y1 in tiles_of(im5.shape[1], im5.shape[0])]
    IM.append({'full': [(img, 0.001)], 'sahi': [(img, 0.001)] + t100, 'recipe': [(img, 0.001)] + t100 + t50})
for _ in range(2): run([(np.zeros((1280, 1280, 3), np.uint8), 0.5)] * 3, ctx)
WL = [('full_1core', 'full', 1), ('sahi_3core', 'sahi', 3), ('recipe_1core', 'recipe', 1), ('recipe_3core', 'recipe', 3)]
log = {'model': os.path.basename(mpath), 'n_images': len(IM), 'phase_s': PH, 'idle_s': ID, 'phases': []}
def mark(name, t0, t1, n_img=0, n_pass=0):
    e = {'phase': name, 't_start': t0, 't_end': t1, 'start_local': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)),
         'end_local': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t1)), 'n_images': n_img, 'n_passes': n_pass}
    log['phases'].append(e); json.dump(log, open(out, 'w'), indent=1)
    print(f"{e['start_local']} -> {e['end_local']}  {name:13s} images {n_img}  passes {n_pass}", flush=True)
for rep in range(REP):
    t0 = time.time(); time.sleep(ID); mark(f'idle_{rep}', t0, time.time())
    for name, key, nc in WL:
        t0 = time.time(); n = p = 0; i = 0
        while time.time() - t0 < PH:
            jobs = IM[i % len(IM)][key]; run(jobs, ctx[:nc]); n += 1; p += len(jobs); i += 1
        mark(f'{name}_{rep}', t0, time.time(), n, p)
        t0 = time.time(); time.sleep(ID / 2); mark(f'cool_{rep}', t0, time.time())
t0 = time.time(); time.sleep(ID); mark('idle_end', t0, time.time())
print('POWER DONE', flush=True)
