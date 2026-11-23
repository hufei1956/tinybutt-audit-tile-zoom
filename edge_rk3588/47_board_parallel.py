"""Runs ON THE RK3588. Throughput of the tile pipeline with one RKNNLite context per NPU core (3 threads).
Usage: python 47_board_parallel.py model.rknn images_dir out.json"""
import sys, os, json, time, glob, threading, queue, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknnlite.api import RKNNLite
import importlib.util
spec = importlib.util.spec_from_file_location('bb', os.path.join(os.path.dirname(os.path.abspath(__file__)), '42_board_bench.py'))
src = open(spec.origin).read().split('rk = RKNNLite()')[0]; ns = {'__file__': spec.origin, '__name__': 'bb'}; exec(src, ns)   # reuse tiles_of, letterbox, decode
tiles_of, letterbox, decode = ns['tiles_of'], ns['letterbox'], ns['decode']
mpath, idir, out = sys.argv[1], sys.argv[2], sys.argv[3]
cores = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2]
ctx = []
for c in cores:
    r = RKNNLite(); assert r.load_rknn(mpath) == 0; assert r.init_runtime(core_mask=c) == 0; ctx.append(r)
def infer(r, img, conf):
    lb, s, l, t = letterbox(img); o = r.inference(inputs=[cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)[None]])
    b, sc = decode(o, conf); return (b - [l, t, l, t]) / s, sc
def run_parallel(jobs, cs=None):
    cs = cs or ctx
    q = queue.Queue(); [q.put(j) for j in jobs]; res = []
    def w(r):
        while True:
            try: img, conf = q.get_nowait()
            except queue.Empty: return
            res.append(infer(r, img, conf))
    th = [threading.Thread(target=w, args=(r,)) for r in cs]; [t.start() for t in th]; [t.join() for t in th]; return res
for _ in range(2): run_parallel([(np.zeros((1280, 1280, 3), np.uint8), 0.5)] * 3)
times = {'full': [], 'sahi': [], 'recipe': [], 'recipe_1core': []}
for p in sorted(glob.glob(f'{idir}/*.jpg')):
    img = cv2.imread(p, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION); H, W = img.shape[:2]
    t100 = [(img[y0:y1, x0:x1], 0.005) for x0, y0, x1, y1 in tiles_of(W, H)]
    im5 = cv2.resize(img, (round(W * .5), round(H * .5)), interpolation=cv2.INTER_AREA)
    t50 = [(im5[y0:y1, x0:x1], 0.005) for x0, y0, x1, y1 in tiles_of(im5.shape[1], im5.shape[0])]
    t0 = time.perf_counter(); run_parallel([(img, 0.001)]); t1 = time.perf_counter()
    run_parallel([(img, 0.001)] + t100); t2 = time.perf_counter()
    run_parallel([(img, 0.001)] + t100 + t50); t3 = time.perf_counter()
    run_parallel([(img, 0.001)] + t100 + t50, ctx[:1]); t4 = time.perf_counter()
    times['full'].append(t1 - t0); times['sahi'].append(t2 - t1); times['recipe'].append(t3 - t2); times['recipe_1core'].append(t4 - t3)
json.dump({k: [float(np.mean(v)), float(np.median(v))] for k, v in times.items()}, open(out, 'w'))
print('parallel s/img', {k: round(float(np.mean(v)), 3) for k, v in times.items()}, flush=True)
