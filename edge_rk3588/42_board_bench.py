"""Runs ON THE RK3588 (env RK_Edge_AI, rknn-toolkit-lite2 2.3.0).
For one RKNN model and a list of validation images, runs full image (1280) + 1.0x + 0.5x tiles on the NPU,
decodes on the CPU, and writes (a) predictions in the same JSON format as the PC runs and (b) per-stage timings.
Usage: python 42_board_bench.py model.rknn images_dir out.json [core_mask: 0=auto,1=core0,7=all three]"""
import sys, os, json, time, glob, numpy as np, cv2
from rknnlite.api import RKNNLite
mpath, idir, out = sys.argv[1], sys.argv[2], sys.argv[3]; cm = int(sys.argv[4]) if len(sys.argv) > 4 else 0
TILE, OV, SCALES, STRIDES = 1280, 0.2, (1.0, 0.5), (8, 16, 32)
def tiles_of(W, H, tile=TILE, ov=OV):
    st = int(tile * (1 - ov)); ys = list(range(0, max(1, H - tile) + 1, st)); xs = list(range(0, max(1, W - tile) + 1, st))
    if ys[-1] + tile < H: ys.append(H - tile)
    if xs[-1] + tile < W: xs.append(W - tile)
    return [(max(0, x), max(0, y), min(W, max(0, x) + tile), min(H, max(0, y) + tile)) for y in ys for x in xs]
def letterbox(im, s=1280):
    h, w = im.shape[:2]; r = min(s / h, s / w); nh, nw = round(h * r), round(w * r)
    im2 = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else im
    top, left = (s - nh) // 2, (s - nw) // 2
    canvas = np.full((s, s, 3), 114, np.uint8); canvas[top:top + nh, left:left + nw] = im2
    return canvas, r, left, top
def decode(outs, conf=0.001, maxdet=300, iou=0.6):
    B, S = [], []
    for i, st in enumerate(STRIDES):
        box, cls = outs[2 * i][0].astype(np.float32), outs[2 * i + 1][0].astype(np.float32)   # (64,h,w), (1,h,w)
        h, w = cls.shape[1:]; sc = 1 / (1 + np.exp(-cls[0])); m = sc > conf
        if not m.any(): continue
        yy, xx = np.nonzero(m); d = box[:, yy, xx].reshape(4, 16, -1)
        d = np.exp(d - d.max(1, keepdims=True)); d /= d.sum(1, keepdims=True); d = (d * np.arange(16)[None, :, None]).sum(1)
        cx, cy = (xx + 0.5) * st, (yy + 0.5) * st
        B.append(np.stack([cx - d[0] * st, cy - d[1] * st, cx + d[2] * st, cy + d[3] * st], 1)); S.append(sc[yy, xx])
    if not B: return np.zeros((0, 4)), np.zeros(0)
    B, S = np.concatenate(B), np.concatenate(S); o = np.argsort(-S)[:30000]; B, S = B[o], S[o]
    k = cv2.dnn.NMSBoxes(np.c_[B[:, :2], B[:, 2:] - B[:, :2]].tolist(), S.tolist(), conf, iou)
    k = np.array(k).reshape(-1)[:maxdet]; return B[k], S[k]
SIZES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'val_sizes.json'))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'val_sizes.json')) else {}
rk = RKNNLite(); assert rk.load_rknn(mpath) == 0
assert rk.init_runtime(core_mask={0: RKNNLite.NPU_CORE_AUTO, 1: RKNNLite.NPU_CORE_0, 7: RKNNLite.NPU_CORE_0_1_2}[cm]) == 0
T = {'pre': [], 'npu': [], 'post': []}
def run(img, conf):
    t0 = time.perf_counter(); lb, r, l, t = letterbox(img); x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)[None]
    t1 = time.perf_counter(); o = rk.inference(inputs=[x]); t2 = time.perf_counter()
    b, s = decode(o, conf); b = (b - [l, t, l, t]) / r; t3 = time.perf_counter()
    T['pre'].append(t1 - t0); T['npu'].append(t2 - t1); T['post'].append(t3 - t2); return b, s
recs, per_img = [], []
files = sorted(glob.glob(f'{idir}/*.jpg'))
for _ in range(3): run(np.zeros((1280, 1280, 3), np.uint8), 0.5)   # warm-up
for k in T: T[k].clear()
for p in files:
    ts = time.perf_counter(); img = cv2.imread(p, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    exp = SIZES.get(os.path.basename(p))
    if exp and img.shape[:2] != (exp[1], exp[0]):
        im2 = cv2.imread(p)
        if im2 is not None and im2.shape[:2] == (exp[1], exp[0]): img = im2   # annotation frame = EXIF-rotated
    H, W = img.shape[:2]
    rec = {'file': os.path.basename(p), 'W': W, 'H': H}
    b, s = run(img, 0.001); rec['full'] = [[*map(lambda v: round(float(v), 1), bb), round(float(c), 4)] for bb, c in zip(b, s)]; tf = time.perf_counter()
    nt = {}
    for sc in SCALES:
        im = img if sc == 1.0 else cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
        tl = []; Tl = tiles_of(im.shape[1], im.shape[0]); nt[sc] = len(Tl)
        for x0, y0, x1, y1 in Tl:
            b, s = run(im[y0:y1, x0:x1], 0.005); b = (b + [x0, y0, x0, y0]) / sc
            tl.append({'tile': [round(v / sc) for v in (x0, y0, x1, y1)], 'pred': [[*map(lambda v: round(float(v), 1), bb), round(float(c), 4)] for bb, c in zip(b, s)]})
        rec[f't{int(sc * 100)}'] = tl
    te = time.perf_counter(); recs.append(rec)
    per_img.append({'file': rec['file'], 'full_s': tf - ts, 'all_s': te - ts, 'n_t100': nt[1.0], 'n_t50': nt[0.5]})
json.dump({'model': os.path.basename(mpath), 'core_mask': cm, 'recs': recs, 'per_image': per_img,
           'stage_ms': {k: [1000 * float(np.mean(v)), 1000 * float(np.median(v))] for k, v in T.items()}}, open(out, 'w'))
print('done', out, {k: round(1000 * float(np.median(v)), 1) for k, v in T.items()}, flush=True)
