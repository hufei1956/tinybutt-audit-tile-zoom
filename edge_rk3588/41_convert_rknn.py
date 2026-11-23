"""Convert ONNX -> RKNN (rk3588) with rknn-toolkit2 2.3.0. Run in the rknn230 env.
The graph is cut at the six head convolutions (box-DFL and class logits for strides 8/16/32), so the
INT8 NPU part never quantises decoded coordinates; DFL decoding, sigmoid and NMS run on the CPU.
Usage: python 41_convert_rknn.py <tag> <fold> [fp16]"""
import os, sys, re, glob, random, onnx
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tiles')); from tilelib import *  # paths: config.py
from rknn.api import RKNN
tag, fold = sys.argv[1], int(sys.argv[2]); fp16 = len(sys.argv) > 3 and sys.argv[3] == 'fp16'
OD = f'{TS}/edge_models'; onx = f'{OD}/{tag}.onnx'
if os.path.exists(f'{OD}/{tag}_{"fp16" if fp16 else "int8"}.rknn'): print('exists', tag, flush=True); sys.exit()
g = onnx.load(onx).graph
heads = [n.output[0] for n in g.node if n.op_type == 'Conv' and re.search(r'/model\.\d+/cv[23]\.\d/cv[23]\.\d\.2/Conv$', n.name)]
def key(t):  # order: scale 0 box, scale 0 cls, scale 1 box, ...
    m = re.search(r'cv([23])\.(\d)', t); return (int(m.group(2)), int(m.group(1)))
heads = sorted(heads, key=key); assert len(heads) == 6, heads
# calibration set: 100 training tiles of this fold (positives and negatives), never the validation fold
cal = f'{OD}/calib_{tag}.txt'
if not os.path.exists(cal):
    lst = [p for p in open(f'{R2}/fold_{fold}/list_base.txt').read().split()]
    try: lst += open(f'{R2}/fold_{fold}/list_randneg.txt').read().split()
    except Exception: pass
    random.Random(fold).shuffle(lst); open(cal, 'w').write('\n'.join(lst[:100]) + '\n')
r = RKNN(verbose=False)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform='rk3588', quantized_dtype='w8a8', optimization_level=3)
assert r.load_onnx(model=onx, outputs=heads) == 0
assert r.build(do_quantization=not fp16, dataset=cal) == 0
out = f'{OD}/{tag}_{"fp16" if fp16 else "int8"}.rknn'
assert r.export_rknn(out) == 0; r.release()
open(f'{OD}/{tag}_heads.txt', 'w').write('\n'.join(heads)); print('OK', out, heads, flush=True)
