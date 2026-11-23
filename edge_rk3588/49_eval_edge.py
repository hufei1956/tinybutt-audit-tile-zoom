"""Sec. 4.10: accuracy and latency of the RK3588 runs (Tables 11-12). Run on the PC after 46_edge_all.sh and 48_run_parallel.sh.
Board accuracy uses exactly the metric code of the external test (external_test/39_eval_external.py, P0 protocol).
Inputs: results/edge/board/*.json (from 42/47), results/pp/fold{f}.json and fold_{f}_val.json (diagnostics/11),
results/tiles/rand_fold{f}.json (tiles/14, C2 seed 0). Output: results/edge/edge_summary.json"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json, glob, os, numpy as np
from scipy import stats
_src=open(os.path.join(REPO,'external_test','39_eval_external.py')).read()
exec(_src.split('RES={}')[0])          # iou1, nms, arr, comb, match, prep, AP, metrics, BSF
E=f'{RESULTS_DIR}/edge'; B=f'{E}/board'; U=RESULTS_DIR
def load_board(fn,fold):
    d=json.load(open(fn)); val=json.load(open(f'{U}/pp/fold_{fold}_val.json'))
    im={i['file_name']:i for i in val['images']}; gt={}
    for a in val['annotations']: gt.setdefault(a['image_id'],[]).append(a['bbox'])
    recs=[]
    for r in d['recs']:
        i=im[r['file']]; assert (r['W'],r['H'])==(i['width'],i['height']),r['file']   # EXIF orientation check
        r['gt']=gt.get(i['id'],[]); recs.append(prep(r))
    return d,recs
res={}
for f in range(1,6):
    _,rr=load_board(f'{B}/real_f{f}_int8_val_f{f}_c0.json',f); _,rc=load_board(f'{B}/rand_f{f}_int8_val_f{f}_c0.json',f)
    res.setdefault('INT8 baseline full',[]).append(metrics(rr,BSF['full'])); res.setdefault('INT8 SAHI',[]).append(metrics(rr,BSF['sahi'])); res.setdefault('INT8 C2',[]).append(metrics(rc,BSF['tile']))
    pp=[prep(r) for r in json.load(open(f'{U}/pp/fold{f}.json'))]; c2=[prep(r) for r in json.load(open(f'{U}/tiles/rand_fold{f}.json'))]
    res.setdefault('PC baseline full',[]).append(metrics(pp,lambda r:arr(r['std']))); res.setdefault('PC SAHI',[]).append(metrics(pp,lambda r:comb([arr(r['std'])]+[arr(t['pred']) for t in r['tiles']])))
    res.setdefault('PC C2',[]).append(metrics(c2,BSF['tile']))
out={}
for k,v in res.items():
    out[k]={m:float(np.mean([x[m] for x in v])) for m in v[0]}; out[k]['ap_folds']=[x['all'] for x in v]
    print(f"{k:20s} AP50 {out[k]['all']:.1f} tiny {out[k]['tiny']:.1f} recall {out[k]['recall']:.1f} FP {out[k]['fpi']:.2f}")
for a,b in [('INT8 C2','PC C2'),('INT8 SAHI','PC SAHI'),('INT8 baseline full','PC baseline full'),('INT8 C2','INT8 SAHI'),('INT8 C2','INT8 baseline full')]:
    x,y=np.array(out[a]['ap_folds']),np.array(out[b]['ap_folds']); print(a,'-',b,round((x-y).mean(),1),(x>y).sum(),'p=%.3f'%stats.ttest_rel(x,y).pvalue)
lat={}
for fn in sorted(glob.glob(f'{B}/*_val_f*_c*.json')):
    d=json.load(open(fn)); pi=d['per_image']; st=d['stage_ms']; inf=sum(v[0] for v in st.values())
    n1=np.mean([p['n_t100'] for p in pi]); n5=np.mean([p['n_t50'] for p in pi])
    lat[os.path.basename(fn)]={'npu_ms':st['npu'][0],'pre_ms':st['pre'][0],'post_ms':st['post'][0],'per_inf_ms':inf,'full_s':float(np.mean([p['full_s'] for p in pi])),
        'all_s':float(np.mean([p['all_s'] for p in pi])),'n_t100':float(n1),'n_t50':float(n5),'sahi_s_est':(1+n1)*inf/1000,'gate27_s_est':(1+0.27*n1)*inf/1000}
for k,v in lat.items(): print(k,{a:round(b,3) for a,b in v.items()})
par=glob.glob(f'{B}/parallel_*.json')
if par: print('3-core parallel s/img (mean, median):',json.load(open(par[0])))
json.dump({'acc':out,'lat':lat,'parallel':json.load(open(par[0])) if par else None},open(f'{E}/edge_summary.json','w'),indent=1)
