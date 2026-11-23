import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json,numpy as np
U=f"{RESULTS_DIR}"
def iou(b,G):
    if len(G)==0: return np.zeros(0)
    x1=np.maximum(b[0],G[:,0]);y1=np.maximum(b[1],G[:,1]);x2=np.minimum(b[2],G[:,2]);y2=np.minimum(b[3],G[:,3])
    X=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None); return X/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-X+1e-9)
def nms(B,S,t=0.5):
    o=np.argsort(-S);keep=[]
    while len(o):
        i=o[0];keep.append(i);o=o[1:][iou(B[i],B[o[1:]] if False else B[o[1:]])<t] if len(o)>1 else []
    return np.array(keep,int)
def nms(B,S,t=0.5):
    o=list(np.argsort(-S));keep=[]
    while o:
        i=o.pop(0);keep.append(i)
        if o: o=[j for j,v in zip(o,iou(B[i],B[o])) if v<t]
    return np.array(keep,int)
def arr(L): a=np.array(L,float).reshape(-1,5); return a[:,:4],a[:,4]
def comb(parts):
    B=np.concatenate([p[0] for p in parts]);S=np.concatenate([p[1] for p in parts]);k=nms(B,S)[:300];return B[k],S[k]
def ev(B,S,G,th=0.25):
    m=S>=th;B,S=B[m],S[m];o=np.argsort(-S);used=set();tp=[];fp=[]
    for i in o:
        io=iou(B[i],G); j=int(io.argmax()) if len(io) else -1
        if j>=0 and io[j]>=0.5 and j not in used: used.add(j);tp.append(B[i])
        else: fp.append(B[i])
    fn=[G[j] for j in range(len(G)) if j not in used]
    return tp,fp,fn
out=[]
for f in range(1,6):
    val=json.load(open(f'{U}/pp/fold_{f}_val.json')); fn={i['id']:i['file_name'] for i in val['images']}
    pp={r['id']:r for r in json.load(open(f'{U}/pp/fold{f}.json'))}
    c5={r['id']:r for r in json.load(open(f'{U}/tiles/c5_fold{f}.json'))}
    for i,r in pp.items():
        G=np.array(r['gt'],float).reshape(-1,4);G[:,2:]+=G[:,:2]
        base=arr(r['std']); sahi=comb([arr(r['std'])]+[arr(t['pred']) for t in r['tiles']])
        c=c5[i]; c5p=comb([arr(c['full'])]+[arr(t['pred']) for t in c['t100']]+[arr(t['pred']) for t in c['t50']])
        res={k:[len(x) for x in ev(*v,G)] for k,v in {'base':base,'sahi':sahi,'c5':c5p}.items()}
        out.append(dict(fold=f,id=i,file=fn[i],W=r['W'],H=r['H'],n=len(G),**res))
json.dump(out,open('perimg.json','w'))
cand=[o for o in out if o['n']>=4]
cand.sort(key=lambda o:-( (o['c5'][0]-o['base'][0]) - 0.5*o['c5'][1] + 0.3*(o['sahi'][1]-o['c5'][1])))
for o in cand[:12]: print(o)
