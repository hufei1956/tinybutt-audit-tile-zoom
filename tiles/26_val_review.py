"""Validation-set double review (blind): (A) every annotated cigarette butt in the 5 val folds and
(B) C5 'false positives' on val images (merged full+1.0x+0.5x tiles, NMS 0.5, conf>=0.2, IoU<=0.1 with every GT box).
A and B are shuffled together so raters cannot tell annotation from model output.
Outputs out/valreview/: sprite_XXX.jpg (10x10 of 192px), val_items.json"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os, sys, json, random, collections, numpy as np, cv2
sys.path.insert(0,os.path.dirname(__file__)); from tilelib import *
O=f'{RESULTS_DIR}'; OD=f'{O}/valreview'; os.makedirs(OD,exist_ok=True)
def nms(B,S,thr=0.5):
    o=np.argsort(-S); keep=[]; x1,y1,x2,y2=B.T; ar=(x2-x1)*(y2-y1)
    while len(o):
        i=o[0]; keep.append(i); xx1=np.maximum(x1[i],x1[o[1:]]); yy1=np.maximum(y1[i],y1[o[1:]]); xx2=np.minimum(x2[i],x2[o[1:]]); yy2=np.minimum(y2[i],y2[o[1:]])
        I=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1); o=o[1:][I/(ar[i]+ar[o[1:]]-I+1e-9)<thr]
    return np.array(keep,int)
items=[]
for g in range(1,6):
    gt=json.load(open(f'{SO}/output/fold_{g}_val.json')); ims={i['id']:i for i in gt['images']}; by=collections.defaultdict(list)
    for a in gt['annotations']: by[a['image_id']].append(a['bbox'])
    preds={r['id']:r for r in json.load(open(f'{O}/tiles/c5_fold{g}.json'))}
    for iid,info in ims.items():
        G=np.array(by[iid],float).reshape(-1,4); G[:,2:]+=G[:,:2]; L=max(info['width'],info['height'])
        for b in G: items.append(dict(fold=g,img=iid,file=info['file_name'],W=info['width'],H=info['height'],box=[float(v) for v in b],src='G',score=None,sz1280=float(np.sqrt((b[2]-b[0])*(b[3]-b[1]))*1280/L)))
        r=preds[iid]; P=[r['full']]+[t['pred'] for t in r['t100']]+[t['pred'] for t in r['t50']]
        A=np.array([x for p in P for x in p],float).reshape(-1,5)
        if not len(A): continue
        k=nms(A[:,:4],A[:,4])[:300]; A=A[k]; A=A[A[:,4]>=0.2]
        for d in A:
            b=d[:4]
            if len(G):
                ix=np.maximum(0,np.minimum(b[2],G[:,2])-np.maximum(b[0],G[:,0])); iy=np.maximum(0,np.minimum(b[3],G[:,3])-np.maximum(b[1],G[:,1])); I=ix*iy
                if (I/((b[2]-b[0])*(b[3]-b[1])+(G[:,2]-G[:,0])*(G[:,3]-G[:,1])-I+1e-9)).max()>0.1: continue
            items.append(dict(fold=g,img=iid,file=info['file_name'],W=info['width'],H=info['height'],box=[float(v) for v in b],src='P',score=float(d[4]),sz1280=float(np.sqrt((b[2]-b[0])*(b[3]-b[1]))*1280/L)))
random.Random(7).shuffle(items)
for i,it in enumerate(items): it['id']=f'v{i:05d}'; it['sheet']=i//100; it['idx']=i%100
S=192; Gs=10; sheet=None; cache={}
for i,it in enumerate(items):
    if i%100==0:
        if sheet is not None: cv2.imwrite(f'{OD}/sprite_{i//100-1:03d}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,82])
        sheet=np.zeros((Gs*S,Gs*S,3),np.uint8)
    key=(it['fold'],it['file'])
    if key not in cache:
        if len(cache)>30: cache.clear()
        cache[key]=read_img(f"{SO}/datasets/cigarette/fold_{it['fold']}/images/val/{it['file']}",it['W'],it['H'])
    im=cache[key]; x0,y0,x1,y1=it['box']; bw,bh=x1-x0,y1-y0; cx,cy=(x0+x1)/2,(y0+y1)/2
    side=int(max(5*max(bw,bh),220)); P=cv2.copyMakeBorder(im,side,side,side,side,cv2.BORDER_CONSTANT,value=(40,40,40))
    ax,ay=int(cx-side/2)+side,int(cy-side/2)+side; cr=cv2.resize(P[ay:ay+side,ax:ax+side],(S,S),interpolation=cv2.INTER_AREA)
    k=S/side; bx0,by0=(x0-(cx-side/2))*k-4,(y0-(cy-side/2))*k-4; bx1,by1=(x1-(cx-side/2))*k+4,(y1-(cy-side/2))*k+4; Lb=max(6,int(0.25*min(bx1-bx0,by1-by0)))
    for (px,py,dx,dy) in [(bx0,by0,1,1),(bx1,by0,-1,1),(bx0,by1,1,-1),(bx1,by1,-1,-1)]:
        px,py=int(px),int(py); cv2.line(cr,(px,py),(px+dx*Lb,py),(0,215,255),2); cv2.line(cr,(px,py),(px,py+dy*Lb),(0,215,255),2)
    j=i%100; sheet[(j//Gs)*S:(j//Gs+1)*S,(j%Gs)*S:(j%Gs+1)*S]=cr
cv2.imwrite(f'{OD}/sprite_{(len(items)-1)//100:03d}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,82])
json.dump(items,open(f'{OD}/val_items.json','w'))
c=collections.Counter(it['src'] for it in items); print('items',len(items),dict(c),'sheets',(len(items)+99)//100); print('VAL REVIEW DONE')
