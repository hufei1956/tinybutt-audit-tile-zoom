"""T3b: is the real-vs-synthetic gap about the OBJECT or the SCENE?
 A) object-free 64px crops: real cigarette scenes (away from butts) vs background-pool images  -> context gap
 B) whole-image embedding: cigarette scenes vs background pool                                   -> scene gap
 C) for each background, its 'scene distance' to the cigarette scenes (kNN in embedding) -> saved for later selection"""
import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import os,sys,json,glob,numpy as np,cv2,random
sys.argv=[sys.argv[0]]
exec(open(f'{REPO}/diagnostics/02_image_tests.py').read().split('# ---------------------------------------------------------------- T1d')[0])
from ultralytics import YOLO
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
m=YOLO(f'{TS}/yolo11s.pt')
def emb(cl,sz):
    fs=[]
    for i in range(0,len(cl),32):
        fs+=[t.float().cpu().numpy().ravel() for t in m.embed(cl[i:i+32],imgsz=sz,verbose=False,device=0)]
    return np.stack(fs)
def probe(A,B):
    n=min(len(A),len(B)); X=np.concatenate([A[:n],B[:n]]); y=np.r_[np.zeros(n),np.ones(n)]
    pr=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=3000)),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
    return float(roc_auc_score(y,pr))
realc=[];realimg=[]
for iid in CIGIMG:
    img,_=read_taco(iid); im,s=to1280(img); H,W=im.shape[:2]; realimg.append(cv2.resize(im,(640,int(640*H/W)) if W>=H else (int(640*W/H),640)))
    B=[[v*s for v in a['bbox']] for a in BYIMG[iid] if a['category_id']==59]
    for _ in range(3):
        for t in range(50):
            cx,cy=RNG.uniform(40,W-40),RNG.uniform(40,H-40)
            if all(abs(cx-(b[0]+b[2]/2))>48 or abs(cy-(b[1]+b[3]/2))>48 for b in B): realc.append(crop(im,cx,cy,64)); break
bgs=sorted(glob.glob(f'{TS}/2_backgroud/images/*')); bgc=[]; bgimg=[]; bgnames=[]
for p in bgs:
    im=cv2.imread(p)
    if im is None: continue
    im,_=to1280(im); H,W=im.shape[:2]; bgimg.append(cv2.resize(im,(640,int(640*H/W)) if W>=H else (int(640*W/H),640))); bgnames.append(os.path.basename(p))
    if len(bgc)<len(realc): bgc+=[crop(im,RNG.uniform(40,W-40),RNG.uniform(40,H-40),64) for _ in range(1)]
ra=emb([cv2.resize(c,(128,128)) for c in realc],128); ba=emb([cv2.resize(c,(128,128)) for c in bgc],128)
ri=emb(realimg,640); bi=emb(bgimg,640)
res={'A_objectfree_crop_AUC':probe(ra,ba),'B_whole_image_AUC':probe(ri,bi),'n_real_crops':len(ra),'n_bg_crops':len(ba)}
# C: scene distance of each background to the target scenes (cosine, mean of 5 NN)
def nrm(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
S=nrm(bi)@nrm(ri).T; knn=np.sort(S,1)[:,-5:].mean(1)
np.save(f'{OUT}/bg_scene_sim.npy',knn); json.dump(bgnames,open(f'{OUT}/bg_names.json','w'))
res['bg_scene_sim_quantiles']=np.percentile(knn,[5,25,50,75,95]).tolist()
self_sim=nrm(ri)@nrm(ri).T; np.fill_diagonal(self_sim,-1); res['real_self_sim_quantiles']=np.percentile(np.sort(self_sim,1)[:,-5:].mean(1),[5,25,50,75,95]).tolist()
json.dump(res,open(f'{OUT}/t3b_context.json','w'),indent=1); print(json.dumps(res,indent=1))
