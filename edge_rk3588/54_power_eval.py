"""Sec. 4.10 / Table 12 power: cuts a 1 Hz meter log (ATORCH CSV: DATE,VBUS,IBUS,POWER,...) into the phases of 52_board_power.py.
Usage: python 54_power_eval.py <power_folder>"""
import json,csv,datetime as dt,numpy as np,collections,sys
import os,sys
P=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','edge','power')   # folder with the meter CSV and power_*.json
TZ=dt.timezone(dt.timedelta(hours=8)); OFF=0.35   # board clock ahead of PC by ~0.35 s
rows=[]
for line in open(sorted(__import__('glob').glob(f'{P}/*.csv'))[0],encoding='utf-8'):
    p=line.strip().split(',')
    if len(p)<4 or not p[0].startswith('20'): continue
    try: t=dt.datetime.strptime(p[0],'%Y-%m-%d_%H:%M:%S').replace(tzinfo=TZ).timestamp(); rows.append((t,float(p[1]),float(p[2]),float(p[3])))
    except ValueError: pass
A=np.array(rows); print('samples',len(A),'span',dt.datetime.fromtimestamp(A[0,0],TZ),dt.datetime.fromtimestamp(A[-1,0],TZ))
dts=np.diff(A[:,0]); print('dt counts',collections.Counter(dts.astype(int)).most_common(4))
L=json.load(open(f'{P}/power_rand_f1_int8.json'))
TRIM=5
res=collections.defaultdict(list); detail=[]
for ph in L['phases']:
    a,b=ph['t_start']-OFF+TRIM,ph['t_end']-OFF-TRIM; m=(A[:,0]>=a)&(A[:,0]<=b); w=A[m,3]
    name=ph['phase'].rsplit('_',1)[0]
    if name=='idle' and ph['phase']=='idle_end': name='idle'
    dur=ph['t_end']-ph['t_start']; ips=ph['n_images']/dur if dur else 0
    detail.append(dict(phase=ph['phase'],n=int(m.sum()),P_mean=float(w.mean()),P_sd=float(w.std()),P_max=float(w.max()),img_per_s=ips,s_per_img=(dur/ph['n_images'] if ph['n_images'] else None),V=float(A[m,1].mean())))
    res[name].append(detail[-1])
for d in detail: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items()})
idle=np.mean([d['P_mean'] for d in res['idle']])
print('\nIDLE mean %.3f W (phases %s)'%(idle,[round(d['P_mean'],3) for d in res['idle']]))
print('cool', [round(d['P_mean'],3) for d in res['cool']])
S={}
for k in ['full_1core','sahi_3core','recipe_1core','recipe_3core']:
    Pm=np.mean([d['P_mean'] for d in res[k]]); spi=np.mean([d['s_per_img'] for d in res[k]])
    S[k]=dict(P=Pm,dP=Pm-idle,s_per_img=spi,E=Pm*spi,dE=(Pm-idle)*spi,reps=[round(d['P_mean'],3) for d in res[k]],Pmax=max(d['P_max'] for d in res[k]))
    print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in S[k].items()})
json.dump({'idle_W':idle,'phases':detail,'summary':S},open(f'{P}/power_summary.json','w'),indent=1)
