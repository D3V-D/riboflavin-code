from common import *
from scipy.spatial.distance import cdist
import json
P=Path(__file__).resolve().parent
d=pd.read_csv(P.parent/'measurements.csv',dtype={'key':str})
arms=['unconstrained','dynamic','physics','hybrid','gb_dynamic','gb_physics','gb_hybrid']
assert len(d)==2100
w=np.array([1/(6*len(next(v for v in FAMILIES.values() if c in v))) for c in RED])
rows=[];meta={};boots=[]
rng=np.random.default_rng(2026)
indices=rng.integers(0,100,(1000,100))
for (ds,k),g in d.groupby(['ds','key']):
 r=read(ds+'_real');r=r[r.key==k].reset_index(drop=True)
 x=r[RED].values;mu=x.mean(0);sd=x.std(0,ddof=1)
 x=(x-mu)/sd
 desc=['brightness','area_fraction','mean_local_std','skeleton_branches','curv_abs']
 mid=r.iloc[(abs(r.area_fraction-r.area_fraction.median())).argmin()]
 meta[k]=[mid.path,*map(float,mid[desc[:4]])]
 print(k,'real',r[desc[:4]].mean().round(4).values,meta[k])
 q=np.unique(np.r_[np.linspace(0,1,len(x)+1),np.linspace(0,1,101)])
 z=(q[:-1]+q[1:])/2
 ref=np.sort(x,0)[(len(x)*z).astype(int)]
 wt=np.diff(q)[:,None]*w
 ix=(z*100).astype(int)
 for a in arms:
  t=g[g.arm==a].sort_values('seed').copy()
  assert list(t.seed)==list(range(42,142))
  y=(t[RED].values-mu)/sd
  dist=cdist(y,x)
  nn=r.iloc[dist.argmin(1)]
  t['nearest']=nn.path.values;t['distance']=dist.min(1)
  t['mean_abs_z']=abs(y)@w
  for c in desc[:4]:t['real_'+c]=nn[c].values
  rows.append(t[['ds','key','arm','seed','filename','nearest','distance','mean_abs_z']+desc+['real_'+c for c in desc[:4]]])
  ys=np.sort(y[indices],axis=1)
  vals=np.concatenate([np.sum(abs(b[:,ix,:]-ref)*wt,axis=(1,2)) for b in np.array_split(ys,50)])
  boots.append(vals)
out=pd.concat(rows)
out.to_csv(P/'image_audit.csv',index=False)
(P/'references.json').write_text(json.dumps(meta))
print(out.groupby(['key','arm'])[['brightness','area_fraction','mean_local_std','skeleton_branches','distance']].median().round(3).to_string())
b=np.array(boots).reshape(3,7,-1)
res=[]
for k,m in zip(list(meta)+['overall'],list(b)+[b.mean(0)]):
 for i in range(4,7):
  for j in [0,i-3]:
   lo,hi=np.quantile(m[i]-m[j],[.025,.975])
   res.append(dict(key=k,arm=arms[i],reference=arms[j],lower=lo,upper=hi))
p=pd.DataFrame(res)
p.to_csv(P/'paired_intervals.csv',index=False)
print(p.round(4).to_string(index=False))
