from pathlib import Path
from math import comb
import pandas as pd,numpy as np
from run_and_eval_offset005 import FAMILIES,ALL,RED,NAMES,fit
P=Path(__file__).resolve().parent
def read(f):return pd.read_csv(f,dtype={'key':str})
r=read(P.parent/'ds1_real.csv')
o=read(P.parent/'synthetic.csv')
n=read('eval_results_offset005/synthetic_features.csv')
ref=read('eval_results_offset005/rf_per_cohort.csv')
real=read(P.parent/'ds1_blocked_predictions.csv')
keys=['12.5_type_0','1_type_1','25_type_0','6.25_type_0']
arms=['ds1_dynamic','ds1_unconstrained']
def subset(x):return x[x.key.isin(keys)&x.group.isin(arms)].sort_values(['group','key','seed']).reset_index(drop=True)
a,b=map(subset,[o,n])
assert len(a)==800 and a[['key','group','seed']].equals(b[['key','group','seed']])
fam={'intensity':FAMILIES[2],'Lab':FAMILIES[3],'morphology':FAMILIES[0]+FAMILIES[1],'texture':FAMILIES[4]+FAMILIES[5]}
assert sorted(sum(fam.values(),[]))==sorted(RED)
conf=[];shifts=[];cf=[]
def record(spec,key,arm,offset,pred):
 y=float(key.split('_')[0])
 counts={str(v):sum(pred==v) for v in [1,6.25,12.5,25,50,100]}
 acc=np.mean(pred==y)
 if arm!='real':
  expected=ref[(ref.group==arm)&(ref.spec==spec)&(ref.key==key)&(ref.noise_offset==offset)].accuracy.item()
  assert abs(expected-acc)<1e-8,(expected,acc)
 conf.append(dict(key=key,arm=arm,offset=offset,spec=spec,n=len(pred),accuracy=acc,**counts))
for spec,cols in [(63,RED),(71,NAMES)]:
 sc,clf,_=fit(r,names=cols)
 for key in keys:
  z=real[(real.condition=='0')&(real.spec==spec)&(real.key==key)]
  assert len(z)==sum(r.key==key)
  record(spec,key,'real','real',z.pred.to_numpy())
 masks=range(16) if spec==63 else [0,15]
 frames=[]
 for mask in masks:
  x=b[cols].copy()
  for i,c in enumerate(fam.values()):
   if mask&(1<<i):x[c]=a[c]
  frames.append(a[cols] if mask==15 else x)
 pred=clf.predict(sc.transform(pd.concat(frames).to_numpy())).astype(float).reshape(len(frames),-1)
 for (g,k),idx in b.groupby(['group','key']).groups.items():
  record(spec,k,g,0,pred[-1,idx]);record(spec,k,g,.05,pred[0,idx])
  if spec!=63:continue
  v=np.mean(pred[:,idx]==float(k.split('_')[0]),axis=1)*100
  row=dict(arm=g,key=k,base=v[15],pilot=v[0])
  for i,name in enumerate(fam):
   bit=1<<i
   row[name]=v[bit]-v[0]
   row[name+'_shap']=sum((v[m+bit]-v[m])/(4*comb(3,m.bit_count())) for m in masks if not m&bit)
  cf.append(row)
  d=r[r.key==k][ALL]
  tab=pd.DataFrame(dict(real_mean=d.mean(),real_sd=d.std()))
  for suffix,frame in [('0',a),('005',b)]:
   t=frame.loc[idx,ALL]
   tab['mean_'+suffix]=t.mean();tab['sd_'+suffix]=t.std()
   tab['z_'+suffix]=(t.mean()-d.mean())/d.std()
   tab['ratio_'+suffix]=t.std()/d.std()
  tab['delta_z']=tab.z_005-tab.z_0
  tab['delta_ratio']=tab.ratio_005-tab.ratio_0
  tab['score']=tab[['delta_z','delta_ratio']].abs().max(axis=1)
  tab['rank']=tab.score.rank(ascending=False,method='first').astype(int)
  tab['focus']=tab.index.isin(['brightness','lab_b_mean','mean_local_std','area_fraction','contrast'])
  shifts.append(tab.assign(arm=g,key=k).rename_axis('feature').reset_index().sort_values('rank'))
s=pd.concat(shifts)
c=pd.DataFrame(conf);f=pd.DataFrame(cf)
for name,df in [('confusion',c),('counterfactual',f),('features',s),('top8_and_focus',s[(s['rank']<=8)|s.focus])]:
 assert np.isfinite(df.select_dtypes('number')).all().all()
 df.to_csv(P/(name+'.csv'),index=False)
print(c.to_string(index=False))
print(f.round(2).to_string(index=False));print(f.mean(numeric_only=True).round(2))
for (g,k),t in s.groupby(['arm','key']):
 print(g,k,*t.feature[:8])
