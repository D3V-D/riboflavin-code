from download import *
import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold
from field_features import NAMES
R=P.parent; O=R/'screened';O.mkdir(exist_ok=True)
def save(d,name):
 assert not d.isna().any().any() and np.isfinite(d.select_dtypes('number')).all().all()
 d.to_csv(O/(name+'.csv'),index=False,float_format='%.7g')
d=pd.concat([pd.read_csv(R/f'fields{i}.csv',dtype={'label':str}) for i in range(3)],ignore_index=True)
assert len(d)==4658 and np.isfinite(d[NAMES]).all().all()
d=d.sort_values(['material','batch','label','frame'])
save(d[d.pixelhash.duplicated(False)],'repeats')
print(d.groupby('material').agg(n=('path','size'),blank=('blank','sum'),gray=('gray','sum'),opaque=('opaque','sum'),unique=('pixelhash','nunique'),files=('sha256','nunique')))
d=d[d.groupby('pixelhash').label.transform('nunique')==1].drop_duplicates('pixelhash')
d['label']=d.label.map(lambda x:str(float(x)) if x[0].isdigit() else x)
feat=[x for x in NAMES if not (x.startswith('gabor_') and x.endswith('_mean')) and x!='lab_b_mean']
assert len(feat)==62
morph='area_fraction num_clusters mean_cluster_area mean_eccentricity skeleton_length skeleton_branches skeleton_endpoints mean_thickness max_thickness fractal_dim solidity aspect_ratio lcc_fraction euler_number branch_density lacunarity'.split()
x=d[feat];scale=x.std().replace(0,1);z=x/scale
from scipy.spatial.distance import pdist
out=[]
for keys,g in d.groupby(['material','batch','label']):
 a=g.area_fraction
 out.append(dict(zip(['material','batch','label'],keys),n=len(g),brightness=g.brightness.mean(),contrast=g.contrast_sd.mean(),coverage=a.mean(),area_sd=a.std(),empty=(a==0).sum(),loose=g.loose.mean(),strict=g.strict.mean(),old_dark=g.old_dark.mean(),median_distance=np.median(pdist(z.loc[g.index]))))
save(pd.DataFrame(out),'cohorts');save(d,'eligible')
A=d[d.material=='Agrochemical'];W=d[d.material=='Wollastonite'];C=d[d.material=='Cephalexin']
scores=[];pred=[]
def bench(name,g,mode):
 print(name,mode,len(g),flush=True)
 y=g.label.to_numpy()
 if mode=='stratified':splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(g,y))
 elif mode=='ordered':
  bins=np.empty(len(g),int)
  for ids in g.groupby(['label','batch']).indices.values():
   for f,idx in enumerate(np.array_split(ids,5)):bins[idx]=f
  splits=[(np.where(bins!=i)[0],np.where(bins==i)[0]) for i in range(5)]
 else:splits=[(np.where(g.batch!=b)[0],np.where(g.batch==b)[0]) for b in sorted(g.batch.unique())]
 for view,cols in [('gray62',feat),('morph16',morph),('brightness',['brightness'])]:
  for j,(tr,te) in enumerate(splits):
   x=g[cols].to_numpy()
   clf=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=10).fit(x[tr],y[tr])
   yp=clf.predict(x[te]);key=dict(task=name,split=mode,view=view,fold=j,test_batch=str(g.batch.iloc[te[0]]) if mode=='transfer' else 'mixed')
   scores.append(dict(**key,n=len(te),accuracy=accuracy_score(y[te],yp),balanced=balanced_accuracy_score(y[te],yp),macro_f1=f1_score(y[te],yp,average='macro')))
   pred.extend(dict(**key,path=g.path.iloc[i],actual=y[i],prediction=p) for i,p in zip(te,yp))
for name,g in [('Validation',A[A.batch=='Validation']),('Cephalexin',C),('CEX_opaque',C[C.opaque==1]),('Wollastonite',W),('Long',A[A.batch=='Long']),('Short',A[A.batch=='Short'])]:
 for mode in ['ordered','stratified']:bench(name,g,mode)
common=set.intersection(*(set(h.label) for _,h in A.groupby('batch')))
print(common);bench('Agro_shared',A[A.label.isin(common)],'transfer');bench('Wollastonite',W,'transfer')
s=pd.DataFrame(scores);save(s,'folds');save(pd.DataFrame(pred),'predictions')
save(s.groupby(['task','split','view']).agg(accuracy=('accuracy','mean'),sd=('accuracy','std'),balanced=('balanced','mean'),macro_f1=('macro_f1','mean')).reset_index(),'benchmark')

