from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist,cdist,squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from features import NAMES as N,HELDOUT_10
P=Path('external_phase2');O=P/'analysis'
C=json.loads((P/'freeze.json').read_text())['gray62']
F=[N[:5]+N[12:14]+['fractal_dim','solidity','aspect_ratio','lcc_fraction','lacunarity','orientation_coherence'],N[9:12]+['euler_number','branch_density'],N[5:9],[c for c in C if c.startswith('gabor_')],N[14:19]+['fft_energy','laplacian_variance','high_freq_fft_ratio']]
assert sorted(sum(F,[]))==sorted(C)
def read(p):return pd.read_csv(p,dtype={'key':str})
def save(a,name):
 assert not a.isna().any().any() and np.isfinite(a.select_dtypes('number')).all().all(),name
 a.to_csv(O/(name+'.csv'),index=False,float_format='%.8g')
def label(k):return k.split('_type')[0]
a=read('eval_results_full/synthetic_features.csv');a=a[~a.group.str.endswith('fixed')].copy();a['arm']=a.group.str[4:]+'_0'
b=read('eval_results_offset005/synthetic_features.csv');b['arm']=b.group.str[4:]+'_005'
e=read(P/'synthetic.csv');r=read(P/'real.csv')
assert (e.seed==e.slot).sum()==3066
dets=[];out=[];floors=[];preds=[]
for ds in ['ds1','ds2','needle','cex']:
 if ds.startswith('ds'):
  real=read('eval_results_diagnostics/'+ds+'_real.csv')
  g=pd.concat([v[v.group.str.startswith(ds)] for v in (a,b)],ignore_index=True)
 else:
  real=r[r.key.str.startswith('needle')==(ds=='needle')]
  g=e[e.key.isin(real.key)].copy()
 assert g.groupby(['key','arm','seed']).size().max()==1
 rf=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=8).fit(real[C],real.key.map(label))
 g['pred']=rf.predict(g[C]);g['ok']=g.pred==g.key.map(label)
 for k,h in g.groupby('key'):
  z=real[real.key==k];assert h.arm.nunique()==4
  shared=set.intersection(*(set(t.seed)&set(range(42,142)) for _,t in h.groupby('arm')))
  mu=z[C].mean();s=z[C].std();cols=s[s>1e-8].index
  X=((z[cols]-mu[cols])/s[cols]).to_numpy()
  dist=pdist(X);scale=np.median(dist);m=squareform(dist);np.fill_diagonal(m,np.inf);nn=m.min(1)
  def metrics(t):
   w={c:wasserstein_distance(t[c],z[c])/s[c] for c in cols}
   fam=[np.mean([w[j] for j in f if j in w]) for f in F]
   return w,fam
  rng=np.random.default_rng(42)
  for arm,t in h.groupby('arm'):
   for view,v in [('all',t),('paired',t[t.seed.isin(shared)])]:
    meta=dict(dataset=ds,key=k,arm=arm,view=view,n=len(v))
    w,fam=metrics(v);Y=((v[cols]-mu[cols])/s[cols]).to_numpy()
    near=cdist(Y,X).min(1)
    out.append(dict(**meta,W=np.mean(fam),flat=np.mean(list(w.values())),held=np.mean([w[j] for j in HELDOUT_10 if j in w]),MAZ=np.mean([np.mean([abs(Y[:,list(cols).index(c)].mean()) for c in f if c in cols]) for f in F]),diversity=np.median(pdist(Y))/scale,area_sd=v.area_fraction.std()/z.area_fraction.std(),RF=v.ok.mean(),nn_ratio=np.median(near)/np.median(nn),closer=(near<np.percentile(nn,1)).mean(),**dict(zip(['geometry','topology','intensity','gabor','texture'],fam))))
    for c in list(cols)+(['brightness'] if ds in ['needle','cex'] else []):
     dets.append(dict(**meta,feature=c,real=z[c].mean(),generated=v[c].mean(),shift=(v[c].mean()-z[c].mean())/z[c].std(),ratio=v[c].std()/z[c].std(),W=w[c] if c in w else wasserstein_distance(v[c],z[c])/z[c].std()))
    preds.extend(dict(**meta,actual=label(k),prediction=y,seed=seed) for y,seed in zip(v.pred,v.seed))
  if ds in ['needle','cex']:
   for j in range(10):
    test=z.sample(len(shared),random_state=j);train=z.drop(test.index)
    floors.append(dict(dataset=ds,key=k,n=len(shared),rep=j,W=np.mean([np.mean([wasserstein_distance(train[c],test[c])/s[c] for c in f if c in cols]) for f in F])))
q=pd.DataFrame(out);save(q,'cohorts');save(pd.DataFrame(dets),'descriptors');save(pd.DataFrame(floors),'real_reference')
p=pd.DataFrame(preds);save(p,'predictions')
q.loc[q.dataset.eq('needle') & (q.key!='needle_5'),'exclude5']=1
q=pd.concat([q,q[q.exclude5==1].assign(dataset='needle_no5')]).drop(columns='exclude5')
s=q.groupby(['dataset','view','arm']).mean(numeric_only=True).reset_index();save(s,'summary')
print(s.query("view=='paired'")[['dataset','arm','W','held','MAZ','diversity','area_sd','RF','nn_ratio']].round(3).to_string(index=False))
