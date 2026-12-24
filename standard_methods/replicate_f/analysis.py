"""Post hoc paired comparisons. Equal cohort weights, matched original generation slots."""
from standard_methods.replicate_f.plan import R,P,read,sha
from standard_methods.pilot.score import families,red,RENAME
import json
import numpy as np
import pandas as pd

out=R/'analysis'
out.mkdir(exist_ok=True)
def save(t,name):
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes('number')).all().all()
    t.to_csv(out/(name+'.csv'),index=False)
def paired(t):
    return t[t['view']=='matched'].copy()
ids=['ds','key','subset','training_seed','arm']
a=paired(read(R/'cohorts.csv')).drop(columns=['view','n']).set_index(ids)
v=paired(read(R/'descriptors.csv'))
assert len(a)==108 and a.index.is_unique
features=list(next(iter(json.loads((R/'ds1_F.json').read_text()).values())))
trained=[RENAME.get(f,f) for f in features]
unused=[f for f in red if f not in trained]
assert len(trained)==16 and len(unused)==47
groups=dict(zip(['morphology','topology','intensity','color','gabor','other_texture'],families))
groups.update(supervised16=trained,unused47=unused)
for name,cols in groups.items():
    a[name]=v[v.feature.isin(cols)].groupby(ids).W.mean()
a['no_color']=(a.W_family*6-a.color)/5
a['area_spread_error']=np.abs(np.log(a.area_sd))
a['diversity_error']=np.abs(np.log(a.diversity))
diff=a.xs('F',level='arm')-a.xs('unconstrained',level='arm')
co=diff.groupby(level=ids[:3]).mean()
save(co.reset_index(),'cohort_deltas')
rows=[]
for scope,z in [('full',a),('remaining',a[a.index.get_level_values('subset')=='remaining']),('pilot',a[a.index.get_level_values('subset')=='pilot'])]:
    for ds in ['combined','ds1','ds2']:
        x=z if ds=='combined' else z[z.index.get_level_values('ds')==ds]
        by=x.groupby(level=['arm','training_seed']).mean()
        f=by.loc['F']
        u=by.loc['unconstrained']
        for name in f.columns:
            rows.append(dict(scope=scope,ds=ds,metric=name,F=f[name].mean(),F_sd=f[name].std(),
                             control=u[name].mean(),control_sd=u[name].std(),delta=(f[name]-u[name]).mean(),
                             delta_sd=(f[name]-u[name]).std()))
stats=pd.DataFrame(rows)
save(stats,'effects')
# Sensitivity to resampling the six concentration levels. Preserve dataset,
# morphology pairing and equal cohort weights, averaging seeds before resampling.
c=co.reset_index()
c['level']=c.key.str.split('_').str[0].astype(float)
z=c.groupby('level')[co.columns].mean()
idx=np.indices([6]*6).reshape(6,-1).T
b=z.to_numpy()[idx].mean(axis=1)
q=np.quantile(b,[.025,.975],axis=0)
save(pd.DataFrame(dict(metric=z.columns,delta=z.mean().values,low=q[0],high=q[1],
                       lower_cohorts=(co<0).sum().values)),'level_sensitivity')
print(stats.query("scope=='full' and ds=='combined'").round(5).to_string(index=False))
print(read(out/'level_sensitivity.csv').round(5).to_string(index=False))
syn=read(R/'synthetic_features.csv')
assert len(syn)==syn.path.nunique()==10800
assert (syn.groupby(['ds','key','arm','training_seed']).size()==100).all()
logs=[]
for d in [P,*[R/str(s) for s in [42,123,456]]]:
    for f in d.glob('adapters/*_F/*/steps.csv'):
        g=read(f)
        assert len(g)==1500 and np.isfinite(g.to_numpy()).all()
        assert g.applied_ratio.max()<=.10001 and (g[g.t>=200].applied_ratio==0).all()
        rec=json.loads(f.with_name('done.json').read_text())
        assert sha(f.with_name('pytorch_lora_weights.safetensors'))==rec['sha']
        logs.append(dict(folder=str(f.parent),max_ratio=g.applied_ratio.max(),active=(g.applied_ratio>0).sum(),
                         capped=(g.uncapped_ratio>.1).sum(),peak_reserved=g.peak_reserved.max()))
assert len(logs)==54
save(pd.DataFrame(logs),'training_checks')
print('verified',len(logs),'adapters')
