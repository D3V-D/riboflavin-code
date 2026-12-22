"""Post hoc referee check. Run from repository root, using the archived CSVs only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

out=Path(__file__).resolve().parent
fams=json.loads(Path('eval_results_final_audit/metric_definitions.json').read_text())['families']
cols=sum(fams.values(),[])
assert len(set(cols))==len(cols)==63
weights=np.array([1/(len(fams)*len(v)) for v in fams.values() for c in v])
assert cols[0]=='area_fraction'
syn=pd.read_csv('eval_results_replication/three_seed/synthetic_features.csv',dtype={'key':str})
rows=[]
# Compute the exact 1-D W1 integrals on the common empirical quantile grid.
def reference(a):
    sd=a.std(axis=0,ddof=1)
    m=len(a)
    grid=np.unique(np.r_[np.arange(m+1)/m,np.arange(101)/100])
    z=(grid[:-1]+grid[1:])/2
    real=np.sort(a,axis=0)[(z*m).astype(int)]
    ix=(z*100).astype(int)
    mass=np.diff(grid)
    def evaluate(b):
        assert len(b)==100
        w=(abs(np.sort(b,axis=0)[ix]-real)*mass[:,None]).sum(axis=0)/sd
        return w@weights,b[:,0].std(ddof=1)/sd[0]
    return evaluate
for ds in ['ds1','ds2']:
    real=pd.read_csv(f'eval_results_diagnostics/{ds}_real.csv',dtype={'key':str})
    for level,a in real.groupby('label'):
        x=a[cols].to_numpy()
        evaluate=reference(x)
        counts=a.key.value_counts().sort_index()
        # With one or two subtypes the nearest-integer allocation sums to 100.
        n=(100*counts/counts.sum()).round().astype(int)
        assert n.sum()==100
        for seed in [42,123,456]:
            for arm in ['unconstrained','dynamic']:
                g=syn[(syn.group==ds+'_'+arm)&(syn.label==level)&(syn.training_seed==seed)]
                blocks=[(g[g.key==key].sort_values('slot')[cols].to_numpy(),num) for key,num in n.items()]
                rng=np.random.default_rng([2026,seed,int(level*100)])
                for rep in range(100 if ds=='ds1' else 1):
                    b=np.concatenate([v[rng.choice(len(v),size=num,replace=False)] for v,num in blocks])
                    w,spread=evaluate(b)
                    if rep==0:
                        direct=[wasserstein_distance(u,v)/u.std(ddof=1) for u,v in zip(x.T,b.T)]
                        assert np.isclose(w,np.dot(direct,weights))
                    rows.append([ds,level,seed,arm,rep,w,spread])
r=pd.DataFrame(rows,columns=['ds','stock','seed','arm','resample','W','area_sd_ratio'])
by_level=r.groupby(['ds','arm','seed','stock'])[['W','area_sd_ratio']].mean()
by_level.to_csv(out/'dilution_sensitivity.csv')
result=by_level.groupby(['ds','arm','seed']).mean()
print(result.round(4))
print(result.groupby(['ds','arm']).agg(['mean','std']).round(4))
print(by_level.groupby(['ds','arm','stock']).mean().round(3))
