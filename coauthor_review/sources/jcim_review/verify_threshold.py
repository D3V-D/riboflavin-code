"""Symmetric mask-threshold sensitivity. Requires the original local image workspace."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path.cwd()))
from features import prepare
out=Path(__file__).resolve().parent
cuts=[90,100,110]
def measure(p):
    img=np.asarray(prepare(p).convert("L"))
    return [(img<c).mean() for c in cuts]
def process(d):
    with ThreadPoolExecutor(8) as pool:
        d[cuts]=np.asarray(list(pool.map(measure,d.path)))
    assert np.allclose(d[100],d.area_fraction,atol=1e-12,rtol=0)
    return d
s=pd.read_csv('eval_results_replication/three_seed/synthetic_features.csv',dtype={'key':str}).rename(columns={'filename':'path'})
assert len(s)==10800
rows=[]
for ds in ['ds1','ds2']:
    r=process(pd.read_csv(f'eval_results_diagnostics/{ds}_real.csv',dtype={'key':str}))
    d=process(s[s.group.str.startswith(ds)].copy())
    for (arm,seed,key),h in d.groupby(['group','training_seed','key']):
        a=r[r.key==key]
        for c in cuts:
            rows.append(dict(ds=ds,arm=arm,seed=seed,key=key,threshold=c,real_mean=a[c].mean(),real_sd=a[c].std(),synthetic_mean=h[c].mean(),synthetic_sd=h[c].std(),ratio=h[c].std()/a[c].std()))
q=pd.DataFrame(rows)
assert np.isfinite(q.ratio).all()
q.to_csv(out/'threshold_sensitivity.csv',index=False)
print(q.groupby(['arm','threshold']).ratio.mean().unstack().round(4))
print(q[q.key=='1_type_0'].groupby(['arm','threshold']).ratio.mean().unstack().round(4))
