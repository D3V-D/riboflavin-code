"""From the repository root with PYTHONPATH=. in ribo_training."""
from pathlib import Path
import pandas as pd
import numpy as np
from run_ml_benchmarks import fit
from features import NAMES
from sklearn.metrics import r2_score
p=Path('eval_results_replication/three_seed')
s=pd.read_csv(p/'synthetic_features.csv')
scores=pd.read_csv(p/'seed.csv')
cols=[c for c in NAMES if not (c.startswith('gabor_') and c.endswith('_mean'))]
rows=[]
for ds in ('ds1','ds2'):
    real=pd.read_csv('eval_results_diagnostics/'+ds+'_real.csv')
    sc,clf,reg=fit(real,names=cols)
    h=s[s.group.str.startswith(ds)].copy()
    x=sc.transform(h[cols].values)
    h['pred']=clf.predict(x).astype(float)
    h['estimate']=reg.predict(x)
    for (a,i),g in h.groupby(['group','training_seed']):
        q=scores[(scores.group==a)&(scores.training_seed==i)].iloc[0]
        assert np.isclose(q.accuracy63,(g.label==g.pred).mean()) and np.isclose(q.r2_63,r2_score(g.label,g.estimate))
    rows.append(h[['group','training_seed','key','seed','label','pred','estimate']])
pd.concat(rows).to_csv(p/'transfer_predictions.csv',index=False)
