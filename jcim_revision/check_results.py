"""Recheck primary distances and study sensitivity from published CSVs, without GPU or images."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import wasserstein_distance
p=Path('eval_results_replication/three_seed')
o=Path('jcim_revision')
def read(f): return pd.read_csv(f,dtype={'key':str})
syn=read(p/'synthetic_features.csv')
summary=read(p/'cohort.csv')
real={d:read(f'eval_results_diagnostics/{d}_real.csv') for d in ['ds1','ds2']}
fams=json.loads(Path('eval_results_final_audit/metric_definitions.json').read_text())['families']
assert len(fams)==6 and len(set(sum(fams.values(),[])))==63
assert len(syn)==10800 and len(summary)==108
assert not syn.duplicated(['group','key','training_seed','slot']).any()
def W(a,g):
    return np.mean([np.mean([wasserstein_distance(a[c],g[c])/a[c].std() for c in cols]) for cols in fams.values()])
rows=[]
for (group,k,seed),g in syn.groupby(['group','key','training_seed']):
    ds=group[:3]
    a=real[ds];a=a[a.key==k]
    assert sorted(g.slot)==list(range(42,142))
    old=summary[(summary.group==group)&(summary.key==k)&(summary.training_seed==seed)].iloc[0]
    w=W(a,g)
    assert np.isclose(w,old.W_family,atol=1e-8)
    m=syn[(syn.key==k)&(syn.training_seed==seed)]
    slots=m[m.slot!=m.seed].slot
    v=W(a,g[~g.slot.isin(slots)]) if len(slots) else w
    rows.append(dict(group=group,key=k,training_seed=seed,W=w,matched_W=v,real_n=len(a),matched_n=100-len(slots)))
r=pd.DataFrame(rows)
r.to_csv(o/'checked_distances.csv',index=False)
print(r.groupby('group')[['W','matched_W']].mean())
t=read(p/'paired_differences.csv')
t['level']=t.key.str.split('_').str[0].astype(float)
for ds,h in t.groupby('ds'):
    print(ds,'by dilution',h.groupby('level').W_family.mean().round(4))
    print('leave one dilution out', [round(h.loc[h.level!=x,'W_family'].mean(),5) for x in sorted(h.level.unique())])
    print('by seed',h.groupby('training_seed').W_family.mean())
    print('wins',sum(h.W_family<0))
    print('individual counts',real[ds].groupby('key').size())
a=read(p/'neighbors.csv')
assert len(a)==10800 and not a[['pixel_match','below']].any().any()
print('all checks passed')
