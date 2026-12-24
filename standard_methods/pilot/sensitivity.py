"""Comparison across weighting schemes, paired by cohort. Run from workspace root."""
from itertools import product
import numpy as np
import pandas as pd
from standard_methods.pilot.score import P, families, common

src=P/'results_BCDEFG'
out=P/'analysis'
out.mkdir(exist_ok=True)
def read(name):
    df=pd.read_csv(src/(name+'.csv'),dtype={'key':str})
    return df[df.view=='matched'].copy()

a=read('cohorts')
v=read('descriptors')
ids=['ds','key','arm']
assert len(a)==42 and a.n.eq(100).all() and not a.duplicated(ids).any()
scores=a.drop(columns='view').set_index(ids)
for used,group in [('full',sum(families,[])),('common',common)]:
    parts=[]
    for name,fam in zip(['morphology','topology','intensity','color','gabor','other_texture'],families,strict=True):
        cols=set(fam).intersection(group)
        if not cols:continue
        col=used+'_'+name
        scores[col]=v[v.feature.isin(cols)].groupby(ids).W.mean()
        parts.append(col)
    scores[used+'_balanced']=scores[parts].mean(axis=1)
scores['without_color']=(scores.W_family*6-scores.W_color)/5
assert np.allclose(scores.full_balanced,scores.W_family)
assert np.isfinite(scores.to_numpy()).all()
scores.to_csv(out/'paired_metrics.csv')
scores.groupby(level='arm').mean().to_csv(out/'weighting_summary.csv')
# All ordered resamples of three cohorts within each dataset. No training-seed inference.
idx=np.array(list(product(range(3),repeat=6)))+[0,0,0,3,3,3]
rows=[]
for metric in ['W_family','W46','W63','MAZ71','common_balanced','without_color','diversity','area_sd']:
    t=scores[metric].unstack('arm').sort_index()
    assert list(t.index.get_level_values('ds'))==['ds1']*3+['ds2']*3
    for ref in ['unconstrained','C','B']:
        delta=(t.F-t[ref]).to_numpy()
        lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
        rows.append(dict(metric=metric,reference=ref,F_minus_reference=delta.mean(),p025=lo,p975=hi,
                         F_lower=(delta<0).sum(),F_higher=(delta>0).sum()))
pd.DataFrame(rows).to_csv(out/'cohort_resampling.csv',index=False)
