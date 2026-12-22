from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
files=sorted(P.glob('ds*.csv'))
assert len(files)==9
d=pd.concat([pd.read_csv(f,dtype={'key':str}) for f in files],ignore_index=True)
assert np.isfinite(d.select_dtypes('number')).all().all()
z=d[d.term=='total'].copy()
assert len(z)==450 and z.t.between(0,199).all()
assert (z.groupby(['ds','key','batch'])[['t','file','op']].nunique()==1).all().all()
def stats(t):
    v=t[t.nonzero==1]
    a=t.applied_ratio
    return dict(n=len(t),zero=len(t)-len(v),raw_median=t.raw_ratio.median(),raw_p90=t.raw_ratio.quantile(.9),raw_max=t.raw_ratio.max(),
        median=a.median(),p90=a.quantile(.9),maximum=a.max(),above_015_pct=100*(a>.15).mean(),above_1_pct=100*(a>1).mean(),
        cos_mean=v.cos.mean(),cos_median=v.cos.median(),negative_pct=100*(v.cos<0).mean(),
        applied_cos_mean=v.applied_cos.mean(),applied_cos_median=v.applied_cos.median(),applied_negative_pct=100*(v.applied_cos<0).mean(),
        scalar_pct=100*t.scalar_ratio.median())
def table(t,keys,name):
    rows=[]
    for key,x in t.groupby(keys):
        if not isinstance(key,tuple):key=(key,)
        rows.append(dict(**dict(zip(keys,key)),**stats(x)))
    df=pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(P/(name+'.csv'),index=False)
    return df
a=table(z,['arm'],'summary')
b=table(z,['ds','key','arm'],'per_cohort')
c=table(d[d.term!='total'],['arm','term'],'terms')
z['t_bin']=(z.t//50)*50
e=table(z,['arm','t_bin'],'timestep_bins')
d.to_csv(P/'batches.csv',index=False)
print(a.round(5).to_string(index=False))
for x in [b,c,e]:
 print(x.drop(columns=['raw_p90','raw_max','above_1_pct','cos_median','applied_cos_median','applied_negative_pct','scalar_pct']).round(4).to_string(index=False))
print('dominant terms')
h=d[d.term!='total'].pivot(index=['arm','key','batch'],columns='term',values='applied_ratio')
print(h.idxmax(axis=1).groupby(level=0).value_counts())
print(z.nlargest(5,'applied_ratio')[['arm','key','t','applied_ratio','applied_cos']])
