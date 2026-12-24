from pathlib import Path
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent
d=pd.read_csv(O/'correspondence.csv',dtype={'key':str})
rows=[]
for ds in ['ds1','ds2']:
    t=pd.read_csv(O/(ds+'_paired.csv'),dtype={'key':str})
    print(ds,'above half',sum(t.soft_mean_eccentricity>.50001),'max',t.soft_mean_eccentricity.max())
    for row in d[(d.ds==ds)&d.active].itertuples():
        g=t[t.key==row.key]
        f=row.feature
        a=(g[f]-row.hard_mean)/row.hard_std
        b=(g['soft_'+f]-row.soft_mean)/row.soft_std
        ha=np.sign(a)*(a.abs()>1);hb=np.sign(b)*(b.abs()>1)
        overlap=((ha!=0)&(ha==hb)).sum()
        rows.append(dict(ds=ds,key=row.key,feature=f,n=len(g),real_out=int((ha!=0).sum()),soft_out=int((hb!=0).sum()),same_direction=int(overlap),opposite=int((ha*hb<0).sum()),hit_rate=overlap/(ha!=0).sum(),signed_agreement=(ha==hb).mean()))
r=pd.DataFrame(rows)
assert np.isfinite(r.select_dtypes('number')).all().all()
r.to_csv(O/'hinge_by_cohort.csv',index=False)
a=r.groupby('feature').agg(median_recall=('hit_rate','median'),median_agreement=('signed_agreement','median'),evaluation_out=('real_out','sum'),surrogate_out=('soft_out','sum'),same_direction=('same_direction','sum'),opposite=('opposite','sum')).reset_index()
a.to_csv(O/'hinge_summary.csv',index=False)
print(a.round(3).to_string(index=False))
c=pd.read_csv(O/'cross_median.csv',index_col=0)
print(c.loc[['skeleton_length','skeleton_branches','skeleton_endpoints'],['mean_thickness','max_thickness']])
print(pd.read_csv(O/'shape_tests.csv').query("shape in ['bar_15','bar_41']")[['shape','max_thickness','soft_max_thickness','soft_skeleton_branches','skeleton_branches']].to_string(index=False))
