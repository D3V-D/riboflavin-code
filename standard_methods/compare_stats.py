"""Descriptive agreement on common valid fields within each cohort."""
import pandas as pd
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent/"comparison"
t=pd.read_csv(D/"values.csv",dtype={"key":str})
results=[]
prior={"component","max_pool","erosion","sobel30"}
for col in t.columns:
    if "__" not in col:continue
    feature,method=col.split("__")
    if method in prior:
        good=t["valid_"+feature]
        assert np.allclose(t.loc[good,col],t.loc[good,"soft_"+feature],atol=1e-5,rtol=1e-4),col
    for (ds,key),group in t.groupby(["ds","key"]):
        valid=group["valid_"+feature]
        x,y=group.loc[valid,feature],group.loc[valid,col]
        assert y.std()>0 and x.std()>0
        u,v=(x-x.mean())/x.std(),(y-y.mean())/y.std()
        beyond=u.abs()>1
        tail=(v.abs()>1)&(np.sign(v)==np.sign(u))
        results.append(dict(dataset=ds,key=key,feature=feature,method=method,n=len(x),
                        rho=x.rank().corr(y.rank()),pearson=x.corr(y),
                        z_mae=(u-v).abs().mean(),tail_recall=tail[beyond].mean(),
                        tail_precision=(tail & beyond).sum()/max(1,(v.abs()>1).sum()),
                        raw_mae=(x-y).abs().mean(),sd_ratio=y.std()/x.std()))
a=pd.DataFrame(results)
assert len(a)==18*len([c for c in t if "__" in c]) and np.isfinite(a.select_dtypes(include="number")).all().all()
a.to_csv(D/"by_cohort.csv",index=False)
s=a.groupby(["feature","method"]).agg(median_rho=("rho","median"),worst_rho=("rho","min"),
    median_z_mae=("z_mae","median"),median_recall=("tail_recall","median"),
    median_precision=("tail_precision","median"),median_raw_mae=("raw_mae","median"))
s.to_csv(D/"summary.csv")
print(s.round(4).to_string())
for f,g in a.groupby("feature"):
    w=g.pivot(index=["dataset","key"],columns="method",values="rho")
    print(f,w.idxmax(axis=1).value_counts().to_dict())
