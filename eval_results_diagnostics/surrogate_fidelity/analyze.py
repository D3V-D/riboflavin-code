from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd, json
from structural import ORDER
O=Path(__file__).resolve().parent
allrows=[];pairs=[];cross=[];coh=[]
def write(name,rows):
    d=pd.DataFrame(rows)
    assert not np.isinf(d.select_dtypes('number')).any().any()
    d.to_csv(O/(name+'.csv'),index=False)
    return d
def partial(a,b,z):
    mat=np.column_stack([np.ones(len(z)),z])
    x=np.column_stack([a,b]);res=x-mat@np.linalg.lstsq(mat,x,rcond=None)[0]
    return np.corrcoef(res.T)[0,1] if (res.std(0)>1e-8).all() else np.nan
for ds in ['ds1','ds2']:
    t=pd.read_csv(O/(ds+'_paired.csv'),dtype={'key':str})
    base=json.load(open('concentration_baselines_'+ds+'.json'))
    assert set(t.key)==set(base)
    for k,g in t.groupby('key'):
        tag=dict(ds=ds,key=k,n=len(g))
        s=['soft_'+f for f in ORDER]
        x=g[ORDER+s]
        r=x.rank()
        p=x.corr();q=r.corr()
        valid={f:base[k][f]['std']>=1e-5 for f in ORDER}
        coh.append(dict(**tag,active=sum(valid.values()),ecc_above_half=(g.soft_mean_eccentricity>.50001).mean(),no_core=(g.mean_eccentricity==0).mean(),max_at_cap=(g.soft_max_thickness>=6.99999).mean(),hard_max_sd=g.max_thickness.std()))
        for f in ORDER:
            j='soft_'+f
            b=base[k][f]
            allrows.append(dict(**tag,feature=f,active=valid[f],pearson=p.at[f,j],spearman=q.at[f,j],hard_mean=x[f].mean(),hard_std=x[f].std(),soft_mean=x[j].mean(),soft_std=x[j].std(),soft_distinct=x[j].nunique(),hard_distinct=x[f].nunique(),mean_diff=x[j].mean()-b['mean'],std_diff=x[j].std()-b['std'],soft_area_rho=q.at[j,'area_fraction'],partial_rank_area=partial(r[f],r[j],r.area_fraction) if f!='area_fraction' and valid[f] else np.nan))
            for h in ORDER:
                cross.append(dict(**tag,training=f,evaluation=h,active=valid[f],pearson=p.at[j,h],spearman=q.at[j,h]))
        for f,h in combinations(ORDER,2):
            pairs.append(dict(**tag,a=f,b=h,active=valid[f] and valid[h],spearman=q.at['soft_'+f,'soft_'+h],pearson=p.at['soft_'+f,'soft_'+h],evaluation_rho=q.at[f,h]))
d=write('correspondence',allrows)
z=write('training_pairs',pairs)
u=write('cross',cross)
c=write('saturation',coh)
assert len(d)==288 and len(c)==18
print('calibration max errors',d[['mean_diff','std_diff']].abs().max().to_dict())
assert np.allclose(d.soft_mean,d.soft_mean-d.mean_diff,rtol=1e-5,atol=1e-6)
assert np.allclose(d.soft_std,d.soft_std-d.std_diff,rtol=1e-5,atol=1e-6)
print(c.round(4).to_string(index=False))
sel=d[d.active]
s=sel.groupby('feature').agg(n=('spearman','count'),r=('pearson','median'),rho=('spearman','median'),lo=('spearman','min'),hi=('spearman','max'),partial=('partial_rank_area','median'),area=('soft_area_rho','median'))
for ds in ['ds1','ds2']:s[ds]=sel[sel.ds==ds].groupby('feature').spearman.median()
s=s.loc[ORDER].reset_index()
write('summary',s)
print(s.round(3).to_string(index=False))
p=z[z.active].groupby(['a','b']).agg(n=('spearman','count'),rho=('spearman','median'),r=('pearson','median'),min_rho=('spearman','min'),max_rho=('spearman','max'),eval_rho=('evaluation_rho','median')).reset_index().sort_values('rho',key=abs,ascending=False)
write('redundancy',p)
print(p.head(9).round(4).to_string(index=False))
m=u[u.active].groupby(['training','evaluation']).spearman.median().unstack().loc[ORDER,ORDER]
m.to_csv(O/'cross_median.csv')
print(m.abs().idxmax(axis=1))
print('undefined counts',sel[['spearman','pearson']].isna().sum().to_dict())

