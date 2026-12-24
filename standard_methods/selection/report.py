"""Descriptive selection checks. No weights or historical outputs changed."""
from standard_methods.selection.measure import *
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
B='area_fraction edge_density mean_intensity std_intensity skew kurtosis mean_thickness mean_local_std std_local_std fractal_dim mean_eccentricity skeleton_length max_thickness'.split()
K=['ds','key']
N=SPEC+SPATIAL
t=read(D/'images.csv')
r=t[t.arm=='real'].copy()
sources=[read(D.parent/'results'/f'{ds}_real.csv') for ds in ('ds1','ds2')]
sources+=[read(p+'/synthetic_features.csv') for p in ['eval_results_diagnostics/harmonized_pilot','eval_results_replication/three_seed']]
a=pd.concat([v[B] for v in sources],ignore_index=True)
assert all((v.path if 'path' in v else v.filename).tolist()==t.path.tolist()[i:i+len(v)] for v,i in zip(sources,[0,3108,8262,9462]))
t[B]=a
r=t[t.arm=='real']
syn=t[t.arm!='real']
assert len(syn)==12000
def w(a,b):
    return wasserstein_distance(a,b)/a.std()
def compare():
    associations=[]
    for ds,real in r.groupby('ds'):
        for c in C:
            associations.append(dict(ds=ds,feature=c,rho_concentration=real[c].corr(real.label,method='spearman'),
                eta_squared=1-real.groupby('label')[c].transform(lambda x:x-x.mean()).var()/real[c].var()))
    save(pd.DataFrame(associations),'concentration')
    corr=[];delta=[];novel=[];dists=[]
    for (ds,k),real in r.groupby(K):
        s=syn[(syn.ds==ds)&(syn.key==k)]
        for c in C:
            targets=B if c in SPEC else B+SPEC[:1]
            for b in targets:
                corr.append(dict(ds=ds,key=k,feature=c,other=b,rho=real[c].corr(real[b],method='spearman')))
        cols=B+C
        for (arm,seed),v in s.groupby(['arm','training_seed']):
            assert len(v)==100
            for c in cols:
                dists.append(dict(ds=ds,key=k,arm=arm,training_seed=seed,feature=c,
                    w1=w(real[c],v[c]),z=(v[c].mean()-real[c].mean())/real[c].std(),sd_ratio=v[c].std()/real[c].std()))
        # Predict candidates from the other hard B measurements on real fields only.
        # OOF reference residuals are ordered by capture number within each cohort.
        for targets,predictors in [(SPEC,B),(SPATIAL+BR,B+SPEC[:1])]:
            ids=real.sort_values('slot').index
            errors=real[targets].copy()
            residual=[]
            for val in np.array_split(ids.to_numpy(),5):
                tr=real.drop(index=val)
                model=make_pipeline(StandardScaler(),Ridge(alpha=1.))
                model.fit(tr[predictors],tr[targets])
                errors.loc[val]=real.loc[val,targets]-model.predict(real.loc[val,predictors])
                residual.append(s[targets]-model.predict(s[predictors]))
            pred=sum(residual)/5
            for c in targets:
                score=1-(errors[c]**2).sum()/((real[c]-real[c].mean())**2).sum()
                for (arm,seed),v in s.groupby(['arm','training_seed']):
                    novel.append(dict(ds=ds,key=k,arm=arm,training_seed=seed,feature=c,blocked_R2=score,
                        residual_w1=w(errors[c],pred.loc[v.index,c])))
    co=pd.DataFrame(corr)
    save(co,'correlations')
    d=pd.DataFrame(dists)
    save(d,'distributions')
    nv=pd.DataFrame(novel)
    save(nv,'conditional')
    pair=co.assign(abs_rho=co.rho.abs()).groupby(['feature','other']).abs_rho.median().reset_index()
    agg=pair.loc[pair.groupby('feature').abs_rho.idxmax()].set_index('feature')
    agg['blocked_R2']=nv.groupby('feature').blocked_R2.median()
    for arm,df in d.groupby('arm'):
        agg[arm+'_W']=df.groupby('feature').w1.median()
        agg[arm+'_residual_W']=nv[nv.arm==arm].groupby('feature').residual_w1.median()
    save(agg.reset_index(),'incremental')
    print(agg[['other','abs_rho','blocked_R2','B_W','B_residual_W','dynamic_W']].round(3).to_string())
    p=read(D/'perturbations.csv')
    sd=r.groupby(K)[C].transform('std')
    for change,v in p.groupby('change'):
        x=v.set_index('id')
        z=(x[C]-r.loc[x.index,C])/sd.loc[x.index]
        for c in C:
            delta.append(dict(change=change,feature=c,median_abs=z[c].abs().median(),median_signed=z[c].median(),
                              p90_abs=z[c].abs().quantile(.9)))
    a=pd.DataFrame(delta)
    save(a,'sensitivity')
    print(a.pivot(index='feature',columns='change',values='median_abs').round(3))
    print('B misses')
    b=d[d.arm=='B'].pivot(index=K,columns='feature',values='w1')
    print(b[C].round(2).to_string())

def soft():
    m=read(D/'soft.csv')
    assert m.path.equals(t.path)
    results=[]
    for (ds,k),v in r.groupby(K):
        idx=v.index
        generated=syn[(syn.ds==ds)&(syn.key==k)].index
        for c in N:
            ref=v[c];test=m.loc[idx,c]
            u=(ref-ref.mean())/ref.std()
            y=(test-test.mean())/test.std()
            results.append(dict(ds=ds,key=k,feature=c,rho=ref.corr(test,method='spearman'),
                z_mae=(u-y).abs().mean(),recall=((u*y>0)&(y.abs()>1))[u.abs()>1].mean(),
                generated_rho=t.loc[generated,c].corr(m.loc[generated,c],method='spearman'),
                generated_z_mae=(((t.loc[generated,c]-ref.mean())/ref.std())-((m.loc[generated,c]-test.mean())/test.std())).abs().mean()))
    out=pd.DataFrame(results)
    save(out,'agreement')
    print(out.groupby('feature').median(numeric_only=True).round(4).to_string())
    print(out.groupby('feature').rho.min())

def gradients():
    g=read(D/'gradients.csv')
    print('joint forward',g.joint_forward_ms.median())
    rec=[]
    for (arm,c),v in g.groupby(['arm','feature']):
        q=v[v.active]
        rec.append(dict(arm=arm,feature=c,n=len(v),nonzero=(v.dz_norm>0).sum(),active=len(q),
            conflict_count=(q.cosine<0).sum(),median_cos=q.cosine.median() if len(q) else 0.,
            med_norm=v.dz_norm.median(),max_norm=v.dz_norm.max(),median_backward_ms=v.backward_ms.median()))
    save(pd.DataFrame(rec),'gradient_summary')
    print(g.groupby('feature').agg(median=('dz_norm','median'),maximum=('dz_norm','max'),nonzero=('dz_norm',lambda a:sum(a>0)),active=('active','sum'),negative=('cosine',lambda a:sum(a<0)),back_ms=('backward_ms','median')).round(5).to_string())

if __name__=='__main__':
    compare()
    soft()
    gradients()
