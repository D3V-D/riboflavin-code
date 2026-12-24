"""Cohort-level and per-seed distance diagnostics. No model changes."""
from standard_methods.pilot.score import P,D,red,read,C,families,np,pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from features import prepare

out=P/'audit_ds2_125'
out.mkdir(exist_ok=True)
s=read(P/'results_BCDEFG/synthetic_features.csv')
meta=read(D/'images.csv')
summary=[];rows=[];effects=[];parts=[]
fam=['morphology','topology','intensity','color','gabor','other_texture']
for ds in ['ds1','ds2']:
    real=read(D.parent/'results'/f'{ds}_real.csv')
    m=meta[(meta.arm=='real')&(meta.ds==ds)].reset_index(drop=True)
    assert real.path.equals(m.path)
    real[C]=m[C]
    for k,group in s[s.ds==ds].groupby('key'):
        a=real[real.key==k].reset_index(drop=True)
        sd=a[red].std()
        x=a[red].values/sd.values
        c=a.capture_num.to_numpy()
        ref=cdist(x,x)
        np.fill_diagonal(ref,np.inf)
        variants={'standard':ref.min(1),'gap10':np.where(abs(c[:,None]-c[None,:])<=10,np.inf,ref).min(1)}
        weights=np.array([1/np.sqrt(len(next(g for g in families if f in g))) for f in red])
        w=cdist(x*weights,x*weights);np.fill_diagonal(w,np.inf)
        variants['balanced']=w.min(1)
        for arm,b in group.groupby('arm'):
            b=b.sort_values('seed').reset_index(drop=True)
            assert b.seed.tolist()==list(range(42,142))
            y=b[red].values/sd.values
            d=cdist(y,x)
            idx=d.argmin(1)
            nn=d.min(1)
            for method,t in variants.items():
                h=cdist(y*weights,x*weights).min(1) if method=='balanced' else nn
                summary.append(dict(ds=ds,key=k,arm=arm,method=method,real_median=np.median(t),real95=np.quantile(t,.95),real99=np.quantile(t,.99),real_max=t.max(),median=np.median(h),p90=np.quantile(h,.9),maximum=h.max(),above95=(h>np.quantile(t,.95)).sum(),above99=(h>np.quantile(t,.99)).sum(),above_max=(h>t.max()).sum(),rf63=(b.pred63==b.label).mean()))
            if ds!='ds2' or k!='12.5':continue
            z=pd.DataFrame((y-x[idx])**2,columns=red)
            for i,row in b.iterrows():
                rows.append(dict(arm=arm,seed=row.seed,path=row.path,real=a.path[idx[i]],capture=c[idx[i]],nn=nn[i],rank_worst=1+(nn>nn[i]).sum(),real_nn=variants['standard'][idx[i]],rf63=row.pred63,rf71=row.pred71,**{f:z.loc[i,g].sum()/nn[i]**2 for f,g in zip(fam,families)}))
            for f in red:
                effects.append(dict(arm=arm,feature=f,real=a[f].mean(),synth=b[f].mean(),z=(b[f].mean()-a[f].mean())/sd[f],real_median=a[f].median(),synth_median=b[f].median(),w=wasserstein_distance(a[f],b[f])/sd[f],share=(z[f]/nn**2).mean(),seed42=b[f].iloc[0],neighbor=a[f][idx[0]],share42=z[f][0]/nn[0]**2,below5=(b[f]<a[f].quantile(.05)).sum(),above95=(b[f]>a[f].quantile(.95)).sum()))
            if arm=='F':
                for title,cols in [('no_gabor',[f for f in red if f not in families[4]]),('shape_only',families[0]+families[1]),('texture',families[4]+families[5]),('no_color',[f for f in red if f!='lab_b_mean'])]:
                    ii=[red.index(f) for f in cols]
                    r=cdist(x[:,ii],x[:,ii]);np.fill_diagonal(r,np.inf)
                    real_nn=r.min(1)
                    h=cdist(y[:,ii],x[:,ii]).min(1)
                    parts.append(dict(method=title,real95=np.quantile(real_nn,.95),median=np.median(h),above95=(h>np.quantile(real_nn,.95)).sum(),seed42=h[0]))
                a.assign(nn=variants['standard']).to_csv(out/'real.csv',index=False)
                b.assign(nn=nn).to_csv(out/'F.csv',index=False)
for name,data in [('summary',summary),('neighbors',rows),('features',effects),('subsets',parts)]:
    t=pd.DataFrame(data)
    assert np.isfinite(t.select_dtypes('number')).all().all()
    t.to_csv(out/(name+'.csv'),index=False)
u=pd.DataFrame(summary)
print(u[((u.key=='12.5')&((u.arm=='F')|(u.method=='standard')))|((u.arm=='F')&(u.method=='standard'))].round(2).to_string(index=False))
print(pd.DataFrame(parts).round(2))
p=pd.DataFrame(rows);d=p.pivot(index='seed',columns='arm',values='nn')
print(d.loc[[42,43]].round(2));print(d.corr(method='spearman').F.round(2))
print(p[p.arm=='F'].sort_values('nn',ascending=False).drop(columns=['path','real']).head(5).round(3).to_string(index=False))
