from evaluate import *
def main():
    df=read(P/'measurements.csv')
    df[NAMES]=inputs()[NAMES]
    extra=[];checks=[]
    for ds in ['ds1','ds2']:
        t=df[df.ds==ds].copy().reset_index(drop=True)
        r=inputs().query("ds==@ds and arm=='real'").reset_index(drop=True)
        assert list(r.file)==list(t.file[:len(r)])
        y=t[names].to_numpy();x=t[NAMES].to_numpy()
        residual=np.zeros_like(y)
        for tr,te in splits(r,'blocked'):
            sc=y[tr].std(0)
            model=ExtraTreesRegressor(n_estimators=120,random_state=42,n_jobs=10,min_samples_leaf=2)
            model.fit(x[tr],y[tr]/sc)
            ix=np.r_[te,np.arange(len(r),len(t))]
            diff=y[ix]-model.predict(x[ix])*sc
            residual[te]=diff[:len(te)]
            residual[len(r):]+=diff[len(te):]/5
        t[names]=residual
        for k,g in t.groupby('key'):
            ref=g[g.arm=='real'][names].values
            for arm in ['dynamic_005','unconstrained_005']:
                b=g[g.arm==arm][names].values
                w=np.array([wasserstein_distance(u,v) for u,v in zip(ref.T,b.T)])/ref.std(0,ddof=1)
                for f,val in zip(names,w):
                    extra.append(dict(ds=ds,key=k,arm=arm,feature=f,family=next(j for j,fs in groups.items() if f in fs),residual_w=val))
    for (ds,k),g in df[df.arm=='real'].groupby(['ds','key']):
        mu=g[names].mean().values
        sd=g[names].std().values
        f=g.file.iloc[0]
        x=gray(f)
        for option,img in [('real',x),('rot90',x.rot90(1)),('flat',torch.full_like(x,220)),('blur',F.avg_pool2d(F.pad(x[None,None],(4,4,4,4),mode='reflect'),9,1)[0,0])]:
            vals=calc(img).numpy()
            err=(np.sqrt(1+((vals-mu)/sd)**2)-1)
            for fam,features in groups.items():
                ix=[names.index(v) for v in features]
                checks.append(dict(ds=ds,key=k,control=option,family=fam,loss=err[ix].mean(),change=np.mean(abs(vals[ix]-g.iloc[0][features].to_numpy(float))/sd[ix])))
    a=pd.DataFrame(extra)
    a.to_csv(P/'residuals.csv',index=False)
    print(a.groupby(['family','ds']).residual_w.mean().unstack().round(3))
    b=pd.DataFrame(checks)
    b.to_csv(P/'controls.csv',index=False)
    c=b.pivot(index=['ds','key','family'],columns='control',values='loss')
    print((c[['flat','blur']].lt(c.real,axis=0)).groupby('family').sum())
    print(b[b.control=='rot90'].groupby('family').change.max())
if __name__=='__main__':main()
