from spatial import *
from features import NAMES
from run_ml_benchmarks import splits
from sklearn.ensemble import RandomForestClassifier,ExtraTreesRegressor
from sklearn.metrics import r2_score
from scipy.stats import wasserstein_distance
def main():
    data=inputs()
    df=read(P/'measurements.csv')
    assert df.file.tolist()==data.file.tolist()
    light=read(P/'illumination.csv')
    groups_idx={k:[names.index(c) for c in v] for k,v in groups.items()}
    scores=[];det=[];errors=[]
    for ds in ('ds1','ds2'):
        real=data[(data.ds==ds)&(data.arm=='real')].copy().reset_index(drop=True)
        t=df[(df.ds==ds)&(df.arm=='real')].reset_index(drop=True)
        y=t[names].values
        x=real[NAMES].values
        labels=real.label.astype(str).values
        cv=list(splits(real,'blocked'))
        yp=np.zeros_like(y)
        ex=np.zeros(len(t))
        for fold,(tr,te) in enumerate(cv):
            sc=y[tr].std(0)
            est=ExtraTreesRegressor(n_estimators=120,random_state=42,n_jobs=10,min_samples_leaf=2)
            yp[te]=est.fit(x[tr],y[tr]/sc).predict(x[te])*sc
            ex[te]=fold
        r2=r2_score(y,yp,multioutput='raw_values')
        for fam,ft in {**groups,'spatial35':names,'original71':NAMES,'combined106':NAMES+names}.items():
            xx=pd.concat([real[NAMES],t[names]],axis=1)[ft].values
            for fold,(tr,te) in enumerate(cv):
                clf=RandomForestClassifier(n_estimators=150,n_jobs=10,random_state=42)
                pred=clf.fit(xx[tr],labels[tr]).predict(xx[te])
                scores.append(dict(ds=ds,family=fam,fold=fold,n=len(te),accuracy=100*(pred==labels[te]).mean()))
        for c,score in zip(names,r2):
            det.append(dict(ds=ds,feature=c,r2=score,family=next(k for k,v in groups.items() if c in v)))
        for k,sub in df[df.ds==ds].groupby('key'):
            r=sub[sub.arm=='real']
            r=r.set_index('file').loc[real[real.key==k].sort_values('capture_num').file,names].values
            sd=r.std(0,ddof=1)
            assert (sd>0).all()
            def put(tag,err):
                for fam,idx in groups_idx.items():
                    errors.append(dict(ds=ds,key=k,condition=tag,family=fam,error=err[idx].mean()))
            def w(u,v):return np.array([wasserstein_distance(a,b) for a,b in zip(u.T,v.T)])/sd
            n=min(100,len(r)//2)
            put('blocked',w(r[:n],r[-n:]))
            for arm,b in sub[sub.arm!='real'].groupby('arm'):
                put(arm,w(r,b[names].values))
            q=light[(light.ds==ds)&(light.key==k)]
            def at(g):return q[q.gain==g].sort_values('file')[names].values
            for pct in (5,10):
                put('shift'+str(pct),np.mean([np.abs(at(1+sign*pct/100)-at(1))/sd for sign in [-1,1]],axis=(0,1)))
    for name,rows in [('cv',scores),('redundancy',det),('errors',errors)]:
        d=pd.DataFrame(rows)
        assert np.isfinite(d.select_dtypes('number')).all().all()
        d.to_csv(P/(name+'.csv'),index=False)
if __name__=='__main__':main()
