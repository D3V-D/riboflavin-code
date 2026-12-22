from generate import P,keys,cohorts,grid,path
from run_and_eval_offset005 import D,E,inputs,extract,prepare,fit,RED,NAMES,FAMILIES,finite,ALL,valid
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.distance import pdist
import pandas as pd,numpy as np,sys
def row(task):
    tag,ds,k,s,c,i=task
    f=path(*task)
    assert valid(f),f
    return dict(tag=tag,ds=ds,key=k,step=s,scale=c,seed=i,filename=str(f.relative_to('/workspace')),
        brightness=np.asarray(prepare(f).convert('L')).mean(),**extract(f))
def save(d,name):
    finite(d)
    d.to_csv(P/(name+'.csv'),index=False)
def distance(x,sd):
    return np.median(pdist(x[RED].to_numpy()/sd[RED].to_numpy()))/np.sqrt(63)
def main():
    old,real=inputs()
    base=[]
    for tag,d in [('original0',old),('offset0025',pd.read_csv(D/'offset0025_pilot/synthetic_features.csv',dtype={'key':str})),('offset005',pd.read_csv(E/'synthetic_features.csv',dtype={'key':str}))]:
        for ds,k in cohorts:
            if ds=='ds2' and tag!='offset005':continue
            x=d[(d.group==ds+'_dynamic')&(d.key==k)].sort_values('seed')
            assert list(x.seed)==list(range(42,142))
            base.append(x[['key','seed','filename']+ALL].assign(tag=tag,ds=ds,step=1500,scale=1.))
    tasks=[(tag,ds,k,s,c,i) for tag,ds,k,s,c,folder,seeds in grid() for i in seeds]
    assert len(tasks)==1400
    check='--check' in sys.argv
    if not check:
        flags=pd.read_csv(P/'generation.csv',dtype={'key':str})
        blocked={(v.tag,v.ds,v.key,v.step,v.scale,v.seed) for v in flags.itertuples() if v.status=='flagged'}
        tasks=[t for t in tasks if t not in blocked]
        assert len(tasks)==1398
        with ProcessPoolExecutor(6) as pool:
            fresh=pd.DataFrame(pool.map(row,tasks,chunksize=10))
        save(fresh,'features')
        base.append(fresh)
    data=pd.concat(base,ignore_index=True)
    predictions=[];results=[]
    for ds,r in real.items():
        d=data[data.ds==ds].copy()
        for cols in (RED,NAMES):
            sc,clf,_=fit(r,names=cols)
            d['pred'+str(len(cols))]=clf.predict(sc.transform(d[cols].to_numpy())).astype(float)
        predictions.append(d[['tag','ds','key','step','scale','seed','pred63','pred71']])
        for (tag,k,s,c),t in d.groupby(['tag','key','step','scale']):
            ref=r[r.key==k]
            sd=ref[ALL].std()
            for n in ([25,100] if len(t)==100 else [25]):
                wanted=set(range(42,42+n))
                if n==25 and tag in ('matched0','repeat005') and k=='12.5_type_0':wanted.remove(49)
                if n==25 and tag in ('scale','offset005') and k=='50_type_0':wanted.remove(50)
                x=t[t.seed.isin(wanted)]
                assert sorted(x.seed)==sorted(wanted)
                z=(x[ALL].mean()-ref[ALL].mean())/sd
                assert np.isfinite(z).all()
                y=float(k.split('_')[0])
                results.append(dict(tag=tag,ds=ds,key=k,step=s,scale=c,n=len(x),
                    rf63=100*(x.pred63==y).mean(),rf71=100*(x.pred71==y).mean(),
                    balanced=np.mean([z[cols].abs().mean() for cols in FAMILIES]),
                    texture=z[FAMILIES[4]+FAMILIES[5]].abs().mean(),brightness_z=z.brightness,
                    area_sd=x.area_fraction.std()/sd.area_fraction,diversity=distance(x,sd)/distance(ref,sd)))
    a=pd.DataFrame(results)
    finite(a)
    if check:
        print('Checked',len(tasks),'tasks and baseline rows',len(a));return
    save(pd.concat(predictions),'predictions')
    final=a[(a.n==100)&(a.ds=='ds1')]
    curve=a[(a.n<=25)&a.tag.isin(['matched0','repeat005'])]
    sweep=a[(a.n<=25)&a.tag.isin(['scale','offset005'])]
    assert (len(final),len(curve),len(sweep))==(13,24,25)
    for name,t in [('final',final),('curve',curve),('sweep',sweep)]:
        save(t,name)
        print(name,t.round(3).to_string(index=False))
    print('DONE')
if __name__=='__main__':main()
