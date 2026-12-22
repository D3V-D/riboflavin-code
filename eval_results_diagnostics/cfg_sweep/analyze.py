from generate import P,baseline,scales,targets,seeds,jobs,path
from run_and_eval_offset005 import NAMES,RED,FAMILIES,D,fit,extract,prepare,finite,valid
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.distance import pdist
import numpy as np,pandas as pd,sys
def row(task):
    g,k,c,s=task
    f=path(*task)
    assert valid(f),f
    return dict(group=g,key=k,cfg=c,seed=s,slot=s,label=float(k.split('_')[0]),filename=str(f.relative_to('/workspace')),
                brightness=np.asarray(prepare(f).convert('L')).mean(),**extract(f))
def distance(x,sd):
    return np.median(pdist(x[RED].to_numpy()/sd[RED].to_numpy()))/np.sqrt(63)
def write(df,name):
    finite(df)
    df.to_csv(P/(name+'.csv'),index=False)
def main():
    test='--check' in sys.argv
    df=baseline()
    if not test:
        tasks=[(g,k,c,s) for g,k in jobs for c in scales for s in seeds]
        with ProcessPoolExecutor(6) as ex:
            new=pd.DataFrame(ex.map(row,tasks,chunksize=10))
        df=pd.concat([df,new],ignore_index=True)
        assert len(df)==1750 and not df.duplicated(['group','key','cfg','seed']).any()
    rows=[]
    for ds in ('ds1','ds2'):
        train=pd.read_csv(D/(ds+'_real.csv'),dtype={'key':str})
        data=df[df.group.str.startswith(ds)].copy()
        for cols in [RED,NAMES]:
            sc,clf,_=fit(train,names=cols)
            data['pred'+str(len(cols))]=clf.predict(sc.transform(data[cols].to_numpy())).astype(float)
        if not test:write(data,'features_predictions_'+ds)
        for (g,k,c),t in data.groupby(['group','key','cfg']):
            assert sorted(t.seed)==seeds
            r=train[train.key==k]
            sd=r[NAMES].std()
            z=(t[NAMES].mean()-r[NAMES].mean()).abs()/sd
            rows.append(dict(ds=ds,key=k,arm=g[4:],subset='failure' if (ds,k) in targets[:4] else 'guardrail',cfg=c,
                rf63=100*(t.pred63==t.label).mean(),rf71=100*(t.pred71==t.label).mean(),
                balanced=np.mean([z[cols].mean() for cols in FAMILIES]),texture=z[FAMILIES[4]+FAMILIES[5]].mean(),
                area_sd=t.area_fraction.std()/sd.area_fraction,diversity=distance(t,sd)/distance(r,sd)))
    d=pd.DataFrame(rows)
    finite(d)
    def avg(keys):return d.groupby(keys+['cfg']).mean(numeric_only=True).reset_index()
    summary=avg(['subset'])
    print(summary.round(3).to_string(index=False))
    if not test:
        write(d,'per_cohort')
        write(avg(['ds','key']),'pooled_cohorts')
        write(avg(['subset','arm']),'by_arm')
        write(summary,'summary')
if __name__=='__main__':main()
