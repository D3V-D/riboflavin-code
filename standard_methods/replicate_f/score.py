"""Paired analysis with identical transforms and RF training across arms."""
from standard_methods.replicate_f.plan import *
from standard_methods.pilot.score import field,red,all71,features,common,families,C
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance
unused_families=[[f for f in fam if f in common] for fam in families]
unused_families=[fam for fam in unused_families if fam]

def save(df,name):
    o.finite(df)
    df.to_csv(R/(name+'.csv'),index=False)

def images():
    old=existing()
    new=[]
    for s in SEEDS:
        root=R/str(s)/'images'
        log=read(root/'generation_log.csv')
        seeds={(r.group,r.key,r.slot):r.seed for r in log.itertuples() if r.status=='saved'}
        for ds,k,seed in JOBS:
            if s!=seed:continue
            group=ds+'_F'
            for i in o.SEEDS:
                new.append(dict(ds=ds,key=k,arm='F',label=float(k.split('_')[0]),training_seed=s,slot=i,
                                seed=seeds[group,k,i],path=str(root/group/k/f'{i}.png')))
    t=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
    assert len(t)==t.path.nunique()==10800
    frames=[]
    with ProcessPoolExecutor(10) as pool:
        for (ds,k,arm,s),v in t.groupby(['ds','key','arm','training_seed']):
            assert sorted(v.slot)==o.SEEDS
            dest=R/str(s)/'features'/f'{ds}_{k}_{arm}.csv'
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                frame=read(dest)
                assert frame.path.tolist()==v.path.tolist()
            else:
                frame=pd.concat([v.reset_index(drop=True),pd.DataFrame(pool.map(field,v.path,chunksize=3))],axis=1)
                o.finite(frame)
                tmp=dest.with_suffix('.tmp')
                frame.to_csv(tmp,index=False);tmp.replace(dest)
            frames.append(frame)
            print('FEATURES',len(frames),'/108',flush=True)
    return pd.concat(frames,ignore_index=True)

def analyze(syn,test):
    meta=read(D/'images.csv')
    rows=[];detail=[];pred=[]
    for ds in ('ds1','ds2'):
        real=read(D.parent/'results'/f'{ds}_real.csv')
        m=meta[(meta.ds==ds)&(meta.arm=='real')].reset_index(drop=True)
        assert m.path.equals(real.path)
        real[C]=m[C]
        assert (real.groupby('key')[features].std()>0).all().all()
        sub=syn[syn.ds==ds].copy()
        for spec,names in [('63',red),('71',all71)]:
            sc,clf,reg=o.fit(real,names=names)
            x=sc.transform(sub[names].values)
            sub['pred'+spec]=clf.predict(x).astype(float)
            sub['est'+spec]=reg.predict(x)
        pred.append(sub)
        for (key,seed),group in sub.groupby(['key','training_seed']):
            ref=real[real.key==key]
            sd=ref[features].std()
            base=np.median(pdist(ref[red].values/sd[red].values))
            bad=set(group[group.slot!=group.seed].slot)
            assert set(group.arm)=={'unconstrained','F'}
            for arm,g in group.groupby('arm'):
                assert sorted(g.slot)==o.SEEDS
                for view,b in [('all',g),('matched',g[~g.slot.isin(bad)])]:
                    tag=dict(ds=ds,key=key,training_seed=seed,arm=arm,view=view,
                             subset='pilot' if (ds,key) in COHORTS else 'remaining',n=len(b))
                    w=pd.Series({f:wasserstein_distance(ref[f],b[f])/sd[f] for f in features})
                    z=(b[features].mean()-ref[features].mean())/sd
                    ratio=b[features].std()/sd
                    rows.append(dict(**tag,W_family=np.mean([w[f].mean() for f in families]),
                        W46=w[common].mean(),W46_balanced=np.mean([w[f].mean() for f in unused_families]),
                        W63=w[red].mean(),MAZ71=z[all71].abs().mean(),area_sd=ratio.area_fraction,
                        diversity=np.median(pdist(b[red].values/sd[red].values))/base,
                        rf63=(b.pred63==b.label).mean(),rf71=(b.pred71==b.label).mean(),
                        mae63=(b.est63-b.label).abs().mean(),mae71=(b.est71-b.label).abs().mean()))
                    detail.extend(dict(**tag,feature=f,W=w[f],z=z[f],sd_ratio=ratio[f]) for f in features)
    a=pd.DataFrame(rows)
    assert len(a)==(24 if test else 216)
    ids=['ds','key','arm','view']
    prior=read(P/'results_BCDEFG'/'cohorts.csv')
    prior=prior[prior.arm.isin(['unconstrained','F'])].set_index(ids).sort_index()
    verify=a[(a.subset=='pilot')&(a.training_seed==42)].set_index(ids).sort_index()
    assert prior.index.equals(verify.index)
    for col in sorted(set(prior)&set(verify)):
        np.testing.assert_allclose(verify[col],prior[col],rtol=1e-6,atol=1e-7)
    print('Pilot scores reproduced across six cohorts and two arms.')
    if test:return
    save(a,'cohorts');save(pd.DataFrame(detail),'descriptors');save(pd.concat(pred),'synthetic_features')
    metrics=list(a.columns)[a.columns.get_loc('W_family'):]
    def summarize(frame,keys,name):
        t=frame.groupby(keys)[metrics].agg(['mean','std'])
        t.columns=['_'.join(c) for c in t.columns]
        save(t.reset_index(),name)
    summarize(a,['ds','key','arm','view'],'cohort_mean_sd')
    allsets=pd.concat([a,a.assign(subset='full')])
    full=pd.concat([allsets,allsets.assign(ds='combined')])
    keys=['subset','ds','view']
    seed=full.groupby(keys+['training_seed','arm'])[metrics].mean().reset_index()
    save(seed,'per_seed')
    summarize(seed,keys+['arm'],'summary')
    pair=seed.set_index(keys+['training_seed','arm'])
    delta=(pair.xs('F',level='arm')-pair.xs('unconstrained',level='arm')).reset_index()
    save(delta,'F_minus_control')
    summarize(delta,keys,'paired_mean_sd')

if __name__=='__main__':
    test='--check' in sys.argv
    if test:
        t=pd.concat([read(P/(a+'_features.csv')) for a in ('F','unconstrained')],ignore_index=True)
        for _,row in t.groupby(['ds','key','arm']).head(1).iterrows():
            values=field(row.path)
            np.testing.assert_allclose([values[k] for k in features],row[features].to_numpy(float),atol=1e-6)
        t['training_seed']=42
    else:t=images()
    analyze(t,test)
