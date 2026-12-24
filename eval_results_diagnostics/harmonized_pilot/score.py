"""Equal cohort weighting. Paired generation slots and descriptive comparisons only."""
import pandas as pd, numpy as np
from pathlib import Path
from scipy.spatial.distance import pdist,cdist
from scipy.stats import wasserstein_distance
import run_and_eval_offset005 as o
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from features import HELDOUT_10,NAMES
P=Path(__file__).resolve().parent
T=Path('eval_results_replication/three_seed')
o.I=P/'images'
def save(df,name):
    o.finite(df)
    df.to_csv(P/(name+'.csv'),index=False)
def read(p):return pd.read_csv(p,dtype={'key':str})
def controls(queue):
    old=read(T/'synthetic_features.csv')
    parts=[]
    for ds,k in sorted(set((g[:3],k) for g,k in queue)):
        for arm in ['dynamic','unconstrained']:
            t=old[(old.training_seed==42)&(old.group==ds+'_'+arm)&(old.key==k)]
            assert sorted(t.slot)==o.SEEDS
            parts.append(t)
    return pd.concat(parts,ignore_index=True)
def take(task):return o.row(task)
def evaluate(queue,unused):
    log=read(o.I/'generation_log.csv')
    saved={(r.group,r.key,r.slot):r.seed for r in log.itertuples() if r.status=='saved'}
    tasks=[(g,k,s,saved[g,k,s]) for g,k in queue for s in o.SEEDS]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn')) as pool:
        new=pd.DataFrame(pool.map(take,tasks,chunksize=8))
    new['training_seed']=42
    assert len(new)==1200
    save(new,'synthetic_features')
    combined=pd.concat([controls(queue),new],ignore_index=True)
    report(combined,unused,True)
    gallery(combined)
def report(syn,unused,complete):
    rows=[];preds=[];detail=[]
    ref=read(T/'cohort.csv')
    for ds in ('ds1','ds2'):
        real=read(o.D/(ds+'_real.csv'))
        sub=syn[syn.group.str.startswith(ds)].copy()
        for spec in ['63','71']:
            names=o.SPECS[spec]
            sc,clf,reg=o.fit(real,names=names)
            x=sc.transform(sub[names].values)
            sub['pred'+spec]=clf.predict(x).astype(float)
            sub['estimate'+spec]=reg.predict(x)
        preds.append(sub[['group','key','label','slot','seed','pred63','estimate63','pred71','estimate71']])
        for k,t in sub.groupby('key'):
            a=real[real.key==k]
            sd=a[NAMES].std();x=a[o.RED].values/sd[o.RED].values
            base=np.median(pdist(x));d=cdist(x,x);np.fill_diagonal(d,np.inf)
            loo=d.min(1);cut=np.quantile(loo,.01)
            bad=set(t.loc[t.slot!=t.seed,'slot'])
            for group,g in t.groupby('group'):
                assert sorted(g.slot)==o.SEEDS
                for view,b in [('all',g),('matched',g[~g.slot.isin(bad)])]:
                    tag=dict(ds=ds,key=k,arm=group[4:],view=view,n=len(b))
                    y=b[o.RED].values/sd[o.RED].values
                    w=pd.Series({f:wasserstein_distance(a[f],b[f])/sd[f] for f in NAMES})
                    z=(b[NAMES].mean()-a[NAMES].mean())/sd
                    fam=[w[c].mean() for c in o.FAMILIES]
                    nn=cdist(y,x).min(1)
                    def corr(t):
                        u=t[o.RED].values
                        u=u-u.mean(0)
                        u/=np.maximum(np.linalg.norm(u,axis=0),1e-12)
                        return u.T@u
                    delta=np.abs(corr(a)-corr(b))
                    result=dict(**tag,W_family=np.mean(fam),W_heldout=w[HELDOUT_10].mean(),W_unused=w[unused].mean(),
                        W_morphology=fam[0],W_topology=fam[1],W_added=w[['mean_eccentricity','skeleton_length','max_thickness']].mean(),
                        area_sd=b.area_fraction.std()/sd.area_fraction,diversity=np.median(pdist(y))/base,
                        corr_abs=delta[np.triu_indices(len(o.RED),1)].mean(),median_nn_ratio=np.median(nn)/np.median(loo),below_p01_rate=(nn<cut).mean(),
                        rf63=(b.label==b.pred63).mean(),rf71=(b.label==b.pred71).mean(),
                        mae63=(b.label-b.estimate63).abs().mean(),mae71=(b.label-b.estimate71).abs().mean())
                    if tag['arm'] in ['dynamic','unconstrained'] and view=='all':
                        saved=ref[(ref.group==group)&(ref.key==k)&(ref.training_seed==42)].iloc[0]
                        for name in ['W_family','W_heldout','diversity','area_sd','rf63','rf71']:
                            assert np.isclose(result[name],saved[name]),(name,result[name],saved[name])
                    rows.append(result)
                    detail.extend(dict(**tag,feature=f,W=w[f],signed_z=z[f],sd_ratio=b[f].std()/sd[f]) for f in NAMES)
    r=pd.DataFrame(rows)
    assert len(r)==(48 if complete else 24)
    if not complete:return
    save(pd.concat(preds),'predictions');save(pd.DataFrame(detail),'descriptors');save(r,'cohort')
    out=pd.concat([r,r.assign(ds='combined')]).groupby(['ds','view','arm']).mean(numeric_only=True).reset_index()
    save(out,'summary')
    dif=[]
    for left,right in [('B','A'),('A','unconstrained'),('B','unconstrained'),('A','dynamic'),('B','dynamic')]:
        def arm(name):return r[r.arm==name].set_index(['ds','key','view']).drop(columns=['arm','n'])
        dif.append((arm(left)-arm(right)).reset_index().assign(comparison=left+' minus '+right))
    save(pd.concat(dif),'paired_differences')
    print(out.round(4).to_string(index=False))


def gallery(t):
    import os
    html=['<meta charset="utf-8"><title>Matched pilot fields</title><style>body{font:16px system-ui;margin:3%}section{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}img{width:100%}</style><h1>Matched pilot fields</h1><p>First three originally requested seeds retained across all four arms per cohort.</p>']
    for (ds,k),a in t.groupby([t.group.str[:3],t.key]):
        slots=sorted(set(a.slot)-set(a[a.slot!=a.seed].slot))[:3]
        for slot in slots:
            html.append(f'<h2>{ds} {k} &middot; seed {slot}</h2><section>')
            for arm in ['unconstrained','dynamic','A','B']:
                path=a[(a.slot==slot)&(a.group==ds+'_'+arm)].filename.item()
                html.append(f'<div>{arm}<img loading="lazy" src="{os.path.relpath(path,P)}"></div>')
            html.append('</section>')
    (P/'gallery.html').write_text('\n'.join(html))
