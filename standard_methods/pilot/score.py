"""Same reference and scoring transforms for every arm. Preserve earlier stage tables."""
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist
import sys
import pandas as pd
import numpy as np
from standard_methods.pilot.run import P,o,queue,COHORTS
from standard_methods.evaluation import extract,REDUCED_63,NAMES
from standard_methods.selection.measure import D,read,one,C

RENAME={'fft_energy':'mean_log_fft_magnitude','branch_density':'junctions_per_1000px',
        'high_freq_fft_ratio':'high_freq_power_fraction'}
def renamed(cols):return [RENAME.get(f,f) for f in cols]
red=renamed(REDUCED_63)
all71=renamed(NAMES)
families=[renamed(f) for f in o.FAMILIES]
assert sorted(sum(families,[]))==sorted(red)
common=[f for f in red if f not in set(renamed('area_fraction edge_density mean_intensity std_intensity skew kurtosis mean_thickness mean_local_std std_local_std fractal_dim fft_energy mean_eccentricity skeleton_length max_thickness lab_b_mean orientation_coherence lacunarity'.split()))]
assert len(common)==46
features=all71+['spectral_entropy','spectral_centroid','high_ac_fraction']

def field(path):
    a=extract(path)
    a.pop('fft_energy')
    a.pop('branch_density')
    a.update(zip(C,one(path)))
    return a

def ready(arm):
    dest=P/(arm+'_features.csv')
    if dest.exists():return read(dest)
    if arm=='unconstrained':
        v=read(D/'images.csv')
        t=v[(v.arm==arm)&(v.training_seed==42)&pd.MultiIndex.from_frame(v[['ds','key']]).isin(COHORTS)]
        t=t[['ds','key','arm','label','slot','seed','path']].reset_index(drop=True)
    else:
        log=read(o.I/'generation_log.csv')
        seeds={(r.group,r.key,r.slot):r.seed for r in log.itertuples() if r.status=='saved'}
        t=pd.DataFrame([dict(ds=g[:3],key=k,arm=arm,label=float(k.split('_')[0]),slot=s,seed=seeds[g,k,s],
            path=str(o.I/g/k/f'{s}.png')) for g,k in queue(arm) for s in o.SEEDS])
    assert len(t)==600 and t.path.is_unique
    with ProcessPoolExecutor(12) as pool:
        t=pd.concat([t,pd.DataFrame(pool.map(field,t.path,chunksize=5))],axis=1)
    o.finite(t)
    tmp=dest.with_suffix('.tmp')
    t.to_csv(tmp,index=False);tmp.replace(dest)
    return t

def report(arms):
    out=P/('results_'+(arms or 'control'))
    out.mkdir(exist_ok=True)
    syn=pd.concat([ready(a) for a in ['unconstrained',*arms]],ignore_index=True)
    selection=read(D/'images.csv')
    rows=[];details=[];predictions=[]
    for ds in ['ds1','ds2']:
        real=read(D.parent/'results'/f'{ds}_real.csv')
        meta=selection[(selection.ds==ds)&(selection.arm=='real')].reset_index(drop=True)
        assert meta.path.equals(real.path)
        for f in C:real[f]=meta[f]
        sub=syn[syn.ds==ds].copy()
        for spec,names in [('63',red),('71',all71)]:
            sc,clf,reg=o.fit(real,names=names)
            x=sc.transform(sub[names].values)
            sub['pred'+spec]=clf.predict(x).astype(float)
            sub['est'+spec]=reg.predict(x)
        predictions.append(sub)
        for key,group in sub.groupby('key'):
            ref=real[real.key==key]
            sd=ref[features].std()
            assert (sd>0).all()
            base=np.median(pdist(ref[red].values/sd[red].values))
            excluded=set(group[group.slot!=group.seed].slot)
            for arm,g in group.groupby('arm'):
                assert sorted(g.slot)==o.SEEDS
                for view,b in [('all',g),('matched',g[~g.slot.isin(excluded)])]:
                    tag=dict(ds=ds,key=key,arm=arm,view=view,n=len(b))
                    w=pd.Series({f:wasserstein_distance(ref[f],b[f])/sd[f] for f in features})
                    z=(b[features].mean()-ref[features].mean())/sd
                    ratio=b[features].std()/sd
                    rows.append(dict(**tag,W46=w[common].mean(),W_family=np.mean([w[f].mean() for f in families]),
                        W63=w[red].mean(),MAZ71=z[all71].abs().mean(),W_color=w.lab_b_mean,
                        W_orientation=w.orientation_coherence,W_entropy=w.spectral_entropy,
                        W_junctions=w.junctions_per_1000px,area_sd=ratio.area_fraction,
                        diversity=np.median(pdist(b[red].values/sd[red].values))/base,
                        rf63=(b.pred63==b.label).mean(),rf71=(b.pred71==b.label).mean(),
                        mae63=(b.est63-b.label).abs().mean(),mae71=(b.est71-b.label).abs().mean()))
                    details.extend(dict(**tag,feature=f,common=f in common,W=w[f],z=z[f],sd_ratio=ratio[f]) for f in features)
    r=pd.DataFrame(rows)
    assert len(r)==12*(1+len(arms))
    summary=pd.concat([r,r.assign(ds='combined')]).groupby(['ds','view','arm']).mean(numeric_only=True).reset_index()
    for name,t in [('cohorts',r),('summary',summary),('descriptors',pd.DataFrame(details)),('synthetic_features',pd.concat(predictions))]:
        o.finite(t)
        t.to_csv(out/(name+'.csv'),index=False)
    print(summary.query("ds=='combined' and view=='matched'").to_string(index=False))
if __name__=='__main__':report(sys.argv[1] if len(sys.argv)>1 else '')
