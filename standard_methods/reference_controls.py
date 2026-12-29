"""Corrected real-field reference, Model F nearest neighbors and frozen VAE controls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from features import prepare
from run_ml_benchmarks import corrected
from standard_methods.pilot.score import red, families
from standard_methods.control_fields import TEMP

OUT = Path('standard_methods/controls')
OUT.mkdir(exist_ok=True)
DATASETS = ('ds1','ds2')

def save(name, rows):
    df = pd.DataFrame(rows)
    assert len(df) and not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(OUT/(name+'.csv'),index=False)
    return df

def distances(a,b,sd):
    return pd.Series({f: wasserstein_distance(a[f], b[f])/sd[f] for f in sd.index})

def balance(w):
    groups = [g for g in families if set(g)<=set(w.index)]
    assert sorted(sum(groups,[])) == sorted(w.index)
    return np.mean([w[g].mean() for g in groups])

def floors():
    rng = np.random.default_rng(42)
    rows = []
    for ds in DATASETS:
        real,_ = corrected(ds)
        for key,g in real.groupby('key'):
            x = g.sort_values('capture_num')[red]
            n = min(100,len(x)//2)
            sd = x.std()
            assert (sd>0).all()
            for scheme,repeats in [('random',20),('blocked',1)]:
                for rep in range(repeats):
                    v = x.iloc[rng.permutation(len(x))] if scheme=='random' else x
                    rows.append(dict(ds=ds,key=key,scheme=scheme,rep=rep,n_per_side=n,
                                     W_family=balance(distances(v.iloc[:n],v.iloc[-n:],sd))))
    detail = save('real_reference_splits',rows)
    by_key = save('real_reference_cohorts',detail.groupby(['ds','key','scheme']).W_family.mean().reset_index())
    print(save('real_reference',by_key.groupby(['ds','scheme']).W_family.mean().reset_index()))

def digest(path):
    return hashlib.sha256(prepare(path).tobytes()).hexdigest()

def neighbors():
    syn = pd.read_csv('eval_results_replication_F/synthetic_features.csv',dtype={'key':str})
    syn = syn[syn.arm=='F'].copy()
    assert len(syn)==5400 and syn.path.is_unique and not syn.duplicated(['ds','key','training_seed','slot']).any()
    assert set(syn.training_seed)=={42,123,456}
    assert (syn.groupby(['ds','key','training_seed']).size()==100).all()
    real = {ds: corrected(ds)[0] for ds in DATASETS}
    paths = pd.concat([r.path for r in real.values()]+[syn.path])
    assert len(paths)==13662 and paths.is_unique
    with ThreadPoolExecutor(10) as pool:
        hashes = dict(zip(paths,pool.map(digest,paths)))
    training = {hashes[p] for r in real.values() for p in r.path}
    rows, details = [], []
    for ds,r in real.items():
        for key,x in r.groupby('key'):
            y = syn[(syn.ds==ds)&(syn.key==key)]
            assert len(y)==300
            q = pd.concat([x[['path',*red]],y[['path',*red]]],ignore_index=True)
            def nearest(ref):
                sd = ref[red].std()
                assert (sd>0).all()
                d = cdist(q[red]/sd,ref[red]/sd)
                d[np.arange(len(x)),ref.index.get_indexer(x.index)] = np.inf
                return d.min(axis=1),ref.path.values[d.argmin(axis=1)]
            dist,nn = nearest(x)
            glob,gn = nearest(r)
            base = dist[:len(x)]
            threshold = np.quantile(base,.01)
            z = pd.DataFrame(dict(ds=ds,key=key,path=q.path,nearest=nn,distance=dist,
                dataset_nearest=gn,dataset_distance=glob,sha256=q.path.map(hashes),
                arm=['real_loo']*len(x)+['F']*len(y),training_seed=[0]*len(x)+y.training_seed.tolist()))
            z['below_real_p01'] = dist<threshold
            z['pixel_match'] = (z.arm=='F') & z.sha256.isin(training)
            details.append(z)
            t = z[z.arm=='F']
            rows.append(dict(ds=ds,key=key,n=len(t),n_real=len(x),real_p01=threshold,
                real_median=np.median(base),median=t.distance.median(),minimum=t.distance.min(),
                median_ratio=t.distance.median()/np.median(base),below_real_p01=t.below_real_p01.sum(),
                pixel_matches=t.pixel_match.sum(),unique_neighbors=t.nearest.nunique()))
    audit=save('memorization_audit',pd.concat(details))
    assert len(audit)==13662
    s=save('memorization_cohorts',rows)
    print(save('memorization_summary',s.groupby('ds').agg(n=('n','sum'),pixel_matches=('pixel_matches','sum'),
        below_real_p01=('below_real_p01','sum'),median_cohort_ratio=('median_ratio','median')).reset_index()))

def vae():
    def load(tag):
        return pd.read_csv(TEMP/(tag+'.csv'),dtype={'key':str})
    rows, paired, details = [], [], []
    for tag in ['ribo','external']:
        decoded = load(tag)
        assert len(decoded)==(1800 if tag=='ribo' else 800)
        real = (pd.concat([corrected(ds)[0].assign(ds=ds) for ds in DATASETS])
                if tag=='ribo' else load('external_real'))
        cols=[f for f in red if tag=='ribo' or f!='lab_b_mean']
        assert sorted(sum([g for g in families if set(g)<=set(cols)],[]))==sorted(cols)
        for (ds,key),v in decoded.groupby(['ds','key']):
            ref=real[(real.ds==ds)&(real.key==key)].set_index('path')
            src=ref.loc[v.path,cols].reset_index(drop=True)
            assert len(v)==len(src)==100 and v.path.is_unique
            sd=ref[cols].std()
            assert (sd>0).all(),(key,sd[sd<=0])
            absolute=(v[cols].reset_index(drop=True)-src).abs().div(sd)
            err=absolute.mean(axis=1)
            full,matched,selection=distances(v,ref,sd),distances(v,src,sd),distances(src,ref,sd)
            names = ['morphology','topology','intensity','color','gabor','other_texture']
            for name,family in zip(names,families,strict=True):
                for f in family:
                    if f in cols:
                        details.append(dict(ds=ds,key=key,feature=f,family=name,real_sd=sd[f],
                            W_full=full[f],W_paired=matched[f],W_source_full=selection[f],
                            paired_abs_z=absolute[f].mean()))
            paired.append(v[['ds','key','path']].assign(paired_abs_z=err.values))
            rows.append(dict(ds=ds,key=key,n=len(v),reference=len(ref),features=len(cols),
                W_family_full=balance(full),W_family_paired=balance(matched),
                W_source_full=balance(selection),paired_abs_z=err.mean()))
    save('vae_descriptors',details)
    save('vae_pairs',pd.concat(paired))
    a=save('vae_cohorts',rows)
    print(save('vae_summary',a.groupby(['ds','features'])[['W_family_full','W_family_paired',
        'W_source_full','paired_abs_z']].mean().reset_index()).to_string(index=False))

if __name__=='__main__':
    for task in sys.argv[1:] or ['floors','neighbors','vae']:
        {'floors':floors,'neighbors':neighbors,'vae':vae}[task]()
