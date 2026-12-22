from run import *
from run_and_eval_offset005 import valid,fit,extract,prepare,RED,NAMES,FAMILIES,HELDOUT_10,D,finite
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist
from concurrent.futures import ProcessPoolExecutor
import spatial_gpu as sp
def read(p):return pd.read_csv(p,dtype={'key':str})
def row(f):
    gray=sp.torch.tensor(np.array(prepare(f).convert("L")),dtype=sp.torch.float32)
    return dict(filename=f,brightness=float(gray.mean()),**extract(f),**dict(zip(sp.names,sp.calc(gray).tolist())))
def dist(x,sd):
    return np.median(pdist(x[RED].values/sd[RED].values))
def score(t,r):
    cols=NAMES+sp.names
    sd=r[cols].std()
    z=(t[cols].mean()-r[cols].mean())/sd
    w=pd.Series({c:wasserstein_distance(r[c],t[c])/sd[c] for c in cols})
    return dict(n=len(t),family_W=np.mean([w[c].mean() for c in FAMILIES]),heldout_W=w[HELDOUT_10].mean(),
        family_MAZ=np.mean([z[c].abs().mean() for c in FAMILIES]),texture_W=w[FAMILIES[4]+FAMILIES[5]].mean(),
        brightness_z=(t.brightness.mean()-r.brightness.mean())/r.brightness.std(),
        area_sd=t.area_fraction.std()/sd.area_fraction,diversity=dist(t,sd)/dist(r,sd),
        **{g+'_W':w[c].mean() for g,c in sp.groups.items()})
def main():
    check='--check' in sys.argv
    old=read(P.parent/'measurements.csv')
    finite(old)
    phys=read(F/'measurements.csv')
    rows=[];existing=[]
    for ds,k in cohorts:
        b=old[(old.ds==ds)&(old.key==k)]
        assert len(b)==400 and b.arm.nunique()==4
        assert all(sorted(v.seed)==list(range(42,142)) for _,v in b.groupby('arm'))
        paths={a:{s:P/'images'/ds/k/a/f'{s}.png' for s in range(42,142)} for a in arms}
        seeds=[s for s in range(42,142) if check or all(valid(paths[a][s]) for a in arms)]
        if len(seeds)<100:print('UNMATCHED',ds,k,sorted(set(range(42,142))-set(seeds)))
        if check:seeds=seeds[:3]
        assert len(seeds)>1
        existing.append(b[b.seed.isin(seeds)])
        for a in arms:
            for seed in seeds:
                f=b[(b.arm=='dynamic')&(b.seed==seed)].filename.item() if check else str(paths[a][seed])
                rows.append(dict(ds=ds,key=k,arm=a,seed=seed,filename=f))
    meta=pd.DataFrame(rows)
    print('MEASURE',len(meta))
    sp.torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        features=pd.DataFrame(pool.map(row,meta.filename.unique(),chunksize=3))
    data=pd.concat(existing+[meta.merge(features,on='filename',validate='many_to_one')],ignore_index=True)
    finite(data)
    results=[]
    for ds in ['ds1','ds2']:
        real=read(D/(ds+'_real.csv'))
        models={len(c):(c,fit(real,names=c)) for c in (RED,NAMES)}
        for (k,arm),t in data[data.ds==ds].groupby(['key','arm']):
            r=real[real.key==k].merge(phys[phys.arm=='real'][['file']+sp.names],left_on='path',right_on='file',validate='one_to_one')
            assert len(r)==sum(real.key==k)
            out=dict(ds=ds,key=k,arm=arm,**score(t,r))
            for spec,(cols,(sc,clf,reg)) in models.items():
                x=sc.transform(t[cols].values)
                out['rf'+str(spec)]=100*np.mean(clf.predict(x).astype(float)==float(k.split('_')[0]))
            results.append(out)
    summary=pd.DataFrame(results)
    finite(summary)
    assert len(summary)==21
    if check:print('PASS');return
    for name,d in [('measurements',data),('per_cohort',summary),('summary',summary.groupby('arm').mean(numeric_only=True).reset_index())]:
        d.to_csv(P/(name+'.csv'),index=False)
        finite(read(P/(name+'.csv')))
    print(summary.round(3).to_string(index=False))
if __name__=='__main__':main()

