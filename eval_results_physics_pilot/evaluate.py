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
    hist=pd.concat([read(ST[i]/'features.csv') for i in [1,3]],ignore_index=True)
    phys=read(F/'measurements.csv')
    rows=[]
    for ds,k in cohorts:
        maps={}
        for a in arms:
            if reused(ds,k,a) or check:
                arm=a if reused(ds,k,a) else 'dynamic'
                x=hist[(hist.ds==ds)&(hist.key==k)&(hist.arm==arm)&(hist.step==1000)&(hist.scale==1)&(hist.train_seed==42)]
                assert len(x)==100
                maps[a]=dict(zip(x.seed,x.filename))
            else:
                maps[a]={s:str(f) for s in range(42,142) if valid(f:=P/'images'/ds/k/a/f'{s}.png')}
        seeds=sorted(set.intersection(*(set(d) for d in maps.values())))
        assert len(seeds)>1
        for a in arms:
            for s in seeds[:3] if check else seeds:
                rows.append(dict(ds=ds,key=k,arm=a,seed=s,filename=maps[a][s]))
    meta=pd.DataFrame(rows)
    print('MEASURE',len(meta))
    sp.torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        features=pd.DataFrame(pool.map(row,meta.filename.unique(),chunksize=3))
    data=meta.merge(features,on='filename',validate='many_to_one')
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
    assert len(summary)==12
    if check:print('PASS');return
    for name,d in [('measurements',data),('per_cohort',summary),('summary',summary.groupby('arm').mean(numeric_only=True).reset_index())]:
        d.to_csv(P/(name+'.csv'),index=False)
        finite(read(P/(name+'.csv')))
    print(summary.round(3).to_string(index=False))
if __name__=='__main__':main()

