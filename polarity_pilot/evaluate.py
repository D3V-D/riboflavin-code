from pathlib import Path
from fields import desc,GRAY
from features import NAMES as N,HELDOUT_10
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np,sys
P=Path('polarity_pilot');E=Path('external_phase2')
keys=['needle_0.5','with_impurity','without_impurity']
F=[N[:5]+N[12:14]+['fractal_dim','solidity','aspect_ratio','lcc_fraction','lacunarity','orientation_coherence'],N[9:12]+['euler_number','branch_density'],N[5:9],[c for c in GRAY if c.startswith('gabor_')],N[14:19]+['fft_energy','laplacian_variance','high_freq_fft_ratio']]
assert sorted(sum(F,[]))==sorted(GRAY)
def extract_one(t):
    k,a,s,seed=t
    with Image.open(P/'Data/generated'/a/k/f'{s}.png') as im:return dict(key=k,arm=a,slot=s,seed=seed,**desc(im))
def evaluate(g):
    real=pd.read_csv(E/'real.csv')
    out=[]
    for needles in [True,False]:
        x=real[real.key.str.startswith('needle')==needles]
        rf=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=6).fit(x[GRAY],x.key)
        for k,h in g[g.key.str.startswith('needle')==needles].groupby('key'):
            z=x[x.key==k];sd=z[GRAY].std();assert sd.min()>0
            shared=set.intersection(*(set(t.seed)&set(range(42,142)) for _,t in h.groupby('arm')))
            for arm,t in h.groupby('arm'):
                for view,v in [('all',t),('paired',t[t.seed.isin(shared)])]:
                    assert len(v)>1
                    w={c:wasserstein_distance(v[c],z[c])/sd[c] for c in GRAY}
                    pred=rf.predict(v[GRAY])
                    out.append(dict(key=k,arm=arm,view=view,n=len(v),W=np.mean([np.mean([w[c] for c in f]) for f in F]),held=np.mean([w[c] for c in HELDOUT_10 if c in w]),flat=np.mean(list(w.values())),RF=np.mean(pred==k),brightness=v.brightness.mean(),brightness_z=(v.brightness.mean()-z.brightness.mean())/z.brightness.std(),area=v.area_fraction.mean(),area_sd=v.area_fraction.std()/sd.area_fraction,diversity=np.median(pdist(v[GRAY]/sd))/np.median(pdist(z[GRAY]/sd))))
    return pd.DataFrame(out)
if __name__=='__main__':
    g=pd.read_csv(E/'synthetic.csv')
    g=g[g.key.isin(keys)&(g.arm=='unconstrained_005')].assign(arm='original_005')
    assert len(g)==300
    check='--check' in sys.argv
    if not check:
        a=pd.read_csv(P/'generated.csv').query("status=='saved'").drop_duplicates(['arm','key','slot'],keep='last')
        with ProcessPoolExecutor(8) as pool:new=pd.DataFrame(pool.map(extract_one,a[['key','arm','slot','seed']].itertuples(index=False,name=None),chunksize=4))
        g=pd.concat([g,new],ignore_index=True)
        assert g.groupby(['key','arm']).ngroups==12 and np.isfinite(g[GRAY]).all().all()
        g.to_csv(P/'synthetic.csv',index=False)
    s=evaluate(g);assert np.isfinite(s.select_dtypes('number')).all().all()
    print(s.query("view=='paired'").to_string(index=False))
    s.to_csv(P/('reference.csv' if check else 'results.csv'),index=False)
