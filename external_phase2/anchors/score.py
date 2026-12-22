from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import wasserstein_distance
from features import NAMES as N,HELDOUT_10
P=Path('external_phase2');O=P/'anchors'
C=json.loads((P/'freeze.json').read_text())['gray62']
F=[N[:5]+N[12:14]+['fractal_dim','solidity','aspect_ratio','lcc_fraction','lacunarity','orientation_coherence'],N[9:12]+['euler_number','branch_density'],N[5:9],[c for c in C if c.startswith('gabor_')],N[14:19]+['fft_energy','laplacian_variance','high_freq_fft_ratio']]
assert sorted(sum(F,[]))==sorted(C)
d=pd.read_csv(P/'real.csv');rows=[];details=[]
def score(name,a,b,rep=0):
    w={c:wasserstein_distance(a[c],b[c])/sd[c] for c in C}
    fam=[np.mean([w[c] for c in f]) for f in F]
    rows.append(dict(dataset=ds,key=k,arm=name,rep=rep,n=len(a),reference=len(b),W=np.mean(fam),held=np.mean([w[c] for c in HELDOUT_10 if c in w]),**dict(zip(['geometry','topology','intensity','gabor','texture'],fam))))
    if name=='VAE_paired':
        for c in C+['brightness']:
            details.append(dict(dataset=ds,key=k,feature=c,real=b[c].mean(),decoded=a[c].mean(),shift=(a[c].mean()-b[c].mean())/sd[c],W=wasserstein_distance(a[c],b[c])/sd[c]))
def save(t,name):
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes('number')).all().all()
    t.to_csv(O/(name+'.csv'),index=False,float_format='%.8g')
v=pd.read_csv(O/'reconstructed.csv')
for k,g in d.groupby('key'):
    ds='needle' if k.startswith('needle') else 'cex'
    sd=g[C+['brightness']].std();assert (sd>0).all()
    a=v[v.key==k];b=g.set_index('path').loc[a.path]
    score('VAE_paired',a,b);score('VAE_full',a,g);score('source_full',b,g)
    for mode in ('ordered','random'):
        for rep in range(1 if mode=='ordered' else 5):
            idx=[[] for _ in range(5)]
            for _,h in g.groupby('series'):
                h=h.sort_values('frame')
                if mode=='random':h=h.sample(frac=1,random_state=42+rep)
                for i,ids in enumerate(np.array_split(h.index.to_numpy(),5)):idx[i].extend(ids)
            for i,ids in enumerate(idx):score(mode,g.loc[ids],g.drop(ids),rep*5+i)
t=pd.DataFrame(rows);save(t,'splits');save(pd.DataFrame(details),'details')
c=t.groupby(['dataset','key','arm']).mean(numeric_only=True).drop(columns='rep').reset_index();save(c,'cohorts')
s=c.groupby(['dataset','arm']).mean(numeric_only=True).reset_index();save(s,'summary')
print(s.round(3).to_string(index=False))
print(c.pivot(index='key',columns='arm',values='W').round(3))
print(pd.DataFrame(details).query("feature in ['brightness','laplacian_variance','area_fraction','mean_local_std','high_freq_fft_ratio']").groupby(['dataset','feature'])[['real','decoded','shift']].mean().round(4))
