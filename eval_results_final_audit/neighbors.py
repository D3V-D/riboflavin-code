from common import *
from features import prepare
from scipy.spatial.distance import cdist
from concurrent.futures import ThreadPoolExecutor
import hashlib
P=Path(__file__).parent
def digest(path):
    return hashlib.sha256(prepare(path).tobytes()).digest()
syn=pd.read_csv('eval_results_offset005/synthetic_features.csv',dtype={'key':str})
allrows=[]; summaries=[]
for ds in ['ds1','ds2']:
    r=read(ds+'_real')
    s=syn[syn.group.str.startswith(ds)].copy()
    assert len(s)==(2400 if ds=='ds1' else 1200)
    with ThreadPoolExecutor(6) as pool:
        hashes=set(pool.map(digest,r.path))
        s['pixel_match']=[int(v in hashes) for v in pool.map(digest,s.filename)]
    r['pixel_match']=0
    r['group']='real_loo'
    r['filename']=r.path
    for key,x in r.groupby('key'):
        y=s[s.key==key]
        assert len(y)==200
        q=pd.concat([x,y],ignore_index=True)
        def nearest(ref,diagonal):
            sd=ref[RED].std()
            d=cdist(q[RED]/sd,ref[RED]/sd)
            d[np.arange(len(x)),diagonal]=np.inf
            ids=d.argmin(1)
            return d.min(1),ref.path.to_numpy()[ids]
        dist,nn=nearest(x,np.arange(len(x)))
        glob,gn=nearest(r,x.index)
        a=q[['group','key','filename','pixel_match']].assign(ds=ds,nearest=nn,distance=dist,dataset_nearest=gn,dataset_distance=glob)
        a['loo_percentile']=np.searchsorted(np.sort(dist[:len(x)]),dist,side='right')/len(x)*100
        allrows.append(a)
        for group,t in a.groupby('group'):
            summaries.append(dict(ds=ds,key=key,group=group,n=len(t),real_median=np.median(dist[:len(x)]),median=t.distance.median(),
                median_ratio=t.distance.median()/np.median(dist[:len(x)]),minimum=t.distance.min(),p05=t.distance.quantile(.05),
                below_real_p01=int((t.distance<np.quantile(dist[:len(x)],.01)).sum()),pixel_matches=t.pixel_match.sum(),unique_neighbors=t.nearest.nunique()))
    print(ds,'done')
a=pd.concat(allrows)
assert len(a)==11862
a.to_csv(P/'memorization_audit.csv',index=False)
t=pd.DataFrame(summaries)
t.to_csv(P/'memorization_summary.csv',index=False)
print(t.groupby('group').agg({'median_ratio':'median','minimum':'min','below_real_p01':'sum','pixel_matches':'sum'}))
