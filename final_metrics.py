"""Seed-42 sensitivity analysis and full post-generation audit."""
from run_and_eval_offset005 import *
import run_and_eval_offset005 as o
import hashlib,multiprocessing as mp
from scipy.spatial.distance import cdist
from concurrent.futures import ThreadPoolExecutor
R=Path('eval_results_replication')
def read(f):return pd.read_csv(f,dtype={'key':str})
def write(n,t):
    t=pd.DataFrame(t);finite(t)
    tmp=O/(n+'.tmp');t.to_csv(tmp,index=False);finite(read(tmp));tmp.replace(O/(n+'.csv'))
    print(n,len(t))
def task(item):
    root,*args=item
    o.I=root
    return o.row(args)
def fetch(seed):
    if seed==42:return read(E/'synthetic_features.csv')
    p=R/str(seed);cache=p/'features.csv'
    if cache.exists():return read(cache)
    im=p/'images';log=read(im/'generation_log.csv')
    a=log[log.status=='saved'].drop_duplicates(['group','key','slot'],keep='last')
    assert len(a)==3600
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn')) as pool:
        t=pd.DataFrame(pool.map(task,[(im,v.group,v.key,v.slot,v.seed) for v in a.itertuples()],chunksize=10))
    finite(t);t.to_csv(p/'features.tmp',index=False);(p/'features.tmp').replace(cache)
    return t
def digest(p):return hashlib.sha256(prepare(p).convert('RGB').tobytes()).digest()
def corr(a):
    u=a-a.mean(0);u/=np.maximum(np.linalg.norm(u,axis=0),1e-12)
    return (u.T@u)[np.triu_indices(63,1)]
def avg(t,by):return t.groupby(by).mean(numeric_only=True).reset_index()
def summary(t,by,cols):
    z=t.groupby(by)[cols].agg(['mean','std']);z.columns=['_'.join(c) for c in z.columns];return z.reset_index()
def audit(syn,full):
    result=[];families=[];details=[];nn=[];rf=[]
    fn=['morphology','topology','intensity','color','gabor','texture_fft']
    for ds in ['ds1','ds2']:
        r=read(D/(ds+'_real.csv'))
        sub=syn[syn.group.str.startswith(ds)].copy()
        if full:
            with ThreadPoolExecutor(5) as pool:
                hashes=set(pool.map(digest,r.path))
                sub['exact']=[int(h in hashes) for h in pool.map(digest,sub.filename)]
        for spec in ['63','71']:
            cols=SPECS[spec];sc,clf,reg=fit(r,names=cols)
            x=sc.transform(sub[cols].values)
            sub['pred'+spec]=clf.predict(x).astype(float);sub['est'+spec]=reg.predict(x)
        for (group,seed),h in sub.groupby(['group','training_seed']):
            row=dict(ds=ds,group=group,training_seed=seed)
            for spec in ['63','71']:
                p=h['pred'+spec];v=h['est'+spec];y=h.label
                row.update({'accuracy'+spec:(p==y).mean(),'macro_f1_'+spec:f1_score(y.astype(str),p.astype(str),average='macro'),'mae'+spec:abs(v-y).mean(),'r2_'+spec:r2_score(y,v)})
            rf.append(row)
        for k,a in r.groupby('key'):
            sd=a[NAMES].std();mu=a[NAMES].mean()
            x=a[RED].values/sd[RED].values
            dist=cdist(x,x);np.fill_diagonal(dist,np.inf);loo=dist.min(1)
            cut=np.quantile(loo,.01);base=np.median(pdist(x))
            for (group,seed),h in sub[sub.key==k].groupby(['group','training_seed']):
                tag=dict(ds=ds,key=k,group=group,training_seed=seed)
                assert len(h)==100
                y=h[RED].values/sd[RED].values
                w=pd.Series({c:stats.wasserstein_distance(a[c],h[c])/sd[c] for c in NAMES})
                z=(h[NAMES].mean()-mu)/sd;ratio=h[NAMES].std()/sd
                fw=[]
                for name,cols in zip(fn,FAMILIES):
                    fw.append(w[cols].mean())
                    families.append(dict(**tag,family=name,W=fw[-1],MAZ=z[cols].abs().mean(),sd_ratio=ratio[cols].median(),abs_log_sd=np.abs(np.log(ratio[cols].clip(lower=1e-8))).mean()))
                for c in NAMES:details.append(dict(**tag,feature=c,W=w[c],signed_z=z[c],sd_ratio=ratio[c],real_mean=mu[c],real_sd=sd[c]))
                delta=abs(corr(x)-corr(y))
                row=dict(**tag,W_family=np.mean(fw),W_flat63=w[RED].mean(),W_without_color=np.mean(fw[:3]+fw[4:]),W_heldout=w[HELDOUT_10].mean(),W_structure=np.mean(fw[:2]),W_71=w.mean(),MAZ=np.mean([z[c].abs().mean() for c in FAMILIES]),diversity=np.median(pdist(y))/base,area_sd=ratio.area_fraction,corr_abs=delta.mean(),corr_frobenius=np.linalg.norm(delta)*np.sqrt(2),rf63=(h.pred63==h.label).mean(),rf71=(h.pred71==h.label).mean())
                if full:
                    d=cdist(y,x);j=d.argmin(1);v=d.min(1)
                    row.update(exact_rate=h.exact.mean(),below_p01_rate=(v<cut).mean(),median_nn_ratio=np.median(v)/np.median(loo))
                    nn.extend(dict(**tag,filename=f,nearest=a.path.iloc[i],distance=l,p01=cut,below=int(l<cut),pixel_match=e) for f,i,l,e in zip(h.filename,j,v,h.exact))
                result.append(row)
        print('scored',ds)
    t=pd.DataFrame(result);f=pd.DataFrame(families)
    write('cohort',t);write('family',f);write('descriptors',details);write('rf',rf)
    by=['ds','group','training_seed']
    agg=avg(t,by).merge(pd.DataFrame(rf),on=by)
    write('seed',agg)
    fam=avg(f,by+['family']);write('family_seed',fam)
    wcols=[c for c in t if c.startswith('W_')]
    ranks=agg[by+wcols].copy()
    ranks[wcols]=agg.groupby(['ds','training_seed'])[wcols].rank()
    write('weighting_ranks',ranks)
    if not full:
        out=[]
        for ds,h in ranks.groupby('ds'):
            for c in wcols:out.append(dict(ds=ds,metric=c,rho=stats.spearmanr(h.W_family,h[c]).statistic))
        write('weighting_spearman',out)
        return
    write('neighbors',nn)
    for name,h,keys in [('overall',agg,['ds','group']),('per_cohort',t,['ds','group','key']),('families',fam,['ds','group','family'])]:
        write(name+'_mean_sd',summary(h,keys,[c for c in h.select_dtypes('number') if c!='training_seed']))
    def paired(a,keys):
        cols=[c for c in a.select_dtypes('number') if c!='training_seed']
        def arm(s):return a[a.group.str.endswith('_'+s)].set_index(keys)[cols]
        return (arm('dynamic')-arm('unconstrained')).reset_index()
    p=paired(t,['ds','key','training_seed']);write('paired_differences',p)
    q=paired(agg,['ds','training_seed']);write('paired_seed',q)
    write('paired_summary',summary(q,['ds'],list(q.columns[2:])))
    rng=np.random.default_rng(42);rows=[]
    for ds,h in p.groupby('ds'):
        for c in wcols+['diversity','rf63','rf71']:
            mat=h.pivot(index='key',columns='training_seed',values=c).values
            assert mat.shape[1]==3
            means=mat.mean(1)
            samples=rng.choice(means,(10000,len(means))).mean(1)
            rows.append(dict(ds=ds,metric=c,delta=means.mean(),negative_cohorts=(means<0).sum(),cohorts=len(means),cohort_boot_low=np.quantile(samples,.025),cohort_boot_high=np.quantile(samples,.975)))
    write('paired_cohort_bootstrap',rows)
    (O/'README.md').write_text('Dynamic minus unconstrained. SD is across the three training seeds. Bootstrap intervals resample cohorts with all seed pairs intact, conditional on the observed seeds. These are descriptive intervals, not independent experiment uncertainty. Negative W favors Dynamic. Diversity targets one. RF scores are fractions. Nearest neighbors use real cohort SD and exact RGB matches use the full corresponding real dataset. Per-dataset W averages cohorts equally.')
if __name__=='__main__':
    full=sys.argv[1]=='full'
    O=R/('three_seed' if full else 'sensitivity');O.mkdir(parents=True,exist_ok=True)
    if full:
        s=pd.concat([fetch(i).assign(training_seed=i) for i in [42,123,456]],ignore_index=True)
        assert len(s)==10800 and all(sorted(h.slot)==SEEDS for _,h in s.groupby(['group','key','training_seed']))
        write('synthetic_features',s)
        print('seed substitutions',int((s.seed!=s.slot).sum()))
    else:
        past=read('eval_results_full/synthetic_features.csv')
        s=pd.concat([h.assign(group=h.group+suffix,training_seed=42) for h,suffix in [(past,'_0'),(fetch(42),'_005')]],ignore_index=True)
    audit(s,full)
    print('AUDIT COMPLETE')
