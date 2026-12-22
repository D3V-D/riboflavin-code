from common import *
from features import HELDOUT_10
P=Path(__file__).parent
cols=NAMES
ix=lambda names:[cols.index(c) for c in names]
families={k:ix(v) for k,v in FAMILIES.items()}
reduced=ix(RED)
ho=ix(HELDOUT_10)
upper=np.triu_indices(63,1)
rng=np.random.default_rng(42)
def calc(a,b,sd):
    n,m=len(a),len(b)
    q=np.unique(np.r_[np.arange(n+1)/n,np.arange(m+1)/m])
    mid=(q[1:]+q[:-1])/2
    w=(np.abs(np.sort(a,0)[(mid*n).astype(int)]-np.sort(b,0)[(mid*m).astype(int)])*np.diff(q)[:,None]).sum(0)/sd
    z=abs(b.mean(0)-a.mean(0))/sd
    def corr(x):
        x=x[:,reduced]
        t=x-x.mean(0)
        u=t/np.maximum(np.linalg.norm(t,axis=0),1e-12)
        mat=u.T@u
        np.fill_diagonal(mat,1)
        return mat
    diff=corr(a)-corr(b)
    def bal(v):return np.mean([v[i].mean() for i in families.values()])
    logsd=abs(np.log(np.maximum(b.std(0,ddof=1)/sd,1e-8)/np.maximum(a.std(0,ddof=1)/sd,1e-8)))
    return dict(W1_family=bal(w),W1_heldout10=w[ho].mean(),MAZ_family=bal(z),MAZ71=z.mean(),MAZ63=z[reduced].mean(),
       abs_log_sd=bal(logsd),corr_frobenius=np.linalg.norm(diff),corr_abs=np.abs(diff[upper]).mean()),w,z
def rf(y,p,v):
    return [100*np.mean(y==p),mean_absolute_error(y,v),r2_score(y,v)]
def load(f):return pd.read_csv(f,dtype={'key':str})
past=load('eval_results_full/synthetic_features.csv')
cur=load('eval_results_offset005/synthetic_features.csv')
vae=read('reconstruction')
vae['label']=vae.key.str.split('_').str[0].astype(float)
st=[load(next((D/'overnight_phase2').glob(f'stage{i}*/features.csv'))) for i in (1,2,3)]
out=[];details=[];families_out=[];seedrows=[]
for ds in ['ds1','ds2']:
    real=read(ds+'_real')
    refs={k:g.sort_values('capture_num')[cols].values for k,g in real.groupby('key')}
    floors={'real_random':{},'real_blocked':{}}
    for k,x in refs.items():
        n=min(100,len(x)//2)
        for tag in floors:
            vals=[]
            for j in range(20 if tag=='real_random' else 1):
                v=rng.permutation(x) if tag=='real_random' else x
                vals.append(calc(v[:n],v[-n:],x.std(0,ddof=1))[0])
            floors[tag][k]=pd.DataFrame(vals).mean().to_dict()
    models={};foldscores={k:{} for k in floors}
    for spec in ('63','71'):
        names=SPECS[spec]
        models[spec]=fit(real,names=names)
        for tag in floors:
            scheme='stratified' if tag=='real_random' else 'blocked'
            arr=[]
            for train,test in splits(real,scheme):
                arr.append(predict(fit(real.iloc[train],names=names),real.iloc[test],names))
            o=pd.concat(arr)
            foldscores[tag].update(zip(['accuracy'+spec+'_pct','mae'+spec,'r2_'+spec],rf(o.label.values,o.pred.values,o.reg.values)))
    def record(tag,t,seed='single'):
        agg=[]
        for k,g in t.groupby('key'):
            x=refs[k]
            if tag in floors:
                row=floors[tag][k]
            else:
                assert len(g)==100,(tag,k,len(g))
                row,w,z=calc(x,g[cols].values,x.std(0,ddof=1))
                if tag in ['dynamic_005','unconstrained_005']:
                    for fam,i in families.items():
                        families_out.append(dict(ds=ds,arm=tag,key=k,family=fam,W1=w[i].mean(),MAZ=z[i].mean()))
            details.append(dict(ds=ds,arm=tag,run=seed,key=k,**row))
            agg.append(row)
        v=pd.DataFrame(agg).mean().to_dict()
        if tag in floors:v.update(foldscores[tag])
        else:
            for spec,model in models.items():
                a=predict(model,t,SPECS[spec])
                v.update(zip(['accuracy'+spec+'_pct','mae'+spec,'r2_'+spec],rf(a.label.values,a.pred.values,a.reg.values)))
        return dict(ds=ds,arm=tag,cohorts=len(agg),n=len(t),**v)
    def add(tag,t):
        out.append(dict(stat='estimate',**record(tag,t)))
    for tag in floors:add(tag,real)
    add('vae',vae[vae.ds==ds])
    for arm in ['fixed','unconstrained','dynamic']:
        add(arm+'_0',past[past.group==ds+'_'+arm])
    for arm in ['unconstrained','dynamic']:
        add(arm+'_005',cur[cur.group==ds+'_'+arm])
        add('shared_'+arm,st[1].query('ds==@ds and arm==@arm and step==2500 and scale==1'))
    for scale in [.8,1.]:
        tag='cosine_'+str(scale)
        x=st[0].query('ds==@ds and step==1000 and scale==@scale')
        runs=[]
        for s in ([42,123] if ds=='ds1' else [42]):
            t=x[(x.train_seed==s)|((x.key!='12.5_type_0')&(x.train_seed==42))]
            runs.append(record(tag,t,str(s)))
        v=pd.DataFrame(runs).mean(numeric_only=True).to_dict()
        out.append(dict(stat='estimate',ds=ds,arm=tag,**v))
    if ds=='ds2':
        for arm in ['unconstrained','dynamic']:
            tag='multiseed_'+arm
            runs=[]
            for seed,t in st[2].query('arm==@arm').groupby('train_seed'):
                v=record(tag,t,str(seed));runs.append(v);seedrows.append(dict(seed=seed,**v))
            df=pd.DataFrame(runs).drop(columns=['arm','ds','cohorts','n'])
            for name,f in [('mean',df.mean()),('sd',df.std())]:
                out.append(dict(stat=name,ds=ds,arm=tag,cohorts=3,n=300,**f.to_dict()))
    print('Completed',ds)
def save(f,df):
    assert np.isfinite(df.select_dtypes('number')).all().all() and not df.isna().any().any()
    df.to_csv(P/(f+'.csv'),index=False,float_format='%.9g')
save('distributional_fidelity',pd.DataFrame(out))
save('cohort_fidelity',pd.DataFrame(details))
save('seed_fidelity',pd.DataFrame(seedrows))
fam=pd.DataFrame(families_out)
save('family_errors_by_cohort',fam)
save('family_errors',fam.groupby(['ds','arm','family'])[['W1','MAZ']].mean().reset_index())
