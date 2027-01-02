"""CPU-only rescore. Re-evaluate both schemas on identical frames, splits and seeds."""
from extract import OUT,P,ROOT,GRAY,OLD,RENAME,FAMILIES,read,save,done_hashes
import json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist,squareform,cdist
from sklearn.ensemble import RandomForestClassifier
from features import HELDOUT_10

THREE=['junctions_per_1000px','high_freq_power_fraction','mean_log_fft_magnitude']
TARGET=['W','topology','texture',*THREE]
LABELS={'needle':'agrochemical','cex':'cephalexin'}
LEGACY=dict(zip(GRAY,OLD,strict=True))
def source_names(names,old):
    return [LEGACY[c] for c in names] if old else list(names)

def dataset(key):
    return 'needle' if key.startswith('needle') else 'cex'

class Reference:
    def __init__(self,z,old):
        self.cols=source_names(GRAY,old)
        self.groups={name:source_names(group,old) for name,group in FAMILIES.items()}
        self.fields=source_names(THREE,old)
        self.held=[c for c in source_names([RENAME.get(k,k) for k in HELDOUT_10 if k!='lab_b_mean'],old)]
        self.sd=z[self.cols+['brightness']].std()
        assert (self.sd>1e-8).all()
        self.mean=z[self.cols].mean()

    def score(self,x,y):
        w={c:wasserstein_distance(x[c],y[c])/self.sd[c] for c in self.cols}
        fam={k:np.mean([w[f] for f in group]) for k,group in self.groups.items()}
        metrics=dict(W=np.mean(list(fam.values())),held=np.mean([w[f] for f in self.held]),
                     **fam,**{c:w[c] for c in self.fields})
        return metrics,w

def avg(t,keys):
    return t.groupby(keys).mean(numeric_only=True).reset_index()

def anchors(real,vae,old):
    rows,details,pairs=[],[],[]
    for key,z in real.groupby('key'):
        ds=dataset(key)
        ref=Reference(z,old)
        a=vae[vae.key==key]
        b=z.set_index('path').loc[a.path]
        assert len(a)==len(b)==100
        def score(arm,x,y,rep=0):
            m,w=ref.score(x,y)
            rows.append(dict(dataset=ds,key=key,arm=arm,rep=rep,n=len(x),reference=len(y),**m))
            if arm=='VAE_paired':
                for c in ref.cols+['brightness']:
                    details.append(dict(dataset=ds,key=key,feature=c,real=y[c].mean(),decoded=x[c].mean(),
                        shift=(x[c].mean()-y[c].mean())/ref.sd[c],W=wasserstein_distance(x[c],y[c])/ref.sd[c]))
        score('VAE_paired',a,b)
        score('VAE_full',a,z)
        score('source_full',b,z)
        err=np.abs(a[ref.cols].values-b[ref.cols].values)/ref.sd[ref.cols].values
        pairs.extend(dict(dataset=ds,key=key,path=path,paired_abs_z=v) for path,v in zip(a.path,err.mean(1)))
        for mode in ['ordered','random']:
            for rep in range(1 if mode=='ordered' else 5):
                idx=[[] for _ in range(5)]
                for _,h in z.groupby('series'):
                    h=h.sort_values('frame')
                    if mode=='random':
                        h=h.sample(frac=1,random_state=42+rep)
                    for i,ids in enumerate(np.array_split(h.index.to_numpy(),5)):
                        idx[i].extend(ids)
                for i,ids in enumerate(idx):
                    score(mode,z.loc[ids],z.drop(ids),rep*5+i)
    splits=pd.DataFrame(rows)
    assert len(splits)==264 and len(pairs)==800
    cohorts=avg(splits.drop(columns='rep'),['dataset','key','arm'])
    return dict(splits=splits,details=pd.DataFrame(details),pairs=pd.DataFrame(pairs),cohorts=cohorts,
                summary=avg(cohorts,['dataset','arm']))

def models(real,syn,old):
    rows,details,predictions,floors=[],[],[],[]
    for ds in LABELS:
        real_ds=real[real.key.map(dataset)==ds]
        g=syn[syn.key.map(dataset)==ds].copy()
        assert not g.duplicated(['key','arm','seed']).any()
        cols=source_names(GRAY,old)
        rf=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=8).fit(real_ds[cols],real_ds.key)
        g['pred']=rf.predict(g[cols])
        for k,h in g.groupby('key'):
            z=real_ds[real_ds.key==k]
            ref=Reference(z,old)
            mu,sd=ref.mean,ref.sd[cols]
            shared=set.intersection(*(set(t.seed)&set(range(42,142)) for _,t in h.groupby('arm')))
            X=((z[cols]-mu)/sd).values
            dist=pdist(X)
            mat=squareform(dist)
            np.fill_diagonal(mat,np.inf)
            nn=mat.min(1)
            for arm,t in h.groupby('arm'):
                for view,v in [('all',t),('paired',t[t.seed.isin(shared)])]:
                    if v.empty:continue
                    meta=dict(dataset=ds,key=k,arm=arm,view=view,n=len(v))
                    metrics,w=ref.score(v,z)
                    Y=((v[cols]-mu)/sd).values
                    near=cdist(Y,X).min(1)
                    maz=np.mean([np.mean([abs(Y[:,cols.index(c)].mean()) for c in f]) for f in ref.groups.values()])
                    rows.append(dict(**meta,**metrics,flat=np.mean(list(w.values())),MAZ=maz,
                        diversity=np.median(pdist(Y))/np.median(dist),area_sd=v.area_fraction.std()/z.area_fraction.std(),
                        RF=(v.pred==v.key).mean(),nn_ratio=np.median(near)/np.median(nn),
                        closer=(near<np.percentile(nn,1)).mean()))
                    for c in cols+['brightness']:
                        details.append(dict(**meta,feature=c,real=z[c].mean(),generated=v[c].mean(),
                            shift=(v[c].mean()-z[c].mean())/ref.sd[c],ratio=v[c].std()/ref.sd[c],
                            W=w[c] if c in w else wasserstein_distance(v[c],z[c])/ref.sd[c]))
                    predictions.extend(dict(**meta,actual=k,prediction=p,seed=s) for p,s in zip(v.pred,v.seed))
            rng=np.random.default_rng(42)
            for rep in range(10):
                test=z.sample(len(shared),random_state=rep)
                m,_=ref.score(z.drop(test.index),test)
                floors.append(dict(dataset=ds,key=k,n=len(shared),rep=rep,**m))
    cohorts=pd.DataFrame(rows)
    extra=cohorts[(cohorts.dataset=='needle') & (cohorts.key!='needle_5')].assign(dataset='needle_no5')
    summary=avg(pd.concat([cohorts,extra]),['dataset','view','arm'])
    return dict(cohorts=cohorts,summary=summary,descriptors=pd.DataFrame(details),
                predictions=pd.DataFrame(predictions),real_reference=pd.DataFrame(floors))

def archived_check(folder,tables):
    for name,frame in tables.items():
        if name=='pairs':continue
        archival=read(P/folder/(name+'.csv'))
        archival=archival[archival.dataset.isin(['cex','needle','needle_no5'])]
        assert len(frame)==len(archival),(folder,name,len(frame),len(archival))
        keys=[k for k in ['dataset','key','arm','view','feature','rep','seed'] if k in archival]
        a=archival.sort_values(keys).reset_index(drop=True)
        b=frame[a.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=6e-8,atol=1e-10)
        print('reproduced',folder,name,len(a))

def compare(folder,old,new):
    result=[]
    for name in ['cohorts','summary']:
        a,b=old[name],new[name]
        ids=[k for k in ['dataset','key','arm','view'] if k in a]
        a=a.set_index(ids).sort_index()
        b=b.set_index(ids).sort_index()
        assert a.index.equals(b.index) and a.index.is_unique
        frame=pd.DataFrame(index=b.index)
        for k in ['n','reference']:
            if k in a:
                assert a[k].equals(b[k])
                frame[k]=b[k]
        for k in b:
            if k in ['n','reference']:continue
            prev=a[LEGACY.get(k,k)]
            frame[k+'_legacy']=prev
            frame[k+'_corrected']=b[k]
            frame[k+'_change']=b[k]-prev
        full=save(frame.reset_index(),folder+'/compare_'+name)
        show=full[ids].copy()
        if 'key' not in show:show['key']='MEAN'
        if 'view' not in show:show['view']='anchor'
        for k in TARGET:
            show[k]=[f'{x:.3f} / {y:.3f}' for x,y in zip(full[k+'_legacy'],full[k+'_corrected'])]
        result.append(show[['dataset','key','view','arm',*TARGET]])
    return pd.concat(result)

def check_vae(anchors_old,anchors_new):
    controls=read(ROOT/'standard_methods/controls/vae_cohorts.csv')
    controls=controls[controls.ds.isin(LABELS.values())].set_index('key')
    out=[]
    for key,r in controls.iterrows():
        d=dict(dataset=r.ds,key=key)
        for arm,ref in [('VAE_full',r.W_family_full),('VAE_paired',r.W_family_paired),('paired_abs_z',r.paired_abs_z)]:
            for label,t in [('legacy',anchors_old),('corrected',anchors_new)]:
                if arm=='paired_abs_z':
                    val=t['pairs'].loc[t['pairs'].key==key,'paired_abs_z'].mean()
                else:
                    f=t['cohorts']
                    val=f.loc[(f.key==key)&(f.arm==arm),'W'].item()
                d[arm+'_'+label]=val
            d[arm+'_reference']=ref
            d[arm+'_difference']=d[arm+'_corrected']-ref
        out.append(d)
    x=save(pd.DataFrame(out),'vae_crosscheck')
    t=save(avg(x,['dataset']),'vae_summary')
    assert len(x)==8
    print(t.round(7).to_string(index=False))
    report=read(ROOT/'standard_methods/controls/vae_summary.csv').set_index('ds').loc[t.dataset]
    for arm,col in [('VAE_full','W_family_full'),('VAE_paired','W_family_paired'),('paired_abs_z','paired_abs_z')]:
        np.testing.assert_allclose(t[arm+'_corrected'],report[col],rtol=0,atol=1e-10)
        np.testing.assert_allclose(x[arm+'_difference'],0,rtol=0,atol=1e-10)

def audit(old,new):
    rows=[]
    for kind,a,b in zip(['real','vae','synthetic'],old,new):
        ids=['key','arm','slot','seed'] if kind=='synthetic' else ['key','path']
        assert a[ids].equals(b[ids])
        for before,after in zip(OLD,GRAY):
            delta=abs(a[before]-b[after])
            rows.append(dict(kind=kind,legacy=before,corrected=after,n=len(a),
                old_mean=a[before].mean(),new_mean=b[after].mean(),max_abs=delta.max(),
                mean_abs=delta.mean(),above_1e_10=(delta>1e-10).sum(),above_1e_6=(delta>1e-6).sum()))
    z=save(pd.DataFrame(rows),'descriptor_audit')
    assert len(z)==186
    print(z.groupby('corrected').max_abs.max().sort_values(ascending=False).head(12))

def main():
    old=[read(P/p) for p in ['real.csv','anchors/reconstructed.csv','synthetic.csv']]
    new=[read(OUT/(k+'.csv')) for k in ['real','vae','synthetic']]
    missing=read(OUT/'availability.csv').missing.sum()
    if missing:
        ids=['key','arm','slot','seed']
        old[2]=new[2][ids].merge(old[2],on=ids,validate='one_to_one')
    audit(old,new)
    compact=[]
    for folder,fn,index in [('anchors',anchors,1),('analysis',models,2)]:
        a=fn(old[0],old[index],True)
        if folder=='anchors' or not missing:archived_check(folder,a)
        b=fn(new[0],new[index],False)
        for name,frame in b.items():save(frame,folder+'/'+name)
        compact.append(compare(folder,a,b))
        if folder=='anchors':check_vae(a,b)
    both=pd.concat(compact,ignore_index=True).sort_values(['dataset','key','view','arm'])
    save(both,'comparison')
    print('Legacy / corrected standardized distances')
    print(both.to_string(index=False))
    for p in OUT.rglob('*.csv'):
        df=read(p)
        assert not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all(),p
    hashes=done_hashes()
    assert len(hashes)==98 and hashes==json.loads((OUT/'done_before.json').read_text())
    print('All result tables finite and 98 completion files unchanged')

if __name__=='__main__':
    main()
