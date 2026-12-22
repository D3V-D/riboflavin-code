from common import *
import sys
ds=sys.argv[1]
r=read(ds+'_real')
shifted=read(ds+'_shifted')
assert len(shifted)==6*len(r) and not shifted.duplicated(['path','shift']).any()
conditions={'0':r}
dev=[]
for shift,d in shifted.groupby('shift'):
    aligned=r[['path','key','label']].merge(d,on='path',validate='one_to_one')
    assert aligned.path.equals(r.path) and np.isfinite(aligned[ALL]).all().all()
    conditions[str(shift)]=aligned
    for key,g in aligned.groupby('key'):
        dev.append(dict(group=ds+'_'+str(shift),key=key,**distances(r[r.key==key],g)))
summarize_z(dev,ds+'_light_z')
v=read('reconstruction')
v=v[v.ds==ds]
conditions['vae']=r[['path','label','key']].merge(v.drop(columns='key'),on='path',how='left',validate='one_to_one')
conditions['paired']=r.where(r.path.isin(v.path))
out=[]
for fold,(a,b) in enumerate(splits(r,'blocked')):
    tests=pd.concat([d.iloc[b].dropna(subset=['brightness']).assign(condition=name) for name,d in conditions.items()],ignore_index=True)
    for spec,cols in SPECS.items():
        print(ds,fold,spec)
        rf=fit(r.iloc[a],names=cols)
        pr=predict(rf,tests,cols)
        out.append(pr.assign(spec=spec,fold=fold,condition=tests.condition,path=tests.path))
p=pd.concat(out,ignore_index=True)
p.to_csv(D/(ds+'_blocked_predictions.csv'),index=False)
rows=[];keys=[];folds=[]
for (spec,condition),g in p.groupby(['spec','condition']):
    args=dict(ds=ds,spec=spec,condition=condition)
    rows.append(dict(**args,**metrics(g)))
    for i,h in g.groupby("fold"):folds.append(dict(**args,fold=i,**metrics(h)))
    for key,h in g.groupby("key"):keys.append(dict(**args,key=key,**metrics(h)))
    for label,h in g.groupby("label"):keys.append(dict(**args,key="label_"+str(label),**metrics(h)))
for filename,data in [('overall',rows),('by_key',keys),('folds',folds)]:
    pd.DataFrame(data).to_csv(D/f'{ds}_blocked_{filename}.csv',index=False)
print("complete")
