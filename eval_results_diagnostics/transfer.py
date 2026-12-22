from common import *
import sys
mode=sys.argv[1]
source=read("synthetic" if mode=="synthetic" else "reconstruction")
rows=[];dev=[];bykey=[]
for ds in CSV:
    r=read(ds+"_real")
    if mode=='synthetic':
        sets=dict(list(source[source.group.str.startswith(ds)].groupby('group')))
    else:
        v=source[source.ds==ds].copy()
        v['label']=v.key.str.split('_').str[0].astype(float)
        sets={ds+'_vae':v}
    for group,d in sets.items():
        for key,g in d.groupby('key'):
            real=r[r.key==key]
            if mode=='vae':real=real[real.path.isin(g.path)]
            assert len(g)==100 and len(real)>=100
            dev.append(dict(group=group,key=key,**distances(real,g)))
    for spec,cols in SPECS.items():
        print(ds,spec)
        rf=fit(r,names=cols)
        for group,d in sets.items():
            p=predict(rf,d,cols)
            rows.append(dict(group=group,spec=spec,**metrics(p)))
            for key,g in p.groupby("key"):
                bykey.append(dict(group=group,spec=spec,key=key,**metrics(g)))
summarize_z(dev,mode+'_z')
pd.DataFrame(rows).to_csv(D/(mode+'_rf.csv'),index=False)
pd.DataFrame(bykey).to_csv(D/(mode+'_rf_cohorts.csv'),index=False)
print('complete')
