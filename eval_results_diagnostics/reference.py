from common import *
dev=[]
for ds in CSV:
    r=read(ds+'_real')
    for fold,(a,b) in enumerate(splits(r,'blocked')):
        train=r.iloc[a]
        for key,g in r.iloc[b].groupby('key'):
            ref=train[train.key==key]
            if len(ref)>1:
                dev.append(dict(group=ds+'_real',fold=fold,key=key,n=len(g),**distances(ref,g)))
df=pd.DataFrame(dev)
df.to_csv(D/'real_blocked_z.csv',index=False)
df.drop(columns=['fold','n']).groupby(['group','key']).mean().groupby('group').mean().to_csv(D/'real_z_summary.csv')
print(df.groupby(['group','key']).size(),df.undefined_sd.max())
