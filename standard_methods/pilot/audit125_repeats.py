"""Additional training seeds belong to the historical arms only."""
from standard_methods.pilot.audit125 import out,pd,np,meta,cdist,red,prepare
from standard_methods.pilot.score import field
from concurrent.futures import ProcessPoolExecutor
real=pd.read_csv(out/'real.csv')
sd=real[red].std()
rows=[]
with ProcessPoolExecutor(10) as pool:
    df=meta[(meta.ds=='ds2')&(meta.key=='12.5')&meta.arm.isin(['dynamic','unconstrained'])]
    assert len(df)==600
    for (arm,ts),v in df.groupby(['arm','training_seed']):
        v=v.sort_values('seed')
        assert list(v.seed)==list(range(42,142))
        x=pd.DataFrame(pool.map(field,v.path,chunksize=4))
        d=cdist(x[red]/sd,real[red]/sd).min(1)
        rows.append(dict(arm=arm,training_seed=ts,median=np.median(d),above95=(d>real.nn.quantile(.95)).sum(),
                         seed42=d[0],rank42=1+(d>d[0]).sum(),area=x.area_fraction.median(),lcc=x.lcc_fraction.median()))
z=pd.DataFrame(rows)
z.to_csv(out/'repeats.csv',index=False)
print(z.to_string(index=False))
n=pd.read_csv(out/'neighbors.csv')
for row in n[(n.arm=='F')&n.seed.isin([139,80,42,43])].itertuples():
    prepare(row.real).save(out/f'real_{row.seed}.png')
