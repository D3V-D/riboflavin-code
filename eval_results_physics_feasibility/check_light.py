from spatial import *
def illum(f):
    x=gray(f)
    return np.stack([calc((x*q).clamp(0,255)).numpy() for q in (.90,.95,1.,1.05,1.10)])
if __name__=='__main__':
    data=inputs()
    subset=data[data.arm=='real'].groupby(['ds','key']).sample(n=20,random_state=42)
    with ProcessPoolExecutor(4) as pool:
        vals=np.stack(list(pool.map(illum,subset.file,chunksize=4)))
    assert np.isfinite(vals).all()
    result=[]
    for j,gain in enumerate([.90,.95,1.,1.05,1.10]):
        result.append(pd.concat([subset[['file','ds','key']].reset_index(drop=True).assign(gain=gain),pd.DataFrame(vals[:,j,:],columns=names)],axis=1))
    pd.concat(result).to_csv(P/'illumination.csv',index=False)
    print('illumination',vals.shape)
