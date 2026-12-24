"""Verify test shapes, output completeness, and gradient alignment."""
from standard_methods.selection.measure import D,one,read,save,pd,np
paths=sorted(Path for Path in (D.parents[1]/'eval_results_diagnostics/surrogate_fidelity/controls').glob('*.png') if Path.stem.startswith(('bar_','cross_')))
rows=[]
for p in paths:
    n,l,j,_=one(p)[-4:]
    rows.append(dict(shape=p.stem,expected=int(p.stem.startswith('cross')),merged=n,pixels=j,length=l))
a=pd.DataFrame(rows)
save(a,'junction_controls')
print(a.to_string(index=False))
g=read(D/'gradients.csv')
assert len(g)==264*8 and (g.dz_norm>0).all()
s=g[g.active].copy()
s['ratio']=s.loss_grad/s.base_grad
s['cos_negative']=s.cosine<0
s=s.groupby('feature').agg(pairs=('ratio','size'),median_ratio=('ratio','median'),median_cosine=('cosine','median'),
                         negative_fraction=('cos_negative','mean'),max_ratio=('ratio','max')).reset_index()
save(s,'alignment')
for f in sorted(D.glob('*.csv')):
    a=read(f)
    assert np.isfinite(a.select_dtypes(include='number')).all().all() and not a.isna().any().any(),f
    print(f.name,len(a))
