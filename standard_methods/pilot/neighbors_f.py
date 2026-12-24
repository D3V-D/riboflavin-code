"""Recover the nearest real field for each displayed Model F example."""
from standard_methods.pilot.score import red, read, D, P, field, C, np, pd
from features import prepare
from scipy.spatial.distance import cdist

out = P / "neighbors_F"
out.mkdir(exist_ok=True)
samples = read(P / "F_features.csv")
idx = read(D / "images.csv")
rows = []
for ds in ("ds1", "ds2"):
    ref = read(D.parent / "results" / f"{ds}_real.csv")
    meta = idx[(idx.ds == ds) & (idx.arm == "real")].reset_index(drop=True)
    assert ref.path.equals(meta.path)
    ref[C] = meta[C]
    for key in (["1_type_1", "12.5_type_0", "50_type_0"] if ds == "ds1" else ["1", "12.5", "50"]):
        a = ref[ref.key == key].reset_index(drop=True)
        b = samples[(samples.ds == ds) & (samples.key == key) & samples.seed.isin([42,43])].sort_values("seed")
        assert b.seed.tolist() == [42,43] and len(red)==63
        sd = a[red].std()
        assert (sd>0).all()
        dist = cdist(b[red]/sd, a[red]/sd)
        for i,(_,sample) in enumerate(b.iterrows()):
            j = dist[i].argmin()
            match = a.iloc[j]
            for item in (sample,match):
                measured = field(item.path)
                np.testing.assert_allclose([measured[k] for k in red],item[red].to_numpy(float),rtol=1e-6,atol=1e-6)
            image = f"{ds}_{key}_{int(sample.seed)}_real.png"
            prepare(match.path).save(out/image)
            rows.append(dict(ds=ds,key=key,seed=int(sample.seed),real=match.path,generated=sample.path,
                capture=int(match.capture_num),crop=image,n=len(a),distance=dist[i,j]))
pd.DataFrame(rows).to_csv(out/"matches.csv",index=False)
