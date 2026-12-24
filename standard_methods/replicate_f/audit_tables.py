"""Portable checks from CSV/JSON only. No Docker, image files, weights or GPU required."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "standard_methods"
R = ROOT / "eval_results_replication_F"
TERMS = ("area_fraction edge_density mean_intensity std_intensity skew kurtosis "
         "mean_thickness mean_local_std std_local_std fractal_dim fft_energy "
         "mean_eccentricity skeleton_length max_thickness lab_b_mean lacunarity").split()
OVERRIDES = {"edge_density": "edge_density__linked",
             "mean_eccentricity": "mean_eccentricity__covariance"}


def read(path):
    return pd.read_csv(path, dtype={"key": str})


def calibration():
    v = read(S / "comparison/values.csv")
    soft = read(S / "selection/soft.csv")
    soft = soft[soft.arm == "real"].reset_index(drop=True)
    assert len(v) == len(soft) == v.path.nunique() == 8262
    assert v[["path","key","ds"]].equals(soft[["path","key","ds"]])
    rows = []
    for ds, n, count in [("ds1",3108,12), ("ds2",5154,6)]:
        profiles = json.loads((R / f"{ds}_F.json").read_text())
        real = read(S / "results" / f"{ds}_real.csv").set_index("path")
        manifest = read(ROOT / f"cohorts_{ds}.csv")
        assert len(real) == len(manifest) == n and len(profiles) == count
        assert real.key.sort_index().equals(manifest.set_index("path").key.sort_index())
        for key, g in v[v.ds == ds].groupby("key"):
            hard = real.loc[g.path]
            assert hard.key.eq(key).all() and len(hard)==real.key.eq(key).sum()
            assert list(profiles[key]) == TERMS
            for f in TERMS:
                if f in ("lab_b_mean","lacunarity"):
                    series = soft.loc[g.index,f]
                    source = "selection/soft.csv"
                    column = f
                else:
                    column = OVERRIDES.get(f,"soft_"+f)
                    source = "comparison/values.csv"
                    series = g.loc[g["valid_"+f],column]
                x = series.to_numpy(float)
                y = real.loc[v.loc[series.index,"path"],f].to_numpy(float)
                assert np.isfinite(x).all() and np.isfinite(y).all() and len(x)>1
                mu, sd = x.mean(), x.std(ddof=1)
                np.testing.assert_allclose([mu,sd],profiles[key][f],rtol=1e-9,atol=1e-10)
                z = (x-mu)/sd
                zh = (y-y.mean())/y.std(ddof=1)
                rho = pd.Series(x).rank().corr(pd.Series(y).rank())
                rows.append(dict(ds=ds,key=key,feature=f,source=source,column=column,
                                 fields=len(g),valid=len(x),target_mean=mu,target_sd=sd,
                                 rho=rho,mean_abs_z_difference=np.abs(z-zh).mean()))
    t = pd.DataFrame(rows)
    assert len(t)==288 and np.isfinite(t.select_dtypes("number")).all().all()
    return t


def paired_results():
    a = read(R / "cohorts.csv")
    a = a[a.view=="matched"].copy()
    assert len(a)==108 and a.groupby("arm").n.sum().eq(5398).all()
    x = read(R / "synthetic_features.csv")
    assert len(x)==x.path.nunique()==10800
    ids = ["ds","key","training_seed","arm"]
    assert not x.duplicated(ids+["slot"]).any()
    assert x.groupby(ids).size().eq(100).all()
    bad = x.slot.ne(x.seed).groupby([x[c] for c in ids[:-1]+["slot"]]).transform("any")
    pd.testing.assert_series_equal(x[~bad].groupby(ids).size().sort_index(),
                                   a.set_index(ids).n.sort_index(),check_names=False)
    effects = read(R / "analysis/effects.csv")
    metrics = list(a.columns)[a.columns.get_loc("W_family"):]
    for arm,field in [("F","F"),("unconstrained","control")]:
        means = a[a.arm==arm].groupby("training_seed")[metrics].mean()
        assert sorted(means.index)==[42,123,456]
        ref = effects[(effects.scope=="full")&(effects.ds=="combined")].set_index("metric")
        np.testing.assert_allclose(means.mean(),ref.loc[metrics,field],atol=1e-10)
        np.testing.assert_allclose(means.std(),ref.loc[metrics,field+"_sd"],atol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the calibration crosswalk")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    table=calibration()
    paired_results()
    dest=R/"analysis/feature_validation.csv"
    if args.write:
        table.to_csv(dest,index=False)
    else:
        pd.testing.assert_frame_equal(table,read(dest),check_exact=False,atol=1e-9,rtol=1e-9)
    print("Verified 288 targets, 10,800 images in the index, matched counts and aggregate results.")
    print(table.groupby("feature").agg(n=("valid","sum"),median=("rho","median"),minimum=("rho","min")).round(5))
