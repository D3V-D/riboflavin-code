"""No training. Fit and check the 14 library-based measurements by cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from features import prepare
from standard_methods.guidance import ORDER, ROOT, VERSION, features, penalty

OUT = ROOT / "results"


def load_batch(paths):
    array = np.stack([np.asarray(prepare(p)) for p in paths])
    return torch.from_numpy(array).permute(0, 3, 1, 2)


def calibrate(ds, expected):
    table = pd.read_csv(f"eval_results_diagnostics/{ds}_real.csv", dtype={"key": str})
    manifest = pd.read_csv(f"cohorts_{ds}.csv", dtype={"key": str})
    assert table.path.nunique() == len(table) == expected
    assert sorted(zip(table.path, table.key)) == sorted(zip(manifest.path, manifest.key))
    loader = DataLoader(table.path.tolist(), batch_size=12, collate_fn=load_batch, num_workers=4)
    records = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            results = [features(rgb[None]) for rgb in batch.cuda().float()]
            values = torch.stack([v for v, _ in results])
            masks = torch.stack([m for _, m in results])
            records.append(torch.cat([values, masks.float()], 1).cpu().numpy())
            if i % 60 == 0:
                print(ds, i * 12 + len(batch), flush=True)
    data = np.concatenate(records)
    assert np.isfinite(data).all()
    paired = table[["path", "key"] + ORDER].copy()
    for j, name in enumerate(ORDER):
        paired["soft_" + name] = data[:, j]
        paired["valid_" + name] = data[:, j + len(ORDER)].astype(bool)
    paired.to_csv(OUT / f"{ds}_measurements.csv", index=False)
    profiles, audit = {}, []
    for key, group in paired.groupby("key"):
        profile = {"version": VERSION}
        for name in ORDER:
            subset = group[group["valid_" + name]]
            soft = subset["soft_" + name].astype(float)
            hard = subset[name]
            mean, sd = soft.mean(), soft.std()
            assert np.isfinite(mean) and sd >= 1e-5 and hard.std() > 0, (key, name)
            profile[name] = dict(mean=mean, std=sd, count=len(soft))
            z_soft = (soft - mean) / sd
            z_hard = (hard - hard.mean()) / hard.std()
            outliers = z_hard.abs() > 1
            hits = (z_soft.abs() > 1) & (np.sign(z_soft) == np.sign(z_hard))
            audit.append(dict(ds=ds, key=key, feature=name, total=len(group),
                              valid=len(soft), pearson=soft.corr(hard),
                              rho=soft.rank().corr(hard.rank()),
                              same_tail_recall=hits[outliers].mean()))
        profiles[key] = profile
        for path in group.sample(2, random_state=83).path:
            x = load_batch([path]).cuda().float().requires_grad_()
            value = penalty(*features(x), profile)
            grad = torch.autograd.grad(value, x)[0]
            assert torch.isfinite(grad).all() and torch.isfinite(value)
    (OUT / f"{ds}_profiles.json").write_text(json.dumps(profiles, indent=2, allow_nan=False))
    return audit


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = calibrate("ds1", 3108) + calibrate("ds2", 5154)
    stats = pd.DataFrame(rows)
    assert len(stats) == 252 and not stats.isna().any().any()
    stats.to_csv(OUT / "correspondence.csv", index=False)
    summary = stats.groupby("feature").agg(median_rho=("rho", "median"), min_rho=("rho", "min"),
                                         valid=("valid", "sum"), recall=("same_tail_recall", "median"))
    summary.to_csv(OUT / "summary.csv")
    print(summary.round(4))
