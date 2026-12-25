"""Paired real-image comparison. Run from the project root after real_reference."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import CSV, NAMES
from run_ml_benchmarks import corrected, fit, score, splits

TABLES = Path(__file__).parent / "tables"
METRICS = ["accuracy", "macro_f1", "mae", "r2"]
KEYS = ["dataset", "spec", "split", "fold"]


def main():
    rows = []
    for ds, path in CSV.items():
        old = pd.read_csv(path)
        new, _ = corrected(ds)
        ids = ["filename", "capture_num", "label"]
        pd.testing.assert_frame_equal(old[ids], new[ids])
        assert not old.duplicated(["label", "capture_num"]).any()
        for split in ("stratified", "blocked"):
            for i, (train, test) in enumerate(splits(old, split), 1):
                for cols in [NAMES, [n for n in NAMES if not (
                        n.startswith("gabor_") and n.endswith("_mean"))]]:
                    model = fit(old.iloc[train], names=cols)
                    rows.append(dict(dataset=ds, spec=len(cols), split=split, fold=i,
                                     **score(model, old.iloc[test], cols)))
            print(ds, split, flush=True)
    legacy = pd.DataFrame(rows)
    historical = pd.read_csv("benchmark_folds.csv").query("model == 'RF'")
    historical = historical.rename(columns={"scheme": "split"}).assign(
        fold=historical.fold + 1, spec=71)
    np.testing.assert_allclose(
        legacy.query("spec == 71").sort_values(KEYS)[METRICS],
        historical.sort_values(KEYS)[METRICS], atol=1e-10)
    new = pd.read_csv(TABLES / "real_folds.csv")
    paired = legacy.merge(new, on=KEYS, suffixes=("_old", "_corrected"),
                          validate="one_to_one")
    assert len(paired) == len(new) == 40
    for m in METRICS:
        paired[m + "_delta"] = paired[m + "_corrected"] - paired[m + "_old"]
    paired.to_csv(TABLES / "rf_paired_folds.csv", index=False)
    summary = paired.drop(columns=["fold", "n"]).groupby(KEYS[:-1]).agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary]
    summary.to_csv(TABLES / "rf_comparison.csv")


if __name__ == "__main__":
    main()
