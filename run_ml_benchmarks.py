"""Fold-local preprocessing for paired classification and regression."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import CSV, HELDOUT_10, NAMES, ORIGINAL_61

GROUPS = {
    "morphology_only": ORIGINAL_61[:5] + ORIGINAL_61[9:14] + HELDOUT_10[:5],
    "texture_only": ORIGINAL_61[5:9]
    + ORIGINAL_61[14:19]
    + ORIGINAL_61[21:]
    + ["laplacian_variance"],
    "spatial_fractal_only": ["fractal_dim", "lacunarity", "orientation_coherence"],
    "frequency_only": ["fft_energy", "high_freq_fft_ratio"],
    "color_only": ["lab_b_mean"],
    "original_61": ORIGINAL_61,
    "new_10_only": HELDOUT_10,
    "all_71": NAMES,
}


def splits(df, scheme):
    if scheme == "stratified":
        yield from StratifiedKFold(5, shuffle=True, random_state=42).split(
            df, df.label.astype(str)
        )
    else:
        blocks = [
            np.array_split(g.sort_values("capture_num").index.to_numpy(), 5)
            for _, g in df.reset_index(drop=True).groupby("label")
        ]
        for group in zip(*blocks):
            test = np.concatenate(group)
            yield np.setdiff1d(np.arange(len(df)), test), test


def fit(train, model="RF", names=NAMES):
    x = train[names].to_numpy()
    keep = (abs(x - x.mean(0)) <= 6 * x.std(0)).all(1)
    scaler = StandardScaler()
    x = scaler.fit_transform(x[keep])
    y = train.label.to_numpy()[keep]
    if model == "RF":
        opts = dict(n_estimators=300, random_state=42, n_jobs=12)
        clf, reg = RandomForestClassifier(**opts), RandomForestRegressor(**opts)
    elif model == "linear":
        clf, reg = LogisticRegression(max_iter=3000, random_state=42), Ridge()
    else:
        opts = dict(random_state=42, early_stopping=False)
        clf, reg = (
            HistGradientBoostingClassifier(**opts),
            HistGradientBoostingRegressor(**opts),
        )
    return scaler, clf.fit(x, y.astype(str)), reg.fit(x, y)


def score(fitted, test, names=NAMES):
    scaler, clf, reg = fitted
    x = scaler.transform(test[names].to_numpy())
    y = test.label.to_numpy()
    c, r = clf.predict(x), reg.predict(x)
    return dict(
        accuracy=accuracy_score(y.astype(str), c),
        macro_f1=f1_score(y.astype(str), c, average="macro"),
        mae=mean_absolute_error(y, r),
        r2=r2_score(y, r),
    )


def importance(fitted, test, base, columns=NAMES):
    """Average ten held-out permutations per column before computing SD across folds."""
    scaler, clf, reg = fitted
    x = scaler.transform(test[columns].to_numpy()).astype(np.float32)
    y = test.label.to_numpy()
    labels = y.astype(str)
    rng = np.random.default_rng(42)
    permutations = np.stack([rng.permutation(len(x)) for _ in range(10)])
    # Batch predictions to amortize forest dispatch. Never mix test folds.
    for start in range(0, len(columns), 5):
        names = columns[start : start + 5]
        batch = np.tile(x, (len(names), 10, 1, 1))
        for i in range(len(names)):
            j = start + i
            batch[i, :, :, j] = x[permutations, j]
        flat = batch.reshape(-1, len(columns))
        pred = clf.predict(flat).reshape(len(names), 10, -1)
        est = reg.predict(flat).reshape(len(names), 10, -1)
        for name, c, r in zip(names, pred, est):
            f1 = np.mean([f1_score(labels, v, average="macro") for v in c])
            yield dict(
                feature=name,
                macro_f1_drop=base["macro_f1"] - f1,
                mae_increase=np.mean(np.abs(r - y)) - base["mae"],
            )


def summarize(rows, keys):
    summary = (
        pd.DataFrame(rows)
        .drop(columns="fold")
        .groupby(keys, sort=False)
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


OUTPUT = Path("standard_methods/benchmarks")


def corrected(ds):
    """Use the same reference as Model F. Join by path, never by row position."""
    from standard_methods.selection.measure import C, D, read
    from standard_methods.pilot.score import all71, renamed

    df = read(D.parent / "results" / f"{ds}_real.csv")
    meta = read(D / "images.csv")
    ref = meta[(meta.ds == ds) & (meta.arm == "real")].set_index("path")
    assert ref.index.is_unique
    assert df.path.is_unique and set(df.path) == set(ref.index)
    ref = ref.loc[df.path].reset_index()
    assert df[["label", "key"]].equals(ref[["label", "key"]])
    df[C] = ref[C]
    groups = {name: renamed(cols) for name, cols in GROUPS.items()}
    assert groups["all_71"] == all71 and len(set(all71)) == 71
    assert np.isfinite(df[all71]).all().all()
    return df, groups


def benchmark(ds):
    rows, ablations, imp = [], [], []
    df, groups = corrected(ds)
    columns = groups["all_71"]
    with threadpool_limits(1, user_api="blas"), threadpool_limits(4, user_api="openmp"):
        for scheme in ("stratified", "blocked"):
            for i, (a, b) in enumerate(splits(df, scheme)):
                train, test = df.iloc[a], df.iloc[b]
                print(ds, scheme, i, flush=True)
                for model in ("linear", "HGB", "RF"):
                    fitted = fit(train, model, columns)
                    metrics = score(fitted, test, columns)
                    rows.append(
                        dict(
                            dataset=ds,
                            scheme=scheme,
                            model=model,
                            fold=i,
                            **metrics,
                        )
                    )
                    if scheme != "blocked" or model == "linear":
                        continue
                    if model == "RF":
                        imp.extend(
                            dict(dataset=ds, fold=i, **data)
                            for data in importance(fitted, test, metrics, columns)
                        )
                    for group, names in groups.items():
                        values = (
                            metrics
                            if group == "all_71"
                            else score(fit(train, model, names), test, names)
                        )
                        ablations.append(
                            dict(
                                dataset=ds,
                                group=group,
                                model=model,
                                fold=i,
                                **values,
                            )
                        )
                print("completed", len(rows), len(ablations), len(imp), flush=True)
    return rows, ablations, imp


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows, ablations, imp = [
            sum(parts, []) for parts in zip(*pool.map(benchmark, CSV))
        ]
    assert (len(rows), len(ablations), len(imp)) == (60, 160, 710)
    for name, data in [("benchmark", rows), ("ablation", ablations), ("permutation", imp)]:
        frame = pd.DataFrame(data)
        assert np.isfinite(frame.select_dtypes("number")).all().all()
        frame.to_csv(OUTPUT / f"{name}_folds.csv", index=False)
    summarize(rows, ["dataset", "scheme", "model"]).to_csv(
        OUTPUT / "benchmark_summary.csv", index=False
    )
    summarize(ablations, ["dataset", "group", "model"]).to_csv(
        OUTPUT / "ablation_summary.csv", index=False
    )
    ranking = summarize(imp, ["dataset", "feature"])
    for metric in ["macro_f1_drop", "mae_increase"]:
        ranking[metric + "_rank"] = (
            ranking.groupby("dataset")[metric + "_mean"]
            .rank(ascending=False, method="first")
            .astype(int)
        )
    ranking.sort_values(["dataset", "macro_f1_drop_rank"]).to_csv(
        OUTPUT / "permutation_importance.csv", index=False
    )


if __name__ == "__main__":
    main()
