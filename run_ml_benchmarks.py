"""Fold-local preprocessing for paired classification and regression."""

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

from features import CSV, NAMES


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


def fit(train, model="RF"):
    x = train[NAMES].to_numpy()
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


def score(fitted, test):
    scaler, clf, reg = fitted
    x = scaler.transform(test[NAMES].to_numpy())
    y = test.label.to_numpy()
    c, r = clf.predict(x), reg.predict(x)
    return dict(
        accuracy=accuracy_score(y.astype(str), c),
        macro_f1=f1_score(y.astype(str), c, average="macro"),
        mae=mean_absolute_error(y, r),
        r2=r2_score(y, r),
    )


def main():
    rows = []
    with threadpool_limits(1, user_api="blas"), threadpool_limits(4, user_api="openmp"):
        for ds, path in CSV.items():
            df = pd.read_csv(path)
            for scheme in ("stratified", "blocked"):
                for i, (a, b) in enumerate(splits(df, scheme)):
                    for model in ("linear", "HGB", "RF"):
                        metrics = score(fit(df.iloc[a], model), df.iloc[b])
                        rows.append(
                            dict(
                                dataset=ds,
                                scheme=scheme,
                                model=model,
                                fold=i,
                                **metrics,
                            )
                        )
                        print(rows[-1], flush=True)
                        pd.DataFrame(rows).to_csv("benchmark_folds.csv", index=False)
    summary = (
        pd.DataFrame(rows)
        .drop(columns="fold")
        .groupby(["dataset", "scheme", "model"])
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv("benchmark_summary.csv")


if __name__ == "__main__":
    main()
