"""Save cohort membership alongside the calibration to avoid re-clustering at train time."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from features import CSV, LABELS, ORIGINAL_61, ROOTS, prepare
from structural import ORDER, extract_differentiable_features


def assign(ds, df):
    groups = []
    for label, g in df.groupby("label"):
        tags = np.zeros(len(g), int)
        if ds == "ds1":
            x = StandardScaler().fit_transform(g[ORIGINAL_61])
            candidates = []
            for k in (2, 3):
                ids = KMeans(k, n_init=10, random_state=42).fit_predict(x)
                candidates.append((silhouette_score(x, ids), ids))
            best, ids = max(candidates, key=lambda pair: pair[0])
            print(label, best, flush=True)
            if best > 0.22:
                tags = ids
        folder = next(f for f, v in LABELS.items() if v == label)
        for name, tag in zip(g.filename, tags):
            key = f"{label:g}" + (f"_type_{tag}" if ds == "ds1" else "")
            groups.append((str(Path(ROOTS[ds]) / folder / name), key))
    return groups


def load(item):
    path, key = item
    return torch.from_numpy(np.array(prepare(path))), key


@torch.no_grad()
def main():
    for ds, csv in CSV.items():
        members = assign(ds, pd.read_csv(csv))
        values = {}
        for batch, keys in DataLoader(
            members, batch_size=16, num_workers=4, collate_fn=collate
        ):
            gray = batch.cuda().float().mean(-1)
            vectors = (
                torch.stack(
                    [extract_differentiable_features(im[None, None]) for im in gray]
                )
                .cpu()
                .numpy()
            )
            for key, v in zip(keys, vectors):
                values.setdefault(key, []).append(v)
        profiles = {}
        for key, rows in values.items():
            a = np.array(rows, dtype=float)
            profiles[key] = {
                name: dict(mean=m, std=s)
                for name, m, s in zip(ORDER, a.mean(0), a.std(0, ddof=1), strict=True)
            }
            print(ds, key, len(rows), flush=True)
        Path(f"concentration_baselines_{ds}.json").write_text(
            json.dumps(profiles, indent=2, allow_nan=False)
        )
        pd.DataFrame(members, columns=["path", "key"]).to_csv(
            f"cohorts_{ds}.csv", index=False
        )


def collate(items):
    images, keys = zip(*(load(x) for x in items))
    return torch.stack(images), keys


if __name__ == "__main__":
    main()
