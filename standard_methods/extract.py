"""Rebuild a versioned feature table from a saved real or generated image index."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from features import NAMES as HISTORICAL
from standard_methods.evaluation import NAMES, extract

OUT = Path(__file__).resolve().parent / "results"


def rebuild(index, name, workers, sample=False):
    source = pd.read_csv(index, dtype={"key": str})
    if sample:
        source = source.groupby("key", group_keys=False).sample(3, random_state=42).reset_index(drop=True)
    paths = source["path" if "path" in source else "filename"]
    if paths.duplicated().any():
        raise ValueError("Input must identify each image with a unique path")
    metadata = source.drop(columns=list(set(HISTORICAL + NAMES)), errors="ignore")
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(extract, paths, chunksize=3):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(name, len(rows), "/", len(source), flush=True)
    current = pd.DataFrame(rows, columns=NAMES)
    assert len(current) == len(source) and np.isfinite(current.to_numpy()).all()
    output = pd.concat([metadata, current], axis=1)
    OUT.mkdir(exist_ok=True)
    path = OUT / (name + ".csv")
    temp = path.with_suffix(".tmp")
    output.to_csv(temp, index=False)
    temp.replace(path)
    shared = [f for f in NAMES if f in source]
    if shared:
        delta = (source[shared] - current[shared]).abs()
        check = pd.DataFrame({"max_abs_diff": delta.max(), "rows_above_1e-6": (delta > 1e-6).sum()})
        check.to_csv(OUT / (name + "_check.csv"))
        print(name, len(output), "rows,", len(shared), "shared columns")
        print(check[check["rows_above_1e-6"] > 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.index:
        if not args.name or not args.name.replace("_", "").isalnum():
            parser.error("Give this index a unique --name using letters, numbers and underscores")
        sources = [(args.index, args.name)]
    else:
        sources = [(Path(f"eval_results_diagnostics/{ds}_real.csv"), ds + "_real") for ds in ("ds1", "ds2")]
    for index, name in sources:
        rebuild(index, name + ("_sample" if args.sample else ""), args.workers, args.sample)
