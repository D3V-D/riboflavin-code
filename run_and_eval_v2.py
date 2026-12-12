"""Sequential balanced LoRA run and cross-method audit. Run from /workspace."""

import argparse
import csv
import fcntl
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
from sklearn.model_selection import train_test_split

from check_pipeline import verify_reference
from evaluate_synthetic import (
    SEEDS,
    compare,
    feature_summaries,
    real_data,
    screened_sample,
)
from features import CSV, NAMES, extract
from run_all_24_loras import BASE, MODELS, caption, jobs, training_command
from run_ml_benchmarks import fit, score, splits

V2 = Path("jcim_models_v2")
IMAGES = Path("generated_images_v2")
RESULTS = Path("eval_results_v2")
WEIGHTS = "pytorch_lora_weights.safetensors"
RETEST = ("ds2_constrained", "6.25")
SOURCE = MODELS / "retest625" / "adapter" / WEIGHTS
CONTROL = "ds2_unconstrained"
FIELDS = ["group", "key", "slot", "seed", "attempt", "status"]


def validate(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if len(f.keys()) != 256:
            raise ValueError(f"Unexpected adapter: {path}")


def original():
    df = pd.read_csv("eval_results/synthetic_features.csv", dtype={"key": str})
    sizes = df.groupby(["group", "key"]).size()
    if set(sizes.index) != set(jobs()) or not sizes.eq(100).all():
        raise ValueError("Incomplete original evaluation")
    df["group"] = df.group.str.replace("_constrained", "_fixed", regex=False)
    return df


def preflight():
    verify_reference()
    validate(SOURCE)
    if (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        != "3f01ec4b0cb881aac5262a258d728e164dfbc06d5d3c8797e04d62059dda605f"
    ):
        raise ValueError("Unexpected 6.25 retest weights")
    queue = []
    for group, key in jobs():
        if group == CONTROL:
            validate(MODELS / group / key / WEIGHTS)
        elif (group, key) != RETEST:
            queue.append((group, key))
    for ds in CSV:
        members = real_data(ds)
        for path in members.path:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    old = original()
    log = pd.read_csv("generated_images/retest625/generation_log.csv")
    if set(log.loc[log.status == "saved", "seed"]) != set(SEEDS):
        raise ValueError("Expected the 100 accepted retest seeds")
    for slot in SEEDS:
        with Image.open(f"generated_images/retest625/{slot}.png") as im:
            im.verify()
    print(
        f"{len(queue)} training jobs, 1 retest and 6 control cohorts reused", flush=True
    )
    return queue, old


def train(queue):
    dest = V2 / RETEST[0] / RETEST[1]
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, dest / WEIGHTS)
    for i, (group, key) in enumerate(queue, 1):
        out = V2 / group / key
        if (out / WEIGHTS).exists():
            validate(out / WEIGHTS)
            continue
        work = out.with_name(key + ".partial")
        work.mkdir(parents=True, exist_ok=True)
        print(f"Training {i}/{len(queue)} {group} {key}", flush=True)
        with (work / "train.log").open("w") as log:
            subprocess.run(
                training_command(group, key, work, balanced=True),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        validate(work / WEIGHTS)
        work.rename(out)


def generate(queue):
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(BASE, torch_dtype=torch.float16).to(
        "cuda"
    )
    pipe.set_progress_bar_config(disable=True)
    for group, key in queue:
        out = IMAGES / group / key
        out.mkdir(parents=True, exist_ok=True)
        if (out / "complete.csv").exists():
            continue
        print("Generating", group, key, flush=True)
        pipe.load_lora_weights(str(V2 / group / key))

        def draw(seed):
            return pipe(
                caption(key),
                height=512,
                width=512,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=torch.Generator("cuda").manual_seed(seed),
            )

        with (out / "pending.csv").open("w", newline="", buffering=1) as file:
            log = csv.writer(file)
            log.writerow(FIELDS)
            for slot in SEEDS:
                image = screened_sample(draw, group, key, slot, log)
                if image is not None:
                    image.save(out / f"{slot}.png")
        pipe.unload_lora_weights()
        (out / "pending.csv").rename(out / "complete.csv")


def collect(queue, old):
    rows = []
    logs = []
    for group, key in [RETEST] + queue:
        reused = (group, key) == RETEST
        out = Path("generated_images/retest625") if reused else IMAGES / group / key
        log = pd.read_csv(out / ("generation_log.csv" if reused else "complete.csv"))
        name = group[:3] + "_dynamic"
        logs.append(log.assign(group=name, key=key))
        print("Extracting", name, key, flush=True)
        for r in log[log.status == "saved"].itertuples():
            path = out / f"{r.slot}.png"
            rows.append(
                dict(
                    group=name,
                    key=key,
                    label=float(key.split("_")[0]),
                    seed=r.seed,
                    filename=str(path),
                    **extract(path),
                )
            )
    pd.concat(logs).to_csv(RESULTS / "generation_log.csv", index=False)
    syn = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    if (
        syn.duplicated(["group", "key", "seed"]).any()
        or not np.isfinite(syn[NAMES]).all().all()
    ):
        raise ValueError("Invalid synthetic descriptors or duplicate seeds")
    syn.to_csv(RESULTS / "synthetic_features.csv", index=False)
    return syn


def audit(syn):
    tests, summary, sets, transfer, aug, matched = [], [], [], [], [], []
    matched_transfer = []
    for ds in CSV:
        real = real_data(ds)
        fitted = fit(real)
        subset = syn[syn.group.str.startswith(ds)]
        groups = dict(list(subset.groupby("group")))
        for group, data in groups.items():
            print("Auditing", group, len(data), flush=True)
            transfer.append(dict(group=group, **score(fitted, data)))
            for key, cohort in data.groupby("key"):
                stats, metrics = compare(real[real.key == key], cohort)
                tests.append(stats.assign(group=group, key=key))
                summary.append(dict(group=group, key=key, **metrics))
                sets.extend(
                    dict(
                        group=group,
                        key=key,
                        real_n=metrics["real_n"],
                        synthetic_n=len(cohort),
                        **s,
                    )
                    for s in feature_summaries(stats)
                )
        # Retry seeds can differ. Repeat fidelity and transfer on common actual seeds.
        common = {group: [] for group in groups}
        for key, ref in real.groupby("key"):
            parts = {g: d[d.key == key] for g, d in groups.items()}
            seeds = set.intersection(*(set(d.seed) for d in parts.values()))
            if not seeds:
                continue
            for group, d in parts.items():
                paired = d[d.seed.isin(seeds)]
                common[group].append(paired)
                stats, _ = compare(ref, paired)
                matched.extend(
                    dict(group=group, key=key, synthetic_n=len(paired), **s)
                    for s in feature_summaries(stats)
                )
        for group, chunks in common.items():
            if chunks:
                paired = pd.concat(chunks)
                matched_transfer.append(
                    dict(group=group, synthetic_n=len(paired), **score(fitted, paired))
                )
        for scheme in ("stratified", "blocked"):
            for fold, (train_idx, test) in enumerate(splits(real, scheme)):
                print("Augmentation", ds, scheme, fold, flush=True)
                for fraction in (0.1, 0.2):
                    idx, _ = train_test_split(
                        train_idx,
                        train_size=fraction,
                        random_state=42,
                        stratify=real.iloc[train_idx].label.astype(str),
                    )
                    base = real.iloc[idx]
                    for method, extra in {"real_only": None, **groups}.items():
                        data = base if extra is None else pd.concat([base, extra])
                        aug.append(
                            dict(
                                dataset=ds,
                                scheme=scheme,
                                fold=fold,
                                fraction=fraction,
                                real_n=len(base),
                                method=method,
                                augmented=extra is not None,
                                generator_saw_holdout=extra is not None,
                                **score(fit(data), real.iloc[test]),
                            )
                        )
    pd.concat(tests).to_csv(RESULTS / "two_sample.csv", index=False)
    for name, rows in dict(
        cohort_summary=summary,
        feature_set_summary=sets,
        matched_feature_set_summary=matched,
        rf_transfer=transfer,
        matched_rf_transfer=matched_transfer,
        exploratory_augmentation=aug,
    ).items():
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    queue, old = preflight()
    if args.check_only:
        return
    with (MODELS / "train.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(queue)
        generate(queue)
        RESULTS.mkdir(exist_ok=True)
        audit(collect(queue, old))
        print("Finished", RESULTS, flush=True)


if __name__ == "__main__":
    main()
