"""Generate matched seeds, audit each cohort and evaluate RF transfer."""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import (
    false_discovery_control,
    mannwhitneyu,
    ttest_ind,
    wasserstein_distance,
)
from sklearn.model_selection import train_test_split

from features import CSV, HELDOUT_10, NAMES, extract
from run_all_24_loras import BASE, MODELS, caption, jobs
from run_ml_benchmarks import fit, score, splits
from structural import ORDER

ROOT = Path("generated_images")
SEEDS = range(42, 142)


FEATURE_SETS = {"loss_related_16": ORDER, "heldout_10": HELDOUT_10, "all_71": NAMES}


def screened_sample(draw, group, key, slot, log):
    """Keep screening enabled. Reserve distinct deterministic seeds for two retries."""
    for attempt in range(3):
        seed = slot + attempt * len(SEEDS)
        result = draw(seed)
        if result.nsfw_content_detected is None:
            raise RuntimeError("Expected active image screening")
        flagged = bool(result.nsfw_content_detected[0])
        status = ("exhausted" if attempt == 2 else "flagged") if flagged else "saved"
        log.writerow([group, key, slot, seed, attempt, status])
        if not flagged:
            return result.images[0]
    warnings.warn(f"Skipping {group}/{key}/{slot} after three flags")
    return None


def generate():
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(BASE, torch_dtype=torch.float16).to(
        "cuda"
    )
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "generation_log.csv").open("w", newline="", buffering=1) as f:
        log = csv.writer(f)
        log.writerow(["group", "key", "slot", "seed", "attempt", "status"])
        for group, key in jobs():
            out = ROOT / group / key
            out.mkdir(parents=True, exist_ok=True)
            pipe.load_lora_weights(str(MODELS / group / key))

            def draw(seed):
                return pipe(
                    caption(key),
                    height=512,
                    width=512,
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    generator=torch.Generator("cuda").manual_seed(seed),
                )

            for slot in SEEDS:
                image = screened_sample(draw, group, key, slot, log)
                if image is not None:
                    image.save(out / f"{slot}.png")
            pipe.unload_lora_weights()
    saved = saved_slots()
    out = ROOT / "showcase"
    out.mkdir(exist_ok=True)
    for group, key in jobs():
        if group == "ds2_constrained":
            matches = [
                i
                for i in SEEDS
                if (g_seed := saved.get((group, key, i))) is not None
                and saved.get(("ds2_unconstrained", key, i)) == g_seed
            ]
            if not matches:
                warnings.warn(f"No matched showcase seeds for {key}")
                continue
            pair = Image.new("RGB", (1024, 512))
            for i, g in enumerate(("ds2_unconstrained", group)):
                with Image.open(ROOT / g / key / f"{matches[0]}.png") as im:
                    pair.paste(im, (512 * i, 0))
            pair.save(out / f"{key}.png")


def real_data(ds):
    df = pd.read_csv(CSV[ds])
    members = pd.read_csv(f"cohorts_{ds}.csv", dtype={"key": str})
    members["filename"] = members.path.str.split("/").str[-1]
    members["label"] = members.key.str.split("_").str[0].astype(float)
    merged = df.merge(members, on=["label", "filename"], validate="one_to_one")
    assert len(merged) == len(df) == len(members)
    return merged


def compare(real, syn):
    a, b = real[NAMES].to_numpy(), syn[NAMES].to_numpy()
    sd = a.std(0, ddof=1)
    delta = b.mean(0) - a.mean(0)
    z = np.divide(delta, sd, out=np.full_like(sd, np.nan), where=sd > 0)
    tests = pd.DataFrame(
        dict(
            descriptor=NAMES,
            real_mean=a.mean(0),
            synthetic_mean=b.mean(0),
            real_sd=sd,
            z=z,
            welch=ttest_ind(a, b, equal_var=False).pvalue,
            mwu=mannwhitneyu(a, b, alternative="two-sided").pvalue,
            wasserstein=[wasserstein_distance(x, y) for x, y in zip(a.T, b.T)],
        )
    )
    for name in ("welch", "mwu"):
        valid = tests[name].notna()
        tests.loc[valid, name + "_bh"] = false_discovery_control(
            tests.loc[valid, name], method="bh"
        )
    return tests, dict(
        maz=np.nanmean(abs(z)),
        rmsz=np.sqrt(np.nanmean(z**2)),
        defined_z=np.isfinite(z).sum(),
        real_n=len(a),
        synthetic_n=len(b),
    )


def saved_slots():
    log = pd.read_csv(ROOT / "generation_log.csv", dtype={"key": str})
    return {
        (r.group, r.key, r.slot): r.seed
        for r in log.itertuples()
        if r.status == "saved"
    }


def feature_summaries(stats):
    z = stats.set_index("descriptor").z
    for name, columns in FEATURE_SETS.items():
        values = z.loc[columns].dropna()
        yield dict(
            feature_set=name,
            defined_z=len(values),
            maz=values.abs().mean(),
            rmsz=np.sqrt((values**2).mean()),
        )


def audit():
    saved = saved_slots()
    rows = []
    for group, key in jobs():
        for slot in SEEDS:
            seed = saved.get((group, key, slot))
            if seed is None:
                continue
            path = ROOT / group / key / f"{slot}.png"
            with Image.open(path) as im:
                if im.size != (512, 512):
                    raise ValueError(path)
            rows.append(
                dict(
                    group=group,
                    key=key,
                    label=float(key.split("_")[0]),
                    seed=seed,
                    filename=str(path),
                    **extract(path),
                )
            )
    missing = set(jobs()) - {(r["group"], r["key"]) for r in rows}
    if missing:
        warnings.warn(f"No accepted images for {missing}")
    if not rows:
        return
    syn = pd.DataFrame(rows)
    syn.to_csv(ROOT / "synthetic_features.csv", index=False)
    tests, summary, transfer, augmentation = [], [], [], []
    breakdown = []
    for ds in CSV:
        real = real_data(ds)
        fitted = fit(real)
        for group, subset in syn[syn.group.str.startswith(ds)].groupby("group"):
            transfer.append(dict(group=group, **score(fitted, subset)))
            for key, cohort in subset.groupby("key"):
                stats, metrics = compare(real[real.key == key], cohort)
                breakdown.extend(
                    dict(
                        group=group,
                        key=key,
                        real_n=metrics["real_n"],
                        synthetic_n=len(cohort),
                        **row,
                    )
                    for row in feature_summaries(stats)
                )
                tests.append(stats.assign(group=group, key=key))
                summary.append(dict(group=group, key=key, **metrics))
        # Exploratory only. The 24 generators have seen the RF holdout images.
        extra = syn[syn.group == ds + "_constrained"]
        for scheme in ("stratified", "blocked"):
            for fold, (train, test) in enumerate(splits(real, scheme)):
                for fraction in (0.1, 0.2):
                    small, _ = train_test_split(
                        train,
                        train_size=fraction,
                        random_state=42,
                        stratify=real.iloc[train].label.astype(str),
                    )
                    base = real.iloc[small]
                    for added, data in [
                        (False, base),
                        (True, pd.concat([base, extra])),
                    ]:
                        augmentation.append(
                            dict(
                                dataset=ds,
                                scheme=scheme,
                                fold=fold,
                                fraction=fraction,
                                real_n=len(base),
                                augmented=added,
                                generator_saw_holdout=True,
                                **score(fit(data), real.iloc[test]),
                            )
                        )
    pd.DataFrame(breakdown).to_csv(ROOT / "feature_set_summary.csv", index=False)
    pd.concat(tests).to_csv(ROOT / "two_sample.csv", index=False)
    pd.DataFrame(summary).to_csv(ROOT / "cohort_summary.csv", index=False)
    pd.DataFrame(transfer).to_csv(ROOT / "rf_transfer.csv", index=False)
    pd.DataFrame(augmentation).to_csv(
        ROOT / "exploratory_augmentation.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        generate()
    audit()
