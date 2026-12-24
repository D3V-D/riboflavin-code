"""Full surrogate diagnostic for Model A (11) and Model B (16) on all 8,262 real images + 34 shapes."""

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from features import prepare
from eval_results_diagnostics.surrogate_v2.structural_v2 import (
    ORDER_A,
    ORDER_B,
    extract_model_a,
    extract_model_b,
)

O = Path(__file__).resolve().parent
OLD_DIAG = Path("eval_results_diagnostics/surrogate_fidelity")


def check_gradients():
    """Verify finite, non-zero gradients through both Model A and Model B on a real image."""
    sample_path = pd.read_csv("eval_results_diagnostics/ds2_real.csv").path.iloc[1000]
    rgb = torch.tensor(
        np.asarray(prepare(sample_path)), device="cuda", dtype=torch.float32
    )
    im_a = rgb.mean(-1)[None, None]
    im_b = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[None, None]
    results = {}
    for mode, fn, order, im in [("A", extract_model_a, ORDER_A, im_a), ("B", extract_model_b, ORDER_B, im_b)]:
        t0 = time.perf_counter()
        x = im.clone().detach().requires_grad_(True)
        out = fn(x, device="cuda")
        assert torch.isfinite(out).all(), f"Non-finite forward in {mode}"
        loss = (out / (out.detach().abs() + 1.0)).sum()
        loss.backward()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert torch.isfinite(x.grad).all(), f"Non-finite grad in {mode}"
        grad_norm = x.grad.norm().item()
        assert grad_norm > 0, f"Zero grad in {mode}"
        # Per-feature gradient check
        per_feat = {}
        for i, name in enumerate(order):
            xf = im.clone().detach().requires_grad_(True)
            of = fn(xf, device="cuda")[i]
            of.backward()
            gn = xf.grad.norm().item()
            assert np.isfinite(gn), f"Non-finite grad for {mode}/{name}"
            per_feat[name] = gn
        results[mode] = dict(
            forward_backward_ms=round(elapsed_ms, 2),
            total_grad_norm=round(grad_norm, 6),
            nonzero_features=sum(v > 0 for v in per_feat.values()),
            total_features=len(order),
            zero_grad_features=[k for k, v in per_feat.items() if v == 0],
        )
    (O / "gradient_check.json").write_text(json.dumps(results, indent=2))
    print("GRADIENT CHECK:", json.dumps(results, indent=2), flush=True)


def run_shapes():
    shapes = pd.read_csv(OLD_DIAG / "shape_tests.csv")
    rows = []
    with torch.no_grad():
        for r in shapes.itertuples():
            p = OLD_DIAG / "controls" / f"{r.shape}.png"
            g = (
                torch.tensor(np.asarray(prepare(p)), device="cuda", dtype=torch.float32)
                .mean(-1)[None, None]
            )
            b_vec = extract_model_b(g, device="cuda").cpu().numpy()
            row = dict(shape=r.shape, foreground=r.foreground)
            for f in ORDER_B:
                row[f] = getattr(r, f)
            for f, v in zip(ORDER_B, b_vec):
                row["softB_" + f] = float(v)
            rows.append(row)
    df = pd.DataFrame(rows)
    assert np.isfinite(df.iloc[:, 1:]).all().all()
    df.to_csv(O / "shape_tests_v2.csv", index=False)
    cols = [
        "shape",
        "mean_eccentricity",
        "softB_mean_eccentricity",
        "skeleton_length",
        "softB_skeleton_length",
        "skeleton_branches",
        "softB_skeleton_branches",
        "skeleton_endpoints",
        "softB_skeleton_endpoints",
        "max_thickness",
        "softB_max_thickness",
    ]
    print("\nSHAPE CONTROLS (Model B):\n", df[cols].round(3).to_string(index=False), flush=True)


def collate(paths):
    return torch.from_numpy(np.stack([np.asarray(prepare(p)) for p in paths]))


@torch.no_grad()
def measure_real():
    start = time.time()
    for ds, n in [("ds1", 3108), ("ds2", 5154)]:
        dest = O / f"{ds}_paired_v2.csv"
        real = pd.read_csv(f"eval_results_diagnostics/{ds}_real.csv", dtype={"key": str})
        assert len(real) == n
        out_b = []
        for i, batch in enumerate(
            DataLoader(real.path.tolist(), batch_size=16, num_workers=6, collate_fn=collate)
        ):
            rgb = batch.cuda().float()
            g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            out_b.append(
                torch.stack([extract_model_b(im[None, None], device="cuda") for im in g])
                .cpu()
                .numpy()
            )
            if i % 60 == 0:
                print(ds, i * 16 + len(batch), round(time.time() - start, 1), flush=True)
        xb = np.vstack(out_b)
        assert np.isfinite(xb).all() and xb.shape == (n, 16)
        tab = real[["path", "key", "label", "capture_num"] + ORDER_B].copy()
        tab.insert(0, "ds", ds)
        for j, k in enumerate(ORDER_B):
            tab["softB_" + k] = xb[:, j].astype(float)
        tab.to_csv(dest, index=False)
        print(ds, "complete", len(tab), round(time.time() - start, 1), flush=True)


def partial(a, b, z):
    mat = np.column_stack([np.ones(len(z)), z])
    x = np.column_stack([a, b])
    res = x - mat @ np.linalg.lstsq(mat, x, rcond=None)[0]
    return np.corrcoef(res.T)[0, 1] if (res.std(0) > 1e-8).all() else np.nan


def analyze():
    allrows, pairs, cross, coh, hinge_rows = [], [], [], [], []
    # Also save calibrated Model A and Model B baseline JSONs (in surrogate_v2/ only, untouched originals!)
    for ds in ["ds1", "ds2"]:
        t = pd.read_csv(O / f"{ds}_paired_v2.csv", dtype={"key": str})
        old_base = json.loads(Path(f"concentration_baselines_{ds}.json").read_text())
        prof_a, prof_b = {}, {}
        for k, g in t.groupby("key"):
            prof_a[k] = {f: old_base[k][f] for f in ORDER_A}
            prof_b[k] = {
                f: dict(mean=float(g["softB_" + f].mean()), std=float(g["softB_" + f].std(ddof=1)))
                for f in ORDER_B
            }
            tag = dict(ds=ds, key=k, n=len(g))
            s = ["softB_" + f for f in ORDER_B]
            x = g[ORDER_B + s]
            r = x.rank()
            p = x.corr()
            q = r.corr()
            valid = {f: prof_b[k][f]["std"] >= 1e-5 for f in ORDER_B}
            coh.append(
                dict(
                    **tag,
                    active=sum(valid.values()),
                    max_at_cap=(g.softB_max_thickness >= 72.999).mean(),
                    hard_max_sd=g.max_thickness.std(),
                    softB_max_sd=g.softB_max_thickness.std(),
                )
            )
            for f in ORDER_B:
                j = "softB_" + f
                allrows.append(
                    dict(
                        **tag,
                        feature=f,
                        active=valid[f],
                        pearson=p.at[f, j],
                        spearman=q.at[f, j],
                        hard_mean=x[f].mean(),
                        hard_std=x[f].std(),
                        soft_mean=x[j].mean(),
                        soft_std=x[j].std(),
                        soft_area_rho=q.at[j, "area_fraction"],
                        partial_rank_area=partial(r[f], r[j], r.area_fraction)
                        if f != "area_fraction" and valid[f]
                        else np.nan,
                    )
                )
                for h in ORDER_B:
                    cross.append(
                        dict(
                            **tag,
                            training=f,
                            evaluation=h,
                            active=valid[f],
                            spearman=q.at[j, h],
                        )
                    )
                if valid[f]:
                    a_z = (g[f] - g[f].mean()) / g[f].std()
                    b_z = (g[j] - g[j].mean()) / g[j].std()
                    ha = np.sign(a_z) * (a_z.abs() > 1)
                    hb = np.sign(b_z) * (b_z.abs() > 1)
                    overlap = ((ha != 0) & (ha == hb)).sum()
                    hinge_rows.append(
                        dict(
                            **tag,
                            feature=f,
                            real_out=int((ha != 0).sum()),
                            soft_out=int((hb != 0).sum()),
                            same_direction=int(overlap),
                            opposite=int((ha * hb < 0).sum()),
                            hit_rate=overlap / (ha != 0).sum(),
                            signed_agreement=(ha == hb).mean(),
                        )
                    )
            for f, h in combinations(ORDER_B, 2):
                pairs.append(
                    dict(
                        **tag,
                        a=f,
                        b=h,
                        active=valid[f] and valid[h],
                        spearman=q.at["softB_" + f, "softB_" + h],
                        evaluation_rho=q.at[f, h],
                    )
                )
        (O / f"baselines_modelA_{ds}.json").write_text(json.dumps(prof_a, indent=2))
        (O / f"baselines_modelB_{ds}.json").write_text(json.dumps(prof_b, indent=2))

    d = pd.DataFrame(allrows)
    d.to_csv(O / "correspondence_v2.csv", index=False)
    c = pd.DataFrame(coh)
    c.to_csv(O / "saturation_v2.csv", index=False)
    h = pd.DataFrame(hinge_rows)
    h.to_csv(O / "hinge_by_cohort_v2.csv", index=False)
    h_sum = (
        h.groupby("feature")
        .agg(
            median_recall=("hit_rate", "median"),
            median_agreement=("signed_agreement", "median"),
            evaluation_out=("real_out", "sum"),
            same_direction=("same_direction", "sum"),
            opposite=("opposite", "sum"),
        )
        .loc[ORDER_B]
        .reset_index()
    )
    h_sum.to_csv(O / "hinge_summary_v2.csv", index=False)

    sel = d[d.active]
    s = sel.groupby("feature").agg(
        active_cohorts=("spearman", "count"),
        r=("pearson", "median"),
        rho=("spearman", "median"),
        lo=("spearman", "min"),
        hi=("spearman", "max"),
    )
    for ds in ["ds1", "ds2"]:
        s[ds] = sel[sel.ds == ds].groupby("feature").spearman.median()
    s = s.loc[ORDER_B].reset_index()
    s = s.merge(h_sum[["feature", "median_recall", "opposite"]], on="feature")

    old_s = pd.read_csv(OLD_DIAG / "summary.csv")
    old_h = pd.read_csv(OLD_DIAG / "hinge_summary.csv")
    old_m = old_s[["feature", "rho"]].rename(columns={"rho": "old_rho"}).merge(
        old_h[["feature", "median_recall", "opposite"]].rename(
            columns={"median_recall": "old_recall", "opposite": "old_opposite"}
        ),
        on="feature",
    )
    comp = s.merge(old_m, on="feature")
    comp["in_modelA"] = comp.feature.isin(ORDER_A)
    comp.to_csv(O / "comparison_old_vs_v2.csv", index=False)

    u = pd.DataFrame(cross)
    m = u[u.active].groupby(["training", "evaluation"]).spearman.median().unstack().loc[ORDER_B, ORDER_B]
    m.to_csv(O / "cross_median_v2.csv")

    z = pd.DataFrame(pairs)
    red = (
        z[z.active]
        .groupby(["a", "b"])
        .agg(rho=("spearman", "median"), eval_rho=("evaluation_rho", "median"))
        .reset_index()
        .sort_values("rho", key=abs, ascending=False)
    )
    red.to_csv(O / "redundancy_v2.csv", index=False)

    print("\n=== OLD vs MODEL B COMPARISON (ALL 8,262 REAL IMAGES) ===", flush=True)
    print(
        comp[
            ["feature", "in_modelA", "active_cohorts", "old_rho", "rho", "ds1", "ds2", "old_recall", "median_recall", "old_opposite", "opposite"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )
    print("\nTOP MATCH FOR EACH MODEL B TRAINING SURROGATE:\n", m.abs().idxmax(axis=1).to_string(), flush=True)
    print("\nSATURATION CHECK (max_at_cap):\n", c[["ds", "key", "active", "max_at_cap", "hard_max_sd", "softB_max_sd"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    check_gradients()
    run_shapes()
    measure_real()
    analyze()
