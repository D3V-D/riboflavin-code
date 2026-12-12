"""Small regression checks for the prepared workspace. No training or generation."""

import hashlib
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from skimage import measure
from transformers import CLIPTokenizer

from evaluate_synthetic import compare, feature_summaries, real_data, screened_sample
from features import (
    HELDOUT_10,
    NAMES,
    ORIGINAL_61,
    extract,
    fractal_dimension,
    geometry,
)
from run_all_24_loras import BASE, caption, jobs
from run_ml_benchmarks import GROUPS, splits
from structural import clean_latents, match_key, structural_loss


def verify_reference():
    # Normalize line endings and compare the original columns, including metadata,
    # in stored row order with d41dd0c data digests and the v2-capable trainer/loss digests.
    for path, expected in json.loads(Path("reference_sha256.json").read_text()).items():
        data = Path(path).read_bytes().replace(b"\r\n", b"\n")
        if path.startswith("features_"):
            data = b"".join(
                b",".join(line.split(b",")[:64]) + b"\n" for line in data.splitlines()
            )
        assert hashlib.sha256(data).hexdigest() == expected, path


def check_edges():
    with TemporaryDirectory() as d:
        path = Path(d) / "edge.png"
        for value in (255, 0):
            im = np.full((512, 512), value, np.uint8)
            Image.fromarray(im).save(path)
            row = extract(path)
            assert np.isfinite(list(row.values())).all()
            assert row["lcc_fraction"] == int(value == 0)
    rng = np.random.default_rng(42)
    for mask in [np.eye(16, dtype=bool), rng.random((64, 64)) < 0.25]:
        regions = measure.regionprops(measure.label(mask, connectivity=2))
        np.testing.assert_allclose(
            geometry(mask),
            [
                np.mean([r.solidity for r in regions]),
                np.mean(
                    [r.axis_major_length / max(r.axis_minor_length, 1) for r in regions]
                ),
                max(r.area for r in regions) / mask.sum(),
            ],
        )
    log = []
    writer = SimpleNamespace(writerow=log.append)

    def draw(seed):
        return SimpleNamespace(nsfw_content_detected=[seed != 142], images=[seed])

    assert screened_sample(draw, "test", "1", 42, writer) == 142
    with warnings.catch_warnings(record=True) as caught:
        assert screened_sample(draw, "test", "1", 43, writer) is None
        assert caught and log[-1][-1] == "exhausted" and len(log) == 5


def main():
    verify_reference()
    check_edges()
    assert len(ORIGINAL_61) == 61 and len(HELDOUT_10) == 10
    assert NAMES == ORIGINAL_61 + HELDOUT_10 and len(set(NAMES)) == 71
    assert sorted(sum(list(GROUPS.values())[:5], [])) == sorted(NAMES)
    for mask, expected in [(np.zeros((512, 512)), 2), (np.full((512, 512), 255), 0)]:
        assert np.isclose(fractal_dimension(mask), expected)
    sparse = np.full((512, 512), 255)
    sparse[::32, ::32] = 0
    assert np.isclose(fractal_dimension(sparse), 0)
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    queue = list(jobs())
    assert len(set(queue)) == 24
    profiles = {}
    for ds, n in [("ds1", 3108), ("ds2", 5154)]:
        df = real_data(ds)
        assert (
            len(df) == n
            and list(df.columns[3:74]) == NAMES
            and np.isfinite(df[NAMES]).all().all()
        )
        assert df.fractal_dim.between(0, 2).all()
        profiles[ds] = json.loads(
            Path(f"concentration_baselines_{ds}.json").read_text()
        )
        assert set(df.key) == set(profiles[ds])
        for _, g in df.groupby("key"):
            row = g.iloc[0]
            np.testing.assert_allclose(
                list(extract(row.path).values()),
                row[NAMES].to_numpy(float),
                rtol=1e-5,
                atol=1e-6,
            )
        for scheme in ("stratified", "blocked"):
            folds = list(splits(df, scheme))
            assert sorted(np.concatenate([b for _, b in folds])) == list(range(n))
            for a, b in folds:
                assert not set(a) & set(b)
                if scheme == "blocked":
                    for _, g in df.groupby("label"):
                        positions = np.flatnonzero(
                            g.sort_values("capture_num").index.isin(b)
                        )
                        assert np.all(np.diff(positions) == 1)
        tests, summary = compare(df, df)
        parts = list(feature_summaries(tests))
        assert [r["defined_z"] for r in parts] == [16, 10, 71]
        assert summary["maz"] == 0 and (tests.wasserstein == 0).all()
    for group, key in queue:
        text = tokenizer.decode(
            tokenizer(caption(key)).input_ids, skip_special_tokens=True
        )
        assert match_key(text, profiles[group[:3]]) == key
    try:
        match_key(caption("1_type_0"), profiles["ds2"])
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected fallback")
    alpha = torch.tensor(0.4)
    x, e = torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32)
    noisy = alpha.sqrt() * x + (1 - alpha).sqrt() * e
    v = alpha.sqrt() * e - (1 - alpha).sqrt() * x
    for pred, kind in [(e, "epsilon"), (v, "v_prediction")]:
        torch.testing.assert_close(clean_latents(noisy, pred, alpha, kind), x)

    class Decoder:
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=1)

        def decode(self, z):
            assert len(z) == 1
            return SimpleNamespace(sample=z)

    scheduler = SimpleNamespace(
        alphas_cumprod=alpha.repeat(1000),
        config=SimpleNamespace(prediction_type="epsilon"),
    )
    loss = structural_loss(
        Decoder(),
        scheduler,
        noisy,
        e.requires_grad_(),
        torch.tensor([499, 500]),
        [caption("25"), caption("6.25")],
        profiles["ds2"],
        500,
    )
    loss.backward()
    assert torch.isfinite(e.grad).all() and not e.grad[1].any() and e.grad[0].any()
    print("Pipeline checks passed")


if __name__ == "__main__":
    main()
