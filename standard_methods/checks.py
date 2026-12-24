"""Exercise published measurements, backpropagation and boundary cases without training."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from standard_methods.calibrate import OUT, load_batch
from standard_methods.evaluation import NAMES, extract, fourier
from standard_methods.guidance import ORDER, features, loss, penalty
from run_all_24_loras import caption


def check_controls():
    rows = []
    root = OUT.parents[1] / "eval_results_diagnostics/surrogate_fidelity/controls"
    for path in sorted(root.glob("*.png")):
        evaluation = extract(path)
        rgb = load_batch([path]).cuda().float().requires_grad_()
        values, valid = features(rgb)
        assert torch.isfinite(torch.autograd.grad(values.sum(), rgb)[0]).all()
        rows.append(dict(shape=path.stem, **evaluation, **{
            "guided_" + name: float(values[i].detach()) for i, name in enumerate(ORDER)
        }))
    controls = pd.DataFrame(rows)
    assert len(controls) == 34
    assert np.isfinite(controls.drop(columns="shape")).all().all()
    controls.to_csv(OUT / "shape_tests.csv", index=False)
    for level in [0, 20, 100, 120, 150, 180, 200, 220, 250, 255]:
        rgb = torch.full((1, 3, 512, 512), float(level), device="cuda", requires_grad=True)
        values, valid = features(rgb)
        assert torch.isfinite(values).all() and torch.isfinite(torch.autograd.grad(values.sum(), rgb)[0]).all()
        assert values[4:6].abs().max() == 0, (level, values)
        assert values[7:9].abs().max() < 1e-4
    assert fourier(np.ones((512, 512)))[1] == 0.0
    stripe = (-1.0) ** np.indices((512, 512))[1]
    assert np.isclose(fourier(stripe)[1], 1.0)
    assert len(NAMES) == len(set(NAMES)) == 71


def check_training_path():
    # Identity decoder for testing dispatch and the timestep gate without a model.
    class Decoder:
        config = SimpleNamespace(scaling_factor=1)
        dtype = torch.float32
        def decode(self, x):
            return SimpleNamespace(sample=x)
    scheduler = SimpleNamespace(config=SimpleNamespace(prediction_type="epsilon"),
                                alphas_cumprod=torch.full((1000,), 0.9))
    results = []
    for ds in ("ds1", "ds2"):
        profiles = json.loads((OUT / f"{ds}_profiles.json").read_text())
        table = pd.read_csv(OUT / f"{ds}_measurements.csv", dtype={"key": str})
        for key, group in table.groupby("key"):
            path = group.sample(1, random_state=81).path.item()
            rgb = load_batch([path]).float().cuda().requires_grad_()
            values, valid = features(rgb)
            for j, name in enumerate(ORDER):
                grad = torch.autograd.grad(values[j], rgb, retain_graph=True)[0]
                assert torch.isfinite(grad).all()
                results.append(dict(ds=ds, key=key, feature=name, valid=bool(valid[j]),
                                    gradient_norm=float(grad.norm())))
            pred = torch.zeros_like(rgb, requires_grad=True)
            noisy = (rgb.detach() / 127.5 - 1) * (0.9 ** 0.5)
            for t in [199, 200]:
                term = loss(Decoder(), scheduler, noisy, pred, torch.tensor([t], device="cuda"),
                            [caption(key)], profiles, 200, hinge=True, mode="B")
                if t == 200:
                    assert term.item() == 0 and not term.requires_grad
                else:
                    assert torch.isfinite(torch.autograd.grad(term, pred)[0]).all()
                    assert torch.isfinite(term)
    d = pd.DataFrame(results)
    d.to_csv(OUT / "image_gradients.csv", index=False)
    assert (d.groupby("feature").gradient_norm.max() > 0).all()
    print("Nonzero gradients by descriptor across 18 sampled fields")
    print(d.assign(nonzero=d.gradient_norm > 0).groupby("feature").nonzero.sum())


if __name__ == "__main__":
    check_controls()
    check_training_path()
    print("Passed controlled shapes, flat fields, spectral limits and gradient checks")
