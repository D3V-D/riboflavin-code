"""Run one subprocess per cohort. Smoke outputs never enter the full run."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = os.environ.get(
    "SD15_BASE",
    "/root/sd15"
    if Path("/root/sd15").exists()
    else "stable-diffusion-v1-5/stable-diffusion-v1-5",
)
MODELS = Path("jcim_models")


def caption(key):
    conc, _, tag = key.partition("_type_")
    detail = f", type_{tag} morphology" if tag else ""
    return f"a microscopic photo of a ribo_crystal crystallization, concentration {conc}{detail}, high resolution"


def cohort_dataset(manifest, key):
    from datasets import Dataset

    with open(manifest) as f:
        paths = [r["path"] for r in csv.DictReader(f) if r["key"] == key]
    if not paths:
        raise ValueError(key)
    return Dataset.from_dict(
        dict(
            image=paths * 8,
            text=[caption(key)] * (8 * len(paths)),
            transform=[i for i in range(8) for _ in paths],
        )
    )


def jobs():
    for group in ("ds2_unconstrained", "ds2_constrained", "ds1_constrained"):
        ds = group[:3]
        profiles = json.loads(Path(f"concentration_baselines_{ds}.json").read_text())
        expected = {
            f"{c}{suffix}"
            for c in (1, 6.25, 12.5, 25, 50, 100)
            for suffix in (["_type_0", "_type_1"] if ds == "ds1" else [""])
        }
        if set(profiles) != expected:
            raise ValueError(f"Unexpected {ds} profiles: {list(profiles)}")
        for key in profiles:
            yield group, key


def training_command(group, key, out, *, smoke=False, balanced=False):
    ds = group[:3]
    cmd = [
        sys.executable,
        "-u",
        "train_text_to_image_lora.py",
        "--pretrained_model_name_or_path",
        BASE,
        "--train_data_dir",
        f"cohorts_{ds}.csv",
        "--cohort_key",
        key,
        "--baselines_path",
        f"concentration_baselines_{ds}.json",
        "--structural_loss_weight",
        "0.0" if group == "ds2_unconstrained" else ("0.05" if balanced else "0.15"),
        "--structural_loss_max_timestep",
        "200" if balanced else "500",
        "--output_dir",
        str(out),
        "--resolution",
        "512",
        "--center_crop",
        "--image_interpolation_mode",
        "bicubic",
        "--train_batch_size",
        "1",
        "--rank",
        "64",
        "--learning_rate",
        "5e-5",
        "--lr_scheduler",
        "constant",
        "--lr_warmup_steps",
        "0",
        "--seed",
        "42",
        "--max_train_steps",
        "20" if smoke else "1500",
        "--checkpointing_steps",
        "2000",
        "--gradient_checkpointing",
        "--use_8bit_adam",
        "--mixed_precision",
        "bf16",
        "--report_to",
        "none",
    ]
    if balanced:
        cmd.append("--balanced_v2")
    if smoke or balanced:
        cmd.append("--audit_steps")
    return cmd


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    lock = (MODELS / "train.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = list(jobs())
    if args.smoke:
        queue = [("ds2_constrained", "6.25")]
    for group, key in queue:
        out = MODELS / ("smoke" if args.smoke else group) / key
        if out.exists() and not args.smoke:
            raise FileExistsError(f"Refusing to overwrite {out}")
        cmd = training_command(group, key, out, smoke=args.smoke)
        print(group, key, flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
