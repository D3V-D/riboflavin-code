"""Opt-in single Model B job. Without --execute, only validate configuration."""
import argparse
import json
import math
import os
import sys

from run_all_24_loras import caption, training_command
from standard_methods.guidance import ROOT, VERSION, ORDER, loss, match_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ds1", "ds2"])
    parser.add_argument("key")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    ds = args.dataset
    path = ROOT / "results" / f"{ds}_profiles.json"
    profiles = json.loads(path.read_text())
    if args.key not in profiles or len(profiles) != (12 if ds == "ds1" else 6):
        parser.error("Unknown cohort or incomplete calibration")
    for key, profile in profiles.items():
        if (profile.get("version") != VERSION or set(profile) != set(ORDER) | {"version"}
                or match_key(caption(key), profiles) != key):
            raise ValueError(f"Invalid calibration for {key}")
        for name in ORDER:
            p = profile[name]
            if not (math.isfinite(p["mean"]) and 1e-5 <= p["std"] < math.inf and p["count"] >= 2):
                raise ValueError((key, name))
    out = ROOT / "adapters" / VERSION / ds / args.key / str(args.seed)
    cmd = training_command(ds + "_constrained", args.key, out, balanced=True)
    cmd[cmd.index("--baselines_path") + 1] = str(path)
    cmd[cmd.index("--seed") + 1] = str(args.seed)
    cmd.extend(["--noise_offset", "0.05"])
    # Reuse the pilot's optimizer and gradient guard without changing its source.
    pilot = ROOT.parent / "eval_results_diagnostics" / "harmonized_pilot"
    sys.path.insert(0, str(pilot))
    import trainer
    trainer.structural_loss = loss
    os.environ["HARMONIZED_MODE"] = "B"
    sys.argv = [trainer.__file__, *cmd[3:]]
    config = trainer.parse_args()
    if not (config.balanced_v2 and config.baselines_path == path and config.seed == args.seed
            and config.structural_loss_max_timestep == 200 and config.noise_offset == 0.05
            and config.cohort_key == args.key and config.max_train_steps == 1500):
        raise ValueError("Unexpected trainer configuration")
    print(VERSION, ds, args.key, args.seed, "validated", len(profiles), "profiles", flush=True)
    if args.execute:
        out.mkdir(parents=True, exist_ok=False)
        trainer.main()


if __name__ == "__main__":
    main()
