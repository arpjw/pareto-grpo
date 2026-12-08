#!/usr/bin/env python3
"""Run the 4-condition seed-matched GRPO Pareto steering sweep on a single T4."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

CONDITIONS = [
    ("fixed_lambda", "fixed", 0.5),
    ("alpha_0.0", "adaptive", 0.0),
    ("alpha_0.5", "adaptive", 0.5),
    ("alpha_1.0", "adaptive", 1.0),
]


def main() -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t0 = time.time()
    for name, mode, alpha in CONDITIONS:
        print(f"\n================ STARTING {name} (mode={mode}, alpha={alpha}) ================", flush=True)
        cmd = [
            sys.executable,
            "scripts/run_experiment.py",
            "--baseline", "results/baseline_pi0.json",
            "--mode", mode,
            "--alpha", str(alpha),
            "--eta", "0.45",
            "--ema-decay", "0.6",
            "--steps", "35",
            "--eval-every", "7",
            "--prompts-per-effort", "2",
            "--group-size", "4",
            "--max-new-tokens", "384",
            "--lr", "4e-5",
            "--kl-coef", "0.04",
            "--micro-batch-size", "4",
            "--seed", "42",
            "--run-name", name,
            "--output-dir", "results",
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            raise SystemExit(f"Run {name} failed with exit code {res.returncode}")
        print(f"================ FINISHED {name} (total elapsed {(time.time()-t0)/60:.1f} min) ================", flush=True)

    print(f"\nALL 4 RUNS COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
