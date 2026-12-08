#!/usr/bin/env python3
"""Run the 5-condition overnight mechanistic ablation sweep on a single T4."""

from __future__ import annotations

import os
import subprocess
import sys
import time

ABLATIONS: list[tuple[str, list[str]]] = [
    (
        "isolated_alpha_0.5",
        [
            "--mode", "adaptive",
            "--alpha", "0.5",
            "--eta", "0.45",
            "--ema-decay", "0.6",
            "--max-lambda", "5.0",
            "--per-effort-lora",
        ],
    ),
    (
        "drgrpo_alpha_1.0",
        [
            "--mode", "adaptive",
            "--alpha", "1.0",
            "--eta", "0.45",
            "--ema-decay", "0.6",
            "--max-lambda", "5.0",
            "--dr-grpo",
        ],
    ),
    (
        "stab_alpha_0.0",
        [
            "--mode", "adaptive",
            "--alpha", "0.0",
            "--eta", "0.10",
            "--ema-decay", "0.8",
            "--max-lambda", "1.0",
            "--max-delta-log-lambda", "0.15",
        ],
    ),
    (
        "stab_alpha_0.5",
        [
            "--mode", "adaptive",
            "--alpha", "0.5",
            "--eta", "0.10",
            "--ema-decay", "0.8",
            "--max-lambda", "1.0",
            "--max-delta-log-lambda", "0.15",
        ],
    ),
    (
        "stab_alpha_1.0",
        [
            "--mode", "adaptive",
            "--alpha", "1.0",
            "--eta", "0.10",
            "--ema-decay", "0.8",
            "--max-lambda", "1.0",
            "--max-delta-log-lambda", "0.15",
        ],
    ),
]


def main() -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t0 = time.time()
    for name, extra_args in ABLATIONS:
        print(f"\n================ STARTING {name} ================", flush=True)
        cmd = [
            sys.executable,
            "scripts/run_experiment.py",
            "--baseline", "results/baseline_pi0.json",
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
            *extra_args,
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            raise SystemExit(f"Run {name} failed with exit code {res.returncode}")
        print(f"================ FINISHED {name} (total elapsed {(time.time()-t0)/60:.1f} min) ================", flush=True)

    print(f"\nALL 5 ABLATION RUNS COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
