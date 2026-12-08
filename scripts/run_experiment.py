#!/usr/bin/env python3
"""Run one seed-matched GRPO Pareto steering experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from pareto_grpo.grpo import GRPOConfig, run_grpo_training
from pareto_grpo.pareto import ParetoBaseline
from pareto_grpo.tasks import load_gsm8k_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="results/baseline_pi0.json")
    parser.add_argument("--mode", choices=["fixed", "adaptive"], required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--eta", type=float, default=0.25)
    parser.add_argument("--ema-decay", type=float, default=0.5)
    parser.add_argument("--max-lambda", type=float, default=5.0)
    parser.add_argument("--max-delta-log-lambda", type=float, default=None)
    parser.add_argument("--per-effort-lora", action="store_true")
    parser.add_argument("--dr-grpo", action="store_true")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--prompts-per-effort", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--micro-batch-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    baseline = ParetoBaseline.load(Path(args.baseline))
    train_problems, eval_problems = load_gsm8k_splits(
        eval_size=baseline.eval_size,
        seed=args.seed,
    )

    cfg = GRPOConfig(
        model_name=baseline.model_name,
        mode=args.mode,
        alpha=args.alpha,
        eta=args.eta,
        ema_decay=args.ema_decay,
        max_lambda=args.max_lambda,
        max_delta_log_lambda=args.max_delta_log_lambda,
        per_effort_lora=args.per_effort_lora,
        dr_grpo=args.dr_grpo,
        cost_scale=baseline.cost_scale,
        num_steps=args.steps,
        eval_every=args.eval_every,
        prompts_per_effort_per_step=args.prompts_per_effort,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        kl_coef=args.kl_coef,
        micro_batch_size=args.micro_batch_size,
        eval_size=baseline.eval_size,
        seed=args.seed,
        run_name=args.run_name,
        output_dir=args.output_dir,
    )
    run_dir = run_grpo_training(cfg, baseline, train_problems, eval_problems)
    print(f"\nCompleted run '{args.run_name}' -> {run_dir}")


if __name__ == "__main__":
    main()
