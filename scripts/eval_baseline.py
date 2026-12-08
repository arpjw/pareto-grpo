#!/usr/bin/env python3
"""Evaluate base policy pi_0 across low/medium/high effort levels and save ParetoBaseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pareto_grpo.grpo import evaluate_policy, load_model_and_tokenizer, set_all_seeds
from pareto_grpo.pareto import EFFORT_LEVELS, ParetoBaseline
from pareto_grpo.tasks import load_gsm8k_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--eval-size", type=int, default=90)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--cost-scale", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/baseline_pi0.json")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    _, eval_problems = load_gsm8k_splits(eval_size=args.eval_size, seed=args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, attach_lora=False)

    ev = evaluate_policy(
        model,
        tokenizer,
        eval_problems,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    measurements = {
        e: (ev["efforts"][e]["solve_rate"], ev["efforts"][e]["mean_tokens"])
        for e in EFFORT_LEVELS
    }
    baseline = ParetoBaseline.from_measurements(
        model_name=args.model,
        eval_size=len(eval_problems),
        measurements=measurements,
        cost_scale=args.cost_scale,
    )
    out_path = Path(args.out)
    baseline.save(out_path)

    samples_path = out_path.with_name("baseline_pi0_samples.json")
    samples_path.write_text(json.dumps(ev, indent=2) + "\n")

    print(f"\nSaved base policy Pareto frontier to {out_path}:")
    for e in EFFORT_LEVELS:
        b = baseline.efforts[e]
        print(
            f"  {e:6s}: solve_rate={b.solve_rate:.3f}, "
            f"mean_tokens={b.mean_tokens:.1f}, init_lambda={b.init_lambda:.4f}"
        )


if __name__ == "__main__":
    main()
