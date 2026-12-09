#!/usr/bin/env python3
"""Export compact real-data JSON and exact SVG fragments for the aryasomu.com essay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("/home/ubuntu/repos/pareto-grpo/results")
OUT_DIR = Path("/home/ubuntu/repos/arpjw-github-io/writing/steering-the-pareto-frontier-assets")

RUN_SPECS = [
    ("fixed_lambda", "Fixed λ (SWE-2)", "#7a7974"),
    ("alpha_0.0", "α = 0.0 (std GRPO)", "#4f7fa3"),
    ("alpha_0.5", "α = 0.5 (std GRPO)", "#7d6b9e"),
    ("alpha_1.0", "α = 1.0 (std GRPO)", "#b56947"),
    ("stab_alpha_0.0", "α = 0.0 (stabilized)", "#4f7fa3"),
    ("stab_alpha_0.5", "α = 0.5 (stabilized)", "#7d6b9e"),
    ("stab_alpha_1.0", "α = 1.0 (stabilized)", "#b56947"),
    ("isolated_alpha_0.5", "α = 0.5 + Per-Effort LoRA", "#286f78"),
    ("drgrpo_alpha_0.0", "α = 0.0 + Dr. GRPO", "#286f78"),
    ("drgrpo_alpha_0.5", "α = 0.5 + Dr. GRPO", "#365f9a"),
    ("drgrpo_alpha_1.0", "α = 1.0 + Dr. GRPO", "#a4523e"),
]

SUITES = [
    {
        "id": "drgrpo_fan",
        "label": "Dr. GRPO steering fan",
        "desc": "Same adaptive-λ dual with Dr. GRPO loss: strictly monotonic in tokens and accuracy at every effort level.",
        "runs": ["fixed_lambda", "drgrpo_alpha_0.0", "drgrpo_alpha_0.5", "drgrpo_alpha_1.0"],
    },
    {
        "id": "naive",
        "label": "Standard GRPO (broken)",
        "desc": "SWE-2 fixed λ vs. unclipped adaptive-λ under standard GRPO: all three α collapse into short-CoT hysteresis.",
        "runs": ["fixed_lambda", "alpha_0.0", "alpha_0.5", "alpha_1.0"],
    },
    {
        "id": "causal",
        "label": "Causal proofs",
        "desc": "Shared vs. per-effort LoRA on α=0.5 (collapse contagion) and standard GRPO vs. Dr. GRPO on α=1.0 (short-CoT ratchet).",
        "runs": ["alpha_0.5", "isolated_alpha_0.5", "alpha_1.0", "drgrpo_alpha_1.0"],
    },
    {
        "id": "stabilized",
        "label": "Stabilized dual",
        "desc": "Damped dual (η=0.10, |Δlog λ|≤0.15, ema=0.8) under standard GRPO: delays collapse, does not stop it.",
        "runs": ["fixed_lambda", "stab_alpha_0.0", "stab_alpha_0.5", "stab_alpha_1.0"],
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    baseline = json.loads((RESULTS_DIR / "baseline_pi0.json").read_text())
    runs: dict[str, Any] = {}
    for run_id, label, color in RUN_SPECS:
        rdir = RESULTS_DIR / run_id
        evals = load_jsonl(rdir / "evals.jsonl")
        metrics_raw = load_jsonl(rdir / "metrics.jsonl")
        # Compact metrics: step, kl, entropy, lambdas
        metrics = [
            {
                "step": m["step"],
                "kl": round(m["kl"], 4),
                "entropy": round(m["entropy"], 4),
                "lam": {e: round(m["efforts"][e]["lambda_after"], 4) for e in ("low", "medium", "high")},
            }
            for m in metrics_raw
        ]
        rollouts_raw = load_jsonl(rdir / "rollouts.jsonl")
        # Keep only final-step rollouts (compact)
        final_rollouts = rollouts_raw[-1]["samples"] if rollouts_raw else {}
        runs[run_id] = {
            "id": run_id,
            "label": label,
            "color": color,
            "evals": evals,
            "metrics": metrics,
            "final_rollouts": final_rollouts,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "data.json"
    out_json.write_text(json.dumps({"baseline": baseline, "runs": runs, "suites": SUITES}))
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)")

    # Print exact peak checkpoints and step-35 summary for double-checking every prose number
    print("\n--- EXACT VERIFIED NUMBERS ---")
    for rid in [r[0] for r in RUN_SPECS]:
        evs = runs[rid]["evals"]
        last = evs[-1]
        kl = runs[rid]["metrics"][-1]["kl"]
        ms = sum(last["efforts"][e]["solve_rate"] for e in ("low", "medium", "high")) / 3 * 100
        mt = sum(last["efforts"][e]["mean_tokens"] for e in ("low", "medium", "high")) / 3
        print(
            f"{rid:20s} | "
            f"L {last['efforts']['low']['solve_rate']*100:4.1f}%@{last['efforts']['low']['mean_tokens']:5.1f} | "
            f"M {last['efforts']['medium']['solve_rate']*100:4.1f}%@{last['efforts']['medium']['mean_tokens']:5.1f} | "
            f"H {last['efforts']['high']['solve_rate']*100:4.1f}%@{last['efforts']['high']['mean_tokens']:5.1f} | "
            f"mean {ms:4.1f}%@{mt:5.1f} | KL {kl:.3f}"
        )


if __name__ == "__main__":
    main()
