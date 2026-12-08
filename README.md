# pareto-grpo

Testing **adaptive-\(\lambda\) Pareto frontier steering** ([Lakkapragada, 2026](https://anishlk.com/swe-2-extended/), extending Cognition's SWE-2 slope-matched reward) on a **real 0.5B LLM (`Qwen/Qwen2.5-0.5B-Instruct`)** with LoRA GRPO on a single 16 GB NVIDIA T4.

## Setup

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (FP16 + LoRA `r=16`, reference log-probs via `disable_adapter()`)
- **Task:** GSM8K with 1-shot multi-effort conditioning (`low`, `medium`, `high`), held-out eval `N = 60`
- **Reward:** `R(S, C; e) = S - lambda^(e) * (tokens / 100)`
- **Conditions (seed-matched, 35 GRPO steps, 24 rollouts/step, `eta=0.45`, `ema_decay=0.6`, `kl_coef=0.04`):**
  - `fixed_lambda`: SWE-2 style fixed Pareto tangent slopes fit to base policy `pi_0`
  - `alpha_0.0`, `alpha_0.5`, `alpha_1.0`: mirror-descent dual updates on `log(lambda^(e))`

## Key Results (Held-Out GSM8K, N = 60)

| Condition | Low (step 35) | Medium (step 35) | High (step 35) | End KL |
| --- | --- | --- | --- | --- |
| Base `pi_0` | 23.3% @ 106.1 tok | 33.3% @ 244.8 tok | 45.0% @ 286.3 tok | 0.000 |
| `fixed_lambda` | 25.0% @ 60.4 tok | 31.7% @ 84.1 tok | **48.3% @ 147.7 tok** | 0.044 |
| `alpha_0.0` | 5.0% @ 22.5 tok | 10.0% @ 44.2 tok | 18.3% @ 53.8 tok | 0.399 |
| `alpha_0.5` | 5.0% @ 28.1 tok | 16.7% @ 49.8 tok | 16.7% @ 59.1 tok | 0.234 |
| `alpha_1.0` | 8.3% @ 29.9 tok | 31.7% @ 73.1 tok | 35.0% @ 118.5 tok | 0.161 |

Peak intermediate checkpoints:
- `fixed_lambda` step 21: `medium` hit **45.0% @ 107.2 tok** (+11.7 pts accuracy, 2.3x fewer tokens than `pi_0`).
- `alpha_1.0` step 7: `high` hit **51.7% @ 234.2 tok** (+6.7 pts accuracy, 18% fewer tokens than `pi_0`).

## Three Real-LLM Failure Modes Not Present in the 5-Parameter Toy Model

1. **Small-baseline relative-gain amplification (`u_hat` overshoot):** Because `s_{0,low} = 0.233`, modest batch solve gains produce `u_hat > +1.0`, slamming `lambda_low` to the `5.0` ceiling (~29x initial slope) in `alpha_0.0` and `alpha_0.5`.
2. **Cross-effort LoRA coupling ("collapse contagion"):** Unlike the toy model's independent per-effort cost parameters `u_e`, shared LoRA weights propagate `low`'s brevity penalty into `medium` and `high`—in `alpha_0.5`, `medium` and `high` collapsed to 50–59 tokens (`16.7%` solve) even while their own `lambda` stayed tiny (`0.018` / `0.003`).
3. **CoT collapse hysteresis:** Once chain-of-thought collapses, slashing `lambda` back toward `0` (as `alpha_1.0` did: `0.003 / 0.000 / 0.000` by step 35) does not restore reasoning length or accuracy.

## Reproduce

```bash
uv sync
.venv/bin/python scripts/eval_baseline.py --eval-size 60 --batch-size 30 --max-new-tokens 384
.venv/bin/python scripts/run_sweep.py
.venv/bin/python scripts/build_report.py --results-dir results --out results/pareto_grpo_report.html
```

Open `results/pareto_grpo_report.html` in any browser for the interactive Pareto playback chart, relative steering trajectories, dual/KL/entropy diagnostics, and side-by-side rollout inspector.
