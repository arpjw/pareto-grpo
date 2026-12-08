# pareto-grpo

Testing **adaptive-λ Pareto frontier steering** ([Lakkapragada, 2026](https://anishlk.com/swe-2-extended/), extending Cognition's SWE-2 slope-matched reward) on a **real 0.5B LLM (`Qwen/Qwen2.5-0.5B-Instruct`)** with LoRA GRPO on a single 16 GB NVIDIA T4.

## Setup

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (FP16 + LoRA `r=16`, reference log-probs via `disable_adapter()`)
- **Task:** GSM8K with 1-shot multi-effort conditioning (`low`, `medium`, `high`), held-out eval `N = 60`
- **Reward:** `R(S, C; e) = S - lambda^(e) * (tokens / 100)`
- **All 9 runs:** seed-matched (`seed=42`), 35 GRPO steps, 24 rollouts/step, `lr=4e-5`, `kl_coef=0.04`, identical problem order.

## Complete Results (Held-Out GSM8K, N = 60, Step 35)

| Suite / Condition | Low (step 35) | Medium (step 35) | High (step 35) | End KL |
| --- | --- | --- | --- | --- |
| Base `pi_0` | 23.3% @ 106.1 tok | 33.3% @ 244.8 tok | 45.0% @ 286.3 tok | 0.000 |
| `fixed_lambda` (SWE-2) | 25.0% @ 60.4 tok | 31.7% @ 84.1 tok | **48.3% @ 147.7 tok** | 0.044 |
| `alpha_0.0` (naive, std GRPO) | 5.0% @ 22.5 tok | 10.0% @ 44.2 tok | 18.3% @ 53.8 tok | 0.399 |
| `alpha_0.5` (naive, std GRPO) | 5.0% @ 28.1 tok | 16.7% @ 49.8 tok | 16.7% @ 59.1 tok | 0.234 |
| `alpha_1.0` (naive, std GRPO) | 8.3% @ 29.9 tok | 31.7% @ 73.1 tok | 35.0% @ 118.5 tok | 0.161 |
| `stab_alpha_0.0` (damped dual, std GRPO) | 10.0% @ 28.4 tok | 30.0% @ 70.4 tok | 38.3% @ 152.8 tok | 0.204 |
| `stab_alpha_0.5` (damped dual, std GRPO) | 21.7% @ 61.9 tok | 23.3% @ 68.4 tok | 36.7% @ 90.5 tok | 0.147 |
| `stab_alpha_1.0` (damped dual, std GRPO) | 6.7% @ 35.1 tok | 15.0% @ 50.8 tok | 18.3% @ 61.5 tok | 0.180 |
| **`isolated_alpha_0.5` (Per-effort LoRA)** | **23.3% @ 49.4 tok** | **28.3% @ 73.2 tok** | **40.0% @ 178.2 tok** | 0.119 |
| **`drgrpo_alpha_1.0` (Dr. GRPO)** | **38.3% @ 109.8 tok** | **46.7% @ 251.5 tok** | **55.0% @ 269.4 tok** | **0.006** |

## Key Scientific Findings

1. **Standard GRPO's `1/L` length normalization creates a short-CoT ratchet that breaks adaptive-λ steering.**
   Under standard GRPO, even `alpha_1.0` (and damped `stab_alpha_1.0`) collapsed to 30–118 tokens despite the dual controller dropping `lambda -> 0.000`. Switching to **Dr. GRPO** (`drgrpo_alpha_1.0`: unnormalized advantages + constant `max_new_tokens` denominator) with the **exact same aggressive dual** completely eliminated collapse and delivered textbook `alpha=1.0` Pareto steering: **+15.0 / +13.4 / +10.0 pts** accuracy gains (`38.3% / 46.7% / 55.0%`) while staying within ±6% of base token cost (`KL = 0.006`).
2. **Shared LoRA weights cause cross-effort "collapse contagion".**
   In naive `alpha_0.5`, `lambda_low` spiked to `5.0` (amplified by small `s_{0,low} = 0.233`), dragging `medium` and `high` down to `16.7% @ 50–59 tok` even while their own `lambda` stayed tiny (`0.018` / `0.003`). Giving each effort its own LoRA adapter (`isolated_alpha_0.5`, exact same aggressive dual) kept `high` at **40.0% @ 178.2 tok** (+23.3 pts over shared) and `low` at **23.3% @ 49.4 tok** (exact base solve rate at 2.1x fewer tokens).
3. **Damping the dual alone is not enough.**
   `stab_alpha_0.0` and `stab_alpha_0.5` improved 2–3x over naive adaptive-λ, but still drifted into late-stage compression under standard GRPO, showing the root cause is the interaction between length-normalized GRPO and the dual controller.

## Reproduce

```bash
uv sync
.venv/bin/python scripts/eval_baseline.py --eval-size 60 --batch-size 30 --max-new-tokens 384
.venv/bin/python scripts/run_sweep.py
.venv/bin/python scripts/run_ablations.py
.venv/bin/python scripts/build_report.py --results-dir results --out results/pareto_grpo_report.html
```

Open `results/pareto_grpo_report.html` in any browser for the interactive Pareto playback chart (with suite switcher tabs), relative steering trajectories, dual/KL/entropy diagnostics, and side-by-side rollout inspector.
