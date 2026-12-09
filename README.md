# pareto-grpo

Testing **adaptive-λ Pareto frontier steering** ([Lakkapragada, 2026](https://anishlk.com/swe-2-extended/), extending Cognition's SWE-2 slope-matched reward) on a **real 0.5B LLM (`Qwen/Qwen2.5-0.5B-Instruct`)** with LoRA GRPO on a single 16 GB NVIDIA T4.

**Interactive essay & full writeup:** [aryasomu.com/writing/steering-the-pareto-frontier](https://aryasomu.com/writing/steering-the-pareto-frontier)

![Standard GRPO vs Dr. GRPO steering fan](assets/fig1_std_vs_drgrpo.png)

![Causal mechanism proofs](assets/fig2_causal_proofs.png)

## Setup

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (FP16 + LoRA `r=16`, reference log-probs via `disable_adapter()`)
- **Task:** GSM8K with 1-shot multi-effort conditioning (`low`, `medium`, `high`), held-out eval `N = 60`
- **Reward:** `R(S, C; e) = S - lambda^(e) * (tokens / 100)`
- **All 11 runs:** seed-matched (`seed=42`), 35 GRPO steps, 24 rollouts/step, `lr=4e-5`, `kl_coef=0.04`, identical problem order.

## Complete Results (Held-Out GSM8K, N = 60, Step 35)

| Suite / Condition | Low (step 35) | Medium (step 35) | High (step 35) | Mean Solve | Mean Tokens | End KL |
| --- | --- | --- | --- | --- | --- | --- |
| Base `pi_0` | 23.3% @ 106.1 | 33.3% @ 244.8 | 45.0% @ 286.3 | 33.9% | 212.4 | 0.000 |
| `fixed_lambda` (SWE-2) | 25.0% @ 60.4 | 31.7% @ 84.1 | **48.3% @ 147.7** | 35.0% | 97.4 | 0.044 |
| `alpha_0.0` (std GRPO) | 5.0% @ 22.5 | 10.0% @ 44.2 | 18.3% @ 53.8 | 11.1% | 40.2 | 0.399 |
| `alpha_0.5` (std GRPO) | 5.0% @ 28.1 | 16.7% @ 49.8 | 16.7% @ 59.1 | 12.8% | 45.7 | 0.234 |
| `alpha_1.0` (std GRPO) | 8.3% @ 29.9 | 31.7% @ 73.1 | 35.0% @ 118.5 | 25.0% | 73.8 | 0.161 |
| `stab_alpha_0.0` (damped dual) | 10.0% @ 28.4 | 30.0% @ 70.4 | 38.3% @ 152.8 | 26.1% | 83.9 | 0.204 |
| `stab_alpha_0.5` (damped dual) | 21.7% @ 61.9 | 23.3% @ 68.4 | 36.7% @ 90.5 | 27.2% | 73.6 | 0.147 |
| `stab_alpha_1.0` (damped dual) | 6.7% @ 35.1 | 15.0% @ 50.8 | 18.3% @ 61.5 | 13.3% | 49.1 | 0.180 |
| **`isolated_alpha_0.5` (Per-effort LoRA)** | **23.3% @ 49.4** | **28.3% @ 73.2** | **40.0% @ 178.2** | 30.6% | 100.3 | 0.119 |
| **`drgrpo_alpha_0.0` (Dr. GRPO, cost)** | **18.3% @ 51.5** | **25.0% @ 76.3** | **43.3% @ 181.7** | **28.9%** | **103.2 (-51.4%)** | **0.042** |
| **`drgrpo_alpha_0.5` (Dr. GRPO, balanced)** | **21.7% @ 67.2** | **43.3% @ 156.2** | **45.0% @ 249.3** | **36.7%** | **157.6 (-25.8%)** | **0.010** |
| **`drgrpo_alpha_1.0` (Dr. GRPO, accuracy)** | **38.3% @ 109.8** | **46.7% @ 251.5** | **55.0% @ 269.4** | **46.7%** | **210.2 (-1.0%)** | **0.006** |

## Key Scientific Findings

1. **Standard GRPO breaks adaptive-λ steering; Dr. GRPO restores a textbook monotonic steering fan.**
   Under standard GRPO, all three `alpha in {0.0, 0.5, 1.0}` collapsed into short-CoT hysteresis (mean 40–74 tok, 11–25% solve, `KL = 0.16–0.40`). Switching to **Dr. GRPO** (unnormalized advantages + constant `max_new_tokens` denominator) with the **exact same aggressive dual** produced strictly monotonic steering in **both** token cost and accuracy at **every single effort level**:
   - `alpha = 0.0`: **-51.4% tokens** (`103.2` tok), `28.9%` mean solve (`high`: `43.3% @ 181.7`)
   - `alpha = 0.5`: **-25.8% tokens** (`157.6` tok), `36.7%` mean solve (+2.8 pts over base)
   - `alpha = 1.0`: **-1.0% tokens** (`210.2` tok), **`46.7%` mean solve** (**+12.8 pts over base**, `KL = 0.006`)
2. **Shared LoRA weights cause cross-effort "collapse contagion".**
   In naive `alpha_0.5`, `lambda_low` spiked to `5.0` (amplified by small `s_{0,low} = 0.233`), dragging `medium` and `high` down to `16.7% @ 50–59 tok` even while their own `lambda` stayed tiny (`0.018` / `0.003`). Giving each effort its own LoRA adapter (`isolated_alpha_0.5`) kept `high` at **40.0% @ 178.2 tok** (+23.3 pts over shared) and `low` at **23.3% @ 49.4 tok** (2.1x fewer tokens at base accuracy).
3. **Damping the dual alone is not enough.**
   `stab_alpha_0.0` and `stab_alpha_0.5` improved 2–3x over naive adaptive-λ, but even `stab_alpha_1.0` collapsed under standard GRPO's `1/L` length normalization.

## Reproduce

```bash
uv sync
.venv/bin/python scripts/eval_baseline.py --eval-size 60 --batch-size 30 --max-new-tokens 384
.venv/bin/python scripts/run_sweep.py
.venv/bin/python scripts/run_ablations.py
.venv/bin/python scripts/run_drgrpo_fan.py
.venv/bin/python scripts/build_report.py --results-dir results --out results/pareto_grpo_report.html
```

Open `results/pareto_grpo_report.html` in any browser for the interactive Pareto playback chart (with suite switcher tabs), relative steering trajectories, dual/KL/entropy diagnostics, and side-by-side rollout inspector.
