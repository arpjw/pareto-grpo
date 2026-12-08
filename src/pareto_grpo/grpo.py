"""Self-contained LoRA GRPO trainer with adaptive-lambda Pareto steering.

Designed to run cleanly and fast on a single 16 GB NVIDIA T4:
- FP16 base weights + LoRA adapters (zero extra VRAM for reference model via disable_adapter())
- Left-padded batched generation with KV cache enabled
- Exact per-token log-prob and KL computation with gradient checkpointing
- Rich RL-science telemetry: solve rate, token count, lambda^(e), u_hat, v_hat,
  zero-variance group fraction, truncation rate, format compliance, entropy, KL, grad norm.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .pareto import (
    EFFORT_LEVELS,
    AdaptiveLambdaController,
    EffortLevel,
    ParetoBaseline,
    compute_reward,
)
from .tasks import MathProblem, format_prompt, verify_completion


@dataclass
class GRPOConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    mode: Literal["fixed", "adaptive"] = "adaptive"
    alpha: float = 0.5
    eta: float = 0.25
    ema_decay: float = 0.5
    max_lambda: float = 5.0
    max_delta_log_lambda: float | None = None
    cost_scale: float = 100.0

    # Training schedule
    num_steps: int = 80
    prompts_per_effort_per_step: int = 2  # 2 * 3 efforts = 6 prompts/step
    group_size: int = 6                   # 6 * 6 = 36 completions/step
    max_new_tokens: int = 384
    temperature: float = 0.8
    top_p: float = 0.95

    # Optimization
    lr: float = 2e-5
    weight_decay: float = 0.01
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    max_grad_norm: float = 1.0
    normalize_advantages: bool = True  # False -> Dr. GRPO style (R_i - mean)
    dr_grpo: bool = False              # Unnormalized advantages + constant length denom
    per_effort_lora: bool = False      # Separate LoRA adapter per effort level
    micro_batch_size: int = 6

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0

    # Eval & logging
    eval_every: int = 20
    eval_batch_size: int = 24
    eval_size: int = 90
    seed: int = 42
    run_name: str = "run"
    output_dir: str = "results"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    model_name: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    attach_lora: bool = True,
    per_effort_lora: bool = False,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="cuda" if use_cuda else None,
    )
    if attach_lora:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        if per_effort_lora:
            model = get_peft_model(model, lora_cfg, adapter_name=EFFORT_LEVELS[0])
            for e in EFFORT_LEVELS[1:]:
                model.add_adapter(e, lora_cfg)
            model.set_adapter(EFFORT_LEVELS[0])
        else:
            model = get_peft_model(model, lora_cfg)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, tokenizer


@torch.no_grad()
def generate_completions(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 384,
    temperature: float = 0.8,
    top_p: float = 0.95,
    do_sample: bool = True,
    batch_size: int = 24,
) -> list[dict[str, Any]]:
    """Batched generation returning exact completion token IDs, lengths, and text."""
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    outputs_all: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
        ).to(device)
        prompt_padded_len = enc["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        seq = model.generate(**enc, **gen_kwargs)

        for i in range(len(batch_prompts)):
            # Strip left-padding from prompt so we store exact unpadded prompt_ids
            attn_i = enc["attention_mask"][i]
            prompt_ids = enc["input_ids"][i][attn_i.bool()].tolist()
            comp_raw = seq[i, prompt_padded_len:].tolist()

            # Trim at first eos_id (inclusive) or pad_id
            comp_ids: list[int] = []
            hit_eos = False
            for tid in comp_raw:
                if tid == pad_id and tid != eos_id:
                    break
                comp_ids.append(tid)
                if tid == eos_id:
                    hit_eos = True
                    break

            if not comp_ids:
                comp_ids = [eos_id]
                hit_eos = True

            text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            truncated = (not hit_eos) and (len(comp_ids) >= max_new_tokens)
            outputs_all.append(
                {
                    "prompt_ids": prompt_ids,
                    "completion_ids": comp_ids,
                    "num_tokens": len(comp_ids),
                    "truncated": truncated,
                    "text": text,
                }
            )
    return outputs_all


def evaluate_policy(
    model: Any,
    tokenizer: Any,
    eval_problems: list[MathProblem],
    max_new_tokens: int = 384,
    batch_size: int = 24,
    efforts: tuple[EffortLevel, ...] = EFFORT_LEVELS,
    per_effort_lora: bool = False,
) -> dict[str, Any]:
    """Deterministic greedy evaluation across all effort levels on fixed eval set."""
    per_effort: dict[str, Any] = {}
    sample_rollouts: dict[str, list[dict[str, Any]]] = {}

    for effort in efforts:
        if per_effort_lora:
            model.set_adapter(effort)
        prompts = [format_prompt(tokenizer, p.question, effort) for p in eval_problems]
        gens = generate_completions(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            batch_size=batch_size,
        )
        corrects = []
        tokens = []
        truncs = []
        strict_fmts = []
        samples = []
        for idx, (prob, g) in enumerate(zip(eval_problems, gens)):
            ver = verify_completion(g["text"], prob.gold_answer)
            corrects.append(1.0 if ver.correct else 0.0)
            tokens.append(g["num_tokens"])
            truncs.append(1.0 if g["truncated"] else 0.0)
            strict_fmts.append(1.0 if ver.strict_format else 0.0)
            if idx < 6:
                samples.append(
                    {
                        "problem_id": prob.problem_id,
                        "question": prob.question,
                        "gold": prob.gold_answer,
                        "extracted": ver.extracted,
                        "correct": ver.correct,
                        "strict_format": ver.strict_format,
                        "num_tokens": g["num_tokens"],
                        "truncated": g["truncated"],
                        "completion": g["text"],
                    }
                )
        per_effort[effort] = {
            "solve_rate": float(np.mean(corrects)),
            "mean_tokens": float(np.mean(tokens)),
            "median_tokens": float(np.median(tokens)),
            "truncation_rate": float(np.mean(truncs)),
            "strict_format_rate": float(np.mean(strict_fmts)),
            "n": len(eval_problems),
        }
        sample_rollouts[effort] = samples

    return {"efforts": per_effort, "samples": sample_rollouts}


def _compute_token_logprobs_and_entropy(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    need_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-token log-probabilities only on completion positions (low VRAM for large vocab)."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    # Shift: logits[:, :-1] predicts input_ids[:, 1:]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = completion_mask[:, 1:]

    # Select only active completion positions so log_softmax never materializes
    # [B, full_seq_len, 151936] in fp32.
    active = shift_mask > 0.5
    token_lp = torch.zeros_like(shift_mask, dtype=torch.float32)
    entropy: torch.Tensor | None = None

    if active.any():
        active_logits = shift_logits[active].float()  # [N_active, V]
        active_labels = shift_labels[active]          # [N_active]
        # Exact log_softmax via cross_entropy (fused, memory-efficient)
        active_lp = -F.cross_entropy(active_logits, active_labels, reduction="none")
        token_lp[active] = active_lp

        if need_entropy:
            with torch.no_grad():
                # Chunked entropy so we never allocate [N_active, V] * 2 at once
                ent_sum = 0.0
                n_act = active_logits.shape[0]
                chunk = 128
                for s in range(0, n_act, chunk):
                    lg = active_logits[s : s + chunk]
                    lp = F.log_softmax(lg, dim=-1)
                    ent_sum += float(-(lp.exp() * lp).sum().item())
                entropy = torch.tensor(ent_sum / max(n_act, 1), device=input_ids.device)
    elif need_entropy:
        entropy = torch.tensor(0.0, device=input_ids.device)

    return token_lp, entropy


def _collate_rollouts(
    rollouts: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad prompt+completion sequences and return (input_ids, attn_mask, comp_mask)."""
    seqs = [r["prompt_ids"] + r["completion_ids"] for r in rollouts]
    prompt_lens = [len(r["prompt_ids"]) for r in rollouts]
    max_len = max(len(s) for s in seqs)

    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)

    for i, (s, plen) in enumerate(zip(seqs, prompt_lens)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        comp_mask[i, plen:L] = 1.0

    return input_ids, attn_mask, comp_mask


def run_grpo_training(
    cfg: GRPOConfig,
    baseline: ParetoBaseline,
    train_problems: list[MathProblem],
    eval_problems: list[MathProblem],
) -> Path:
    """Run one complete GRPO experiment and write all logs & eval snapshots."""
    set_all_seeds(cfg.seed)
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")

    model, tokenizer = load_model_and_tokenizer(
        cfg.model_name,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        attach_lora=True,
        per_effort_lora=cfg.per_effort_lora,
    )
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    controller = AdaptiveLambdaController(
        baseline=baseline,
        mode=cfg.mode,
        alpha=cfg.alpha,
        eta=cfg.eta,
        ema_decay=cfg.ema_decay,
        max_lambda=cfg.max_lambda,
        max_delta_log_lambda=cfg.max_delta_log_lambda,
    )

    if cfg.per_effort_lora:
        trainable_params = [
            p for n, p in model.named_parameters() if "lora_" in n
        ]
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    metrics_path = run_dir / "metrics.jsonl"
    evals_path = run_dir / "evals.jsonl"
    rollouts_path = run_dir / "rollouts.jsonl"

    # Write step-0 eval from baseline so all trajectories start from the exact same pi_0
    step0_eval = {
        "step": 0,
        "elapsed_sec": 0.0,
        "lambdas": controller.current_lambdas(),
        "efforts": {
            e: {
                "solve_rate": baseline.efforts[e].solve_rate,
                "mean_tokens": baseline.efforts[e].mean_tokens,
            }
            for e in EFFORT_LEVELS
        },
    }
    with evals_path.open("w") as f:
        f.write(json.dumps(step0_eval) + "\n")

    t_start = time.time()
    prob_cursor = 0
    total_train = len(train_problems)

    for step in range(1, cfg.num_steps + 1):
        step_t0 = time.time()

        # 1. Build multi-effort prompt batch (same problems across conditions for same seed!)
        batch_specs: list[tuple[MathProblem, EffortLevel]] = []
        for effort in EFFORT_LEVELS:
            for _ in range(cfg.prompts_per_effort_per_step):
                prob = train_problems[prob_cursor % total_train]
                prob_cursor += 1
                batch_specs.append((prob, effort))

        expanded_prompts: list[str] = []
        expanded_meta: list[tuple[int, MathProblem, EffortLevel]] = []
        for g_idx, (prob, effort) in enumerate(batch_specs):
            prompt_str = format_prompt(tokenizer, prob.question, effort)
            for _ in range(cfg.group_size):
                expanded_prompts.append(prompt_str)
                expanded_meta.append((g_idx, prob, effort))

        # 2. Sample G rollouts per prompt
        if cfg.per_effort_lora:
            gens = []
            # batch_specs is grouped sequentially by effort in EFFORT_LEVELS
            per_eff_count = cfg.prompts_per_effort_per_step * cfg.group_size
            for e_idx, effort in enumerate(EFFORT_LEVELS):
                model.set_adapter(effort)
                s_i = e_idx * per_eff_count
                e_i = s_i + per_eff_count
                gens.extend(
                    generate_completions(
                        model,
                        tokenizer,
                        expanded_prompts[s_i:e_i],
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        do_sample=True,
                        batch_size=min(36, per_eff_count),
                    )
                )
        else:
            gens = generate_completions(
                model,
                tokenizer,
                expanded_prompts,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                do_sample=True,
                batch_size=min(36, len(expanded_prompts)),
            )

        # 3. Verify & compute rewards + group-relative advantages
        rollouts: list[dict[str, Any]] = []
        effort_corrects: dict[EffortLevel, list[float]] = {e: [] for e in EFFORT_LEVELS}
        effort_tokens: dict[EffortLevel, list[int]] = {e: [] for e in EFFORT_LEVELS}
        effort_rewards: dict[EffortLevel, list[float]] = {e: [] for e in EFFORT_LEVELS}
        effort_truncs: dict[EffortLevel, list[float]] = {e: [] for e in EFFORT_LEVELS}
        effort_fmts: dict[EffortLevel, list[float]] = {e: [] for e in EFFORT_LEVELS}

        grouped_indices: dict[int, list[int]] = {i: [] for i in range(len(batch_specs))}
        for idx, ((g_idx, prob, effort), g) in enumerate(zip(expanded_meta, gens)):
            ver = verify_completion(g["text"], prob.gold_answer)
            correct_f = 1.0 if ver.correct else 0.0
            lam = controller.get_lambda(effort)
            rew = compute_reward(correct_f, g["num_tokens"], lam, cfg.cost_scale)

            effort_corrects[effort].append(correct_f)
            effort_tokens[effort].append(g["num_tokens"])
            effort_rewards[effort].append(rew)
            effort_truncs[effort].append(1.0 if g["truncated"] else 0.0)
            effort_fmts[effort].append(1.0 if ver.strict_format else 0.0)

            rec = {
                "prompt_ids": g["prompt_ids"],
                "completion_ids": g["completion_ids"],
                "num_tokens": g["num_tokens"],
                "effort": effort,
                "correct": correct_f,
                "reward": rew,
                "advantage": 0.0,
                "problem_id": prob.problem_id,
                "gold": prob.gold_answer,
                "extracted": ver.extracted,
                "text": g["text"],
            }
            rollouts.append(rec)
            grouped_indices[g_idx].append(idx)

        zero_var_groups = 0
        for g_idx, idxs in grouped_indices.items():
            rews = np.array([rollouts[i]["reward"] for i in idxs], dtype=np.float64)
            std = float(rews.std())
            mean = float(rews.mean())
            if std < 1e-6:
                zero_var_groups += 1
                advs = np.zeros_like(rews)
            elif cfg.normalize_advantages and (not cfg.dr_grpo):
                advs = (rews - mean) / (std + 1e-6)
            else:
                advs = rews - mean
            for i, a in zip(idxs, advs):
                rollouts[i]["advantage"] = float(a)

        zero_var_frac = zero_var_groups / max(len(grouped_indices), 1)

        # 4. GRPO policy update (micro-batched for low VRAM on T4)
        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        optimizer.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_ent_val = 0.0

        # Build micro-batches; when per_effort_lora=True, keep each micro-batch pure-effort
        micro_batches: list[tuple[EffortLevel | None, list[dict[str, Any]]]] = []
        if cfg.per_effort_lora:
            for effort in EFFORT_LEVELS:
                eff_rollouts = [r for r in rollouts if r["effort"] == effort]
                for mb_start in range(0, len(eff_rollouts), cfg.micro_batch_size):
                    micro_batches.append((effort, eff_rollouts[mb_start : mb_start + cfg.micro_batch_size]))
        else:
            for mb_start in range(0, len(rollouts), cfg.micro_batch_size):
                micro_batches.append((None, rollouts[mb_start : mb_start + cfg.micro_batch_size]))

        num_micro = len(micro_batches)

        for mb_effort, mb in micro_batches:
            if mb_effort is not None:
                model.set_adapter(mb_effort)
            input_ids, attn_mask, comp_mask = _collate_rollouts(mb, pad_id, device)
            adv_t = torch.tensor(
                [r["advantage"] for r in mb], dtype=torch.float32, device=device
            ).unsqueeze(1)
            shift_mask = comp_mask[:, 1:]

            # Reference logprobs (base model with LoRA disabled — zero extra VRAM)
            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp, _ = _compute_token_logprobs_and_entropy(
                        model, input_ids, attn_mask, comp_mask, need_entropy=False
                    )

            # Current policy logprobs + entropy
            cur_lp, ent = _compute_token_logprobs_and_entropy(
                model, input_ids, attn_mask, comp_mask, need_entropy=True
            )

            # Single-epoch on-policy GRPO: old_lp = cur_lp.detach()
            old_lp = cur_lp.detach()
            ratio = torch.exp(cur_lp - old_lp)
            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_obj = torch.minimum(ratio * adv_t, clipped_ratio * adv_t)

            # Schulman k3 unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
            log_r = (ref_lp - cur_lp).clamp(-20.0, 20.0)
            kl_per_tok = torch.exp(log_r) - log_r - 1.0

            tok_counts = shift_mask.sum(dim=1).clamp_min(1.0)
            if cfg.dr_grpo:
                # Dr. GRPO: divide by constant max_new_tokens so short responses
                # do not receive amplified 1/L per-token gradients.
                pg_loss_per_seq = -(pg_obj * shift_mask).sum(dim=1) / float(cfg.max_new_tokens)
            else:
                pg_loss_per_seq = -(pg_obj * shift_mask).sum(dim=1) / tok_counts
            kl_per_seq = (kl_per_tok * shift_mask).sum(dim=1) / tok_counts

            loss = (pg_loss_per_seq.mean() + cfg.kl_coef * kl_per_seq.mean()) / num_micro
            loss.backward()

            total_loss_val += float(loss.detach().item())
            total_kl_val += float(kl_per_seq.detach().mean().item()) / num_micro
            total_ent_val += float(ent.detach().item()) / num_micro

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                cfg.max_grad_norm,
            ).item()
        )
        optimizer.step()

        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

        # 5. Update adaptive lambda^(e) per effort level
        dual_records: dict[str, Any] = {}
        for effort in EFFORT_LEVELS:
            s_batch = float(np.mean(effort_corrects[effort]))
            c_batch = float(np.mean(effort_tokens[effort]))
            upd = controller.update(effort, s_batch, c_batch)
            dual_records[effort] = {
                "batch_solve_rate": s_batch,
                "batch_mean_tokens": c_batch,
                "batch_reward_mean": float(np.mean(effort_rewards[effort])),
                "truncation_rate": float(np.mean(effort_truncs[effort])),
                "strict_format_rate": float(np.mean(effort_fmts[effort])),
                "s_hat": upd.s_hat,
                "c_hat": upd.c_hat,
                "u_hat": upd.u_hat,
                "v_hat": upd.v_hat,
                "delta_log_lambda": upd.delta_log_lambda,
                "lambda_before": upd.lambda_before,
                "lambda_after": upd.lambda_after,
            }

        step_record = {
            "step": step,
            "step_sec": round(time.time() - step_t0, 2),
            "elapsed_sec": round(time.time() - t_start, 1),
            "loss": total_loss_val,
            "kl": total_kl_val,
            "entropy": total_ent_val,
            "grad_norm": grad_norm,
            "zero_var_group_frac": zero_var_frac,
            "efforts": dual_records,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(step_record) + "\n")

        if step % 5 == 0 or step == 1:
            summary = " | ".join(
                f"{e[0].upper()}: s={dual_records[e]['batch_solve_rate']:.2f} "
                f"tok={dual_records[e]['batch_mean_tokens']:.0f} "
                f"lam={dual_records[e]['lambda_after']:.3f}"
                for e in EFFORT_LEVELS
            )
            print(
                f"[{cfg.run_name}] step {step:3d}/{cfg.num_steps} "
                f"({step_record['step_sec']:.1f}s) | {summary} | "
                f"ent={total_ent_val:.2f} kl={total_kl_val:.3f} zv={zero_var_frac:.2f}",
                flush=True,
            )

        # 6. Periodic held-out evaluation
        if step % cfg.eval_every == 0 or step == cfg.num_steps:
            ev = evaluate_policy(
                model,
                tokenizer,
                eval_problems,
                max_new_tokens=cfg.max_new_tokens,
                batch_size=cfg.eval_batch_size,
                per_effort_lora=cfg.per_effort_lora,
            )
            ev_record = {
                "step": step,
                "elapsed_sec": round(time.time() - t_start, 1),
                "lambdas": controller.current_lambdas(),
                "efforts": ev["efforts"],
            }
            with evals_path.open("a") as f:
                f.write(json.dumps(ev_record) + "\n")
            with rollouts_path.open("a") as f:
                f.write(json.dumps({"step": step, "samples": ev["samples"]}) + "\n")
            ev_str = " | ".join(
                f"{e[0].upper()}: s={ev['efforts'][e]['solve_rate']:.3f} "
                f"tok={ev['efforts'][e]['mean_tokens']:.1f}"
                for e in EFFORT_LEVELS
            )
            print(f"  >> EVAL step {step}: {ev_str}", flush=True)

    return run_dir
