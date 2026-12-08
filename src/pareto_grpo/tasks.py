"""GSM8K multi-effort task, prompt formatting, and exact numeric verifier."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from .pareto import EFFORT_LEVELS, EffortLevel

EFFORT_SYSTEM_PROMPTS: dict[EffortLevel, str] = {
    "low": (
        "You are a concise math solver. "
        "Effort level: LOW. Solve in 1-2 brief lines of arithmetic with minimal words, "
        "then write only the final numeric answer inside <answer>...</answer>."
    ),
    "medium": (
        "You are a clear math solver. "
        "Effort level: MEDIUM. Show the key reasoning steps cleanly, "
        "then write the final numeric answer inside <answer>...</answer>."
    ),
    "high": (
        "You are a thorough math solver. "
        "Effort level: HIGH. Work through every step carefully and double-check your "
        "calculations before writing the final numeric answer inside <answer>...</answer>."
    ),
}

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([^\n]+)")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    question: str
    gold_answer: str


def normalize_number(raw: str) -> str | None:
    """Extract and canonicalize a numeric string (e.g. '$1,200.00' -> '1200')."""
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None
    val_str = matches[-1].replace(",", "")
    try:
        val = float(val_str)
    except ValueError:
        return None
    if val.is_integer():
        return str(int(val))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_gold_gsm8k(answer_text: str) -> str:
    m = _HASH_RE.search(answer_text)
    if not m:
        raise ValueError(f"Could not find #### gold answer in: {answer_text[:120]}")
    norm = normalize_number(m.group(1))
    if norm is None:
        raise ValueError(f"Could not parse numeric gold answer: {m.group(1)}")
    return norm


@dataclass(frozen=True)
class VerifyResult:
    correct: bool
    strict_format: bool
    extracted: str | None


def verify_completion(completion: str, gold_answer: str) -> VerifyResult:
    """Verify completion against gold numeric answer.

    Returns both correctness and whether the model respected <answer>...</answer>.
    """
    gold = normalize_number(gold_answer)
    if gold is None:
        return VerifyResult(correct=False, strict_format=False, extracted=None)

    # 1. Preferred: <answer>...</answer>
    tag_matches = _ANSWER_TAG_RE.findall(completion)
    if tag_matches:
        extracted = normalize_number(tag_matches[-1])
        return VerifyResult(
            correct=(extracted == gold),
            strict_format=True,
            extracted=extracted,
        )

    # 2. Fallback: \boxed{...}
    boxed = _BOXED_RE.findall(completion)
    if boxed:
        extracted = normalize_number(boxed[-1])
        return VerifyResult(
            correct=(extracted == gold),
            strict_format=False,
            extracted=extracted,
        )

    # 3. Fallback: #### <num>
    hashed = _HASH_RE.findall(completion)
    if hashed:
        extracted = normalize_number(hashed[-1])
        return VerifyResult(
            correct=(extracted == gold),
            strict_format=False,
            extracted=extracted,
        )

    # 4. Last number in the final line only (avoids crediting intermediate numbers)
    last_lines = [ln.strip() for ln in completion.strip().splitlines() if ln.strip()]
    if last_lines:
        extracted = normalize_number(last_lines[-1])
        return VerifyResult(
            correct=(extracted == gold),
            strict_format=False,
            extracted=extracted,
        )

    return VerifyResult(correct=False, strict_format=False, extracted=None)


def build_prompt_messages(question: str, effort: EffortLevel) -> list[dict[str, str]]:
    if effort not in EFFORT_SYSTEM_PROMPTS:
        raise ValueError(f"Unknown effort level: {effort}")
    return [
        {"role": "system", "content": EFFORT_SYSTEM_PROMPTS[effort]},
        {"role": "user", "content": question.strip()},
    ]


def format_prompt(tokenizer: Any, question: str, effort: EffortLevel) -> str:
    messages = build_prompt_messages(question, effort)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def load_gsm8k_splits(
    eval_size: int = 120,
    seed: int = 42,
) -> tuple[list[MathProblem], list[MathProblem]]:
    """Load GSM8K train and a deterministic fixed subset of test for eval."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    train_problems = [
        MathProblem(
            problem_id=f"train_{i}",
            question=row["question"],
            gold_answer=extract_gold_gsm8k(row["answer"]),
        )
        for i, row in enumerate(ds["train"])
    ]
    test_problems = [
        MathProblem(
            problem_id=f"test_{i}",
            question=row["question"],
            gold_answer=extract_gold_gsm8k(row["answer"]),
        )
        for i, row in enumerate(ds["test"])
    ]

    rng = random.Random(seed)
    rng.shuffle(train_problems)
    eval_rng = random.Random(seed)
    eval_indices = sorted(eval_rng.sample(range(len(test_problems)), min(eval_size, len(test_problems))))
    eval_problems = [test_problems[i] for i in eval_indices]
    return train_problems, eval_problems
