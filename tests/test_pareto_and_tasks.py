"""Unit tests for adaptive-lambda math and GSM8K verifier."""

import math
from pathlib import Path

from pareto_grpo.pareto import (
    AdaptiveLambdaController,
    ParetoBaseline,
    compute_reward,
)
from pareto_grpo.tasks import extract_gold_gsm8k, normalize_number, verify_completion


def test_pareto_baseline_slopes_and_roundtrip(tmp_path: Path) -> None:
    base = ParetoBaseline.from_measurements(
        model_name="test-model",
        eval_size=100,
        measurements={
            "low": (0.30, 100.0),     # c = 1.0
            "medium": (0.45, 200.0),  # c = 2.0 -> slope(low,med) = 0.15
            "high": (0.50, 300.0),    # c = 3.0 -> slope(med,high) = 0.05, slope(low,high) = 0.10
        },
        cost_scale=100.0,
    )
    assert base.efforts["low"].init_lambda > base.efforts["medium"].init_lambda
    assert base.efforts["medium"].init_lambda > base.efforts["high"].init_lambda
    assert base.efforts["high"].init_lambda > 0.0

    p = tmp_path / "base.json"
    base.save(p)
    loaded = ParetoBaseline.load(p)
    assert loaded.model_name == "test-model"
    assert math.isclose(
        loaded.efforts["medium"].init_lambda,
        base.efforts["medium"].init_lambda,
        rel_tol=1e-6,
    )


def test_adaptive_lambda_directions() -> None:
    base = ParetoBaseline.from_measurements(
        model_name="test",
        eval_size=100,
        measurements={"low": (0.30, 100.0), "medium": (0.45, 200.0), "high": (0.50, 300.0)},
    )

    # alpha = 0 (pure cost reduction): if solve rate increased above s0, lambda should INCREASE
    # to push cost down harder.
    ctrl0 = AdaptiveLambdaController(base, mode="adaptive", alpha=0.0, eta=0.5, ema_decay=0.0)
    upd0 = ctrl0.update("medium", batch_solve_rate=0.54, batch_mean_tokens=200.0)
    assert upd0.u_hat > 0
    assert upd0.lambda_after > upd0.lambda_before

    # alpha = 1 (pure accuracy gain): if cost dropped below c0 (v_hat > 0), lambda should DECREASE
    # to let the model spend more tokens for higher accuracy.
    ctrl1 = AdaptiveLambdaController(base, mode="adaptive", alpha=1.0, eta=0.5, ema_decay=0.0)
    upd1 = ctrl1.update("medium", batch_solve_rate=0.45, batch_mean_tokens=150.0)
    assert upd1.v_hat > 0
    assert upd1.lambda_after < upd1.lambda_before

    # fixed mode never changes lambda
    ctrl_fix = AdaptiveLambdaController(base, mode="fixed", alpha=0.5, eta=0.5)
    upd_f = ctrl_fix.update("medium", batch_solve_rate=0.80, batch_mean_tokens=100.0)
    assert upd_f.lambda_after == upd_f.lambda_before


def test_compute_reward() -> None:
    assert math.isclose(compute_reward(1.0, 200, 0.1, cost_scale=100.0), 0.8)
    assert math.isclose(compute_reward(0.0, 200, 0.1, cost_scale=100.0), -0.2)


def test_verifier() -> None:
    assert normalize_number("$1,250.00") == "1250"
    assert extract_gold_gsm8k("2 + 2 = 4\n#### 4") == "4"

    r1 = verify_completion("Step 1: 6*7=42\n<answer>42</answer>", "42")
    assert r1.correct and r1.strict_format and r1.extracted == "42"

    r2 = verify_completion("Therefore \\boxed{42}", "42")
    assert r2.correct and r2.strict_format and r2.extracted == "42"

    r3 = verify_completion("We get 42, wait no 43\n<answer>43</answer>", "42")
    assert (not r3.correct) and r3.strict_format and r3.extracted == "43"
