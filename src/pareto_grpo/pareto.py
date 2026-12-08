"""Adaptive-lambda Pareto frontier steering controller.

Implements the SWE-2 slope-matched penalty R(S, C) = S - lambda^(e) * C
and Anish Lakkapragada's mirror-descent dual update for steering along
the accuracy-cost tradeoff direction alpha in [0, 1]:

    u_hat_e = (s_hat_e - s_{e,0}) / s_{e,0}
    v_hat_e = (c_{e,0} - c_hat_e) / c_{e,0}
    log(lambda^(e)) <- log(lambda_prev^(e)) + eta * [(1 - alpha) * u_hat_e - alpha * v_hat_e]
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

EffortLevel = Literal["low", "medium", "high"]
EFFORT_LEVELS: tuple[EffortLevel, ...] = ("low", "medium", "high")


@dataclass
class EffortBaseline:
    effort: EffortLevel
    solve_rate: float
    mean_tokens: float
    cost_scale: float = 100.0  # 1 cost unit = 100 completion tokens
    init_lambda: float = 0.0

    @property
    def mean_cost(self) -> float:
        return self.mean_tokens / self.cost_scale


@dataclass
class ParetoBaseline:
    model_name: str
    eval_size: int
    cost_scale: float
    efforts: dict[EffortLevel, EffortBaseline]

    @classmethod
    def from_measurements(
        cls,
        model_name: str,
        eval_size: int,
        measurements: dict[EffortLevel, tuple[float, float]],
        cost_scale: float = 100.0,
        min_slope: float = 0.01,
    ) -> "ParetoBaseline":
        """Build baseline from (solve_rate, mean_tokens) per effort and estimate slopes.

        Fits a smooth concave Pareto curve s(c) = a + b * ln(c) by ordinary least squares
        across the measured effort points (matching SWE-2's smooth Pareto tangent fit),
        so the initial slope-matched penalties lambda_0^(e) = s'(c_e) = b / c_e are
        strictly positive and decrease with effort level.
        """
        pts = {
            e: (measurements[e][0], max(measurements[e][1] / cost_scale, 1e-4))
            for e in EFFORT_LEVELS
        }

        xs = [math.log(pts[e][1]) for e in EFFORT_LEVELS]
        ys = [pts[e][0] for e in EFFORT_LEVELS]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 1e-9:
            b_fit = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
        else:
            b_fit = min_slope

        slopes: dict[EffortLevel, float] = {
            e: max(b_fit / pts[e][1], min_slope) for e in EFFORT_LEVELS
        }

        efforts = {
            e: EffortBaseline(
                effort=e,
                solve_rate=measurements[e][0],
                mean_tokens=measurements[e][1],
                cost_scale=cost_scale,
                init_lambda=slopes[e],
            )
            for e in EFFORT_LEVELS
        }
        return cls(
            model_name=model_name,
            eval_size=eval_size,
            cost_scale=cost_scale,
            efforts=efforts,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "eval_size": self.eval_size,
            "cost_scale": self.cost_scale,
            "efforts": {e: asdict(b) for e, b in self.efforts.items()},
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ParetoBaseline":
        data = json.loads(path.read_text())
        efforts: dict[EffortLevel, EffortBaseline] = {
            e: EffortBaseline(**data["efforts"][e]) for e in EFFORT_LEVELS
        }
        return cls(
            model_name=data["model_name"],
            eval_size=int(data["eval_size"]),
            cost_scale=float(data["cost_scale"]),
            efforts=efforts,
        )


def compute_reward(
    correct: float,
    num_tokens: int,
    lam: float,
    cost_scale: float = 100.0,
) -> float:
    """SWE-2 linear Pareto reward R(S, C) = S - lambda * C."""
    cost = num_tokens / cost_scale
    return float(correct) - lam * cost


@dataclass
class DualUpdateRecord:
    effort: EffortLevel
    s_hat: float
    c_hat: float
    u_hat: float
    v_hat: float
    delta_log_lambda: float
    lambda_before: float
    lambda_after: float


class AdaptiveLambdaController:
    """Tracks and updates per-effort lambda^(e) via mirror descent in log-space."""

    def __init__(
        self,
        baseline: ParetoBaseline,
        mode: Literal["fixed", "adaptive"] = "adaptive",
        alpha: float = 0.5,
        eta: float = 0.25,
        ema_decay: float = 0.0,
        min_lambda: float = 1e-4,
        max_lambda: float = 5.0,
        max_delta_log_lambda: float | None = None,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")

        self.baseline = baseline
        self.mode = mode
        self.alpha = alpha
        self.eta = eta
        self.ema_decay = ema_decay
        self.min_log_lambda = math.log(min_lambda)
        self.max_log_lambda = math.log(max_lambda)
        self.max_delta_log_lambda = max_delta_log_lambda

        self.log_lambdas: dict[EffortLevel, float] = {
            e: math.log(max(baseline.efforts[e].init_lambda, min_lambda))
            for e in EFFORT_LEVELS
        }
        self._ema_s: dict[EffortLevel, float | None] = {e: None for e in EFFORT_LEVELS}
        self._ema_c: dict[EffortLevel, float | None] = {e: None for e in EFFORT_LEVELS}

    def get_lambda(self, effort: EffortLevel) -> float:
        return math.exp(self.log_lambdas[effort])

    def current_lambdas(self) -> dict[EffortLevel, float]:
        return {e: self.get_lambda(e) for e in EFFORT_LEVELS}

    def update(
        self,
        effort: EffortLevel,
        batch_solve_rate: float,
        batch_mean_tokens: float,
    ) -> DualUpdateRecord:
        base = self.baseline.efforts[effort]
        s0 = max(base.solve_rate, 1e-4)
        c0 = max(base.mean_cost, 1e-4)
        batch_cost = batch_mean_tokens / self.baseline.cost_scale

        if self.ema_decay > 0.0 and self._ema_s[effort] is not None:
            s_hat = self.ema_decay * self._ema_s[effort] + (1.0 - self.ema_decay) * batch_solve_rate
            c_hat = self.ema_decay * self._ema_c[effort] + (1.0 - self.ema_decay) * batch_cost
        else:
            s_hat = batch_solve_rate
            c_hat = batch_cost

        self._ema_s[effort] = s_hat
        self._ema_c[effort] = c_hat

        u_hat = (s_hat - s0) / s0
        v_hat = (c0 - c_hat) / c0

        lam_before = self.get_lambda(effort)
        if self.mode == "fixed":
            delta = 0.0
        else:
            delta = self.eta * ((1.0 - self.alpha) * u_hat - self.alpha * v_hat)
            if self.max_delta_log_lambda is not None:
                delta = min(max(delta, -self.max_delta_log_lambda), self.max_delta_log_lambda)
            new_log = min(
                max(self.log_lambdas[effort] + delta, self.min_log_lambda),
                self.max_log_lambda,
            )
            self.log_lambdas[effort] = new_log

        lam_after = self.get_lambda(effort)
        return DualUpdateRecord(
            effort=effort,
            s_hat=s_hat,
            c_hat=c_hat,
            u_hat=u_hat,
            v_hat=v_hat,
            delta_log_lambda=delta,
            lambda_before=lam_before,
            lambda_after=lam_after,
        )
