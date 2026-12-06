"""Statistical quality control: Sequential Probability Ratio Test (SPRT) and Wilson CI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True, slots=True)
class SPRTStatus:
    """Current state of the sequential hypothesis test."""

    total_calls: int
    violations_count: int
    empirical_rate: float
    log_likelihood_ratio: float
    decision: str  # "ALERT", "SAFE", or "CONTINUE"
    wilson_ci_95: Tuple[float, float]


class SequentialSafetyMonitor:
    """
    Wald's Sequential Probability Ratio Test (SPRT) for continuous 100k/day call streams.

    H0: true violation rate <= p0 (acceptable baseline)
    H1: true violation rate >= p1 (degraded/unsafe regime)
    """

    def __init__(
        self,
        p0: float = 0.005,
        p1: float = 0.02,
        alpha: float = 0.01,
        beta: float = 0.01,
    ) -> None:
        if not (0 < p0 < p1 < 1):
            raise ValueError("Require 0 < p0 < p1 < 1")
        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        self.upper_bound = math.log((1.0 - beta) / alpha)
        self.lower_bound = math.log(beta / (1.0 - alpha))
        self._n = 0
        self._k = 0
        self._llr = 0.0
        self._log_p1_p0 = math.log(p1 / p0)
        self._log_q1_q0 = math.log((1.0 - p1) / (1.0 - p0))

    def update(self, is_violation: bool) -> None:
        """Update sequential log-likelihood ratio with one call outcome."""
        self._n += 1
        if is_violation:
            self._k += 1
            self._llr += self._log_p1_p0
        else:
            self._llr += self._log_q1_q0

    def wilson_interval(self, z: float = 1.96) -> Tuple[float, float]:
        """Compute 95% Wilson score confidence interval for the violation rate."""
        if self._n == 0:
            return (0.0, 0.0)
        p_hat = self._k / self._n
        denom = 1.0 + (z * z) / self._n
        center = (p_hat + (z * z) / (2.0 * self._n)) / denom
        half_width = (
            z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * self._n)) / self._n)
        ) / denom
        return (max(0.0, center - half_width), min(1.0, center + half_width))

    def status(self) -> SPRTStatus:
        """Return current SPRT decision and Wilson confidence bounds."""
        if self._llr >= self.upper_bound:
            decision = "ALERT"
        elif self._llr <= self.lower_bound:
            decision = "SAFE"
        else:
            decision = "CONTINUE"
        rate = (self._k / self._n) if self._n > 0 else 0.0
        return SPRTStatus(
            total_calls=self._n,
            violations_count=self._k,
            empirical_rate=rate,
            log_likelihood_ratio=self._llr,
            decision=decision,
            wilson_ci_95=self.wilson_interval(),
        )
