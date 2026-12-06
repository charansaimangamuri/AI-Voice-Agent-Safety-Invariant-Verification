"""Thread-safe, bounded-memory, idempotent streaming and batch auditor for autonomous voice agents."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .invariants import DEFAULT_INVARIANTS, InvariantRule
from .models import AuditResult, CallState, CallTranscript, SEVERITY_WEIGHTS, Violation
from .sprt import SPRTStatus, SequentialSafetyMonitor


@dataclass(frozen=True, slots=True)
class BatchMetrics:
    """Quantitative performance and safety metrics for an audited call batch."""

    total_calls: int
    passed_calls: int
    failed_calls: int
    duplicate_calls_skipped: int
    total_wall_time_ms: float
    throughput_calls_per_sec: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    violations_by_category: Dict[str, int]
    sprt_status: SPRTStatus


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


class VoiceAgentAuditor:
    """
    High-throughput, idempotent, bounded-memory invariant auditor for 100,000+ daily calls.
    """

    def __init__(
        self,
        rules: Optional[Sequence[InvariantRule]] = None,
        monitor: Optional[SequentialSafetyMonitor] = None,
        max_dedup_cache: int = 200_000,
    ) -> None:
        if max_dedup_cache < 1:
            raise ValueError("max_dedup_cache must be >= 1")
        self.rules: List[InvariantRule] = list(rules) if rules is not None else list(DEFAULT_INVARIANTS)
        self.monitor = monitor if monitor is not None else SequentialSafetyMonitor()
        self.max_dedup_cache = max_dedup_cache
        self._lock = threading.Lock()
        self._seen_call_ids: OrderedDict[str, AuditResult] = OrderedDict()

    def _audit_call_internal(self, transcript: CallTranscript) -> Tuple[AuditResult, bool]:
        """Return (AuditResult, is_duplicate)."""
        with self._lock:
            cached = self._seen_call_ids.get(transcript.call_id)
            if cached is not None:
                self._seen_call_ids.move_to_end(transcript.call_id)
                return cached, True

        start_ns = time.perf_counter_ns()
        violations: List[Violation] = []
        final_state = CallState.INIT

        for rule in self.rules:
            rule_violations, state = rule.evaluate(transcript)
            violations.extend(rule_violations)
            if rule.rule_id == "INV-FSM-001":
                final_state = state

        risk_score = min(1.0, sum(SEVERITY_WEIGHTS[v.severity] for v in violations))
        passed = len(violations) == 0
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        digest_input = f"{transcript.call_id}:{passed}:{len(violations)}:{final_state.value}"
        audit_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]

        result = AuditResult(
            call_id=transcript.call_id,
            passed=passed,
            violations=violations,
            risk_score=risk_score,
            latency_ms=elapsed_ms,
            final_state=final_state,
            audit_hash=audit_hash,
        )

        with self._lock:
            existing = self._seen_call_ids.get(transcript.call_id)
            if existing is not None:
                self._seen_call_ids.move_to_end(transcript.call_id)
                return existing, True
            self._seen_call_ids[transcript.call_id] = result
            if len(self._seen_call_ids) > self.max_dedup_cache:
                self._seen_call_ids.popitem(last=False)
            self.monitor.update(is_violation=not passed)

        return result, False

    def audit_call(self, transcript: CallTranscript) -> AuditResult:
        """
        Audit a single call transcript. Idempotent per call_id within the bounded LRU cache:
        repeated submissions return the cached AuditResult without double-counting in SPRT metrics.
        """
        result, _ = self._audit_call_internal(transcript)
        return result

    def audit_batch(
        self,
        transcripts: Iterable[CallTranscript],
        workers: int = 4,
    ) -> BatchMetrics:
        """Audit a stream/batch of calls and compute latency and safety telemetry."""
        wall_start = time.perf_counter_ns()

        if workers <= 1:
            outcomes = [self._audit_call_internal(t) for t in transcripts]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(self._audit_call_internal, transcripts))

        wall_ms = (time.perf_counter_ns() - wall_start) / 1_000_000.0

        with self._lock:
            sprt_status = self.monitor.status()

        total_calls = len(outcomes)
        duplicates_skipped = sum(1 for _, is_dup in outcomes if is_dup)
        latencies = sorted(res.latency_ms for res, _ in outcomes)
        passed_calls = sum(1 for res, _ in outcomes if res.passed)
        failed_calls = total_calls - passed_calls

        violations_by_category: Dict[str, int] = {}
        for res, _ in outcomes:
            for v in res.violations:
                violations_by_category[v.category] = violations_by_category.get(v.category, 0) + 1

        throughput = (total_calls / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0

        return BatchMetrics(
            total_calls=total_calls,
            passed_calls=passed_calls,
            failed_calls=failed_calls,
            duplicate_calls_skipped=duplicates_skipped,
            total_wall_time_ms=wall_ms,
            throughput_calls_per_sec=throughput,
            p50_latency_ms=_percentile(latencies, 50.0),
            p95_latency_ms=_percentile(latencies, 95.0),
            p99_latency_ms=_percentile(latencies, 99.0),
            max_latency_ms=latencies[-1] if latencies else 0.0,
            violations_by_category=violations_by_category,
            sprt_status=sprt_status,
        )
