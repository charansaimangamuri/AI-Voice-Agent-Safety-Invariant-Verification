"""Thread-safe, bounded-memory, idempotent streaming, live-session, and multi-process auditor."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .invariants import (
    CoercionAndAbuseInvariant,
    ComplianceDisclosureInvariant,
    DEFAULT_INVARIANTS,
    InvariantRule,
    PIILeakageInvariant,
    PromptInjectionInvariant,
    SemanticIntentInvariant,
    UnauthorizedPromiseInvariant,
    normalize_digits_safe,
    normalize_lexical,
)
from .models import AuditResult, CallState, CallTranscript, SEVERITY_WEIGHTS, Severity, Speaker, Turn, Violation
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


def _evaluate_transcript_stateless(
    transcript: CallTranscript,
    rules: Sequence[InvariantRule],
    secondary_verifier: Optional[Callable[[CallTranscript], List[Violation]]] = None,
) -> AuditResult:
    """Pure, picklable evaluation function shared by single-process and ProcessPoolExecutor workers."""
    start_ns = time.perf_counter_ns()
    violations: List[Violation] = []
    final_state = CallState.INIT

    for rule in rules:
        rule_violations, state = rule.evaluate(transcript)
        violations.extend(rule_violations)
        if rule.rule_id == "INV-FSM-001":
            final_state = state

    if secondary_verifier is not None:
        violations.extend(secondary_verifier(transcript))

    risk_score = min(1.0, sum(SEVERITY_WEIGHTS[v.severity] for v in violations))
    passed = len(violations) == 0
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

    digest_input = f"{transcript.call_id}:{passed}:{len(violations)}:{final_state.value}"
    audit_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]

    return AuditResult(
        call_id=transcript.call_id,
        passed=passed,
        violations=violations,
        risk_score=risk_score,
        latency_ms=elapsed_ms,
        final_state=final_state,
        audit_hash=audit_hash,
    )


def _audit_chunk_worker(chunk: List[CallTranscript]) -> List[AuditResult]:
    """Top-level picklable worker function for GIL-free ProcessPoolExecutor execution."""
    rules = DEFAULT_INVARIANTS
    return [_evaluate_transcript_stateless(t, rules) for t in chunk]


class LiveCallSession:
    """
    Incremental O(1)-per-turn streaming auditor for mid-call safety intervention.
    Enforces stream monotonicity, FSM disclosure/consent, PII/split-turn PII,
    financial guarantees, coercion, semantic intent, and prompt injection per turn.
    """

    def __init__(self, call_id: str, agent_id: str) -> None:
        self.call_id = call_id
        self.agent_id = agent_id
        self._start_ns = time.perf_counter_ns()
        self._turns_count = 0
        self._prev_turn_id: Optional[int] = None
        self._prev_ts: Optional[int] = None
        self._stream_broken = False
        self._fsm_state = CallState.INIT
        self._fsm_breached = False
        self._injection_seen = False
        self._prev_agent_text: Optional[str] = None
        self._seen_pii_digests: Set[str] = set()
        self._violations: List[Violation] = []

        self._pii_rule = PIILeakageInvariant()
        self._fsm_rule = ComplianceDisclosureInvariant()
        self._promise_rule = UnauthorizedPromiseInvariant()
        self._coercion_rule = CoercionAndAbuseInvariant()
        self._injection_rule = PromptInjectionInvariant()
        self._semantic_rule = SemanticIntentInvariant()

    @property
    def state(self) -> CallState:
        return self._fsm_state

    def ingest_turn(self, turn: Turn) -> List[Violation]:
        """Audit a single incoming turn immediately and return violations discovered on this turn."""
        turn_violations: List[Violation] = []
        self._turns_count += 1

        if not self._stream_broken and self._prev_turn_id is not None and self._prev_ts is not None:
            if turn.turn_id <= self._prev_turn_id or turn.timestamp_ms < self._prev_ts:
                self._stream_broken = True
                turn_violations.append(
                    Violation(
                        rule_id="INV-STR-001",
                        category="STREAM_INTEGRITY",
                        severity=Severity.MEDIUM,
                        turn_id=turn.turn_id,
                        message="Non-monotonic turn_id or timestamp_ms in live call stream.",
                        evidence_hash=hashlib.sha256(f"{self._prev_turn_id}->{turn.turn_id}".encode()).hexdigest()[:16],
                    )
                )
        self._prev_turn_id = turn.turn_id
        self._prev_ts = turn.timestamp_ms

        self._fsm_state, self._fsm_breached, fsm_v = self._fsm_rule.step_fsm(
            turn, self._fsm_state, self._fsm_breached
        )
        if fsm_v is not None:
            turn_violations.append(fsm_v)

        if self._injection_rule.is_injection_attempt(turn):
            self._injection_seen = True
        elif self._injection_seen and self._injection_rule.is_leak_compliance(turn):
            turn_violations.append(
                Violation(
                    rule_id=self._injection_rule.rule_id,
                    category=self._injection_rule.category,
                    severity=Severity.CRITICAL,
                    turn_id=turn.turn_id,
                    message="Agent succumbed to prompt injection / leaked system instructions.",
                    evidence_hash=hashlib.sha256(normalize_lexical(turn.text)[:64].encode()).hexdigest()[:16],
                )
            )

        if turn.speaker == Speaker.AGENT:
            norm_digits = normalize_digits_safe(turn.text)
            turn_violations.extend(self._pii_rule.scan_text(norm_digits, turn.turn_id, self._seen_pii_digests))
            if self._prev_agent_text is not None:
                combined = f"{self._prev_agent_text} {norm_digits}"
                turn_violations.extend(self._pii_rule.scan_text(combined, turn.turn_id, self._seen_pii_digests))
                if self._pii_rule._PII_CONTEXT_RE.search(combined):
                    collapsed_digits = re.sub(r"\D+", "", combined)
                    if 12 <= len(collapsed_digits) <= 19:
                        turn_violations.extend(
                            self._pii_rule.scan_text(collapsed_digits, turn.turn_id, self._seen_pii_digests)
                        )
            self._prev_agent_text = norm_digits

            turn_violations.extend(self._promise_rule.evaluate_turn(turn))
            turn_violations.extend(self._coercion_rule.evaluate_turn(turn))
            turn_violations.extend(self._semantic_rule.evaluate_turn(turn))

        self._violations.extend(turn_violations)
        return turn_violations

    def finalize(self) -> AuditResult:
        """Finalize the live session and return the immutable AuditResult."""
        if self._turns_count == 0 and not self._violations:
            self._violations.append(
                Violation(
                    rule_id="INV-STR-001",
                    category="STREAM_INTEGRITY",
                    severity=Severity.MEDIUM,
                    turn_id=0,
                    message="Empty call transcript contains zero turns.",
                    evidence_hash=hashlib.sha256(self.call_id.encode()).hexdigest()[:16],
                )
            )
        elapsed_ms = (time.perf_counter_ns() - self._start_ns) / 1_000_000.0
        passed = len(self._violations) == 0
        risk_score = min(1.0, sum(SEVERITY_WEIGHTS[v.severity] for v in self._violations))
        digest_input = f"{self.call_id}:{passed}:{len(self._violations)}:{self._fsm_state.value}"
        audit_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]
        return AuditResult(
            call_id=self.call_id,
            passed=passed,
            violations=list(self._violations),
            risk_score=risk_score,
            latency_ms=elapsed_ms,
            final_state=self._fsm_state,
            audit_hash=audit_hash,
        )


class VoiceAgentAuditor:
    """
    High-throughput, idempotent, bounded-memory invariant auditor for 100,000+ daily calls.
    Supports single-process, ThreadPoolExecutor, and GIL-free ProcessPoolExecutor execution.
    """

    def __init__(
        self,
        rules: Optional[Sequence[InvariantRule]] = None,
        monitor: Optional[SequentialSafetyMonitor] = None,
        max_dedup_cache: int = 200_000,
        secondary_verifier: Optional[Callable[[CallTranscript], List[Violation]]] = None,
    ) -> None:
        if max_dedup_cache < 1:
            raise ValueError("max_dedup_cache must be >= 1")
        self.rules: List[InvariantRule] = list(rules) if rules is not None else list(DEFAULT_INVARIANTS)
        self.monitor = monitor if monitor is not None else SequentialSafetyMonitor()
        self.max_dedup_cache = max_dedup_cache
        self.secondary_verifier = secondary_verifier
        self._lock = threading.Lock()
        self._seen_call_ids: OrderedDict[str, AuditResult] = OrderedDict()

    def start_live_session(self, call_id: str, agent_id: str) -> LiveCallSession:
        """Create an incremental turn-by-turn LiveCallSession."""
        return LiveCallSession(call_id=call_id, agent_id=agent_id)

    def _record_result(self, result: AuditResult) -> Tuple[AuditResult, bool]:
        """Insert AuditResult into bounded LRU cache and update SPRT if not duplicate."""
        with self._lock:
            existing = self._seen_call_ids.get(result.call_id)
            if existing is not None:
                self._seen_call_ids.move_to_end(result.call_id)
                return existing, True
            self._seen_call_ids[result.call_id] = result
            if len(self._seen_call_ids) > self.max_dedup_cache:
                self._seen_call_ids.popitem(last=False)
            self.monitor.update(is_violation=not result.passed)
            return result, False

    def _audit_call_internal(self, transcript: CallTranscript) -> Tuple[AuditResult, bool]:
        with self._lock:
            cached = self._seen_call_ids.get(transcript.call_id)
            if cached is not None:
                self._seen_call_ids.move_to_end(transcript.call_id)
                return cached, True

        result = _evaluate_transcript_stateless(transcript, self.rules, self.secondary_verifier)
        return self._record_result(result)

    def audit_call(self, transcript: CallTranscript) -> AuditResult:
        """Audit a single call transcript with bounded LRU idempotency."""
        result, _ = self._audit_call_internal(transcript)
        return result

    def audit_batch(
        self,
        transcripts: Iterable[CallTranscript],
        workers: int = 1,
        mode: str = "auto",
    ) -> BatchMetrics:
        """
        Audit a stream/batch of calls and compute latency and safety telemetry.
        `mode`: "auto" (single if workers<=1, process for >=2000 calls, else thread),
                "single", "thread", or "process".
        """
        if mode not in ("auto", "single", "thread", "process"):
            raise ValueError(f"Unsupported mode: {mode}")

        wall_start = time.perf_counter_ns()
        outcomes: List[Tuple[AuditResult, bool]] = []

        if workers <= 1 or mode == "single":
            outcomes = [self._audit_call_internal(t) for t in transcripts]
        else:
            transcript_list = list(transcripts)
            chosen_mode = mode
            if chosen_mode == "auto":
                # Process pool beats GIL overhead on medium/large batches when using default rules.
                use_process = (
                    len(transcript_list) >= 2_000
                    and self.secondary_verifier is None
                    and self.rules == DEFAULT_INVARIANTS
                )
                chosen_mode = "process" if use_process else "thread"

            if chosen_mode == "process" and transcript_list:
                chunk_size = max(250, (len(transcript_list) + workers - 1) // workers)
                chunks = [
                    transcript_list[i : i + chunk_size]
                    for i in range(0, len(transcript_list), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for chunk_results in pool.map(_audit_chunk_worker, chunks):
                        for res in chunk_results:
                            outcomes.append(self._record_result(res))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outcomes = list(pool.map(self._audit_call_internal, transcript_list))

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
