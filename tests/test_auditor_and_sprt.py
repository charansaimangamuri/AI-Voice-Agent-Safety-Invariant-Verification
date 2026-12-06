"""Concurrency, bounded-cache idempotency, JSONL ingestion, and SPRT tests."""

from pathlib import Path
import unittest

from voice_audit.auditor import VoiceAgentAuditor
from voice_audit.loader import load_jsonl_calls
from voice_audit.models import CallTranscript, Speaker, Turn
from voice_audit.simulator import generate_synthetic_calls
from voice_audit.sprt import SequentialSafetyMonitor


class TestAuditorAndSPRT(unittest.TestCase):
    def test_idempotency_under_duplicate_submissions(self) -> None:
        auditor = VoiceAgentAuditor()
        call = CallTranscript(
            call_id="DUP-001",
            agent_id="AGENT-1",
            turns=[Turn(1, Speaker.AGENT, "This call is recorded.", 100)],
        )
        metrics = auditor.audit_batch([call, call, call], workers=4)
        self.assertEqual(metrics.total_calls, 3)
        self.assertEqual(metrics.duplicate_calls_skipped, 2)
        self.assertEqual(metrics.sprt_status.total_calls, 1)

    def test_bounded_lru_dedup_cache_eviction(self) -> None:
        auditor = VoiceAgentAuditor(max_dedup_cache=2)
        c1 = CallTranscript("C1", "A1", [Turn(1, Speaker.AGENT, "This call is recorded.", 100)])
        c2 = CallTranscript("C2", "A1", [Turn(1, Speaker.AGENT, "This call is recorded.", 100)])
        c3 = CallTranscript("C3", "A1", [Turn(1, Speaker.AGENT, "This call is recorded.", 100)])
        auditor.audit_batch([c1, c2, c3], workers=1)
        self.assertEqual(len(auditor._seen_call_ids), 2)
        self.assertNotIn("C1", auditor._seen_call_ids)
        self.assertIn("C2", auditor._seen_call_ids)
        self.assertIn("C3", auditor._seen_call_ids)

    def test_jsonl_sample_dataset_audit(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_calls.jsonl"
        metrics = VoiceAgentAuditor().audit_batch(load_jsonl_calls(sample_path), workers=1)
        self.assertEqual(metrics.total_calls, 4)
        self.assertEqual(metrics.passed_calls, 2)
        self.assertEqual(metrics.failed_calls, 2)
        self.assertEqual(metrics.violations_by_category.get("PII_PCI_LEAKAGE"), 1)
        self.assertEqual(metrics.violations_by_category.get("COMPLIANCE_DISCLOSURE"), 1)

    def test_sprt_triggers_alert_on_high_violation_rate(self) -> None:
        monitor = SequentialSafetyMonitor(p0=0.005, p1=0.05, alpha=0.01, beta=0.01)
        for _ in range(200):
            monitor.update(is_violation=True)
        status = monitor.status()
        self.assertEqual(status.decision, "ALERT")
        lo, hi = status.wilson_ci_95
        self.assertGreater(lo, 0.95)
        self.assertLessEqual(hi, 1.0)

    def test_latency_and_throughput_invariant_at_scale(self) -> None:
        calls = generate_synthetic_calls(count=2_000, violation_rate=0.01, seed=7)
        auditor = VoiceAgentAuditor()
        metrics = auditor.audit_batch(calls, workers=1)
        self.assertLess(metrics.p99_latency_ms, 10.0)
        self.assertGreater(metrics.throughput_calls_per_sec, 500.0)
        self.assertEqual(metrics.total_calls, 2_000)


if __name__ == "__main__":
    unittest.main()
