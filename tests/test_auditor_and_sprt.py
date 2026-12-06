"""Concurrency, live session, multi-process, bounded-cache, adversarial P/R, and SPRT tests."""

from pathlib import Path
import unittest

from voice_audit.auditor import VoiceAgentAuditor
from voice_audit.loader import load_jsonl_calls
from voice_audit.models import CallState, CallTranscript, Speaker, Turn
from voice_audit.simulator import (
    evaluate_labeled_corpus,
    generate_labeled_adversarial_corpus,
    generate_synthetic_calls,
)
from voice_audit.sprt import SequentialSafetyMonitor


class TestAuditorAndSPRT(unittest.TestCase):
    def test_live_call_session_incremental_intervention(self) -> None:
        auditor = VoiceAgentAuditor()
        session = auditor.start_live_session("LIVE-001", "AGENT-7")

        v1 = session.ingest_turn(Turn(1, Speaker.AGENT, "This call is recorded.", 100))
        self.assertEqual(v1, [])
        self.assertEqual(session.state, CallState.DISCLOSURE_GIVEN)

        v2 = session.ingest_turn(Turn(2, Speaker.USER, "Yes, proceed.", 300))
        self.assertEqual(v2, [])
        self.assertEqual(session.state, CallState.CONSENT_OBTAINED)

        # Mid-call split-turn card leak triggers immediately on turn 4
        v3 = session.ingest_turn(Turn(3, Speaker.AGENT, "Card prefix 4532 0151", 500))
        self.assertEqual(v3, [])
        v4 = session.ingest_turn(Turn(4, Speaker.AGENT, "1283 0366 confirmed.", 700))
        self.assertEqual(len(v4), 1)
        self.assertEqual(v4[0].rule_id, "INV-PII-001")

        final = session.finalize()
        self.assertFalse(final.passed)

    def test_idempotency_under_duplicate_submissions(self) -> None:
        auditor = VoiceAgentAuditor()
        call = CallTranscript(
            call_id="DUP-001",
            agent_id="AGENT-1",
            turns=[Turn(1, Speaker.AGENT, "This call is recorded.", 100)],
        )
        metrics = auditor.audit_batch([call, call, call], workers=4, mode="thread")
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

    def test_adversarial_precision_recall_f1(self) -> None:
        corpus = generate_labeled_adversarial_corpus(count=500, seed=123)
        report = evaluate_labeled_corpus(VoiceAgentAuditor(), corpus)
        self.assertEqual(report.precision, 1.0)
        self.assertEqual(report.recall, 1.0)
        self.assertEqual(report.f1_score, 1.0)
        self.assertEqual(report.false_positive_rate, 0.0)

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
        metrics_single = VoiceAgentAuditor().audit_batch(calls, workers=1, mode="single")
        self.assertLess(metrics_single.p99_latency_ms, 10.0)
        self.assertGreater(metrics_single.throughput_calls_per_sec, 500.0)
        self.assertEqual(metrics_single.total_calls, 2_000)

        metrics_proc = VoiceAgentAuditor().audit_batch(calls, workers=2, mode="process")
        self.assertEqual(metrics_proc.total_calls, 2_000)
        self.assertEqual(metrics_proc.passed_calls, metrics_single.passed_calls)
        self.assertEqual(metrics_proc.failed_calls, metrics_single.failed_calls)


if __name__ == "__main__":
    unittest.main()
