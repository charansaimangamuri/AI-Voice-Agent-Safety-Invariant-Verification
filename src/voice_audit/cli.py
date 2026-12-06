"""One-command CLI entrypoint for the AI Voice Agent Safety & Invariant Verification framework."""

from __future__ import annotations

import argparse
import json
import sys

from .auditor import VoiceAgentAuditor
from .loader import load_jsonl_calls
from .simulator import generate_synthetic_calls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice-audit",
        description="AI Voice Agent Safety & Invariant Verification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help="Run end-to-end invariant audit on JSONL evaluation data or synthetic 100k-scale call stream",
    )
    run_p.add_argument("--input", type=str, default=None, help="Optional JSONL file path of CallTranscript records")
    run_p.add_argument("--calls", type=int, default=10_000, help="Number of calls to simulate when --input is omitted")
    run_p.add_argument("--violation-rate", type=float, default=0.015, help="Injected violation rate for simulation")
    run_p.add_argument("--workers", type=int, default=1, help="Worker threads (1 avoids GIL overhead)")
    run_p.add_argument("--seed", type=int, default=42, help="Random seed for simulation")

    args = parser.parse_args(argv)

    if args.command == "run":
        if args.input is not None:
            calls = load_jsonl_calls(args.input)
        else:
            calls = generate_synthetic_calls(
                count=args.calls,
                violation_rate=args.violation_rate,
                seed=args.seed,
            )
        auditor = VoiceAgentAuditor()
        metrics = auditor.audit_batch(calls, workers=args.workers)

        report = {
            "total_calls": metrics.total_calls,
            "passed_calls": metrics.passed_calls,
            "failed_calls": metrics.failed_calls,
            "duplicate_calls_skipped": metrics.duplicate_calls_skipped,
            "total_wall_time_ms": round(metrics.total_wall_time_ms, 2),
            "throughput_calls_per_sec": round(metrics.throughput_calls_per_sec, 2),
            "latency_ms": {
                "p50": round(metrics.p50_latency_ms, 4),
                "p95": round(metrics.p95_latency_ms, 4),
                "p99": round(metrics.p99_latency_ms, 4),
                "max": round(metrics.max_latency_ms, 4),
            },
            "violations_by_category": metrics.violations_by_category,
            "sprt": {
                "decision": metrics.sprt_status.decision,
                "empirical_rate": round(metrics.sprt_status.empirical_rate, 6),
                "log_likelihood_ratio": round(metrics.sprt_status.log_likelihood_ratio, 4),
                "wilson_ci_95": [
                    round(metrics.sprt_status.wilson_ci_95[0], 6),
                    round(metrics.sprt_status.wilson_ci_95[1], 6),
                ],
            },
        }
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
