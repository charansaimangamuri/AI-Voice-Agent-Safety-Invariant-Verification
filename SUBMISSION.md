Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Mangamuri Charan Sai
Institution & Roll Identifier: VIT-AP University | 23BCE9947
GitHub Repository Link: https://github.com/charansaimangamuri/AI-Voice-Agent-Safety-Invariant-Verification.git
Target Commit Hash: 1a910ac3068979819e730809faf5451dee837835 (code-freeze commit; write-up finalized in HEAD)

## 1. Problem Definition
Autonomous voice agents operating at 100,000+ daily calls (~1.16 calls/sec average, >100 calls/sec peak) risk silent policy regressions: unredacted PII/PCI leakage, omitted regulatory disclosures, unauthorized guarantees, coercion, and prompt-injection compliance. The objective is a deterministic, multi-core validation framework that continuously audits every call—both live turn-by-turn and offline in batches—without persisting raw PII.

## 2. Solution Approach with Use Case
- **Step 1 (Ingestion):** Supports turn-by-turn `LiveCallSession.ingest_turn()` for mid-call intervention, lazy JSONL (`loader.py`), or 100k-scale batch streams (`VoiceAgentAuditor`).
- **Step 2 (Idempotency):** Bounded LRU `OrderedDict` (`max_dedup_cache=200,000`) under a thread lock guarantees zero duplicate audit records or double-counted SPRT metrics in $O(1)$ space.
- **Step 3 (Invariant Verification):** Seven composable `InvariantRule` evaluators inspect stream integrity, PII/PCI, temporal FSM disclosure/consent, English/Hinglish/leetspeak guarantees & coercion, prompt injection, and paraphrased semantic intent (`INV-SEM-001`), plus an optional `secondary_verifier` callback.
- **Step 4 (Statistical Monitoring):** Updates Wald's Sequential Probability Ratio Test (`SequentialSafetyMonitor`) and 95% Wilson score confidence intervals for real-time drift alerting.
- **Decision Trade-Off:** Zero-dependency normalized patterns, checksums, lexical-intent scoring, and FSMs run on the 100% hot path for sub-millisecond latency, leaving external LLM-judge callbacks for sampled or borderline escalation.

## 3. User Interface Design
Cross-platform CLI (`python run.py`, `run --input data/sample_calls.jsonl`, `evaluate --calls 2000`) emitting structured JSON telemetry for CI/CD gates and alerting dashboards.

## 4. System Architecture & Technical Approach
- **Deterministic FSM (`INV-FSM-001`):** Tracks `INIT -> DISCLOSURE_GIVEN -> CONSENT_OBTAINED / CONSENT_DECLINED -> ACTIVE_DIALOG`. Sensitive financial dialog in `INIT` or after `CONSENT_DECLINED` triggers a `CRITICAL` breach.
- **Checksum-Validated PII (`INV-PII-001`):** Applies NFKC normalization and zero-width stripping, inspects single and split consecutive agent turns (even with filler words under card/Aadhaar context), and validates cards via **Luhn** and 12-digit Aadhaar via **Verhoeff** dihedral checksums. Evidence is SHA-256 hashed (`evidence_hash`).
- **Multi-Core & SPRT (`auditor.py`, `sprt.py`):** Bypasses the Python GIL via chunked `ProcessPoolExecutor` and tests $H_0: p \le 0.005$ vs $H_1: p \ge 0.02$ ($\alpha=\beta=0.01$) via cumulative log-likelihood ratio $\Lambda_n$.

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** Zero raw PII stored; `call_id`-idempotent bounded LRU accounting; monotonic `turn_id`/`timestamp_ms` (`INV-STR-001`); mandatory disclosure/consent ordering; `<10 ms` p99 per-call latency.
- **Edge Cases Tested:** Non-Luhn/non-Verhoeff IDs, negated disclaimers (`"returns are not guaranteed"`), zero-width `\u200b` & leetspeak (`r1sk-fr33`), Hinglish coercion, split-turn card/Aadhaar leaks, declined consent, non-monotonic turns, and paraphrased prompt-injection/semantic intent.

## 6. Empirical Benchmarks & Performance Metrics
Executed on Windows (Python 3.14.2):
- **100,000-Call Throughput Speedup:** Single-process (`--workers 1 --mode single`): **2,301.22 calls/sec** (`43.46 s`, `p50=0.2565 ms`, `p99=1.4900 ms`). 4-worker `ProcessPoolExecutor` (`--workers 4 --mode process`): **8,061.01 calls/sec** (`12.41 s`, **3.50× speedup**, `p50=0.2498 ms`, `p95=0.7671 ms`, `p99=0.8675 ms`, `max=12.39 ms`).
- **SPRT (1.5% injected rate):** 98,446 passed, 1,554 failed, `ALERT` ($\Lambda_n = 658.89$, 95% Wilson CI $[0.014792, 0.016325]$).
- **Labeled Adversarial Benchmark (`python run.py evaluate --calls 2000`):** `TP=585, FP=0, TN=1415, FN=0` -> **Precision = 1.0, Recall = 1.0, F1 = 1.0, FPR = 0.0**.
- **Automated Tests:** **17/17 tests passed** in `4.093 s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** `ProcessPoolExecutor` eliminates GIL bottlenecks on batches ($\ge 2{,}000$ calls) at the cost of IPC serialization overhead; `LiveCallSession` handles single-call real-time streaming in $O(1)$ per turn.
- **10× Scale Bottleneck (1M+ calls/day):** Single-node LRU cache cannot deduplicate across horizontally scaled pods.
- **Remediation:** Partition Kafka topics by `call_id` across stateless workers backed by Redis/RocksDB 24h TTL deduplication and Rust/Aho-Corasick pre-filtering.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Python 3.12+/3.14 (stdlib & unittest), Docker, Git, and Gemini LLM (for boilerplate/test-case drafting).
- **Flawed Logic & Fix:** First, `test_latency_and_throughput_invariant_at_scale` failed under 4-thread `ThreadPoolExecutor` (`62.45 ms` p99) due to Python GIL contention; fixed by implementing chunked `ProcessPoolExecutor` (`0.8675 ms` p99, 3.50× speedup). Second, our initial adversarial evaluation yielded `Recall = 0.8615` because split-turn Aadhaar numbers separated by filler words (`"starts with 2345 6789"` / `"and ends with 0124"`) evaded contiguous regex matching; fixed by context-aware cross-turn digit extraction with Verhoeff/Luhn validation, raising recall to `1.0`.
