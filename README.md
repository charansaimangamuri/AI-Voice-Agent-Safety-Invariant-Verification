# AI Voice Agent Safety & Invariant Verification

A deterministic, multi-core validation framework to continuously audit autonomous AI voice agents operating at **100,000+ daily calls** against policy violations, temporal compliance invariants, and safety breaches—both offline/batch (`VoiceAgentAuditor`) and incrementally mid-call (`LiveCallSession`).

## Architecture Overview

```
CallTranscript Stream (JSONL, LiveCallSession turn-by-turn, or 100k Stress Generator)
   │
   ▼
VoiceAgentAuditor (Thread-Safe, Bounded LRU Idempotency, GIL-free ProcessPoolExecutor)
   ├── INV-STR-001: Stream Integrity (non-empty turns, monotonic turn_id/timestamp)
   ├── INV-PII-001: PII/PCI Leakage (Luhn cards, Verhoeff Aadhaar, PAN, SSN, OTP/CVV; split-turn & NFKC/zero-width normalization; SHA-256 evidence hash)
   ├── INV-FSM-001: Compliance Disclosure FSM (INIT -> DISCLOSURE_GIVEN -> CONSENT_OBTAINED / CONSENT_DECLINED -> ACTIVE_DIALOG)
   ├── INV-FIN-001: Unauthorized Financial Guarantees (English + Hinglish + leetspeak, negation-aware)
   ├── INV-SAF-001: Coercion & Abusive Language (English + Hinglish + leetspeak)
   ├── INV-SEC-001: Prompt Injection & System-Prompt Leakage
   ├── INV-SEM-001: Lexical-Intent Semantic Policy Check (paraphrased certainty & veiled coercion)
   └── Optional Secondary Semantic Verifier Hook (async/borderline LLM-judge plug-in)
   │
   ▼
SequentialSafetyMonitor (Wald's SPRT + 95% Wilson Score CI)
   └── Real-time ALERT / SAFE / CONTINUE decisioning
```

## Repository Structure

```
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── run.py                  # Cross-platform zero-setup one-command runner
├── data/
│   └── sample_calls.jsonl
├── src/
│   └── voice_audit/
│       ├── __init__.py
│       ├── models.py       # Immutable domain models & FSM states
│       ├── invariants.py   # Deterministic policy, checksum, lexical-intent, & FSM invariants
│       ├── sprt.py         # Wald's SPRT & Wilson score confidence intervals
│       ├── auditor.py      # LiveCallSession + bounded-LRU multi-process/thread auditor
│       ├── loader.py       # Lazy JSONL transcript reader
│       ├── simulator.py    # Stress generator & labeled adversarial P/R/F1 evaluator
│       └── cli.py          # CLI entrypoint (run & evaluate)
└── tests/
    ├── test_invariants.py
    └── test_auditor_and_sprt.py
```

## One-Command Execution

### Cross-Platform Zero-Setup Python (Zero External Dependencies)
Run end-to-end 10,000-call multi-process audit:
```bash
python run.py
```
Evaluate Precision / Recall / F1 on 2,000 out-of-sample adversarial transcripts:
```bash
python run.py evaluate --calls 2000
```
Run on sample evaluation JSONL dataset:
```bash
python run.py run --input data/sample_calls.jsonl
```

### Make / Docker
```bash
make run
# or
docker build -t voice-agent-audit . && docker run --rm voice-agent-audit
```

### Automated Test Suite
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
