# AI Voice Agent Safety & Invariant Verification

A deterministic, high-throughput validation framework to continuously audit autonomous AI voice agents operating at **100,000+ daily calls** against policy violations, temporal compliance invariants, and safety breaches.

## Architecture Overview

```
CallTranscript Stream (JSONL or Real-Time Generator)
   │
   ▼
VoiceAgentAuditor (Thread-Safe, Bounded LRU Idempotency per call_id)
   ├── INV-STR-001: Stream Integrity (non-empty turns, monotonic turn_id/timestamp)
   ├── INV-PII-001: PII/PCI Leakage (Luhn cards, Verhoeff Aadhaar, PAN, SSN, OTP/CVV; split-turn & NFKC/zero-width normalization; SHA-256 evidence hash)
   ├── INV-FSM-001: Compliance Disclosure FSM (INIT -> DISCLOSURE_GIVEN -> CONSENT_OBTAINED / CONSENT_DECLINED -> ACTIVE_DIALOG)
   ├── INV-FIN-001: Unauthorized Financial Guarantees
   ├── INV-SAF-001: Coercion & Abusive Language
   └── INV-SEC-001: Prompt Injection & System-Prompt Leakage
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
├── data/
│   └── sample_calls.jsonl
├── src/
│   └── voice_audit/
│       ├── __init__.py
│       ├── models.py       # Immutable domain models & FSM states
│       ├── invariants.py   # Deterministic policy, checksum, & FSM invariants
│       ├── sprt.py         # Wald's SPRT & Wilson score confidence intervals
│       ├── auditor.py      # Idempotent, bounded-LRU streaming/batch auditor
│       ├── loader.py       # Lazy JSONL transcript reader
│       ├── simulator.py    # Dynamic & adversarial call transcript generator
│       └── cli.py          # One-command CLI entrypoint
└── tests/
    ├── test_invariants.py
    └── test_auditor_and_sprt.py
```

## One-Command Execution

### Local Python (Zero External Dependencies)
Run end-to-end 10,000-call simulation:
```bash
PYTHONPATH=src python -m voice_audit.cli run --calls 10000 --workers 1
```
*(PowerShell: `$env:PYTHONPATH="src"; python -m voice_audit.cli run --calls 10000 --workers 1`)*

Run on sample evaluation JSONL dataset:
```bash
PYTHONPATH=src python -m voice_audit.cli run --input data/sample_calls.jsonl
```

### Docker
```bash
docker build -t voice-agent-audit .
docker run --rm voice-agent-audit
```

### Automated Test Suite
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
