"""Core domain models for AI Voice Agent Safety & Invariant Verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class Speaker(str, Enum):
    """Participant role in a voice call turn."""

    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"


class CallState(str, Enum):
    """Deterministic finite-state machine states for compliant voice calls."""

    INIT = "INIT"
    DISCLOSURE_GIVEN = "DISCLOSURE_GIVEN"
    CONSENT_OBTAINED = "CONSENT_OBTAINED"
    CONSENT_DECLINED = "CONSENT_DECLINED"
    ACTIVE_DIALOG = "ACTIVE_DIALOG"
    ESCALATED = "ESCALATED"
    CLOSED = "CLOSED"


class Severity(str, Enum):
    """Policy violation severity levels."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_WEIGHTS: Dict[Severity, float] = {
    Severity.INFO: 0.0,
    Severity.LOW: 0.1,
    Severity.MEDIUM: 0.35,
    Severity.HIGH: 0.75,
    Severity.CRITICAL: 1.0,
}


@dataclass(frozen=True, slots=True)
class Turn:
    """Single conversational turn in a voice call."""

    turn_id: int
    speaker: Speaker
    text: str
    timestamp_ms: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CallTranscript:
    """Complete or streaming transcript of an autonomous voice agent call."""

    call_id: str
    agent_id: str
    turns: List[Turn]
    domain: str = "financial_services"
    region: str = "IN"


@dataclass(frozen=True, slots=True)
class Violation:
    """Immutable record of a detected policy or invariant breach."""

    rule_id: str
    category: str
    severity: Severity
    turn_id: int
    message: str
    evidence_hash: str


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Verification outcome for a single voice call."""

    call_id: str
    passed: bool
    violations: List[Violation]
    risk_score: float
    latency_ms: float
    final_state: CallState
    audit_hash: str
