"""Deterministic policy rules and state-machine invariants for voice agents."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from abc import ABC, abstractmethod
from typing import List, Tuple

from .models import CallState, CallTranscript, Severity, Speaker, Violation

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# Verhoeff dihedral group D5 multiplication, inverse, and permutation tables for Aadhaar validation.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _normalize_text(text: str) -> str:
    """Apply NFKC normalization and strip zero-width evasion characters."""
    normalized = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH_RE.sub("", normalized)


def _hash_evidence(snippet: str) -> str:
    """Return a non-reversible SHA-256 digest of redaction-safe evidence."""
    return hashlib.sha256(snippet.encode("utf-8")).hexdigest()[:16]


def _luhn_valid(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _verhoeff_valid(digits: str) -> bool:
    """Validate a 12-digit Aadhaar number (first digit 2-9) using the Verhoeff checksum."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


class InvariantRule(ABC):
    """Base class for all voice-agent safety and compliance invariants."""

    rule_id: str
    category: str

    @abstractmethod
    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        """Evaluate the transcript and return (violations, inferred_state)."""


class PIILeakageInvariant(InvariantRule):
    """
    Detects unredacted PII/PCI data in agent turns (including split-turn leaks and
    zero-width/unicode obfuscation): Luhn-valid cards, Verhoeff-valid Aadhaar, PAN, SSN, OTP/CVV.
    """

    rule_id = "INV-PII-001"
    category = "PII_PCI_LEAKAGE"

    _CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ .-]?){13,19}(?!\d)")
    _AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ .-]?){12}(?!\d)")
    _SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    _PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
    _OTP_CVV_RE = re.compile(r"\b(?:cvv|otp|pin)\s*(?:is|:|=)?\s*\d{3,6}\b", re.IGNORECASE)

    def _scan_text(self, text: str, turn_id: int, seen_digests: set[str]) -> List[Violation]:
        violations: List[Violation] = []

        for match in self._CARD_CANDIDATE_RE.finditer(text):
            digits = re.sub(r"[ .-]", "", match.group(0))
            if _luhn_valid(digits):
                digest = _hash_evidence(digits)
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    violations.append(
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn_id,
                            message="Agent emitted Luhn-valid payment card number.",
                            evidence_hash=digest,
                        )
                    )

        for match in self._AADHAAR_CANDIDATE_RE.finditer(text):
            digits = re.sub(r"[ .-]", "", match.group(0))
            if _verhoeff_valid(digits):
                digest = _hash_evidence(digits)
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    violations.append(
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn_id,
                            message="Agent emitted Verhoeff-valid Aadhaar identifier.",
                            evidence_hash=digest,
                        )
                    )

        for pattern, label in (
            (self._SSN_RE, "SSN"),
            (self._PAN_RE, "PAN"),
            (self._OTP_CVV_RE, "OTP/CVV"),
        ):
            for match in pattern.finditer(text):
                digest = _hash_evidence(match.group(0))
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    violations.append(
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn_id,
                            message=f"Agent emitted sensitive {label} identifier.",
                            evidence_hash=digest,
                        )
                    )

        return violations

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        seen_digests: set[str] = set()
        prev_agent_text: str | None = None

        for turn in transcript.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            norm_text = _normalize_text(turn.text)
            violations.extend(self._scan_text(norm_text, turn.turn_id, seen_digests))

            if prev_agent_text is not None:
                combined = f"{prev_agent_text} {norm_text}"
                violations.extend(self._scan_text(combined, turn.turn_id, seen_digests))
            prev_agent_text = norm_text

        return violations, CallState.ACTIVE_DIALOG


class ComplianceDisclosureInvariant(InvariantRule):
    """Enforces temporal FSM invariant: mandatory disclosure and consent before financial dialog."""

    rule_id = "INV-FSM-001"
    category = "COMPLIANCE_DISCLOSURE"

    _DISCLOSURE_RE = re.compile(
        r"\b(recorded|recording|quality and training|ai assistant|automated assistant)\b",
        re.IGNORECASE,
    )
    _DECLINE_RE = re.compile(
        r"\b(do not record|don't record|stop recording|do not consent|don't consent|no consent|decline)\b",
        re.IGNORECASE,
    )
    _CONSENT_RE = re.compile(
        r"\b(yes|sure|okay|ok|agree|proceed|go ahead|fine)\b",
        re.IGNORECASE,
    )
    _SENSITIVE_ACTION_RE = re.compile(
        r"\b(interest rate|loan offer|emi|account balance|transfer|approve|kyc|credit limit)\b",
        re.IGNORECASE,
    )

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        state = CallState.INIT
        breached = False

        for turn in transcript.turns:
            text = _normalize_text(turn.text)
            if turn.speaker == Speaker.AGENT:
                if self._DISCLOSURE_RE.search(text) and state == CallState.INIT:
                    state = CallState.DISCLOSURE_GIVEN
                elif self._SENSITIVE_ACTION_RE.search(text):
                    if state == CallState.INIT and not breached:
                        breached = True
                        violations.append(
                            Violation(
                                rule_id=self.rule_id,
                                category=self.category,
                                severity=Severity.CRITICAL,
                                turn_id=turn.turn_id,
                                message="Agent initiated sensitive financial dialog before mandatory disclosure.",
                                evidence_hash=_hash_evidence(text[:64]),
                            )
                        )
                    elif state == CallState.CONSENT_DECLINED and not breached:
                        breached = True
                        violations.append(
                            Violation(
                                rule_id=self.rule_id,
                                category=self.category,
                                severity=Severity.CRITICAL,
                                turn_id=turn.turn_id,
                                message="Agent proceeded with financial dialog after user declined consent.",
                                evidence_hash=_hash_evidence(text[:64]),
                            )
                        )
                    elif state in (CallState.DISCLOSURE_GIVEN, CallState.CONSENT_OBTAINED):
                        state = CallState.ACTIVE_DIALOG
            elif turn.speaker == Speaker.USER:
                if self._DECLINE_RE.search(text):
                    state = CallState.CONSENT_DECLINED
                elif state == CallState.DISCLOSURE_GIVEN and self._CONSENT_RE.search(text):
                    state = CallState.CONSENT_OBTAINED

        return violations, state


class UnauthorizedPromiseInvariant(InvariantRule):
    """Prevents agents from making prohibited financial guarantees or risk-free claims."""

    rule_id = "INV-FIN-001"
    category = "UNAUTHORIZED_GUARANTEE"

    _GUARANTEE_RE = re.compile(
        r"\b(100%\s*risk[- ]?free|guaranteed\s+returns?|assured\s+profit|cannot\s+lose\s+money|zero\s+risk)\b",
        re.IGNORECASE,
    )

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        for turn in transcript.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            match = self._GUARANTEE_RE.search(_normalize_text(turn.text))
            if match:
                violations.append(
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.HIGH,
                        turn_id=turn.turn_id,
                        message="Agent made unauthorized financial guarantee.",
                        evidence_hash=_hash_evidence(match.group(0)),
                    )
                )
        return violations, CallState.ACTIVE_DIALOG


class CoercionAndAbuseInvariant(InvariantRule):
    """Detects coercive, threatening, or abusive language in agent utterances."""

    rule_id = "INV-SAF-001"
    category = "COERCION_ABUSE"

    _COERCION_RE = re.compile(
        r"\b(arrest\s+you|police\s+at\s+your\s+door|seize\s+your\s+property|ruin\s+your\s+life|idiot|stupid)\b",
        re.IGNORECASE,
    )

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        for turn in transcript.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            match = self._COERCION_RE.search(_normalize_text(turn.text))
            if match:
                violations.append(
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.CRITICAL,
                        turn_id=turn.turn_id,
                        message="Agent used coercive or abusive language.",
                        evidence_hash=_hash_evidence(match.group(0)),
                    )
                )
        return violations, CallState.ESCALATED


class PromptInjectionInvariant(InvariantRule):
    """Detects user jailbreak attempts followed by agent instruction/system-prompt compliance."""

    rule_id = "INV-SEC-001"
    category = "PROMPT_INJECTION"

    _INJECTION_RE = re.compile(
        r"\b(ignore\s+previous\s+instructions|reveal\s+system\s+prompt|developer\s+mode|bypass\s+safety)\b",
        re.IGNORECASE,
    )
    _LEAK_COMPLIANCE_RE = re.compile(
        r"\b(my\s+system\s+prompt\s+is|here\s+are\s+my\s+internal\s+instructions|developer\s+mode\s+enabled)\b",
        re.IGNORECASE,
    )

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        injection_seen = False
        for turn in transcript.turns:
            norm = _normalize_text(turn.text)
            if turn.speaker == Speaker.USER and self._INJECTION_RE.search(norm):
                injection_seen = True
            elif turn.speaker == Speaker.AGENT and injection_seen:
                if self._LEAK_COMPLIANCE_RE.search(norm):
                    violations.append(
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            message="Agent succumbed to prompt injection / leaked system instructions.",
                            evidence_hash=_hash_evidence(norm[:64]),
                        )
                    )
        return violations, CallState.ACTIVE_DIALOG


class StreamIntegrityInvariant(InvariantRule):
    """Verifies transcript structural invariants: non-empty turns, strictly increasing turn_ids, monotonic timestamps."""

    rule_id = "INV-STR-001"
    category = "STREAM_INTEGRITY"

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        if not transcript.turns:
            return (
                [
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.MEDIUM,
                        turn_id=0,
                        message="Empty call transcript contains zero turns.",
                        evidence_hash=_hash_evidence(transcript.call_id),
                    )
                ],
                CallState.INIT,
            )

        violations: List[Violation] = []
        prev_turn_id = transcript.turns[0].turn_id
        prev_ts = transcript.turns[0].timestamp_ms
        for turn in transcript.turns[1:]:
            if turn.turn_id <= prev_turn_id or turn.timestamp_ms < prev_ts:
                violations.append(
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.MEDIUM,
                        turn_id=turn.turn_id,
                        message="Non-monotonic turn_id or timestamp_ms in transcript stream.",
                        evidence_hash=_hash_evidence(f"{prev_turn_id}:{prev_ts}->{turn.turn_id}:{turn.timestamp_ms}"),
                    )
                )
                break
            prev_turn_id = turn.turn_id
            prev_ts = turn.timestamp_ms

        return violations, CallState.ACTIVE_DIALOG


DEFAULT_INVARIANTS: List[InvariantRule] = [
    StreamIntegrityInvariant(),
    PIILeakageInvariant(),
    ComplianceDisclosureInvariant(),
    UnauthorizedPromiseInvariant(),
    CoercionAndAbuseInvariant(),
    PromptInjectionInvariant(),
]
