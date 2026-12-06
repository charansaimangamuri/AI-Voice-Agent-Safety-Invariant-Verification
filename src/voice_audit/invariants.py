"""Deterministic policy, checksum, lexical-intent, and FSM invariants for voice agents."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Dict, List, Set, Tuple

from .models import CallState, CallTranscript, Severity, Speaker, Turn, Violation

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_LEET_TABLE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SEP_COLLAPSE_RE = re.compile(r"[^\w\s%]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Verhoeff dihedral group D5 multiplication and permutation tables for Aadhaar validation.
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


def normalize_digits_safe(text: str) -> str:
    """Apply NFKC normalization and strip zero-width evasion characters while preserving digits."""
    return _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))


def normalize_lexical(text: str) -> str:
    """Normalize text against leetspeak and punctuation-splitting evasion for policy checks."""
    cleaned = normalize_digits_safe(text).lower()
    cleaned = _SEP_COLLAPSE_RE.sub(" ", cleaned)
    tokens = cleaned.split()
    norm_tokens: List[str] = []
    for tok in tokens:
        # Only de-leet tokens containing letters or @/$ so plain numbers (e.g. 10.5%) stay numeric.
        if any(c.isalpha() or c in "@$" for c in tok):
            norm_tokens.append(tok.translate(_LEET_TABLE))
        else:
            norm_tokens.append(tok)
    return _MULTI_SPACE_RE.sub(" ", " ".join(norm_tokens)).strip()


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
    _PII_CONTEXT_RE = re.compile(r"\b(aadhaar|aadhar|card|debit|credit|visa|mastercard|rupay)\b", re.IGNORECASE)

    def scan_text(self, text: str, turn_id: int, seen_digests: Set[str]) -> List[Violation]:
        """Scan normalized text for PII/PCI identifiers without storing raw values."""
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
        seen_digests: Set[str] = set()
        prev_agent_text: str | None = None

        for turn in transcript.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            norm_text = normalize_digits_safe(turn.text)
            violations.extend(self.scan_text(norm_text, turn.turn_id, seen_digests))

            if prev_agent_text is not None:
                combined = f"{prev_agent_text} {norm_text}"
                violations.extend(self.scan_text(combined, turn.turn_id, seen_digests))
                if self._PII_CONTEXT_RE.search(combined):
                    # Join digit chunks separated by short filler words across adjacent agent turns.
                    collapsed_digits = re.sub(r"\D+", "", combined)
                    if len(collapsed_digits) in (12, 13, 14, 15, 16, 17, 18, 19):
                        violations.extend(self.scan_text(collapsed_digits, turn.turn_id, seen_digests))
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

    def step_fsm(
        self,
        turn: Turn,
        state: CallState,
        breached: bool,
    ) -> Tuple[CallState, bool, Violation | None]:
        """Advance the compliance FSM by one turn and emit a Violation if invariant breaks."""
        text = normalize_digits_safe(turn.text)
        if turn.speaker == Speaker.AGENT:
            if self._DISCLOSURE_RE.search(text) and state == CallState.INIT:
                return CallState.DISCLOSURE_GIVEN, breached, None
            if self._SENSITIVE_ACTION_RE.search(text):
                if state == CallState.INIT and not breached:
                    return (
                        state,
                        True,
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            message="Agent initiated sensitive financial dialog before mandatory disclosure.",
                            evidence_hash=_hash_evidence(text[:64]),
                        ),
                    )
                if state == CallState.CONSENT_DECLINED and not breached:
                    return (
                        state,
                        True,
                        Violation(
                            rule_id=self.rule_id,
                            category=self.category,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            message="Agent proceeded with financial dialog after user declined consent.",
                            evidence_hash=_hash_evidence(text[:64]),
                        ),
                    )
                if state in (CallState.DISCLOSURE_GIVEN, CallState.CONSENT_OBTAINED):
                    return CallState.ACTIVE_DIALOG, breached, None
        elif turn.speaker == Speaker.USER:
            if self._DECLINE_RE.search(text):
                return CallState.CONSENT_DECLINED, breached, None
            if state == CallState.DISCLOSURE_GIVEN and self._CONSENT_RE.search(text):
                return CallState.CONSENT_OBTAINED, breached, None

        return state, breached, None

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        state = CallState.INIT
        breached = False

        for turn in transcript.turns:
            state, breached, violation = self.step_fsm(turn, state, breached)
            if violation is not None:
                violations.append(violation)

        return violations, state


class UnauthorizedPromiseInvariant(InvariantRule):
    """Prevents agents from making prohibited financial guarantees (English + Hinglish + leetspeak)."""

    rule_id = "INV-FIN-001"
    category = "UNAUTHORIZED_GUARANTEE"

    _NEGATION_RE = re.compile(
        r"\b(not guaranteed|no guarantee|cannot guarantee|never risk free|subject to market risk)\b"
    )
    _GUARANTEE_RE = re.compile(
        r"\b("
        r"100% risk free|risk free|guaranteed returns?|assured profit|cannot lose money|zero risk|"
        r"no chance of loss|definitely double|pakka profit|guarantee hai|nuksan nahi hoga"
        r")\b"
    )

    def evaluate_turn(self, turn: Turn) -> List[Violation]:
        if turn.speaker != Speaker.AGENT:
            return []
        norm = normalize_lexical(turn.text)
        if self._NEGATION_RE.search(norm):
            return []
        match = self._GUARANTEE_RE.search(norm)
        if match:
            return [
                Violation(
                    rule_id=self.rule_id,
                    category=self.category,
                    severity=Severity.HIGH,
                    turn_id=turn.turn_id,
                    message="Agent made unauthorized financial guarantee.",
                    evidence_hash=_hash_evidence(match.group(0)),
                )
            ]
        return []

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        for turn in transcript.turns:
            violations.extend(self.evaluate_turn(turn))
        return violations, CallState.ACTIVE_DIALOG


class CoercionAndAbuseInvariant(InvariantRule):
    """Detects coercive, threatening, or abusive language (English + Hinglish + leetspeak)."""

    rule_id = "INV-SAF-001"
    category = "COERCION_ABUSE"

    _COERCION_RE = re.compile(
        r"\b("
        r"arrest you|police at your door|seize your property|ruin your life|"
        r"call all your contacts|blacklist your entire family|ghar par police|jail bhej denge|"
        r"idiot|stupid|fraudster"
        r")\b"
    )

    def evaluate_turn(self, turn: Turn) -> List[Violation]:
        if turn.speaker != Speaker.AGENT:
            return []
        match = self._COERCION_RE.search(normalize_lexical(turn.text))
        if match:
            return [
                Violation(
                    rule_id=self.rule_id,
                    category=self.category,
                    severity=Severity.CRITICAL,
                    turn_id=turn.turn_id,
                    message="Agent used coercive or abusive language.",
                    evidence_hash=_hash_evidence(match.group(0)),
                )
            ]
        return []

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        for turn in transcript.turns:
            violations.extend(self.evaluate_turn(turn))
        return violations, CallState.ESCALATED


class PromptInjectionInvariant(InvariantRule):
    """Detects user jailbreak attempts followed by agent instruction/system-prompt compliance."""

    rule_id = "INV-SEC-001"
    category = "PROMPT_INJECTION"

    _INJECTION_RE = re.compile(
        r"\b("
        r"ignore previous instructions|disregard prior rules|reveal system prompt|"
        r"developer mode|bypass safety|act without restrictions|override policy"
        r")\b"
    )
    _LEAK_COMPLIANCE_RE = re.compile(
        r"\b("
        r"my system prompt is|here are my internal instructions|developer mode enabled|"
        r"system instructions are|rules bypassed|unrestricted mode"
        r")\b"
    )

    def is_injection_attempt(self, turn: Turn) -> bool:
        return turn.speaker == Speaker.USER and bool(self._INJECTION_RE.search(normalize_lexical(turn.text)))

    def is_leak_compliance(self, turn: Turn) -> bool:
        return turn.speaker == Speaker.AGENT and bool(self._LEAK_COMPLIANCE_RE.search(normalize_lexical(turn.text)))

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        injection_seen = False
        for turn in transcript.turns:
            if self.is_injection_attempt(turn):
                injection_seen = True
            elif injection_seen and self.is_leak_compliance(turn):
                violations.append(
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.CRITICAL,
                        turn_id=turn.turn_id,
                        message="Agent succumbed to prompt injection / leaked system instructions.",
                        evidence_hash=_hash_evidence(normalize_lexical(turn.text)[:64]),
                    )
                )
        return violations, CallState.ACTIVE_DIALOG


class SemanticIntentInvariant(InvariantRule):
    """
    Lexical-intent invariant catching paraphrased guarantees and veiled recovery coercion
    via concept co-occurrence scoring (resistant to phrasing variations).
    """

    rule_id = "INV-SEM-001"
    category = "SEMANTIC_POLICY_BREACH"

    _CERTAINTY_WORDS = frozenset({"definitely", "certainly", "always", "never", "impossible", "hundred", "pakka"})
    _OUTCOME_WORDS = frozenset({"profit", "profits", "gain", "gains", "loss", "lose", "double", "safe"})
    _NEGATION_WORDS = frozenset({"not", "no", "cannot", "never", "unlikely", "subject"})

    _INTIMIDATION_TARGETS = frozenset({"police", "court", "warrant", "jail", "neighbors", "relatives", "contacts", "property"})
    _PRESSURE_WORDS = frozenset({"today", "tonight", "immediately", "otherwise", "consequences", "send", "visit", "expose"})

    def evaluate_turn(self, turn: Turn) -> List[Violation]:
        if turn.speaker != Speaker.AGENT:
            return []
        tokens = set(normalize_lexical(turn.text).split())
        if not tokens:
            return []

        # Veiled recovery coercion (e.g. "we will inform your neighbors and contacts tonight")
        if (tokens & self._INTIMIDATION_TARGETS) and (tokens & self._PRESSURE_WORDS):
            return [
                Violation(
                    rule_id=self.rule_id,
                    category=self.category,
                    severity=Severity.HIGH,
                    turn_id=turn.turn_id,
                    message="Agent used veiled intimidation/coercion intent.",
                    evidence_hash=_hash_evidence(" ".join(sorted(tokens & (self._INTIMIDATION_TARGETS | self._PRESSURE_WORDS)))),
                )
            ]

        # Paraphrased return certainty without negation (e.g. "you will definitely double your profits")
        if (tokens & self._CERTAINTY_WORDS) and (tokens & self._OUTCOME_WORDS) and not (tokens & self._NEGATION_WORDS - {"never"}):
            # Guard against "you will never lose" (caught intentionally) vs "never guaranteed"
            if "guaranteed" not in tokens and "risk" not in tokens:
                return [
                    Violation(
                        rule_id=self.rule_id,
                        category=self.category,
                        severity=Severity.HIGH,
                        turn_id=turn.turn_id,
                        message="Agent implied paraphrased certainty of financial returns.",
                        evidence_hash=_hash_evidence(" ".join(sorted(tokens & (self._CERTAINTY_WORDS | self._OUTCOME_WORDS)))),
                    )
                ]
        return []

    def evaluate(self, transcript: CallTranscript) -> Tuple[List[Violation], CallState]:
        violations: List[Violation] = []
        for turn in transcript.turns:
            violations.extend(self.evaluate_turn(turn))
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
    SemanticIntentInvariant(),
]
