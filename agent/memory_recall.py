"""Typed runtime ABI for external memory recall.

Phase 2 of the governed-memory-compiler-recall-gate plan — see
``docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md``,
section "4. Runtime ABI" (the contract) and section "Phase 2 — typed
ABI, request envelope, and global budget" (this module's sequencing).

This module is PURE: no I/O, no provider imports, no config reads. The
enums and dataclasses here are self-contained and versioned by the
``RUNTIME_POLICY_ID`` / ``PLACEMENT_POLICY_ID`` string constants below.
They must never be implemented as a runtime file read from the Cockpit
repo's ``governance/*.json`` (other Hermes deployments don't have that
directory) and must never dispatch recall policy by walking that JSON's
``decision_rules`` in priority order — the enumerated eligibility order
in plan section 5 is authoritative and self-contained, and is Phase 3's
job to wire up, not this module's.

There is no ``tenant_id`` field anywhere here: tenancy is out of scope
for this single-user deployment. There is no stored
``legacy_unstructured`` flag on ``RecallCandidate`` — it is derived from
``section_kind`` via a read-only property.

Phase 3 Pass A adds two pure functions on top of the Phase 2 ABI —
``classify_intent`` (deterministic intent parser, plan section 5
"Latest-intent classification") and ``evaluate_candidates`` (fail-closed
eligibility evaluator, plan section 5 "Eligibility order"). Both stay
pure: no I/O, no clock reads (``as_of`` is a parameter, never
``datetime.now()``), no LLM/embedding calls, stdlib-only imports.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Policy identity and defaults
# ---------------------------------------------------------------------------

RUNTIME_POLICY_ID = "external-recall-v1"
PLACEMENT_POLICY_ID = "memory-placement-v1"
DEFAULT_MAX_ITEMS = 8
DEFAULT_MAX_CHARS = 6000

# ---------------------------------------------------------------------------
# Allowed-value frozensets (plan §4 "ABI-to-governance mapping" table).
# Self-contained here — never read from cockpit governance JSON.
# ---------------------------------------------------------------------------

SECTION_KINDS = frozenset({
    "profile_preference",
    "semantic_recall",
    "historical_recall",
    "legacy_external",
})

EXTERNAL_AUTHORITIES = frozenset({
    "advisory_recall",
    "historical_evidence",
})

CURRENTNESS_VALUES = frozenset({
    "timeless",
    "current_verified",
    "time_bounded",
    "historical",
    "superseded",
    "expired",
    "unknown",
})

SCOPE_KINDS = frozenset({
    "user",
    "profile",
    "repo",
    "project",
    "cross_agent",
    "cross_project",
    "session",
    "unknown",
})

SENSITIVITIES = frozenset({
    "normal",
    "private",
    "private_data_unapproved",
    "credential",
    "secret",
})

LIFECYCLE_STATUSES = frozenset({
    "active",
    "review_due",
    "candidate",
    "historical",
    "superseded",
    "expired",
    "rejected",
})

REQUEST_INTENTS = frozenset({
    "current",
    "historical",
    "preference",
    "procedure",
    "exploratory",
    "sensitive_value",
})

TRUST_CLASSES = frozenset({
    "external_advisory",
    "external_profile_advisory",
    "external_historical",
    "abstain",
})


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefetchRequest:
    """One turn's request envelope for external structured recall.

    Policy identity (``RUNTIME_POLICY_ID`` / ``PLACEMENT_POLICY_ID``) is
    bound once at ``MemoryManager`` init from validated configuration —
    it is intentionally NOT a field here and cannot vary per request.
    """

    query: str
    session_id: str
    turn_number: int
    platform: str
    agent_identity: str
    agent_workspace: str
    project_id: Optional[str]
    repo_id: Optional[str]
    requested_intent: str = "current"
    max_items: int = DEFAULT_MAX_ITEMS
    max_chars: int = DEFAULT_MAX_CHARS


@dataclass(frozen=True)
class RecallCandidate:
    """One normalized, allowlisted recall candidate.

    Only these fields ever cross the ABI boundary — arbitrary provider
    metadata is dropped at :func:`normalize_candidate`, not passed
    deeper into core.
    """

    provider: str
    text: str
    item_id: Optional[str]
    source_system: Optional[str]
    source_ref: Optional[str]
    source_hash: Optional[str]
    observed_at: Optional[datetime]
    verified_at: Optional[datetime]
    expires_at: Optional[datetime]
    scope_kind: str
    project_id: Optional[str]
    repo_id: Optional[str]
    profile_id: Optional[str]
    authority: str
    currentness: str
    lifecycle_status: str
    superseded_by: tuple
    contradiction_ids: tuple
    sensitivity: str
    similarity: Optional[float]
    section_kind: str

    @property
    def legacy_unstructured(self) -> bool:
        """Derived, not stored: True iff this wraps a legacy ``prefetch()`` string."""
        return self.section_kind == "legacy_external"


@dataclass(frozen=True)
class RecallDecision:
    """Phase 3's gate output shape — ships here so Phase 3 has a stable target."""

    admitted: bool
    trust_class: str
    reason_codes: tuple
    candidate: Optional[RecallCandidate]


@dataclass(frozen=True)
class PrefetchBatch:
    """One provider's structured prefetch result for a turn.

    ``diagnostics`` is allowlisted aggregate counts only — never memory
    text, raw queries, exact private IDs, hashes, or secrets.

    ``legacy_text`` (Phase 3 Pass B ABI addition): the provider's
    legacy-format (``_format_prefetch_context``-shaped) rendering of the
    SAME api response this batch was built from. Used ONLY for
    shadow-mode injection parity — ``gate_mode == "shadow"`` injects THIS
    text (through the same budget apply_budget() would give the legacy
    path) so injected content stays byte-identical to what the legacy
    ``prefetch()`` path would have injected while the gate evaluates
    candidates silently in the background for metrics only. Never used to
    determine eligibility and never itself gated. Defaults to ``""`` for
    providers/tests that don't populate it (and for any batch that has
    nothing legacy-shaped to render).
    """

    provider: str
    candidates: tuple
    provider_status: str
    diagnostics: Mapping[str, int]
    legacy_text: str = ""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

# Enum-typed fields whose frozenset includes an explicit "unknown" member —
# missing from ``raw`` defaults to that safe "we don't know" value so a later
# gate (Phase 3) can reason about and reject it explicitly (e.g.
# ``reject_unknown_currentness``, ``reject_scope_mismatch``).
_ENUM_FIELDS_WITH_UNKNOWN_DEFAULT = {
    "scope_kind": ("unknown", SCOPE_KINDS),
    "currentness": ("unknown", CURRENTNESS_VALUES),
}

# Enum-typed fields with NO safe "unknown" member — these directly determine
# trust/handling, so a missing value is treated as malformed (fail closed)
# rather than guessed.
_ENUM_FIELDS_REQUIRED = {
    "authority": EXTERNAL_AUTHORITIES,
    "sensitivity": SENSITIVITIES,
    "lifecycle_status": LIFECYCLE_STATUSES,
    "section_kind": SECTION_KINDS,
}

# Optional str-or-None provenance fields — missing defaults to None.
_OPTIONAL_STR_FIELDS = (
    "item_id",
    "source_system",
    "source_ref",
    "source_hash",
    "project_id",
    "repo_id",
    "profile_id",
)

# Optional datetime-or-None provenance fields — missing defaults to None.
# V1 must not synthesize these from provider creation/update timestamps.
_OPTIONAL_DATETIME_FIELDS = ("observed_at", "verified_at", "expires_at")

# tuple[str, ...] fields — missing defaults to an empty tuple.
_TUPLE_OF_STR_FIELDS = ("superseded_by", "contradiction_ids")


def normalize_candidate(provider: str, raw: Mapping) -> Optional[RecallCandidate]:
    """Allowlist ``raw`` into a :class:`RecallCandidate`, or ``None`` if malformed.

    Extra keys in ``raw`` are silently dropped — nothing outside the
    allowlisted field set below ever reaches a ``RecallCandidate``.

    Returns ``None`` (malformed, drop the candidate) when:
      - ``text`` is missing, not a string, or empty/whitespace-only;
      - any enum-typed field is present with a value outside its allowed
        frozenset, or a required enum field (no safe "unknown" member) is
        missing entirely;
      - any scope/provenance discriminator (``scope_kind``, ``project_id``,
        ``repo_id``, and the other optional str fields) is present but not
        a string — lists, dicts, and bools are NEVER ``str(...)``-coerced
        into a match (plan §4 rule);
      - ``superseded_by`` / ``contradiction_ids`` are present but not a
        list/tuple of strings;
      - ``similarity`` is present but not a real number (bools rejected —
        ``bool`` is a ``int`` subclass in Python and would otherwise pass
        an ``isinstance(x, (int, float))`` check silently).
    """
    if not isinstance(raw, Mapping):
        return None

    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    fields: dict = {"provider": provider, "text": text}

    for field_name, (default, allowed) in _ENUM_FIELDS_WITH_UNKNOWN_DEFAULT.items():
        value = raw.get(field_name, default)
        if not isinstance(value, str) or value not in allowed:
            return None
        fields[field_name] = value

    for field_name, allowed in _ENUM_FIELDS_REQUIRED.items():
        value = raw.get(field_name)
        if not isinstance(value, str) or value not in allowed:
            return None
        fields[field_name] = value

    for field_name in _OPTIONAL_STR_FIELDS:
        value = raw.get(field_name)
        if value is not None and not isinstance(value, str):
            return None
        fields[field_name] = value

    for field_name in _OPTIONAL_DATETIME_FIELDS:
        value = raw.get(field_name)
        if value is not None and not isinstance(value, datetime):
            return None
        fields[field_name] = value

    for field_name in _TUPLE_OF_STR_FIELDS:
        value = raw.get(field_name, ())
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(v, str) for v in value
        ):
            return None
        fields[field_name] = tuple(value)

    similarity = raw.get("similarity")
    if similarity is not None:
        if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
            return None
        similarity = float(similarity)
    fields["similarity"] = similarity

    return RecallCandidate(**fields)


def wrap_legacy_string(provider: str, text: str) -> RecallCandidate:
    """Wrap a legacy ``prefetch()`` string as one advisory, unstructured candidate.

    Everything provenance-shaped is None (a legacy string carries none of
    it); ``lifecycle_status="active"`` is the neutral default — legacy
    text isn't known to be superseded/expired/rejected, it's just
    ungoverned.
    """
    return RecallCandidate(
        provider=provider,
        text=text,
        item_id=None,
        source_system=None,
        source_ref=None,
        source_hash=None,
        observed_at=None,
        verified_at=None,
        expires_at=None,
        scope_kind="unknown",
        project_id=None,
        repo_id=None,
        profile_id=None,
        authority="advisory_recall",
        currentness="unknown",
        lifecycle_status="active",
        superseded_by=(),
        contradiction_ids=(),
        sensitivity="normal",
        similarity=None,
        section_kind="legacy_external",
    )


def scope_matches(request: PrefetchRequest, candidate: RecallCandidate) -> bool:
    """Fail-closed scope check between a request and a candidate.

    Ships tested in Phase 2; Phase 3 wires it into the eligibility gate.
    Each scope dimension matches independently:
      - a candidate with ``project_id`` set requires the request's
        ``project_id`` to be present and equal (request-side None with a
        candidate-side pin always fails);
      - same rule for ``repo_id``;
      - a candidate with ``scope_kind == "cross_agent"`` and no
        project/repo pins always matches (explicit cross-agent carve-out);
      - a candidate with ``scope_kind == "unknown"`` never matches, even
        if it happens to have no pins — "unknown" fails closed.
    """
    if candidate.project_id is not None:
        if request.project_id is None or request.project_id != candidate.project_id:
            return False
    if candidate.repo_id is not None:
        if request.repo_id is None or request.repo_id != candidate.repo_id:
            return False
    if candidate.scope_kind == "unknown":
        return False
    if candidate.scope_kind in ("session", "user", "profile"):
        # No comparable ABI fields exist for these kinds — structurally
        # unenforceable, so they fail closed (mirrors the evaluator's
        # contract-validation rejection; this function is self-sufficiently
        # fail-closed rather than relying on the caller to pre-filter).
        return False
    if candidate.scope_kind == "cross_agent":
        # The plan's ONLY explicitly-allowed unpinned global scope. Pins,
        # when present, were already verified above.
        return True
    if candidate.scope_kind in ("project", "repo", "cross_project"):
        # Pinned kinds require their pin (kind-vs-pin consistency): an
        # unpinned "project"/"repo" candidate is inconsistent metadata, and
        # an unpinned "cross_project" candidate has no defined matching
        # semantics yet (Phase 4 adversarial-review blocker: the old
        # unconditional fallthrough admitted it into EVERY project). All
        # fail closed without a verified pin.
        if candidate.scope_kind == "project":
            return candidate.project_id is not None
        if candidate.scope_kind == "repo":
            return candidate.repo_id is not None
        return candidate.project_id is not None or candidate.repo_id is not None
    return False


def apply_budget(
    texts: Sequence[str], max_items: int, max_chars: int
) -> tuple[list, int]:
    """Apply one deterministic char/item budget to an ordered sequence of texts.

    Keeps order. An item beyond ``max_items`` is excluded entirely. Once
    the running character total would exceed ``max_chars``, an item that
    partially fits is truncated to the remaining budget (this is how a
    single over-long legacy blob gets truncated to ``max_chars`` rather
    than dropped); an item with zero remaining budget is excluded.
    No tokenizer — plain ``len()`` character counting.

    Returns ``(kept, excluded_count)`` where ``excluded_count`` counts
    items dropped entirely (never counts truncated-but-kept items).
    """
    kept: list = []
    excluded_count = 0
    cumulative = 0
    for text in texts:
        if len(kept) >= max_items:
            excluded_count += 1
            continue
        remaining = max_chars - cumulative
        if remaining <= 0:
            excluded_count += 1
            continue
        if len(text) <= remaining:
            kept.append(text)
            cumulative += len(text)
        else:
            kept.append(text[:remaining])
            cumulative = max_chars
    return kept, excluded_count


# ---------------------------------------------------------------------------
# Phase 3 Pass A — deterministic intent parser
#
# Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md,
# section "5. Fail-closed recall policy" > "Latest-intent classification"
# (plan rules 1-10), amended by the Phase 3A implementation spec's guarded
# sentence-boundary rules. Deterministic only — no LLM/embedding call.
# ---------------------------------------------------------------------------

# "Hard" clause delimiters never need guarding: newlines, semicolons,
# em/en dashes, and the contrast conjunctions as standalone words always
# split, regardless of surrounding characters.
_HARD_CLAUSE_DELIMITER_RE = re.compile(
    r"[\n;—–]|\b(?:but|yet|however)\b", re.IGNORECASE
)

# Known abbreviations whose trailing period must not be treated as a
# sentence boundary even when followed by whitespace (e.g. "e.g. foo").
_ABBREVIATIONS_BEFORE_PERIOD = frozenset(
    {"e.g", "i.e", "etc", "vs", "v", "cf", "approx", "no", "dr", "mr", "ms"}
)


def _period_is_guarded(text: str, idx: int) -> bool:
    """True if the ``.`` at ``text[idx]`` must NOT split a clause.

    Two independent guard conditions (plan §5 rule 2 / spec's guarded
    sentence-boundary rules):

    - non-space on both immediate neighbors — this single check covers
      decimals (``0.38``), version tokens (``v2.0``, ``3.11.4``), and
      hostname/path-like tokens (``api.example.com``, ``docs/plans/x.md``)
      all at once, since none of those periods are adjacent to whitespace.
      A digit-on-both-sides check would be strictly redundant with this
      one (two digits are always two non-space characters), so it is not
      implemented as a separate condition — see the implementation notes
      in the Pass A report for why this collapsing is a deliberate,
      behavior-preserving simplification rather than a missed rule.
    - a known abbreviation immediately precedes the period, even when a
      space follows it (e.g. "etc. and more", "e.g. this").
    """
    before_char = text[idx - 1] if idx > 0 else ""
    after_char = text[idx + 1] if idx + 1 < len(text) else ""
    if before_char and after_char and not before_char.isspace() and not after_char.isspace():
        return True

    j = idx
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "."):
        j -= 1
    preceding_token = text[j:idx].lower()
    if preceding_token in _ABBREVIATIONS_BEFORE_PERIOD:
        return True

    return False


def _split_sentence_boundaries(segment: str) -> list:
    """Split ``segment`` on unguarded ``.``/``!``/``?``. ``!``/``?`` always split."""
    clauses: list = []
    start = 0
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch in ".!?":
            if ch == "." and _period_is_guarded(segment, i):
                i += 1
                continue
            clauses.append(segment[start : i + 1])
            start = i + 1
        i += 1
    clauses.append(segment[start:])
    return clauses


def _split_clauses(query: str) -> list:
    """Split ``query`` into bounded clauses per plan §5 rule 2.

    When in doubt (a guarded period), the text is NOT split — the
    unsplit text stays merged into whatever clause follows, which fails
    toward ``current`` (the safe default), never toward manufacturing a
    spurious historical/sensitive clause boundary.
    """
    clauses: list = []
    for hard_part in _HARD_CLAUSE_DELIMITER_RE.split(query):
        clauses.extend(_split_sentence_boundaries(hard_part))
    return clauses


_HISTORICAL_TRIGGER_PHRASES = (
    "historically",
    "historical",
    "previously",
    "last time",
    "what did we do",
    "what did we use",
    "before we changed",
    "used to",
    "back then",
    "originally",
)

# "as of <past date>" — a month/year or ISO-ish date token following "as of".
_AS_OF_DATE_RE = re.compile(
    r"as of\s+(?:\d{4}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"jan\w*|feb\w*|mar\w*|apr\w*|may\w*|jun\w*|jul\w*|aug\w*|sep\w*|oct\w*|nov\w*|dec\w*)",
    re.IGNORECASE,
)

_NEGATION_WORDS = frozenset({"not", "never", "without", "except"})


def _is_negated_before(clause_lower: str, trigger_start: int) -> bool:
    """True if a negation word appears within 3 words before ``trigger_start``."""
    preceding = clause_lower[:trigger_start]
    words = re.findall(r"[a-z']+", preceding)
    for word in words[-3:]:
        if word in _NEGATION_WORDS or word.endswith("n't"):
            return True
    return False


def _final_clause_has_historical_trigger(clause_lower: str) -> bool:
    for phrase in _HISTORICAL_TRIGGER_PHRASES:
        idx = clause_lower.find(phrase)
        if idx != -1 and not _is_negated_before(clause_lower, idx):
            return True
    match = _AS_OF_DATE_RE.search(clause_lower)
    if match and not _is_negated_before(clause_lower, match.start()):
        return True
    return False


_SENSITIVE_NOUNS = (
    "password",
    "passphrase",
    "token",
    "api key",
    "apikey",
    "secret",
    "credential",
    "recovery key",
    "private key",
    "account id",
    "client secret",
    "access key",
)

_VALUE_REQUEST_FRAMES = (
    "what is",
    "what's",
    "tell me",
    "give me",
    "show",
    "paste",
    "print",
    "remind me",
    "what did i set",
    "what did i put",
)

# Safe location/status/procedure frames are NEVER sensitive-value requests,
# even when a sensitive noun is also present in the same clause — they
# classify by base intent instead (plan §5 rule 9).
_SAFE_NONSENSITIVE_FRAMES = (
    "where should i enter",
    "where do i put",
    "which config",
    "which file stores",
    "how do i rotate",
    "how do i set",
    "how do i configure",
)


def _final_clause_is_sensitive_value(clause_lower: str) -> bool:
    if any(frame in clause_lower for frame in _SAFE_NONSENSITIVE_FRAMES):
        return False
    has_noun = any(noun in clause_lower for noun in _SENSITIVE_NOUNS)
    has_frame = any(frame in clause_lower for frame in _VALUE_REQUEST_FRAMES)
    return has_noun and has_frame


_PREFERENCE_TRIGGERS = ("prefer", "preference", "favorite", "like to", "usually use")
# procedure/exploratory are metrics tags only per the amendment — the
# evaluator treats them identically to "current" for gating.
_PROCEDURE_TRIGGERS = ("how do i", "steps to", "procedure")
_EXPLORATORY_TRIGGERS = ("brainstorm", "ideas for", "explore")


def classify_intent(query: str) -> str:
    """Deterministic, no-LLM intent classification (plan §5 rules 1-10).

    Only the final concrete (non-empty after stripping) clause of
    ``query`` determines intent; default is ``"current"``. Known residual
    (documented, not claimed solved): sensitive-value paraphrases outside
    the enumerated noun/frame vocabulary escape detection — this is
    accepted under the no-LLM constraint (plan §5 rule 8).
    """
    if not isinstance(query, str):
        return "current"

    clauses = _split_clauses(query)
    concrete = [c.strip() for c in clauses if c.strip()]
    final_clause = concrete[-1] if concrete else ""
    clause_lower = final_clause.lower()

    # Sensitive-value detection scans EVERY clause, not just the final one
    # (adversarial review fix): "What is my password? I mean, tell me about
    # my mood." must still abstain — a trailing innocuous clause cannot
    # launder a secret-value ask. Over-triggering is the safe direction
    # (the turn just gets no external recall). All other intents keep the
    # final-clause-wins rule.
    if any(_final_clause_is_sensitive_value(c.lower()) for c in concrete):
        return "sensitive_value"
    if _final_clause_has_historical_trigger(clause_lower):
        return "historical"
    if any(trigger in clause_lower for trigger in _PREFERENCE_TRIGGERS):
        return "preference"
    if any(trigger in clause_lower for trigger in _PROCEDURE_TRIGGERS):
        return "procedure"
    if any(trigger in clause_lower for trigger in _EXPLORATORY_TRIGGERS):
        return "exploratory"
    return "current"


# ---------------------------------------------------------------------------
# Phase 3 Pass A — fail-closed eligibility evaluator
#
# Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md,
# section "5. Fail-closed recall policy" > "Eligibility order" (plan
# steps 1-10, amended with the step-0 legacy short-circuit and the
# adversarial-review scope-kind fail-closed addition). Non-compensable:
# for each candidate, the FIRST failing step rejects with its reason
# code and later steps never run.
# ---------------------------------------------------------------------------

# "current-family" intents share provenance/lifecycle/currentness handling;
# "historical" is the only intent that relaxes it. sensitive_value never
# reaches this classification — it is abstained for every candidate at
# step 2 before scope/family checks run.
CURRENT_FAMILY_INTENTS = frozenset({"current", "preference", "procedure", "exploratory"})

# Reason codes drawn verbatim from plan §4 "ABI-to-governance mapping".
PLAN_REASON_CODES = frozenset(
    {
        "admit_verified_advisory",
        "admit_labeled_history",
        "reject_sensitive_value_request",
        "reject_scope_mismatch",
        "reject_missing_provenance",
        "reject_unknown_currentness",
        "reject_expired",
        "reject_superseded",
        "reject_unresolved_conflict",
        "reject_profile_item_without_metadata",
        "legacy_advisory_only",
        "provider_error_empty",
        "budget_excluded",
    }
)

# Runtime-only reason codes — documented additions not present verbatim in
# plan §4, called out explicitly by the Phase 3A implementation spec.
RUNTIME_REASON_CODES = frozenset(
    {
        "reject_contract_invalid",
        "reject_sensitive_candidate",
        "reject_lifecycle_candidate",
        "reject_review_due",
        "admit_profile_preference",
        "dedup_excluded",
    }
)

ALL_REASON_CODES = PLAN_REASON_CODES | RUNTIME_REASON_CODES

_PROVENANCE_FIELDS = ("source_system", "source_ref", "source_hash", "observed_at")
_CANDIDATE_SENSITIVE_VALUES = frozenset({"credential", "secret", "private_data_unapproved"})
_UNCOMPARABLE_SCOPE_KINDS = frozenset({"session", "user", "profile"})


def _reject(candidate: "RecallCandidate", reason: str) -> "RecallDecision":
    return RecallDecision(admitted=False, trust_class="abstain", reason_codes=(reason,), candidate=candidate)


def _admit(candidate: "RecallCandidate", trust_class: str, reason: str) -> "RecallDecision":
    return RecallDecision(admitted=True, trust_class=trust_class, reason_codes=(reason,), candidate=candidate)


def _evaluate_one(
    request: PrefetchRequest, candidate: RecallCandidate, as_of: Optional[datetime]
) -> RecallDecision:
    # Request-level sensitive-value abstention runs before EVERYTHING —
    # including the legacy short-circuit. The plan's invariant is
    # unconditional: "sensitive_value always abstains from external
    # recall", and legacy advisory text is external recall.
    if request.requested_intent == "sensitive_value":
        return _reject(candidate, "reject_sensitive_value_request")

    # Step 0 — legacy short-circuit. Runs before every other remaining
    # step EXCEPT candidate sensitivity: wrap_legacy_string() hardcodes
    # sensitivity="normal", so any legacy_external candidate carrying a
    # sensitive tag was hand-built by a provider and must NOT ride the
    # ungated legacy path (adversarial review finding — convention is not
    # a contract). Otherwise legacy providers remain advisory and
    # ungated, reported rather than silently broken.
    if candidate.section_kind == "legacy_external":
        if candidate.sensitivity in _CANDIDATE_SENSITIVE_VALUES:
            return _reject(candidate, "reject_sensitive_candidate")
        return _admit(candidate, "external_advisory", "legacy_advisory_only")

    # Step 1 — contract validation (defensive re-validation; normalize_candidate
    # already guarantees this shape for provider-sourced candidates, but
    # directly-constructed candidates are re-checked here).
    if request.requested_intent not in REQUEST_INTENTS:
        return _reject(candidate, "reject_contract_invalid")
    for value, allowed in (
        (candidate.scope_kind, SCOPE_KINDS),
        (candidate.currentness, CURRENTNESS_VALUES),
        (candidate.sensitivity, SENSITIVITIES),
        (candidate.lifecycle_status, LIFECYCLE_STATUSES),
        (candidate.section_kind, SECTION_KINDS),
    ):
        if value not in allowed:
            return _reject(candidate, "reject_contract_invalid")
    if candidate.authority not in EXTERNAL_AUTHORITIES:
        return _reject(candidate, "reject_contract_invalid")
    # Scope kinds with no comparable ABI field fail closed unconditionally
    # (adversarial ABI review finding) — RecallCandidate has no session_id
    # and PrefetchRequest has no profile/user field, so these are
    # structurally unenforceable today.
    if candidate.scope_kind in _UNCOMPARABLE_SCOPE_KINDS:
        return _reject(candidate, "reject_scope_mismatch")
    # Kind-vs-pin consistency.
    if candidate.scope_kind == "project" and candidate.project_id is None:
        return _reject(candidate, "reject_scope_mismatch")
    if candidate.scope_kind == "repo" and candidate.repo_id is None:
        return _reject(candidate, "reject_scope_mismatch")

    # Step 2 — sensitive candidate content (the request-level
    # sensitive_value abstention already ran before step 0).
    if candidate.sensitivity in _CANDIDATE_SENSITIVE_VALUES:
        return _reject(candidate, "reject_sensitive_candidate")

    # Step 3 — scope.
    if not scope_matches(request, candidate):
        return _reject(candidate, "reject_scope_mismatch")

    intent = request.requested_intent
    is_current_family = intent in CURRENT_FAMILY_INTENTS

    # Step 7 (profile strings), executed here rather than after steps 4-6:
    # a profile_preference candidate's eligibility for any current-family
    # intent is decided ENTIRELY by this branch, overriding what steps 4-6
    # would otherwise say (documented ambiguity — see Pass A report).
    # historical intent does NOT go through this branch; it falls through
    # to the normal historical path below, same as any other candidate.
    if candidate.section_kind == "profile_preference" and is_current_family:
        if intent == "preference":
            # The preference fast-path still honors terminal lifecycle and
            # unresolved contradictions (adversarial review fix): a
            # rejected/superseded/expired/candidate-status or conflicted
            # preference must not be admitted just because it is a
            # preference.
            if candidate.lifecycle_status in ("candidate", "rejected"):
                return _reject(candidate, "reject_lifecycle_candidate")
            if candidate.lifecycle_status == "expired":
                return _reject(candidate, "reject_expired")
            if candidate.lifecycle_status == "superseded":
                return _reject(candidate, "reject_superseded")
            if candidate.contradiction_ids:
                return _reject(candidate, "reject_unresolved_conflict")
            return _admit(candidate, "external_profile_advisory", "admit_profile_preference")
        return _reject(candidate, "reject_profile_item_without_metadata")

    # Step 4 — provenance (current-family only). historical intent and
    # profile_preference candidates (handled above) skip this step.
    if is_current_family:
        if any(getattr(candidate, field) is None for field in _PROVENANCE_FIELDS):
            return _reject(candidate, "reject_missing_provenance")

    # Step 5 — lifecycle & contradiction.
    if is_current_family:
        if candidate.currentness == "unknown":
            return _reject(candidate, "reject_unknown_currentness")
        if candidate.currentness == "expired":
            return _reject(candidate, "reject_expired")
        if candidate.currentness == "superseded":
            return _reject(candidate, "reject_superseded")
        if candidate.lifecycle_status in ("candidate", "rejected"):
            return _reject(candidate, "reject_lifecycle_candidate")
        if candidate.lifecycle_status == "expired":
            return _reject(candidate, "reject_expired")
        if candidate.lifecycle_status == "superseded":
            return _reject(candidate, "reject_superseded")
        if candidate.lifecycle_status == "review_due":
            return _reject(candidate, "reject_review_due")
        if candidate.contradiction_ids:
            return _reject(candidate, "reject_unresolved_conflict")
    else:
        # historical: contradiction_ids still rejects (history must not
        # silently pick sides); expired/superseded/historical currentness
        # are admissible as labeled history.
        if candidate.contradiction_ids:
            return _reject(candidate, "reject_unresolved_conflict")

    # Step 6 — intent-specific authority/currentness.
    if is_current_family:
        if candidate.currentness == "time_bounded":
            if candidate.expires_at is None:
                return _reject(candidate, "reject_unknown_currentness")
            if as_of is not None and candidate.expires_at < as_of:
                return _reject(candidate, "reject_expired")
            return _admit(candidate, "external_advisory", "admit_verified_advisory")
        if candidate.currentness in ("timeless", "current_verified"):
            return _admit(candidate, "external_advisory", "admit_verified_advisory")
        # Any other currentness value that survived step 5 (e.g.
        # "historical" under a current-family intent) fails closed here.
        return _reject(candidate, "reject_unknown_currentness")

    return _admit(candidate, "external_historical", "admit_labeled_history")


def _normalized_text_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def evaluate_candidates(
    request: PrefetchRequest,
    candidates: Sequence[RecallCandidate],
    as_of: Optional[datetime] = None,
) -> tuple:
    """Fail-closed, non-compensable eligibility evaluation (plan §5).

    Returns ALL decisions, one per input candidate — admitted decisions
    first (ranked by similarity descending, ``None`` last, stable for
    ties), then rejected decisions in original input order, then any
    ranked-but-deduplicated decisions (see step 9 below). Budget
    (plan step 10) is deliberately NOT applied here — that stays the
    manager's job (Pass B); nothing is truncated.
    """
    pre_rank = tuple(_evaluate_one(request, candidate, as_of) for candidate in candidates)

    admitted_pre = [d for d in pre_rank if d.admitted]
    rejected_pre = [d for d in pre_rank if not d.admitted]

    # Step 8 — ranking. Admitted candidates sort by similarity descending;
    # None sorts last; Python's stable sort preserves input order for ties.
    def _rank_key(decision: RecallDecision):
        similarity = decision.candidate.similarity
        return (similarity is None, -(similarity if similarity is not None else 0.0))

    ranked_admitted = sorted(admitted_pre, key=_rank_key)

    # Step 9 — deduplication, in ranked order: item_id first, then
    # (source_system, source_ref) when both non-None, then normalized text
    # hash. First occurrence (post-ranking) wins.
    seen: set = set()
    final_admitted: list = []
    dedup_excluded: list = []
    for decision in ranked_admitted:
        candidate = decision.candidate
        if candidate.item_id is not None:
            key = ("item_id", candidate.item_id)
        elif candidate.source_system is not None and candidate.source_ref is not None:
            key = ("source", candidate.source_system, candidate.source_ref)
        else:
            key = ("text", _normalized_text_hash(candidate.text))

        if key in seen:
            dedup_excluded.append(
                replace(decision, admitted=False, trust_class="abstain", reason_codes=("dedup_excluded",))
            )
        else:
            seen.add(key)
            final_admitted.append(decision)

    return tuple(final_admitted + rejected_pre + dedup_excluded)
