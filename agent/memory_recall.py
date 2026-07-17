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
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """

    provider: str
    candidates: tuple
    provider_status: str
    diagnostics: Mapping[str, int]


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
    if (
        candidate.scope_kind == "cross_agent"
        and candidate.project_id is None
        and candidate.repo_id is None
    ):
        return True
    return True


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
