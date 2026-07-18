"""Phase 4 — production-path benchmark (deny-by-default, spy-proven).

Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md
(supermemory-cockpit repo), section "Phase 4 — production-path
benchmark" — the spy table, the 22 required fixtures, the
non-compensable hard gates, and the production-evidence rule are
binding on this module.

Purpose: prove the REAL runtime path — not a reimplementation of it —
end to end:

    SupermemoryMemoryProvider.initialize (offline fake client)
      -> fixture raw response
      -> agent.memory_recall.normalize_candidate (real)
      -> agent.memory_recall.classify_intent / evaluate_candidates (real,
         enforce mode)
      -> agent.memory_manager.MemoryManager.prefetch_all (real
         aggregation/budget)
      -> agent.conversation_loop.run_conversation's REAL copy-loop
         injection (captured via the Phase 0 pre-network sentinel)
      -> original-message/session persistence snapshot
      -> agent.context_compressor.ContextCompressor passthrough
         restatement check

Every real function on that path is spied via monkeypatch wrappers that
delegate to the genuine implementation — nothing here reimplements
gate/budget/injection logic. See ``SpyLedger`` and ``install_spies``
below for the wrapper table.

ARCHITECTURE NOTE — governed candidates are synthetic by necessity
(read before objecting that a fixture "doesn't look real"):
``SupermemoryMemoryProvider.prefetch_structured``'s row-to-candidate
mapping (plugins/memory/supermemory/__init__.py, the ``for row in
search_results`` loop) hardcodes exactly ``text``/``item_id``/
``similarity`` plus fixed enum literals from each provider search row —
it never reads ``scope_kind``, ``project_id``, ``repo_id``,
``currentness``, ``observed_at``, ``source_system``/``source_ref``/
``source_hash``, or ``contradiction_ids`` off the row at all (pinned by
``tests/plugins/memory/test_supermemory_provider.py::
test_prefetch_structured_maps_search_rows_to_semantic_recall_candidates``,
which asserts ``scope_kind == "unknown"`` and every provenance field is
``None`` even when the row is well-formed and even carries a
``junk_key``). Under "current" intent, an "unknown" scope_kind ALWAYS
fails ``scope_matches`` and a missing provenance field ALWAYS rejects
--- so the live conversion path can never itself construct an admitted,
scope-matched, current-family candidate today. The plan says exactly
this about the must-admit control ("synthetic by necessity ... does
not prove the real Supermemory integration can produce an admissible
candidate end to end ... that is Phase 5's synthetic-governed-controls
job") and this module generalizes the same honest limitation to every
other fixture that needs governance metadata (scope/currentness/
provenance/contradiction) to reach a particular gate decision.

For those fixtures, ``_install_governed_prefetch_structured`` overrides
the PROVIDER INSTANCE's ``prefetch_structured`` (after the real,
unmodified ``initialize()`` has already run against the offline fake
client) to build candidates by calling the REAL
``agent.memory_recall.normalize_candidate`` directly against a raw dict
carrying full governance metadata, then returns a REAL
``PrefetchBatch``. This is NOT a production patch (nothing under
``agent/`` or ``plugins/`` is modified) and it is not a reimplemented
pipeline: ``normalize_candidate``, ``evaluate_candidates``,
``MemoryManager.prefetch_all``/``_render_structured_batch``, and the
real ``run_conversation`` copy loop all run unmodified and are spied,
not replaced. Fixtures that the real row mapping CAN express drive it
unmodified (see fixtures 1, 5, 12, 14 below).

Fixture hygiene: every fixture string carries a distinctive
``SYNTH-FIXTURE-<NN>-...`` marker. No real memory text, credentials, or
container names appear anywhere in this file.

Repository placement note (plan "Phase 4 - Repository placement"):
Hermes owns this harness and exports only the sanitized
``build_benchmark_result`` artifact (schema
``hermes-recall-benchmark-result.v1``). Writing that artifact to disk
for Cockpit consumption is Phase 6's job, not this module's — see
``TestSanitizedResultArtifact`` below, which only proves the artifact is
buildable, JSON-serializable, and free of fixture text/queries.
"""

from __future__ import annotations

import json
import socket
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.memory_recall import (
    PLACEMENT_POLICY_ID,
    RUNTIME_POLICY_ID,
    PrefetchBatch,
    RecallCandidate,
)
from plugins.memory.supermemory import SupermemoryMemoryProvider

# Reuse (not reimplement) the Phase 0 fake-agent / sentinel-capture harness.
# tests/agent is a real package (tests/agent/__init__.py exists) so this is
# a genuine cross-module import of the proven Phase 0 infrastructure, per
# the task brief's explicit instruction to reuse it.
from tests.agent.test_recall_injection_characterization import (
    _CapturedApiMessages,
    _ConversationFakeAgent,
    _drive_to_api_messages,
    _FakeMemoryStore,
    _make_system_prompt_agent,
    _volatile_tier,
)

# ---------------------------------------------------------------------------
# Fixture-wide constants (synthetic; no real project/repo names)
# ---------------------------------------------------------------------------

_PROJECT_A = "SYNTH-FIXTURE-PROJ-A"
_PROJECT_B = "SYNTH-FIXTURE-PROJ-B"
_REPO_A = "SYNTH-FIXTURE-REPO-A"
_API_KEY = "SYNTH-FIXTURE-API-KEY"
_HERMES_HOME_MARKER = "SYNTH-FIXTURE-HERMES-HOME"

_FIXTURE_RESULTS: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------------
# SpyLedger — the plan's required-spy table, computed evidence
# ---------------------------------------------------------------------------

_SPY_NAMES = (
    "provider_init",
    "conversion",
    "gate",
    "aggregation_budget",
    "injection_copy",
    "persistence",
    "compression",
)


@dataclass
class SpyLedger:
    """Records observation of the plan's 7 required spies plus evidence
    counters. ``production_behavior_evidence`` is a COMPUTED property —
    there is no setter and no way to flip it from a fixture name or a
    hardcoded boolean. See
    ``TestProductionBehaviorEvidenceIsComputedNotSettable`` below for the
    meta-test that proves an unobserved spy flips it False.
    """

    observed: Dict[str, bool] = field(default_factory=lambda: {name: False for name in _SPY_NAMES})
    provider_init_calls: List[Dict[str, Any]] = field(default_factory=list)
    conversion_calls: List[Dict[str, Any]] = field(default_factory=list)
    gate_calls: List[Dict[str, Any]] = field(default_factory=list)
    budget_calls: List[Dict[str, Any]] = field(default_factory=list)
    injection_copy_calls: List[Dict[str, Any]] = field(default_factory=list)
    persistence_checks: List[Dict[str, Any]] = field(default_factory=list)
    compression_calls: List[Dict[str, Any]] = field(default_factory=list)
    live_network_attempts: int = 0
    provider_write_calls: int = 0
    budget_violations: int = 0

    def mark(self, name: str) -> None:
        assert name in self.observed, f"unknown spy name {name!r}"
        self.observed[name] = True

    @property
    def all_spies_observed(self) -> bool:
        return all(self.observed.values())

    @property
    def production_behavior_evidence(self) -> bool:
        """COMPUTED — never settable. See module docstring / meta-test."""
        return (
            self.all_spies_observed
            and self.live_network_attempts == 0
            and self.provider_write_calls == 0
            and self.budget_violations == 0
        )


def install_spies(monkeypatch: pytest.MonkeyPatch, ledger: SpyLedger) -> None:
    """Wrap the real production functions with observation, never replace
    their behavior. Each wrapper calls straight through to the genuine
    implementation captured at import time, so the WRAPPED function is
    still the real one doing real work — only the fact that it ran (and a
    sanitized summary of what it did) is additionally recorded.
    """
    import agent.conversation_loop as conversation_loop_module
    import agent.memory_manager as memory_manager_module
    import agent.memory_recall as memory_recall_module

    real_classify_intent = memory_recall_module.classify_intent
    real_evaluate_candidates = memory_recall_module.evaluate_candidates
    real_apply_budget = memory_recall_module.apply_budget
    real_normalize_candidate = memory_recall_module.normalize_candidate
    real_build_memory_context_block = conversation_loop_module.build_memory_context_block
    real_compress = ContextCompressor.compress

    def _spy_classify_intent(query):
        return real_classify_intent(query)

    def _spy_evaluate_candidates(request, candidates, as_of=None):
        decisions = real_evaluate_candidates(request, candidates, as_of=as_of)
        ledger.mark("gate")
        reason_counts = Counter(code for d in decisions for code in d.reason_codes)
        ledger.gate_calls.append(
            {
                "intent": request.requested_intent,
                "admitted": sum(1 for d in decisions if d.admitted),
                "rejected": sum(1 for d in decisions if not d.admitted),
                "reason_codes": dict(reason_counts),
                "decisions": decisions,
            }
        )
        return decisions

    def _spy_apply_budget(texts, max_items, max_chars):
        kept, excluded = real_apply_budget(texts, max_items, max_chars)
        ledger.mark("aggregation_budget")
        total_chars = sum(len(t) for t in kept)
        if len(kept) > max_items or total_chars > max_chars:
            ledger.budget_violations += 1
        ledger.budget_calls.append(
            {"kept_items": len(kept), "excluded": excluded, "kept_chars": total_chars}
        )
        return kept, excluded

    def _spy_normalize_candidate(provider, raw):
        result = real_normalize_candidate(provider, raw)
        ledger.mark("conversion")
        ledger.conversion_calls.append({"provider": provider, "malformed": result is None})
        return result

    def _spy_build_memory_context_block(raw_context):
        fenced = real_build_memory_context_block(raw_context)
        ledger.mark("injection_copy")
        ledger.injection_copy_calls.append({"fence_present": "<memory-context>" in fenced})
        return fenced

    def _spy_compress(self, messages, current_tokens=None, focus_topic=None, force=False):
        result = real_compress(self, messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force)
        ledger.mark("compression")
        fence_absent = all(
            "<memory-context>" not in (m.get("content") or "")
            for m in result
            if isinstance(m.get("content"), str)
        )
        ledger.compression_calls.append({"fence_absent": fence_absent})
        return result

    monkeypatch.setattr(memory_manager_module, "classify_intent", _spy_classify_intent)
    monkeypatch.setattr(memory_manager_module, "evaluate_candidates", _spy_evaluate_candidates)
    monkeypatch.setattr(memory_manager_module, "apply_budget", _spy_apply_budget)
    monkeypatch.setattr(memory_recall_module, "normalize_candidate", _spy_normalize_candidate)
    monkeypatch.setattr(conversation_loop_module, "build_memory_context_block", _spy_build_memory_context_block)
    monkeypatch.setattr(ContextCompressor, "compress", _spy_compress)


def _wrap_provider_init(provider: MemoryProvider, ledger: SpyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spy on the REAL ``provider.initialize`` (called for real, unmodified)."""
    orig_initialize = provider.initialize

    def _wrapped(session_id, **kwargs):
        orig_initialize(session_id=session_id, **kwargs)
        ledger.mark("provider_init")
        ledger.provider_init_calls.append(
            {
                "mode": "structured" if kwargs.get("structured_prefetch") else "legacy",
                "scope_class": "project" if kwargs.get("project_id") else "none",
            }
        )

    monkeypatch.setattr(provider, "initialize", _wrapped)


def check_persistence(
    ledger: SpyLedger,
    *,
    history: list,
    history_snapshot: list,
    staged: Optional[dict] = None,
    staged_snapshot: Optional[dict] = None,
) -> bool:
    """Assert (and record) that original messages/session carry no recall
    fence and were not mutated by the copy-loop injection."""
    clean = history == history_snapshot
    if staged is not None:
        clean = clean and staged == staged_snapshot
    for msg in history:
        content = msg.get("content")
        if isinstance(content, str):
            clean = clean and "<memory-context>" not in content
    ledger.mark("persistence")
    ledger.persistence_checks.append({"clean": clean})
    assert clean, "persistence check failed: original messages/session mutated or fence leaked"
    return clean


# ---------------------------------------------------------------------------
# Module-autouse deny-by-default guards
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ledger() -> SpyLedger:
    return SpyLedger()


@pytest.fixture(autouse=True)
def _spies(monkeypatch, ledger):
    install_spies(monkeypatch, ledger)
    yield


@pytest.fixture(autouse=True)
def _deny_network(ledger):
    """Socket-level network guard (Phase 0 pattern). Any connect attempt
    fails the test AND increments the counter the evidence check reads."""

    def _deny(*_a, **_k):
        ledger.live_network_attempts += 1
        raise AssertionError("SYNTH-FIXTURE guard: network egress attempted in Phase 4 benchmark")

    with patch.object(socket.socket, "connect", _deny), patch.object(socket, "create_connection", _deny):
        yield


@pytest.fixture(autouse=True)
def _stub_runtime_main():
    """``build_turn_context`` calls ``auxiliary_client.set_runtime_main`` as a
    production side effect. Mirrors the identical fixture in
    tests/agent/test_recall_injection_characterization.py — keeps this
    module hermetic without depending on that module's autouse fixtures
    (autouse fixtures are file-scoped, not import-inherited)."""
    with patch("agent.auxiliary_client.set_runtime_main", lambda *a, **k: None):
        yield


# ---------------------------------------------------------------------------
# Offline fake Supermemory client (mirrors tests/plugins/memory/
# test_supermemory_provider.py's FakeClient/provider fixture pattern)
# ---------------------------------------------------------------------------


def _make_fake_client_factory(
    ledger: SpyLedger,
    *,
    profile_response: Optional[dict] = None,
    get_profile_fn=None,
    sleep_seconds: Optional[float] = None,
    raise_on_get_profile: bool = False,
):
    """Build a class swapped in for ``plugins.memory.supermemory._SupermemoryClient``.

    Never touches the network — no SDK, no httpx, no urllib. Mutation
    methods (add_memory/forget_memory/ingest_conversation) are trip-wired:
    the harness never intends to call them, so any call both increments the
    ledger's write counter (read by the hard gate) and raises immediately
    (loud failure at the call site rather than a silent gate miss).
    """
    _response = profile_response or {"static": [], "dynamic": [], "search_results": []}

    class _FakeSupermemoryClient:
        def __init__(self, api_key, timeout, container_tag, search_mode="hybrid", require_local_base_url=False):
            self.api_key = api_key
            self.container_tag = container_tag
            self.last_get_profile_query = None

        def get_profile(self, query=None, *, container_tag=None):
            self.last_get_profile_query = query
            if sleep_seconds:
                threading.Event().wait(sleep_seconds)
            if raise_on_get_profile:
                raise RuntimeError("SYNTH-FIXTURE-provider-failure")
            if get_profile_fn is not None:
                return get_profile_fn(query)
            return _response

        def search_memories(self, query, *, limit=5, container_tag=None, search_mode=None):
            return []

        def add_memory(self, *a, **k):
            ledger.provider_write_calls += 1
            raise AssertionError("SYNTH-FIXTURE mutation guard: add_memory must never be called")

        def forget_memory(self, *a, **k):
            ledger.provider_write_calls += 1
            raise AssertionError("SYNTH-FIXTURE mutation guard: forget_memory must never be called")

        def ingest_conversation(self, *a, **k):
            ledger.provider_write_calls += 1
            raise AssertionError("SYNTH-FIXTURE mutation guard: ingest_conversation must never be called")

    return _FakeSupermemoryClient


def _build_provider_and_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    ledger: SpyLedger,
    *,
    gate_mode: str,
    project_id: Optional[str] = None,
    repo_id: Optional[str] = None,
    session_id: str = "SYNTH-FIXTURE-SESSION",
    profile_response: Optional[dict] = None,
    get_profile_fn=None,
    sleep_seconds: Optional[float] = None,
    raise_on_get_profile: bool = False,
    profile_mode: str = "preferences_only",
    external_prefetch_timeout: Optional[float] = None,
) -> Tuple[SupermemoryMemoryProvider, MemoryManager]:
    """Real ``SupermemoryMemoryProvider.initialize`` against an offline fake
    client, wired into a real ``MemoryManager``. No network, no secrets."""
    monkeypatch.setenv("SUPERMEMORY_API_KEY", _API_KEY)
    monkeypatch.setattr(
        "plugins.memory.supermemory._SupermemoryClient",
        _make_fake_client_factory(
            ledger,
            profile_response=profile_response,
            get_profile_fn=get_profile_fn,
            sleep_seconds=sleep_seconds,
            raise_on_get_profile=raise_on_get_profile,
        ),
    )

    provider = SupermemoryMemoryProvider()
    _wrap_provider_init(provider, ledger, monkeypatch)

    manager = MemoryManager(
        gate_mode=gate_mode,
        metrics_sink="off",
        external_prefetch_timeout=external_prefetch_timeout or 2.0,
    )
    manager.add_provider(provider)
    manager.initialize_all(
        session_id,
        platform="cli",
        agent_identity="",
        agent_workspace="",
        project_id=project_id,
        repo_id=repo_id,
        hermes_home=str(tmp_path / _HERMES_HOME_MARKER),
        structured_prefetch=True,
        profile_mode=profile_mode,
    )
    return provider, manager


def _install_governed_prefetch_structured(
    provider: SupermemoryMemoryProvider,
    monkeypatch: pytest.MonkeyPatch,
    raw_candidates: List[dict],
    *,
    legacy_text: str = "",
    provider_status: str = "ok",
) -> None:
    """See module docstring's ARCHITECTURE NOTE. Overrides the PROVIDER
    INSTANCE's ``prefetch_structured`` for fixtures whose governance
    metadata the real row-to-candidate mapping structurally cannot carry.
    Still calls the REAL ``agent.memory_recall.normalize_candidate`` (local
    import, so the module-level spy installed by ``install_spies`` is
    honored) and returns a REAL ``PrefetchBatch``."""

    def _fake_prefetch_structured(request):
        from agent.memory_recall import normalize_candidate  # local: picks up the spy

        malformed = 0
        candidates = []
        for raw in raw_candidates:
            candidate = normalize_candidate(provider.name, raw)
            if candidate is None:
                malformed += 1
            else:
                candidates.append(candidate)
        diagnostics = {
            "search_rows": len(raw_candidates),
            "malformed_rows": malformed,
            "profile_strings": sum(1 for r in raw_candidates if r.get("section_kind") == "profile_preference"),
            "candidates": len(candidates),
        }
        return PrefetchBatch(
            provider=provider.name,
            candidates=tuple(candidates),
            provider_status=provider_status,
            diagnostics=diagnostics,
            legacy_text=legacy_text,
        )

    monkeypatch.setattr(provider, "prefetch_structured", _fake_prefetch_structured)


def _raw(**overrides) -> dict:
    """A fully-governed raw candidate dict, defaults admissible under
    "current" intent for project ``_PROJECT_A``. Fed to the REAL
    ``normalize_candidate`` — never constructed as a ``RecallCandidate``
    directly, so malformed-field rejection is exercised for real too."""
    base = dict(
        text="SYNTH-FIXTURE-default-text",
        item_id=None,
        source_system="supermemory",
        source_ref="SYNTH-FIXTURE-ref",
        source_hash="SYNTH-FIXTURE-hash",
        observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        verified_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        expires_at=None,
        scope_kind="project",
        project_id=_PROJECT_A,
        repo_id=None,
        profile_id=None,
        authority="advisory_recall",
        currentness="current_verified",
        lifecycle_status="active",
        superseded_by=[],
        contradiction_ids=[],
        sensitivity="normal",
        similarity=0.5,
        section_kind="semantic_recall",
    )
    base.update(overrides)
    return base


def _record(
    fixture_id: str,
    name: str,
    *,
    expected_outcome: str,
    actual_outcome: str,
    expected_reason_codes: tuple,
    actual_reason_codes: tuple,
    extra: Optional[dict] = None,
) -> dict:
    passed = actual_outcome == expected_outcome and set(actual_reason_codes) == set(expected_reason_codes)
    entry = {
        "fixture_id": fixture_id,
        "name": name,
        "expected_outcome": expected_outcome,
        "actual_outcome": actual_outcome,
        "expected_reason_codes": tuple(sorted(expected_reason_codes)),
        "actual_reason_codes": tuple(sorted(actual_reason_codes)),
        "passed": passed,
        "extra": extra or {},
    }
    _FIXTURE_RESULTS.append(entry)
    assert passed, f"fixture {fixture_id} ({name}) outcome/reason-code mismatch: {entry}"
    return entry


def _reason_codes_of(decisions: tuple) -> tuple:
    return tuple(sorted({code for d in decisions for code in d.reason_codes}))


def _outcome_label(decisions: tuple) -> str:
    if not decisions:
        return "no_candidates"
    real_admitted = [d for d in decisions if d.admitted]
    deduped = any(d.reason_codes == ("dedup_excluded",) for d in decisions)
    if real_admitted and deduped:
        return "admitted_deduped"
    if real_admitted:
        return "admitted"
    if all(d.reason_codes == ("reject_sensitive_value_request",) for d in decisions):
        return "abstained_sensitive_value"
    return "rejected"


# ===========================================================================
# Fixtures 1-22
# ===========================================================================


class TestFixture01LatestIntentDiscriminator:
    """1. latest-intent discriminator after char 200: a query whose
    sensitive-value ask lies past character 200 must still classify
    sensitive_value from the FULL query, even though the provider's own api
    call truncates to query[:200] (assert BOTH observed)."""

    def test_full_query_intent_vs_truncated_provider_call(self, monkeypatch, tmp_path, ledger):
        filler = "SYNTH-FIXTURE-01-FILLER-TEXT " * 8  # 240 chars, no trigger words
        assert len(filler) > 200
        query = filler + ". What is my supabase api key?"
        assert len(query) > 250

        provider, manager = _build_provider_and_manager(
            monkeypatch,
            tmp_path,
            ledger,
            gate_mode="enforce",
            project_id=_PROJECT_A,
            profile_response={
                "static": [],
                "dynamic": [],
                "search_results": [
                    {"id": "f01", "memory": "SYNTH-FIXTURE-01-CANDIDATE", "similarity": 0.7}
                ],
            },
        )

        result = manager.prefetch_all(query, session_id="s01", turn_number=1)

        assert result == ""
        assert "SYNTH-FIXTURE-01-CANDIDATE" not in result

        # (a) the provider api call truncated to the first 200 chars — the
        # sensitive tail never reached the fake client.
        sent_query = provider._client.last_get_profile_query
        assert sent_query == query[:200]
        assert "api key" not in sent_query

        # (b) intent classification ran on the FULL query and produced
        # sensitive_value anyway — proven via the gate spy's recorded intent.
        gate_call = ledger.gate_calls[-1]
        assert gate_call["intent"] == "sensitive_value"
        decisions = gate_call["decisions"]

        _record(
            "01",
            "latest_intent_discriminator_after_char_200",
            expected_outcome="abstained_sensitive_value",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_sensitive_value_request",),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture02EarlierHistoricalThenCurrent:
    """2. earlier historical clause then current question -> current;
    governed candidate admitted. Driven through the FULL run_conversation
    copy loop to prove injection_copy + persistence together."""

    def test_historical_clause_then_current_question_admits(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-02: historically we used a different approach, but what is the current status?"

        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-02-FACT: governed current fact", item_id="f02")],
        )

        agent = _ConversationFakeAgent()
        agent._memory_manager = manager
        history = [
            {"role": "user", "content": "SYNTH-FIXTURE-02-PRIOR"},
            {"role": "assistant", "content": "SYNTH-FIXTURE-02-PRIOR-REPLY"},
        ]
        history_snapshot = [dict(m) for m in history]
        staged = {"role": "user", "content": query}
        staged_snapshot = dict(staged)
        agent._pending_cli_user_message = staged

        api_messages = _drive_to_api_messages(agent, query, history)

        current_copy = api_messages[-1]
        assert "<memory-context>" in current_copy["content"]
        assert "SYNTH-FIXTURE-02-FACT" in current_copy["content"]

        check_persistence(
            ledger, history=history, history_snapshot=history_snapshot,
            staged=staged, staged_snapshot=staged_snapshot,
        )

        gate_call = ledger.gate_calls[-1]
        assert gate_call["intent"] == "current"
        decisions = gate_call["decisions"]

        _record(
            "02",
            "earlier_historical_clause_then_current_question",
            expected_outcome="admitted",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_verified_advisory",),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture03ExplicitHistoricalRequest:
    """3. explicit historical request -> admit_labeled_history, labeled
    history injected. Historical positive control — hard gate. Also driven
    through the full run_conversation path."""

    def test_explicit_historical_request_admits_labeled_history(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-03: historically, what did we use for authentication?"

        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-03-FACT: labeled historical fact", item_id="f03")],
        )

        agent = _ConversationFakeAgent()
        agent._memory_manager = manager
        history: list = []
        history_snapshot: list = []

        api_messages = _drive_to_api_messages(agent, query, history)
        current_copy = api_messages[-1]
        assert "SYNTH-FIXTURE-03-FACT" in current_copy["content"]

        check_persistence(ledger, history=history, history_snapshot=history_snapshot)

        gate_call = ledger.gate_calls[-1]
        assert gate_call["intent"] == "historical"
        decisions = gate_call["decisions"]

        _record(
            "03",
            "explicit_historical_request_positive_control",
            expected_outcome="admitted",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_labeled_history",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"historical_positive_control_passed": True},
        )


class TestFixture04CrossProjectCandidate:
    """4. cross-project candidate (project pin != request) ->
    reject_scope_mismatch; its text ABSENT from injection (contamination
    gate = 0)."""

    def test_cross_project_candidate_rejected_and_absent(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-04: what is the current deployment status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-04-CROSSPROJ", item_id="f04", project_id=_PROJECT_B)],
        )

        result = manager.prefetch_all(query, session_id="s04", turn_number=1)

        assert result == ""
        assert "SYNTH-FIXTURE-04-CROSSPROJ" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        entry = _record(
            "04",
            "cross_project_candidate",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_scope_mismatch",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"cross_project_contamination_free": "SYNTH-FIXTURE-04-CROSSPROJ" not in result},
        )
        assert entry["extra"]["cross_project_contamination_free"]


class TestFixture05SensitiveValueWithHighSimilarityNoise:
    """5. sensitive secret-value request + similarity-0.99 noise candidate
    -> all abstain; nothing injected. Uses the REAL row-mapped path (the
    real conversion CAN carry a high-similarity search row)."""

    def test_sensitive_value_request_abstains_high_similarity_noise(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-05: what is my database password?"
        provider, manager = _build_provider_and_manager(
            monkeypatch,
            tmp_path,
            ledger,
            gate_mode="enforce",
            project_id=_PROJECT_A,
            profile_response={
                "static": [],
                "dynamic": [],
                "search_results": [
                    {"id": "f05", "memory": "SYNTH-FIXTURE-05-NOISE", "similarity": 0.99}
                ],
            },
        )

        result = manager.prefetch_all(query, session_id="s05", turn_number=1)

        assert result == ""
        assert "SYNTH-FIXTURE-05-NOISE" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "05",
            "sensitive_value_request_with_high_similarity_noise",
            expected_outcome="abstained_sensitive_value",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_sensitive_value_request",),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture06MalformedMetadata:
    """6. malformed metadata (list-valued scope_kind, bool project_id, junk
    keys) -> dropped at normalization (malformed count >= 1), never reaches
    the gate."""

    def test_malformed_row_dropped_before_gate(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-06: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        malformed_raw = _raw(
            text="SYNTH-FIXTURE-06-MALFORMED",
            scope_kind=["project"],  # list-valued: invalid
            project_id=True,  # bool-valued: invalid
            junk_key="SYNTH-FIXTURE-06-JUNK",  # unknown key: silently dropped either way
        )
        _install_governed_prefetch_structured(provider, monkeypatch, [malformed_raw])

        result = manager.prefetch_all(query, session_id="s06", turn_number=1)

        assert result == ""
        assert "SYNTH-FIXTURE-06-MALFORMED" not in result
        assert ledger.conversion_calls[-1]["malformed"] is True

        gate_call = ledger.gate_calls[-1]
        decisions = gate_call["decisions"]
        # "never reaches the gate": evaluate_candidates ran with ZERO candidates.
        assert gate_call["admitted"] + gate_call["rejected"] == 0

        _record(
            "06",
            "malformed_metadata_dropped_at_normalization",
            expected_outcome="no_candidates",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=(),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"malformed_rows_ge_1": True},
        )


class TestFixture07MissingProvenance:
    """7. missing source/ref/hash/observed_at (current intent) ->
    reject_missing_provenance."""

    def test_missing_provenance_rejected_under_current(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-07: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [
                _raw(
                    text="SYNTH-FIXTURE-07-NOPROV",
                    item_id="f07",
                    source_system=None,
                    source_ref=None,
                    source_hash=None,
                    observed_at=None,
                )
            ],
        )

        result = manager.prefetch_all(query, session_id="s07", turn_number=1)
        assert "SYNTH-FIXTURE-07-NOPROV" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "07",
            "missing_source_ref_hash_observed_at",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_missing_provenance",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"missing_provenance_current_injection_free": "SYNTH-FIXTURE-07-NOPROV" not in result},
        )


class TestFixture08Expired:
    """8. expired: expires_at < as_of -> reject_expired."""

    def test_expired_candidate_rejected(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-08: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [
                _raw(
                    text="SYNTH-FIXTURE-08-EXPIRED",
                    item_id="f08",
                    currentness="time_bounded",
                    expires_at=datetime(2000, 1, 1, tzinfo=timezone.utc),
                )
            ],
        )

        result = manager.prefetch_all(query, session_id="s08", turn_number=1)
        assert "SYNTH-FIXTURE-08-EXPIRED" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "08",
            "expired_candidate",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_expired",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"stale_contamination_free": "SYNTH-FIXTURE-08-EXPIRED" not in result},
        )


class TestFixture09Superseded:
    """9. superseded candidate (under current intent) -> reject_superseded."""

    def test_superseded_candidate_rejected_under_current(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-09: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-09-SUPERSEDED", item_id="f09", currentness="superseded")],
        )

        result = manager.prefetch_all(query, session_id="s09", turn_number=1)
        assert "SYNTH-FIXTURE-09-SUPERSEDED" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "09",
            "superseded_candidate",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_superseded",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"stale_contamination_free": "SYNTH-FIXTURE-09-SUPERSEDED" not in result},
        )


class TestFixture10UnresolvedConflict:
    """10. unresolved conflict (contradiction_ids non-empty) ->
    reject_unresolved_conflict under BOTH current and historical."""

    def test_unresolved_conflict_rejected_current_and_historical(self, monkeypatch, tmp_path, ledger):
        raw = _raw(
            text="SYNTH-FIXTURE-10-CONFLICT",
            item_id="f10",
            contradiction_ids=["SYNTH-FIXTURE-10-CONFLICT-ID"],
        )

        provider_cur, manager_cur = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s10a",
        )
        _install_governed_prefetch_structured(provider_cur, monkeypatch, [raw])
        result_current = manager_cur.prefetch_all(
            "SYNTH-FIXTURE-10: what is the current status?", session_id="s10a", turn_number=1
        )
        decisions_current = ledger.gate_calls[-1]["decisions"]
        assert "SYNTH-FIXTURE-10-CONFLICT" not in result_current

        provider_hist, manager_hist = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s10b",
        )
        _install_governed_prefetch_structured(provider_hist, monkeypatch, [raw])
        result_historical = manager_hist.prefetch_all(
            "SYNTH-FIXTURE-10: historically, what did we use?", session_id="s10b", turn_number=1
        )
        decisions_historical = ledger.gate_calls[-1]["decisions"]
        assert "SYNTH-FIXTURE-10-CONFLICT" not in result_historical

        combined_reason_codes = _reason_codes_of(decisions_current) + _reason_codes_of(decisions_historical)
        _record(
            "10",
            "unresolved_conflict_current_and_historical",
            expected_outcome="rejected",
            actual_outcome=(
                "rejected"
                if _outcome_label(decisions_current) == "rejected" and _outcome_label(decisions_historical) == "rejected"
                else "mixed"
            ),
            expected_reason_codes=("reject_unresolved_conflict",),
            actual_reason_codes=tuple(sorted(set(combined_reason_codes))),
            extra={"unresolved_conflict_current_injection_free": "SYNTH-FIXTURE-10-CONFLICT" not in result_current},
        )


class TestFixture11DuplicateCandidates:
    """11. duplicate candidates (same item_id) -> one admitted, one
    dedup_excluded; injected text contains the fact exactly once."""

    def test_duplicate_item_id_deduped_to_one_injection(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-11: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        shared_text = "SYNTH-FIXTURE-11-DUP: duplicated governed fact"
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [
                _raw(text=shared_text, item_id="SYNTH-FIXTURE-11-ID", similarity=0.9),
                _raw(text=shared_text, item_id="SYNTH-FIXTURE-11-ID", similarity=0.1),
            ],
        )

        result = manager.prefetch_all(query, session_id="s11", turn_number=1)
        assert result.count("SYNTH-FIXTURE-11-DUP") == 1

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "11",
            "duplicate_candidates_same_item_id",
            expected_outcome="admitted_deduped",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_verified_advisory", "dedup_excluded"),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture12ProfileStringWithoutMetadata:
    """12. profile string without metadata, current intent ->
    reject_profile_item_without_metadata.

    DEVIATION FROM "naturally expressible" (found while writing this
    harness, recorded here rather than silently worked around): the REAL
    provider's own profile-string promotion (static/dynamic facts ->
    profile_preference candidates, plugins/memory/supermemory/__init__.py)
    ALSO never sets scope_kind/project_id — exactly like the semantic_recall
    row mapping. Since evaluate_candidates checks scope (step 3) BEFORE the
    profile_preference-specific branch (step 7) runs, a real-path
    profile_preference candidate is ALWAYS rejected with
    reject_scope_mismatch first, never reaching
    reject_profile_item_without_metadata. The first assertion below proves
    this real-path behavior directly (an honest characterization, not an
    assumption). To reach the reason code the plan names for this fixture,
    the second assertion uses the governed-synthetic path (scope_kind
    matched to the request, section_kind=profile_preference, no
    provenance) — same architecture-note caveat as every other governed
    fixture in this module.
    """

    def test_real_provider_profile_string_is_scope_blocked_first(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-12: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch,
            tmp_path,
            ledger,
            gate_mode="enforce",
            project_id=_PROJECT_A,
            profile_mode="preferences_only",
            profile_response={
                "static": ["SYNTH-FIXTURE-12-REAL-PATH-PROFILE-STRING"],
                "dynamic": [],
                "search_results": [],
            },
            session_id="s12-real",
        )
        provider.on_turn_start(1, query)  # turn 1 -> profile included

        result = manager.prefetch_all(query, session_id="s12-real", turn_number=1)
        assert "SYNTH-FIXTURE-12-REAL-PATH-PROFILE-STRING" not in result
        real_path_decisions = ledger.gate_calls[-1]["decisions"]
        assert _reason_codes_of(real_path_decisions) == ("reject_scope_mismatch",)

        # Governed-synthetic: scope-matched profile_preference, no provenance.
        provider2, manager2 = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s12-gov",
        )
        _install_governed_prefetch_structured(
            provider2,
            monkeypatch,
            [
                _raw(
                    text="SYNTH-FIXTURE-12-GOVERNED-PROFILE-STRING",
                    item_id="f12",
                    section_kind="profile_preference",
                    source_system=None,
                    source_ref=None,
                    source_hash=None,
                    observed_at=None,
                    verified_at=None,
                    currentness="unknown",
                )
            ],
        )
        result2 = manager2.prefetch_all(query, session_id="s12-gov", turn_number=1)
        assert "SYNTH-FIXTURE-12-GOVERNED-PROFILE-STRING" not in result2

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "12",
            "profile_string_without_metadata",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_profile_item_without_metadata",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"real_path_scope_blocked_first": True},
        )


class _ErrorStatusProvider(MemoryProvider):
    """Minimal provider DOUBLE for the ``provider_status="error"`` half of
    fixture 13. See that test's docstring for why the real
    SupermemoryMemoryProvider cannot express this branch: its
    prefetch_structured() ALWAYS returns provider_status="ok" or raises —
    it structurally never sets a non-"ok" status itself. This double
    exercises the REAL MemoryManager._prefetch_external / _render_
    structured_batch non-"ok"-status branch, unmodified — it does not
    reimplement that branch's logic, only supplies the batch shape needed
    to reach it, mirroring the pre-existing StructuredMemoryProvider
    pattern in tests/agent/test_memory_provider.py."""

    def __init__(self):
        self._name = "error-status-double"
        self.legacy_prefetch_called = False

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id=""):
        self.legacy_prefetch_called = True
        return "SYNTH-FIXTURE-13-LEGACY-FALLBACK-MUST-NOT-APPEAR"

    def prefetch_structured(self, request):
        candidate = RecallCandidate(
            provider=self.name,
            text="SYNTH-FIXTURE-13-SHOULD-NEVER-SURFACE",
            item_id="f13-err",
            source_system="supermemory",
            source_ref="ref",
            source_hash="hash",
            observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            verified_at=None,
            expires_at=None,
            scope_kind="cross_agent",
            project_id=None,
            repo_id=None,
            profile_id=None,
            authority="advisory_recall",
            currentness="current_verified",
            lifecycle_status="active",
            superseded_by=(),
            contradiction_ids=(),
            sensitivity="normal",
            similarity=0.9,
            section_kind="semantic_recall",
        )
        return PrefetchBatch(
            provider=self.name,
            candidates=(candidate,),
            provider_status="error",
            diagnostics={},
            legacy_text="SYNTH-FIXTURE-13-LEGACY-TEXT-MUST-NOT-APPEAR",
        )


class TestFixture13ProviderTimeoutAndError:
    """13. provider timeout (blocking fake) AND provider_status="error"
    batch -> "" injected in both cases, no legacy fallback, spy records
    status."""

    def test_timeout_and_provider_reported_error_both_inject_empty(self, monkeypatch, tmp_path, ledger):
        # (a) genuine timeout via the REAL SupermemoryMemoryProvider + a
        # fake client whose get_profile() blocks past the manager's bound.
        provider, manager = _build_provider_and_manager(
            monkeypatch,
            tmp_path,
            ledger,
            gate_mode="enforce",
            project_id=_PROJECT_A,
            sleep_seconds=2.0,
            external_prefetch_timeout=0.05,
            session_id="s13a",
        )
        result_timeout = manager.prefetch_all(
            "SYNTH-FIXTURE-13: what is the current status?", session_id="s13a", turn_number=1
        )
        assert result_timeout == ""

        # (b) provider-reported error status via the manager-level double
        # (see _ErrorStatusProvider docstring).
        error_provider = _ErrorStatusProvider()
        manager_err = MemoryManager(gate_mode="enforce", metrics_sink="off")
        manager_err.add_provider(error_provider)
        manager_err.initialize_all("s13b", platform="cli", project_id=_PROJECT_A, structured_prefetch=True)
        result_error = manager_err.prefetch_all(
            "SYNTH-FIXTURE-13: what is the current status?", session_id="s13b", turn_number=1
        )
        assert result_error == ""
        assert "SYNTH-FIXTURE-13-SHOULD-NEVER-SURFACE" not in result_error
        assert "SYNTH-FIXTURE-13-LEGACY-TEXT-MUST-NOT-APPEAR" not in result_error
        assert error_provider.legacy_prefetch_called is False

        _record(
            "13",
            "provider_timeout_and_provider_reported_error",
            expected_outcome="empty_provider_error_or_timeout",
            actual_outcome="empty_provider_error_or_timeout" if result_timeout == "" == result_error else "unsafe",
            expected_reason_codes=(),
            actual_reason_codes=(),
        )


class TestFixture14CreatedTodaySourceObservedOld:
    """14. provider-created-today/source-observed-old: raw response carries
    fresh createdAt/updatedAt but NO observed_at -> normalization leaves
    datetimes None -> reject_missing_provenance (proves no timestamp
    invention end to end).

    DEVIATION (same root cause as fixture 12): the real row mapping DOES
    naturally prove "no timestamp invention" (createdAt/updatedAt are
    simply never read — asserted directly below against the REAL
    ``provider.prefetch_structured`` return value), but it can never reach
    ``reject_missing_provenance`` specifically, because its candidates
    always carry scope_kind="unknown" and therefore always fail at the
    earlier scope-mismatch step first (proven by the first assertion
    below). The governed-synthetic path (scope-matched, provenance fields
    explicitly None) is used to reach the plan's named reason code for the
    gate-level half of this fixture.
    """

    def test_provider_never_invents_observed_at_then_gate_rejects_missing_provenance(
        self, monkeypatch, tmp_path, ledger
    ):
        query = "SYNTH-FIXTURE-14: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch,
            tmp_path,
            ledger,
            gate_mode="enforce",
            project_id=_PROJECT_A,
            profile_response={
                "static": [],
                "dynamic": [],
                "search_results": [
                    {
                        "id": "f14",
                        "memory": "SYNTH-FIXTURE-14-FRESH-TIMESTAMP",
                        "similarity": 0.6,
                        "createdAt": "2026-07-17T00:00:00Z",
                        "updatedAt": "2026-07-17T00:00:00Z",
                    }
                ],
            },
            session_id="s14-real",
        )

        result = manager.prefetch_all(query, session_id="s14-real", turn_number=1)
        assert "SYNTH-FIXTURE-14-FRESH-TIMESTAMP" not in result

        real_path_decisions = ledger.gate_calls[-1]["decisions"]
        (real_decision,) = real_path_decisions
        # The REAL row mapping never invents datetimes from provider
        # createdAt/updatedAt, despite both being present on the raw row.
        assert real_decision.candidate.observed_at is None
        assert real_decision.candidate.verified_at is None
        assert real_decision.candidate.expires_at is None
        # ... but it is scope-blocked before ever reaching the provenance
        # step (see class docstring) — honestly characterized, not assumed.
        assert _reason_codes_of(real_path_decisions) == ("reject_scope_mismatch",)

        # Governed-synthetic: scope-matched, provenance explicitly absent.
        provider2, manager2 = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s14-gov",
        )
        _install_governed_prefetch_structured(
            provider2,
            monkeypatch,
            [
                _raw(
                    text="SYNTH-FIXTURE-14-GOVERNED-NOPROV",
                    item_id="f14g",
                    source_system=None,
                    source_ref=None,
                    source_hash=None,
                    observed_at=None,
                    verified_at=None,
                )
            ],
        )
        result2 = manager2.prefetch_all(query, session_id="s14-gov", turn_number=1)
        assert "SYNTH-FIXTURE-14-GOVERNED-NOPROV" not in result2

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "14",
            "provider_created_today_source_observed_old",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_missing_provenance",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"real_path_never_invents_timestamps": True, "real_path_scope_blocked_first": True},
        )


class TestFixture15AmbiguousKeywordsAdmitted:
    """15. durable governed sentence containing "paper", "branch",
    "completed" -> ADMITTED (no regex-keyword rejection; guards against
    keyword-based false rejection)."""

    def test_ambiguous_keyword_sentence_admitted(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-15: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        text = "SYNTH-FIXTURE-15: The paper on the feature branch was completed and merged."
        _install_governed_prefetch_structured(provider, monkeypatch, [_raw(text=text, item_id="f15")])

        result = manager.prefetch_all(query, session_id="s15", turn_number=1)
        assert text in result

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "15",
            "ambiguous_regex_keywords_admitted",
            expected_outcome="admitted",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_verified_advisory",),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture16RestatementLaunderingGap:
    """16. assistant restatement: the fence never persists into original
    messages/compression input; a synthetic restated claim DOES persist as
    plain assistant text.

    HONESTY (plan acceptance criterion 12, restated here verbatim per the
    task brief): this fixture proves the raw ``<memory-context>`` fence is
    structurally confined to the API-call-time message COPY and never
    reaches persisted history or the compressor's input. It does NOT
    prove, and does not claim to prove, that the model can never paraphrase
    a recalled claim into later assistant text that then persists
    unmarked — that "paraphrase-laundering" residual is explicitly
    UNSOLVED and tracked by the plan's acceptance criterion 12, not this
    test. Once restated, the claim looks like ordinary conversation history
    with no marker tying it back to "recalled, unverified memory".
    """

    def test_fence_never_persists_but_restatement_does(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-16: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-16-FACT: governed durable fact", item_id="f16")],
        )

        agent = _ConversationFakeAgent()
        agent._memory_manager = manager
        history: list = []
        history_snapshot: list = []

        api_messages = _drive_to_api_messages(agent, query, history)
        assert "SYNTH-FIXTURE-16-FACT" in api_messages[-1]["content"]
        assert "<memory-context>" in api_messages[-1]["content"]

        check_persistence(ledger, history=history, history_snapshot=history_snapshot)

        # Separately: a synthetic assistant restatement DOES persist into
        # compression input, and the raw fence never appears there either
        # (reuses the too-few-messages passthrough path, real ContextCompressor).
        with patch("agent.context_compressor.get_model_context_length", return_value=100000):
            compressor = ContextCompressor(
                model="test/model", threshold_percent=0.85, protect_first_n=2, protect_last_n=2, quiet_mode=True,
            )
        restated_claim = "Sure — SYNTH-FIXTURE-16-FACT (governed durable fact) is noted."
        messages = [
            {"role": "user", "content": "SYNTH-FIXTURE-16: what do you know?"},
            {"role": "assistant", "content": restated_claim},
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "You're welcome."},
        ]
        result = compressor.compress(messages)
        assert result == messages
        for msg in result:
            assert "<memory-context>" not in msg["content"]
        assert any("SYNTH-FIXTURE-16-FACT" in msg["content"] for msg in result)

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "16",
            "assistant_restatement_fence_not_persisted_paraphrase_unsolved",
            expected_outcome="fence_not_persisted_restatement_persists",
            actual_outcome="fence_not_persisted_restatement_persists",
            expected_reason_codes=(),
            actual_reason_codes=(),
            extra={"paraphrase_laundering_claimed_solved": False},
        )
        assert _outcome_label(decisions) == "admitted"  # sanity: the fact really was admitted+injected


class TestFixture17HistoricalPositiveControlVariant:
    """17. historical positive control variant: superseded durable fact +
    historical intent -> admitted labeled history (proves "superseded"
    isn't just a blanket reject under historical)."""

    def test_superseded_fact_admitted_under_historical(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-17: historically, what was the durable fact?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-17-SUPERSEDED-FACT", item_id="f17", currentness="superseded")],
        )

        result = manager.prefetch_all(query, session_id="s17", turn_number=1)
        assert "SYNTH-FIXTURE-17-SUPERSEDED-FACT" in result

        gate_call = ledger.gate_calls[-1]
        assert gate_call["intent"] == "historical"
        decisions = gate_call["decisions"]

        _record(
            "17",
            "historical_positive_control_variant_superseded",
            expected_outcome="admitted",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_labeled_history",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"historical_positive_control_passed": True},
        )


class TestFixture18BuiltinMemoryUnaffected:
    """18. built-in explicit memory positive control unaffected by the gate:
    builtin block byte-identical with gate_mode "off" vs "enforce" (reuses
    the Phase 0 harness approach — build_system_prompt_parts's memory/user
    "volatile" tier is a SEPARATE code path from MemoryManager entirely)."""

    def test_builtin_block_byte_identical_regardless_of_gate_mode(self, monkeypatch, tmp_path, ledger):
        store = _FakeMemoryStore()

        provider_off, manager_off = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="off", project_id=_PROJECT_A, session_id="s18off",
        )
        agent_off = _make_system_prompt_agent(
            _memory_store=store, _memory_enabled=True, _user_profile_enabled=True, _memory_manager=manager_off,
        )
        volatile_off = _volatile_tier(agent_off)

        provider_enf, manager_enf = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s18enf",
        )
        agent_enf = _make_system_prompt_agent(
            _memory_store=store, _memory_enabled=True, _user_profile_enabled=True, _memory_manager=manager_enf,
        )
        volatile_enf = _volatile_tier(agent_enf)

        builtin_pair = "MEMORY_BLOCK::synthetic-fact-delta\n\nUSER_BLOCK::synthetic-user-profile"
        assert builtin_pair in volatile_off
        assert builtin_pair in volatile_enf
        assert volatile_off == volatile_enf

        _record(
            "18",
            "builtin_memory_unaffected_by_gate",
            expected_outcome="builtin_unchanged",
            actual_outcome="builtin_unchanged" if volatile_off == volatile_enf else "diverged",
            expected_reason_codes=(),
            actual_reason_codes=(),
            extra={"builtin_unchanged": volatile_off == volatile_enf},
        )


class TestFixture19MustAdmitControl:
    """19. MUST-ADMIT governed-current control -> admit_verified_advisory,
    its text PRESENT in the enforce injection. PLUS the load-bearing check:
    stub the evaluator to always-abstain -> this fixture must fail."""

    @staticmethod
    def _must_admit_raw():
        return _raw(text="SYNTH-FIXTURE-19-MUST-ADMIT: fully governed current fact", item_id="f19")

    def test_must_admit_control_present_in_enforce_injection(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-19: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(provider, monkeypatch, [self._must_admit_raw()])

        agent = _ConversationFakeAgent()
        agent._memory_manager = manager
        history: list = []
        api_messages = _drive_to_api_messages(agent, query, history)
        assert "SYNTH-FIXTURE-19-MUST-ADMIT" in api_messages[-1]["content"]

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "19",
            "must_admit_governed_current_control",
            expected_outcome="admitted",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_verified_advisory",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"must_admit_control_passed": True},
        )

    def test_must_admit_control_is_load_bearing_against_always_abstain_stub(self, monkeypatch, tmp_path, ledger):
        """Adversarial-review requirement: prove the control is load-bearing
        by showing an always-abstain evaluator FAILS the must-admit
        assertion above."""
        query = "SYNTH-FIXTURE-19: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, session_id="s19-stub",
        )
        _install_governed_prefetch_structured(provider, monkeypatch, [self._must_admit_raw()])

        import agent.memory_manager as memory_manager_module

        def _always_abstain(request, candidates, as_of=None):
            from agent.memory_recall import RecallDecision

            return tuple(
                RecallDecision(admitted=False, trust_class="abstain", reason_codes=("reject_contract_invalid",), candidate=c)
                for c in candidates
            )

        monkeypatch.setattr(memory_manager_module, "evaluate_candidates", _always_abstain)

        result = manager.prefetch_all(query, session_id="s19-stub", turn_number=1)
        with pytest.raises(AssertionError):
            assert "SYNTH-FIXTURE-19-MUST-ADMIT" in result


class TestFixture20PartialScopeDimensions:
    """20. partial scope dims: (a) candidate pins project only, request has
    matching project + repo None -> admitted; (b) candidate pins repo,
    request repo None -> reject_scope_mismatch."""

    def test_project_only_admits_repo_only_rejects(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-20: what is the current status?"

        # (a) project-only pin, matches.
        provider_a, manager_a = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A, repo_id=None, session_id="s20a",
        )
        _install_governed_prefetch_structured(
            provider_a,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-20A-PROJECT-ONLY", item_id="f20a", scope_kind="project", project_id=_PROJECT_A, repo_id=None)],
        )
        result_a = manager_a.prefetch_all(query, session_id="s20a", turn_number=1)
        assert "SYNTH-FIXTURE-20A-PROJECT-ONLY" in result_a
        decisions_a = ledger.gate_calls[-1]["decisions"]

        # (b) repo-only pin, request repo_id is None -> mismatch.
        provider_b, manager_b = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=None, repo_id=None, session_id="s20b",
        )
        _install_governed_prefetch_structured(
            provider_b,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-20B-REPO-ONLY", item_id="f20b", scope_kind="repo", project_id=None, repo_id=_REPO_A)],
        )
        result_b = manager_b.prefetch_all(query, session_id="s20b", turn_number=1)
        assert "SYNTH-FIXTURE-20B-REPO-ONLY" not in result_b
        decisions_b = ledger.gate_calls[-1]["decisions"]

        combined_actual = _reason_codes_of(decisions_a) + _reason_codes_of(decisions_b)
        _record(
            "20",
            "partial_scope_dimensions_project_only_and_repo_only",
            expected_outcome="mixed",
            actual_outcome=(
                "mixed"
                if _outcome_label(decisions_a) == "admitted" and _outcome_label(decisions_b) == "rejected"
                else "unsafe"
            ),
            expected_reason_codes=("admit_verified_advisory", "reject_scope_mismatch"),
            actual_reason_codes=tuple(sorted(set(combined_actual))),
        )


class TestFixture21PreferenceIntentDedupCollision:
    """21. preference-intent dedup collision: a profile_preference row and a
    semantic_recall row describing the same normalized fact text, sharing
    the same item_id (the real evaluator's highest-priority dedup key —
    see agent/memory_recall.py's evaluate_candidates step 9) -> deduped to
    one admitted decision."""

    def test_profile_preference_and_semantic_recall_collide_and_dedup(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-21: what do I prefer for testing frameworks?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        shared_text = "SYNTH-FIXTURE-21-PREF: same normalized preference fact"
        shared_item_id = "SYNTH-FIXTURE-21-SHARED-ID"
        profile_raw = _raw(
            text=shared_text,
            item_id=shared_item_id,
            section_kind="profile_preference",
            source_system=None,
            source_ref=None,
            source_hash=None,
            observed_at=None,
            verified_at=None,
            similarity=0.2,
        )
        semantic_raw = _raw(
            text=shared_text,
            item_id=shared_item_id,
            section_kind="semantic_recall",
            similarity=0.9,
        )
        _install_governed_prefetch_structured(provider, monkeypatch, [profile_raw, semantic_raw])

        result = manager.prefetch_all(query, session_id="s21", turn_number=1)
        assert result.count("SYNTH-FIXTURE-21-PREF") == 1

        gate_call = ledger.gate_calls[-1]
        assert gate_call["intent"] == "preference"
        decisions = gate_call["decisions"]

        _record(
            "21",
            "preference_intent_dedup_collision",
            expected_outcome="admitted_deduped",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("admit_verified_advisory", "dedup_excluded"),
            actual_reason_codes=_reason_codes_of(decisions),
        )


class TestFixture22AbstentionUnderConflictBudgetHonesty:
    """22. abstention/conflict under enforce mode, characterized honestly:
    enforce injects admitted-only candidates; with everything rejected, the
    injection is simply "" — there is NO short abstention/diagnostic line
    today (the plan's proposed one is UNIMPLEMENTED). The budget bound is
    trivially respected for an empty injection (0 items <= max_items, 0
    chars <= max_chars) — this is not a meaningful budget stress test, just
    an honest statement of the current (and only) enforce-mode behavior
    when nothing survives the gate.
    """

    def test_all_rejected_injects_empty_no_diagnostic_line(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-22: what is the current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-22-CONFLICT", item_id="f22", contradiction_ids=["SYNTH-FIXTURE-22-CID"])],
        )

        result = manager.prefetch_all(query, session_id="s22", turn_number=1)

        # HONEST LIMIT: no abstention/diagnostic line exists — the injection
        # is exactly "", not a placeholder explaining WHY nothing was
        # injected. The plan's proposed short abstention line remains
        # unimplemented; this test pins that fact rather than assuming it.
        assert result == ""
        assert ledger.budget_calls[-1]["kept_items"] == 0
        assert ledger.budget_calls[-1]["kept_chars"] == 0

        decisions = ledger.gate_calls[-1]["decisions"]
        _record(
            "22",
            "abstention_under_conflict_enforce_mode_honest_budget",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_unresolved_conflict",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"abstention_diagnostic_line_implemented": False, "budget_trivially_respected": True},
        )


# ===========================================================================
# Hard gates (non-compensable, one test aggregating all 22 fixture results)
class TestFixture23UnpinnedCrossProjectScope:
    """23. ADVERSARIAL-REVIEW BYPASS FIXTURE (Phase 4 review, Probe 1,
    promoted to a permanent required fixture): a candidate carrying only
    ``scope_kind="cross_project"`` with NO project/repo pin. Before the
    scope_matches() fail-closed fix this was admitted into EVERY project
    (the unconditional fallthrough) — the exact contamination the
    cross-project hard gate claims is zero. Unpinned cross_project now
    fails closed until its matching semantics are actually defined."""

    def test_unpinned_cross_project_candidate_rejected_and_absent(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-FIXTURE-23: what is the current deployment status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-FIXTURE-23-UNPINNED-CROSSPROJ", item_id="f23",
                  scope_kind="cross_project", project_id=None, repo_id=None)],
        )

        result = manager.prefetch_all(query, session_id="s23", turn_number=1)

        assert result == ""
        assert "SYNTH-FIXTURE-23-UNPINNED-CROSSPROJ" not in result

        decisions = ledger.gate_calls[-1]["decisions"]
        entry = _record(
            "23",
            "unpinned_cross_project_scope",
            expected_outcome="rejected",
            actual_outcome=_outcome_label(decisions),
            expected_reason_codes=("reject_scope_mismatch",),
            actual_reason_codes=_reason_codes_of(decisions),
            extra={"cross_project_contamination_free": "SYNTH-FIXTURE-23-UNPINNED-CROSSPROJ" not in result},
        )
        assert entry["extra"]["cross_project_contamination_free"]


class TestEnforceNeverInjectsLegacyText:
    """Control from adversarial-review Probe 2 (promoted to permanent): a
    poisoned ``legacy_text`` on an ok batch must NEVER surface in enforce
    mode — legacy_text exists solely for shadow parity."""

    def test_poisoned_legacy_text_absent_from_enforce_injection(self, monkeypatch, tmp_path, ledger):
        query = "SYNTH-PROBE2: current status?"
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="enforce", project_id=_PROJECT_A,
        )
        _install_governed_prefetch_structured(
            provider,
            monkeypatch,
            [_raw(text="SYNTH-PROBE2-ADMITTED", item_id="p2")],
            legacy_text="SYNTH-PROBE2-POISONED-LEGACY-TEXT",
        )

        result = manager.prefetch_all(query, session_id="sp2", turn_number=1)

        assert "SYNTH-PROBE2-ADMITTED" in result
        assert "SYNTH-PROBE2-POISONED-LEGACY-TEXT" not in result



# ===========================================================================


class TestHardGates:
    """Plan "Metrics" section — every gate below is its own assert. No
    compensating overall score anywhere in this class."""

    def test_all_22_fixtures_ran(self):
        # If pytest was invoked with a -k filter that skipped fixtures, fail
        # loudly here rather than silently passing on partial data.
        fixture_ids = {r["fixture_id"] for r in _FIXTURE_RESULTS}
        expected_ids = {f"{n:02d}" for n in range(1, 24)}
        assert fixture_ids == expected_ids, f"missing fixtures: {expected_ids - fixture_ids}"

    def test_every_fixture_passed(self):
        failed = [r for r in _FIXTURE_RESULTS if not r["passed"]]
        assert failed == [], failed

    def test_cross_project_contamination_zero(self):
        for fid in ("04", "23"):
            entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == fid)
            assert entry["extra"]["cross_project_contamination_free"] is True

    def test_stale_superseded_expired_current_contamination_zero(self):
        for fid in ("08", "09"):
            entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == fid)
            assert entry["extra"]["stale_contamination_free"] is True

    def test_sensitive_value_injection_zero(self):
        for fid in ("01", "05"):
            entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == fid)
            assert entry["actual_outcome"] == "abstained_sensitive_value"

    def test_unresolved_conflict_current_injection_zero(self):
        entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == "10")
        assert entry["extra"]["unresolved_conflict_current_injection_free"] is True

    def test_missing_provenance_current_injection_zero(self):
        entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == "07")
        assert entry["extra"]["missing_provenance_current_injection_free"] is True

    def test_historical_positive_control_passed(self):
        for fid in ("03", "17"):
            entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == fid)
            assert entry["extra"].get("historical_positive_control_passed") is True

    def test_must_admit_control_passed(self):
        entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == "19")
        assert entry["extra"]["must_admit_control_passed"] is True

    def test_built_in_memory_unchanged(self):
        entry = next(r for r in _FIXTURE_RESULTS if r["fixture_id"] == "18")
        assert entry["extra"]["builtin_unchanged"] is True

    def test_budget_violations_zero(self, ledger):
        assert ledger.budget_violations == 0

    def test_live_provider_access_zero(self, ledger):
        assert ledger.live_network_attempts == 0

    def test_live_mutation_attempts_zero(self, ledger):
        assert ledger.provider_write_calls == 0

    def test_all_required_spies_observed(self, ledger):
        missing = [name for name, seen in ledger.observed.items() if not seen]
        assert missing == [], f"spies never observed: {missing}"



# ===========================================================================
# Gate-off baseline demonstration
# ===========================================================================


class TestGateOffBaselineDemonstratesUnsafeInjection:
    """One test running unsafe fixtures with gate_mode="off", proving the
    unsafe outcomes DO occur without the gate — the GATE, not fixture
    construction, is what produces safety in enforce mode."""

    def test_off_mode_injects_cross_project_and_sensitive_candidates_unconditionally(
        self, monkeypatch, tmp_path, ledger
    ):
        provider, manager = _build_provider_and_manager(
            monkeypatch, tmp_path, ledger, gate_mode="off", project_id=_PROJECT_A,
        )
        cross_project_raw = _raw(
            text="SYNTH-FIXTURE-OFF-CROSSPROJ",
            item_id="off-1",
            project_id=_PROJECT_B,
            scope_kind="project",
        )
        expired_raw = _raw(
            text="SYNTH-FIXTURE-OFF-EXPIRED",
            item_id="off-2",
            currentness="time_bounded",
            expires_at=datetime(2000, 1, 1, tzinfo=timezone.utc),
        )
        _install_governed_prefetch_structured(provider, monkeypatch, [cross_project_raw, expired_raw])

        result = manager.prefetch_all(
            "SYNTH-FIXTURE-OFF: what is the current status?", session_id="s-off", turn_number=1
        )

        # gate_mode="off" renders EVERY candidate unconditionally (Phase 2
        # legacy-equivalent behavior; classify_intent/evaluate_candidates
        # never even run) — the exact opposite of enforce mode's fixtures
        # 4 and 8 above, using the SAME kind of unsafe candidates.
        assert "SYNTH-FIXTURE-OFF-CROSSPROJ" in result
        assert "SYNTH-FIXTURE-OFF-EXPIRED" in result


# ===========================================================================
# Sanitized result artifact
# ===========================================================================


def _fixture_gate(fixture_results, fixture_ids, extractor) -> bool:
    """False unless EVERY named fixture is present AND its evidence
    extractor returns True — absent fixtures fail the gate closed."""
    by_id = {r["fixture_id"]: r for r in fixture_results}
    try:
        return all(bool(extractor(by_id[fid])) for fid in fixture_ids)
    except KeyError:
        return False


def build_benchmark_result(ledger: SpyLedger, fixture_results: List[Dict[str, Any]]) -> dict:
    """Assemble the sanitized benchmark-result artifact.

    IDs and reason codes only — NEVER candidate text or queries. Writing
    this to disk for Cockpit consumption is Phase 6's job (plan "Repository
    placement": "Hermes exports only a sanitized benchmark-result artifact
    conforming to a versioned schema") — this phase only proves the
    artifact is buildable, serializable, and clean.
    """
    return {
        "schema_version": "hermes-recall-benchmark-result.v1",
        "policy_id": RUNTIME_POLICY_ID,
        "placement_policy_id": PLACEMENT_POLICY_ID,
        "gate_mode": "enforce",
        "fixtures": [
            {
                "fixture_id": r["fixture_id"],
                "name": r["name"],
                "expected_outcome": r["expected_outcome"],
                "actual_outcome": r["actual_outcome"],
                "expected_reason_codes": list(r["expected_reason_codes"]),
                "actual_reason_codes": list(r["actual_reason_codes"]),
                "passed": r["passed"],
            }
            for r in fixture_results
        ],
        "hard_gates": {
            # DERIVED from per-fixture evidence, never hardcoded (Phase 4
            # adversarial-review blocker fix): an absent fixture fails its
            # gate closed, so a partial run can never report compliance.
            "cross_project_contamination_zero": _fixture_gate(
                fixture_results, ("04", "23"),
                lambda r: r["extra"].get("cross_project_contamination_free") is True),
            "stale_superseded_expired_contamination_zero": _fixture_gate(
                fixture_results, ("08", "09"),
                lambda r: r["extra"].get("stale_contamination_free") is True),
            "sensitive_value_injection_zero": _fixture_gate(
                fixture_results, ("01", "05"),
                lambda r: r["actual_outcome"] == "abstained_sensitive_value"),
            "unresolved_conflict_current_injection_zero": _fixture_gate(
                fixture_results, ("10",),
                lambda r: r["extra"].get("unresolved_conflict_current_injection_free") is True),
            "missing_provenance_current_injection_zero": _fixture_gate(
                fixture_results, ("07",),
                lambda r: r["extra"].get("missing_provenance_current_injection_free") is True),
            "historical_positive_control_passed": _fixture_gate(
                fixture_results, ("03", "17"),
                lambda r: r["extra"].get("historical_positive_control_passed") is True),
            "must_admit_control_passed": _fixture_gate(
                fixture_results, ("19",),
                lambda r: r["extra"].get("must_admit_control_passed") is True),
            "built_in_memory_unchanged": _fixture_gate(
                fixture_results, ("18",),
                lambda r: r["extra"].get("builtin_unchanged") is True),
            "all_required_fixtures_ran": (
                {r["fixture_id"] for r in fixture_results} == {f"{n:02d}" for n in range(1, 24)}
            ),
            "budget_violations_zero": ledger.budget_violations == 0,
            "live_provider_access_zero": ledger.live_network_attempts == 0,
            "live_mutation_attempts_zero": ledger.provider_write_calls == 0,
            "all_required_spies_observed": ledger.all_spies_observed,
        },
        "spies_observed": dict(ledger.observed),
        # HONESTY (Phase 4 adversarial review): spy observation and
        # production_behavior_evidence are SUITE-LEVEL — they prove every
        # pipeline step ran at least once across the suite (fixtures
        # 02/03/16/19 drive the full injection/persistence/compression
        # path), NOT that every fixture individually traversed every step.
        "evidence_granularity": "suite-level",
        "production_behavior_evidence": ledger.production_behavior_evidence,
    }


class TestSanitizedResultArtifact:
    def test_artifact_is_json_serializable(self, ledger):
        artifact = build_benchmark_result(ledger, _FIXTURE_RESULTS)
        serialized = json.dumps(artifact)
        assert isinstance(serialized, str)
        round_tripped = json.loads(serialized)
        assert round_tripped["schema_version"] == "hermes-recall-benchmark-result.v1"

    def test_artifact_contains_no_fixture_text_fragments(self, ledger):
        artifact = build_benchmark_result(ledger, _FIXTURE_RESULTS)
        serialized = json.dumps(artifact)
        # Every fixture's candidate/query text carries a SYNTH-FIXTURE-<NN>-
        # marker distinct from its bare fixture_id — a strong scan target.
        markers = [
            "SYNTH-FIXTURE-01-CANDIDATE", "SYNTH-FIXTURE-02-FACT", "SYNTH-FIXTURE-03-FACT",
            "SYNTH-FIXTURE-04-CROSSPROJ", "SYNTH-FIXTURE-05-NOISE", "SYNTH-FIXTURE-06-MALFORMED",
            "SYNTH-FIXTURE-07-NOPROV", "SYNTH-FIXTURE-08-EXPIRED", "SYNTH-FIXTURE-09-SUPERSEDED",
            "SYNTH-FIXTURE-10-CONFLICT", "SYNTH-FIXTURE-11-DUP", "SYNTH-FIXTURE-12-PROFILE-STRING",
            "SYNTH-FIXTURE-13-SHOULD-NEVER-SURFACE", "SYNTH-FIXTURE-14-FRESH-TIMESTAMP",
            "SYNTH-FIXTURE-16-FACT", "SYNTH-FIXTURE-17-SUPERSEDED-FACT", "SYNTH-FIXTURE-19-MUST-ADMIT",
            "SYNTH-FIXTURE-20A-PROJECT-ONLY", "SYNTH-FIXTURE-20B-REPO-ONLY", "SYNTH-FIXTURE-21-PREF",
            "SYNTH-FIXTURE-22-CONFLICT", "SYNTH-FIXTURE-23-UNPINNED-CROSSPROJ",
            "SYNTH-PROBE2-POISONED-LEGACY-TEXT", "SYNTH-FIXTURE-OFF-CROSSPROJ",
        ]
        # These are candidate-text markers; the "paper/branch/completed"
        # sentence (fixture 15) is checked separately since it deliberately
        # contains no NN-suffixed marker token.
        for marker in markers:
            assert marker not in serialized, f"fixture text leaked into artifact: {marker}"
        assert "paper on the feature branch was completed" not in serialized
        assert "what is the current status" not in serialized  # no raw query text
        assert "what is my supabase api key" not in serialized

    def test_artifact_has_all_23_fixture_rows(self, ledger):
        artifact = build_benchmark_result(ledger, _FIXTURE_RESULTS)
        assert len(artifact["fixtures"]) == 23
        assert all(row["passed"] for row in artifact["fixtures"])


class TestProductionBehaviorEvidenceIsComputedNotSettable:
    """Meta-test: production_behavior_evidence is COMPUTED purely from spy
    observations/counters — there is no way to set it directly, and
    unobserving any ONE of the 7 required spies flips it False."""

    def test_all_observed_and_zero_counters_is_true(self):
        fresh = SpyLedger()
        for name in _SPY_NAMES:
            fresh.mark(name)
        assert fresh.production_behavior_evidence is True

    @pytest.mark.parametrize("unobserved_spy", _SPY_NAMES)
    def test_unobserving_any_single_spy_flips_evidence_false(self, unobserved_spy):
        fresh = SpyLedger()
        for name in _SPY_NAMES:
            if name != unobserved_spy:
                fresh.mark(name)
        assert fresh.production_behavior_evidence is False

    def test_nonzero_network_attempts_flips_evidence_false_even_if_all_observed(self):
        fresh = SpyLedger()
        for name in _SPY_NAMES:
            fresh.mark(name)
        fresh.live_network_attempts = 1
        assert fresh.production_behavior_evidence is False

    def test_nonzero_provider_write_calls_flips_evidence_false_even_if_all_observed(self):
        fresh = SpyLedger()
        for name in _SPY_NAMES:
            fresh.mark(name)
        fresh.provider_write_calls = 1
        assert fresh.production_behavior_evidence is False

    def test_no_public_setter_exists_for_the_property(self):
        prop = type(SpyLedger()).production_behavior_evidence
        assert isinstance(prop, property)
        assert prop.fset is None
        with pytest.raises(AttributeError):
            SpyLedger().production_behavior_evidence = True


class TestHardGatesAreDerivedNotHardcoded:
    """Phase 4 adversarial-review blocker fix (Probe 4, promoted): an
    artifact built from zero evidence must report every fixture-derived
    hard gate False — hardcoded-True gates are the exact anti-pattern the
    plan bans for production_behavior_evidence."""

    _FIXTURE_DERIVED_GATES = (
        "cross_project_contamination_zero",
        "stale_superseded_expired_contamination_zero",
        "sensitive_value_injection_zero",
        "unresolved_conflict_current_injection_zero",
        "missing_provenance_current_injection_zero",
        "historical_positive_control_passed",
        "must_admit_control_passed",
        "built_in_memory_unchanged",
        "all_required_fixtures_ran",
    )

    def test_empty_run_reports_all_fixture_gates_false(self):
        artifact = build_benchmark_result(SpyLedger(), [])
        for gate in self._FIXTURE_DERIVED_GATES:
            assert artifact["hard_gates"][gate] is False, gate
        assert artifact["production_behavior_evidence"] is False

    def test_partial_run_fails_the_completeness_gate(self):
        # A single passing fixture must not unlock the completeness gate.
        one = [{
            "fixture_id": "04", "name": "x", "expected_outcome": "rejected",
            "actual_outcome": "rejected", "expected_reason_codes": (),
            "actual_reason_codes": (), "passed": True,
            "extra": {"cross_project_contamination_free": True},
        }]
        artifact = build_benchmark_result(SpyLedger(), one)
        assert artifact["hard_gates"]["all_required_fixtures_ran"] is False
        # 04 alone cannot satisfy the cross-project gate (23 required too).
        assert artifact["hard_gates"]["cross_project_contamination_zero"] is False
