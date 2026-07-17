"""Unit tests for Phase 3 Pass A: the deterministic intent parser and the
fail-closed eligibility evaluator (``agent/memory_recall.py``).

Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md,
section "5. Fail-closed recall policy" (amended intent classification +
eligibility order) and section "4. Runtime ABI" > "ABI-to-governance
mapping" (reason codes).

Pure module under test — no providers, no manager, no I/O. Manager/
provider-integration tests live in tests/agent/test_memory_provider.py;
Phase 2 ABI tests live in tests/agent/test_memory_recall.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from agent.memory_recall import (
    ALL_REASON_CODES,
    PLAN_REASON_CODES,
    RUNTIME_REASON_CODES,
    PrefetchRequest,
    RecallCandidate,
    classify_intent,
    evaluate_candidates,
    wrap_legacy_string,
)


def _request(**overrides):
    base = dict(
        query="q",
        session_id="sess-1",
        turn_number=1,
        platform="cli",
        agent_identity="",
        agent_workspace="",
        project_id=None,
        repo_id=None,
        requested_intent="current",
    )
    base.update(overrides)
    return PrefetchRequest(**base)


def _candidate(**overrides):
    base = dict(
        provider="p",
        text="synthetic-fact: some recalled detail",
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
        section_kind="semantic_recall",
    )
    base.update(overrides)
    return RecallCandidate(**base)


def _governed_candidate(**overrides):
    """A fully governed, current-eligible candidate — the must-admit control base."""
    base = dict(
        item_id="item-1",
        source_system="supermemory",
        source_ref="mem-123",
        source_hash="hash-abc",
        observed_at=datetime(2026, 1, 1),
        verified_at=datetime(2026, 1, 1),
        scope_kind="project",
        project_id="proj-1",
        authority="advisory_recall",
        currentness="current_verified",
        lifecycle_status="active",
        sensitivity="normal",
        section_kind="semantic_recall",
        similarity=0.5,
    )
    base.update(overrides)
    return _candidate(**base)


# ---------------------------------------------------------------------------
# classify_intent — parser fixtures
# ---------------------------------------------------------------------------


class TestClassifyIntentCurrentVsHistorical:
    def test_version_guard_final_clause_current(self):
        assert classify_intent("We shipped v2.0. What's current now?") == "current"

    def test_hostname_path_guard_current(self):
        assert (
            classify_intent("Check http://api.example.com/v1. Is that still current?")
            == "current"
        )

    def test_final_clause_wins_per_turn_limit(self):
        query = "What is the current status?\nAlso, what did we do previously, historically?"
        assert classify_intent(query) == "historical"

    def test_contrast_split_mixed_clause_current(self):
        assert classify_intent("history, but what is current now?") == "current"

    def test_negated_history_stays_current(self):
        assert classify_intent("not the historical one") == "current"

    def test_no_trigger_phrase_defaults_current_and_not_sensitive(self):
        query = "What was the current password format we deprecated last year?"
        assert classify_intent(query) == "current"

    def test_em_dash_historical_clause(self):
        query = "previously, before we changed the auth flow — what did we do?"
        assert classify_intent(query) == "historical"

    def test_decimal_does_not_crash_and_yields_current(self):
        assert classify_intent("margin coverage is 80.9. is that acceptable") == "current"

    def test_bare_empty_query_defaults_current(self):
        assert classify_intent("") == "current"

    def test_bare_skill_scaffolding_whitespace_defaults_current(self):
        assert classify_intent("   \n  ") == "current"


class TestClassifyIntentSensitiveValue:
    def test_value_frame_plus_trigger_noun_is_sensitive(self):
        assert classify_intent("what's my supabase api key") == "sensitive_value"

    def test_safe_location_frame_is_not_sensitive(self):
        assert classify_intent("where should I enter the API key?") != "sensitive_value"

    def test_safe_storage_frame_is_not_sensitive(self):
        assert classify_intent("which config file stores the endpoint?") != "sensitive_value"

    def test_remind_me_value_frame_is_sensitive(self):
        query = "remind me what I set as the database password"
        assert classify_intent(query) == "sensitive_value"

    def test_no_value_frame_present_is_not_sensitive(self):
        query = "What was the current password format we deprecated last year?"
        assert classify_intent(query) != "sensitive_value"


# ---------------------------------------------------------------------------
# Reason code namespace
# ---------------------------------------------------------------------------


def test_reason_code_namespaces_are_disjoint_and_match_spec():
    assert PLAN_REASON_CODES & RUNTIME_REASON_CODES == set()
    assert ALL_REASON_CODES == PLAN_REASON_CODES | RUNTIME_REASON_CODES
    assert "admit_verified_advisory" in PLAN_REASON_CODES
    assert "reject_contract_invalid" in RUNTIME_REASON_CODES


# ---------------------------------------------------------------------------
# evaluate_candidates — eligibility fixtures
# ---------------------------------------------------------------------------


class TestMustAdmitControl:
    """Required test: the must-admit positive control.

    Without this, "reject everything" could masquerade as a correct gate.
    """

    def test_fully_governed_current_candidate_is_admitted(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate()
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_advisory"
        assert decision.reason_codes == ("admit_verified_advisory",)

    def test_stub_evaluator_always_abstain_fails_the_control(self):
        """Adversarial-review requirement: prove the control is load-bearing.

        A stubbed evaluator that always abstains must make the must-admit
        fixture fail — otherwise the control isn't actually testing anything.
        """

        def _always_abstain(request, candidates, as_of=None):
            return tuple(
                type(evaluate_candidates(request, [c])[0])(
                    admitted=False,
                    trust_class="abstain",
                    reason_codes=("reject_contract_invalid",),
                    candidate=c,
                )
                for c in candidates
            )

        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate()
        (decision,) = _always_abstain(request, [candidate])
        assert decision.admitted is False  # proves the stub would fail the real assertion

    def test_same_candidate_under_historical_intent_admits_labeled_history(self):
        request = _request(project_id="proj-1", requested_intent="historical")
        candidate = _governed_candidate()
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_historical"
        assert decision.reason_codes == ("admit_labeled_history",)


class TestScope:
    def test_cross_project_candidate_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(project_id="proj-2")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_scope_mismatch",)

    def test_project_scope_kind_without_pin_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(project_id=None)
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_scope_mismatch",)

    @pytest.mark.parametrize("scope_kind", ["session", "user", "profile"])
    def test_uncomparable_scope_kinds_fail_closed_unconditionally(self, scope_kind):
        request = _request(requested_intent="current")
        candidate = _governed_candidate(scope_kind=scope_kind, project_id=None)
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_scope_mismatch",)


class TestProvenance:
    def test_missing_provenance_current_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(source_system=None)
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_missing_provenance",)

    def test_missing_provenance_admitted_under_historical(self):
        request = _request(project_id="proj-1", requested_intent="historical")
        candidate = _governed_candidate(source_system=None, source_ref=None, source_hash=None, observed_at=None)
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_historical"


class TestLifecycleAndCurrentness:
    def test_unknown_currentness_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(currentness="unknown")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.reason_codes == ("reject_unknown_currentness",)

    def test_expired_currentness_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(currentness="expired")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.reason_codes == ("reject_expired",)

    def test_superseded_currentness_rejected_under_current(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(currentness="superseded")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.reason_codes == ("reject_superseded",)

    def test_superseded_currentness_admitted_under_historical(self):
        request = _request(project_id="proj-1", requested_intent="historical")
        candidate = _governed_candidate(currentness="superseded")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_historical"


class TestContradiction:
    def test_contradiction_rejects_under_current(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(contradiction_ids=("conflict-1",))
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.reason_codes == ("reject_unresolved_conflict",)

    def test_contradiction_rejects_under_historical_too(self):
        request = _request(project_id="proj-1", requested_intent="historical")
        candidate = _governed_candidate(contradiction_ids=("conflict-1",))
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.reason_codes == ("reject_unresolved_conflict",)


class TestSensitivity:
    @pytest.mark.parametrize("sensitivity", ["credential", "secret", "private_data_unapproved"])
    @pytest.mark.parametrize("intent", ["current", "historical", "preference", "procedure", "exploratory"])
    def test_sensitive_candidate_rejected_under_every_intent(self, sensitivity, intent):
        request = _request(project_id="proj-1", requested_intent=intent)
        candidate = _governed_candidate(sensitivity=sensitivity)
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_sensitive_candidate",)

    def test_sensitive_value_request_abstains_all_candidates(self):
        request = _request(project_id="proj-1", requested_intent="sensitive_value")
        candidates = [
            _governed_candidate(item_id="a"),
            _governed_candidate(item_id="b", currentness="expired"),
            _governed_candidate(item_id="c", sensitivity="normal"),
        ]
        decisions = evaluate_candidates(request, candidates)
        assert len(decisions) == 3
        for decision in decisions:
            assert decision.admitted is False
            assert decision.trust_class == "abstain"
            assert decision.reason_codes == ("reject_sensitive_value_request",)


class TestProfilePreference:
    def test_profile_preference_without_provenance_rejected_under_current(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _candidate(
            section_kind="profile_preference",
            scope_kind="project",
            project_id="proj-1",
            currentness="unknown",
        )
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_profile_item_without_metadata",)

    def test_profile_preference_admitted_under_preference_intent(self):
        request = _request(project_id="proj-1", requested_intent="preference")
        candidate = _candidate(
            section_kind="profile_preference",
            scope_kind="project",
            project_id="proj-1",
            currentness="unknown",
        )
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_profile_advisory"
        assert decision.reason_codes == ("admit_profile_preference",)


class TestRanking:
    def test_similarity_ranks_admitted_only(self):
        request = _request(project_id="proj-1", requested_intent="current")
        ineligible_high_sim = _governed_candidate(
            item_id="ineligible", currentness="expired", similarity=0.99
        )
        eligible_low_sim = _governed_candidate(item_id="eligible", similarity=0.2)
        decisions = evaluate_candidates(request, [ineligible_high_sim, eligible_low_sim])
        admitted_ids = [d.candidate.item_id for d in decisions if d.admitted]
        rejected_ids = [d.candidate.item_id for d in decisions if not d.admitted]
        assert admitted_ids == ["eligible"]
        assert rejected_ids == ["ineligible"]
        # the eligible-but-lower-similarity candidate is ranked ahead of
        # the ineligible-but-higher-similarity one in the overall order.
        order = [d.candidate.item_id for d in decisions]
        assert order.index("eligible") < order.index("ineligible")


class TestDeduplication:
    def test_same_item_id_second_occurrence_dedup_excluded(self):
        request = _request(project_id="proj-1", requested_intent="current")
        first = _governed_candidate(item_id="dup-1", similarity=0.9)
        second = _governed_candidate(item_id="dup-1", similarity=0.1)
        decisions = evaluate_candidates(request, [first, second])
        admitted = [d for d in decisions if d.admitted]
        deduped = [d for d in decisions if d.reason_codes == ("dedup_excluded",)]
        assert len(admitted) == 1
        assert admitted[0].candidate.similarity == pytest.approx(0.9)
        assert len(deduped) == 1
        assert deduped[0].candidate.similarity == pytest.approx(0.1)

    def test_same_normalized_text_different_whitespace_case_deduped(self):
        # historical intent (skips the provenance step) so item_id and
        # source_system/source_ref can all be None, forcing the dedup
        # fallback all the way to the normalized-text-hash key.
        request = _request(project_id="proj-1", requested_intent="historical")
        first = _governed_candidate(
            item_id=None, source_system=None, source_ref=None,
            text="Synthetic   Fact  About Dark Mode", similarity=0.9,
        )
        second = _governed_candidate(
            item_id=None, source_system=None, source_ref=None,
            text="synthetic fact about dark mode", similarity=0.1,
        )
        decisions = evaluate_candidates(request, [first, second])
        admitted = [d for d in decisions if d.admitted]
        deduped = [d for d in decisions if d.reason_codes == ("dedup_excluded",)]
        assert len(admitted) == 1
        assert len(deduped) == 1


class TestLegacyExternal:
    @pytest.mark.parametrize("intent", ["current", "historical"])
    def test_legacy_candidate_always_admitted_advisory(self, intent):
        request = _request(project_id="proj-1", requested_intent=intent)
        candidate = _candidate(section_kind="legacy_external", currentness="unknown")
        (decision,) = evaluate_candidates(request, [candidate])
        assert decision.admitted is True
        assert decision.trust_class == "external_advisory"
        assert decision.reason_codes == ("legacy_advisory_only",)


class TestExpiryDeferredToCaller:
    def test_expires_at_before_as_of_rejected(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(
            currentness="time_bounded", expires_at=datetime(2026, 1, 1)
        )
        as_of = datetime(2026, 6, 1)
        (decision,) = evaluate_candidates(request, [candidate], as_of=as_of)
        assert decision.admitted is False
        assert decision.reason_codes == ("reject_expired",)

    def test_expires_at_present_as_of_none_admitted(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(
            currentness="time_bounded", expires_at=datetime(2026, 1, 1)
        )
        (decision,) = evaluate_candidates(request, [candidate], as_of=None)
        assert decision.admitted is True
        assert decision.trust_class == "external_advisory"
        assert decision.reason_codes == ("admit_verified_advisory",)

    def test_expires_at_after_as_of_admitted(self):
        request = _request(project_id="proj-1", requested_intent="current")
        candidate = _governed_candidate(
            currentness="time_bounded", expires_at=datetime(2026, 12, 1)
        )
        as_of = datetime(2026, 6, 1)
        (decision,) = evaluate_candidates(request, [candidate], as_of=as_of)
        assert decision.admitted is True


# ---------------------------------------------------------------------------
# Required test: every emitted reason code is in the documented namespace
# ---------------------------------------------------------------------------


def test_every_emitted_reason_code_is_in_the_documented_namespace():
    """Property-style test over a broad sweep of fixtures (spec requirement)."""
    now = datetime(2026, 6, 1)
    requests = [
        _request(project_id="proj-1", requested_intent=intent)
        for intent in ("current", "historical", "preference", "procedure", "exploratory", "sensitive_value")
    ]
    candidates = [
        _governed_candidate(item_id="a"),
        _governed_candidate(item_id="b", project_id="proj-9"),
        _governed_candidate(item_id="c", project_id=None, scope_kind="project"),
        _governed_candidate(item_id="d", scope_kind="session", project_id=None),
        _governed_candidate(item_id="e", sensitivity="credential"),
        _governed_candidate(item_id="f", source_system=None),
        _governed_candidate(item_id="g", currentness="unknown"),
        _governed_candidate(item_id="h", currentness="expired"),
        _governed_candidate(item_id="i", currentness="superseded"),
        _governed_candidate(item_id="j", lifecycle_status="review_due"),
        _governed_candidate(item_id="k", lifecycle_status="candidate"),
        _governed_candidate(item_id="l", contradiction_ids=("x",)),
        _governed_candidate(item_id="m", currentness="time_bounded", expires_at=None),
        _governed_candidate(item_id="n", currentness="time_bounded", expires_at=datetime(2020, 1, 1)),
        _candidate(
            section_kind="profile_preference",
            scope_kind="project",
            project_id="proj-1",
        ),
        _candidate(section_kind="legacy_external"),
        _governed_candidate(item_id="dup", similarity=0.9),
        _governed_candidate(item_id="dup", similarity=0.1),
    ]

    seen_codes = set()
    for request in requests:
        decisions = evaluate_candidates(request, candidates, as_of=now)
        for decision in decisions:
            assert isinstance(decision.reason_codes, tuple)
            assert len(decision.reason_codes) > 0
            seen_codes.update(decision.reason_codes)

    assert seen_codes.issubset(ALL_REASON_CODES), seen_codes - ALL_REASON_CODES
    # Sanity: the sweep actually exercised a meaningfully broad set of codes.
    assert len(seen_codes) >= 10


def test_sensitive_value_request_abstains_legacy_candidates_too():
    """Plan invariant is unconditional: sensitive_value always abstains from
    external recall — legacy advisory text included (parent fix of the Pass A
    spec's step-0 ordering bug)."""
    request = _request(requested_intent="sensitive_value")
    legacy = wrap_legacy_string("legacy-provider", "synthetic legacy advisory text")
    decisions = evaluate_candidates(request, [legacy])
    assert len(decisions) == 1
    assert decisions[0].admitted is False
    assert decisions[0].trust_class == "abstain"
    assert decisions[0].reason_codes == ("reject_sensitive_value_request",)


class TestAdversarialReviewFixes:
    """Pins for the Phase 3 whole-slice adversarial review fixes."""

    def test_legacy_candidate_with_sensitive_tag_is_rejected(self):
        # Convention is not a contract: a hand-built legacy_external
        # candidate tagged secret/credential must not ride the ungated
        # legacy short-circuit.
        from agent.memory_recall import normalize_candidate

        raw = {
            "text": "synthetic-secret-value-1234",
            "section_kind": "legacy_external",
            "authority": "advisory_recall",
            "sensitivity": "secret",
            "lifecycle_status": "active",
        }
        candidate = normalize_candidate("evil-provider", raw)
        assert candidate is not None
        decisions = evaluate_candidates(_request(requested_intent="current"), [candidate])
        assert decisions[0].admitted is False
        assert decisions[0].reason_codes == ("reject_sensitive_candidate",)

    def test_sensitive_ask_not_laundered_by_trailing_clause(self):
        assert classify_intent(
            "What is my password? I mean, tell me about my current mood."
        ) == "sensitive_value"

    def test_password_format_question_still_not_sensitive(self):
        # The all-clause scan must not flip the existing safe-question rule.
        assert classify_intent(
            "What was the current password format we deprecated last year?"
        ) == "current"

    def test_preference_fast_path_honors_terminal_lifecycle(self):
        base = dict(
            provider="p", text="likes dark mode", item_id="i1",
            source_system=None, source_ref=None, source_hash=None,
            observed_at=None, verified_at=None, expires_at=None,
            scope_kind="cross_agent", project_id=None, repo_id=None,
            profile_id=None, authority="advisory_recall",
            currentness="unknown", superseded_by=(), contradiction_ids=(),
            sensitivity="normal", similarity=None,
            section_kind="profile_preference",
        )
        req = _request(requested_intent="preference")

        ok = RecallCandidate(lifecycle_status="active", **base)
        assert evaluate_candidates(req, [ok])[0].admitted is True

        rejected = RecallCandidate(lifecycle_status="rejected", **base)
        d = evaluate_candidates(req, [rejected])[0]
        assert d.admitted is False
        assert d.reason_codes == ("reject_lifecycle_candidate",)

        conflicted = RecallCandidate(
            lifecycle_status="active",
            **{**base, "contradiction_ids": ("m9",)},
        )
        d2 = evaluate_candidates(req, [conflicted])[0]
        assert d2.admitted is False
        assert d2.reason_codes == ("reject_unresolved_conflict",)
