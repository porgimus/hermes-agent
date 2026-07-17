"""Unit tests for the pure Phase 2 typed-ABI module (``agent/memory_recall.py``).

Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md,
section "4. Runtime ABI" (the contract) and "Phase 2 — typed ABI,
request envelope, and global budget" (this file's required-tests list,
items 10-13 in the implementation spec).

These tests only exercise the pure module — no providers, no manager, no
I/O. Manager/provider-integration tests live in
tests/agent/test_memory_provider.py.
"""

from __future__ import annotations

import dataclasses

import pytest

from agent.memory_recall import (
    CURRENTNESS_VALUES,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_ITEMS,
    PLACEMENT_POLICY_ID,
    RUNTIME_POLICY_ID,
    PrefetchRequest,
    RecallCandidate,
    apply_budget,
    normalize_candidate,
    scope_matches,
    wrap_legacy_string,
)


def _valid_raw(**overrides):
    """Minimal raw dict with every REQUIRED (no-safe-default) enum field set."""
    base = {
        "text": "synthetic-fact: user prefers dark mode",
        "authority": "advisory_recall",
        "sensitivity": "normal",
        "lifecycle_status": "active",
        "section_kind": "semantic_recall",
    }
    base.update(overrides)
    return base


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
    )
    base.update(overrides)
    return PrefetchRequest(**base)


def _candidate(**overrides):
    base = dict(
        provider="p",
        text="t",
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


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_policy_ids_are_the_pinned_constants():
    assert RUNTIME_POLICY_ID == "external-recall-v1"
    assert PLACEMENT_POLICY_ID == "memory-placement-v1"


def test_default_budget_constants():
    assert DEFAULT_MAX_ITEMS == 8
    assert DEFAULT_MAX_CHARS == 6000


# ---------------------------------------------------------------------------
# PrefetchRequest — no policy-id fields, requested_intent defaults to "current"
# ---------------------------------------------------------------------------


def test_prefetch_request_has_no_policy_id_fields():
    field_names = {f.name for f in dataclasses.fields(PrefetchRequest)}
    assert "runtime_policy_id" not in field_names
    assert "placement_policy_id" not in field_names
    assert "tenant_id" not in field_names


def test_prefetch_request_default_intent_and_budget():
    request = _request()
    assert request.requested_intent == "current"
    assert request.max_items == DEFAULT_MAX_ITEMS
    assert request.max_chars == DEFAULT_MAX_CHARS


def test_prefetch_request_is_frozen():
    request = _request()
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.query = "changed"


# ---------------------------------------------------------------------------
# Required test 13 — legacy_unstructured is derived, not a field
# ---------------------------------------------------------------------------


class TestLegacyUnstructuredDerived:
    def test_not_a_dataclass_field(self):
        field_names = {f.name for f in dataclasses.fields(RecallCandidate)}
        assert "legacy_unstructured" not in field_names
        assert "tenant_id" not in field_names

    def test_not_constructible_as_a_field(self):
        with pytest.raises(TypeError):
            _candidate(legacy_unstructured=True)

    def test_true_when_section_kind_is_legacy_external(self):
        candidate = _candidate(section_kind="legacy_external")
        assert candidate.legacy_unstructured is True

    def test_false_for_structured_section_kinds(self):
        for kind in ("profile_preference", "semantic_recall", "historical_recall"):
            assert _candidate(section_kind=kind).legacy_unstructured is False


# ---------------------------------------------------------------------------
# wrap_legacy_string
# ---------------------------------------------------------------------------


class TestWrapLegacyString:
    def test_shape(self):
        candidate = wrap_legacy_string("honcho", "synthetic legacy text")
        assert candidate.provider == "honcho"
        assert candidate.text == "synthetic legacy text"
        assert candidate.section_kind == "legacy_external"
        assert candidate.authority == "advisory_recall"
        assert candidate.currentness == "unknown"
        assert candidate.scope_kind == "unknown"
        assert candidate.sensitivity == "normal"
        assert candidate.legacy_unstructured is True

    def test_provenance_fields_are_none_or_empty(self):
        candidate = wrap_legacy_string("honcho", "x")
        assert candidate.item_id is None
        assert candidate.source_system is None
        assert candidate.source_ref is None
        assert candidate.source_hash is None
        assert candidate.observed_at is None
        assert candidate.verified_at is None
        assert candidate.expires_at is None
        assert candidate.project_id is None
        assert candidate.repo_id is None
        assert candidate.profile_id is None
        assert candidate.similarity is None
        assert candidate.superseded_by == ()
        assert candidate.contradiction_ids == ()


# ---------------------------------------------------------------------------
# normalize_candidate — required test 11
# ---------------------------------------------------------------------------


class TestNormalizeCandidate:
    def test_valid_candidate_roundtrips(self):
        raw = _valid_raw(
            scope_kind="project",
            currentness="current_verified",
            project_id="proj-1",
            similarity=0.87,
        )
        candidate = normalize_candidate("hy-memory", raw)
        assert candidate is not None
        assert candidate.provider == "hy-memory"
        assert candidate.text == raw["text"]
        assert candidate.scope_kind == "project"
        assert candidate.project_id == "proj-1"
        assert candidate.similarity == pytest.approx(0.87)

    def test_drops_arbitrary_metadata_keys(self):
        raw = _valid_raw(unexpected_key="should be dropped", another_junk_field=123)
        candidate = normalize_candidate("hy-memory", raw)
        assert candidate is not None
        assert not hasattr(candidate, "unexpected_key")
        assert not hasattr(candidate, "another_junk_field")
        field_names = {f.name for f in dataclasses.fields(RecallCandidate)}
        assert "unexpected_key" not in field_names

    def test_missing_text_returns_none(self):
        raw = _valid_raw()
        del raw["text"]
        assert normalize_candidate("p", raw) is None

    def test_empty_text_returns_none(self):
        assert normalize_candidate("p", _valid_raw(text="")) is None
        assert normalize_candidate("p", _valid_raw(text="   ")) is None

    def test_non_string_text_returns_none(self):
        assert normalize_candidate("p", _valid_raw(text=12345)) is None

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("scope_kind", "not-a-real-scope"),
            ("currentness", "not-a-real-currentness"),
            ("authority", "explicit_user_authority"),  # deliberately excluded per plan §4
            ("sensitivity", "extremely-secret"),
            ("lifecycle_status", "made-up-status"),
            ("section_kind", "raw_external_dump"),
        ],
    )
    def test_malformed_enum_value_returns_none(self, field_name, bad_value):
        raw = _valid_raw(**{field_name: bad_value})
        assert normalize_candidate("p", raw) is None

    @pytest.mark.parametrize("missing_field", ["authority", "sensitivity", "lifecycle_status", "section_kind"])
    def test_missing_required_enum_field_returns_none(self, missing_field):
        """Fields with no safe 'unknown' member are required, not defaulted."""
        raw = _valid_raw()
        del raw[missing_field]
        assert normalize_candidate("p", raw) is None

    def test_missing_optional_enum_fields_default_to_unknown(self):
        raw = _valid_raw()  # no scope_kind / currentness supplied
        candidate = normalize_candidate("p", raw)
        assert candidate is not None
        assert candidate.scope_kind == "unknown"
        assert candidate.currentness == "unknown"

    def test_missing_optional_fields_default_to_none_or_empty_tuple(self):
        candidate = normalize_candidate("p", _valid_raw())
        assert candidate is not None
        assert candidate.item_id is None
        assert candidate.source_system is None
        assert candidate.source_ref is None
        assert candidate.source_hash is None
        assert candidate.observed_at is None
        assert candidate.verified_at is None
        assert candidate.expires_at is None
        assert candidate.project_id is None
        assert candidate.repo_id is None
        assert candidate.profile_id is None
        assert candidate.similarity is None
        assert candidate.superseded_by == ()
        assert candidate.contradiction_ids == ()

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("scope_kind", ["project"]),
            ("scope_kind", {"kind": "project"}),
            ("scope_kind", True),
            ("project_id", ["proj-1"]),
            ("project_id", {"id": "proj-1"}),
            ("project_id", False),
            ("repo_id", ["repo-1"]),
            ("repo_id", {"id": "repo-1"}),
        ],
    )
    def test_list_dict_bool_scope_discriminators_never_coerced(self, field_name, bad_value):
        """Plan §4: never str(...)-coerce lists/dicts/bools into trusted matches."""
        raw = _valid_raw(**{field_name: bad_value})
        assert normalize_candidate("p", raw) is None

    def test_superseded_by_must_be_list_or_tuple_of_strings(self):
        assert normalize_candidate("p", _valid_raw(superseded_by="not-a-list")) is None
        assert normalize_candidate("p", _valid_raw(superseded_by=[1, 2])) is None
        candidate = normalize_candidate("p", _valid_raw(superseded_by=["id-1", "id-2"]))
        assert candidate is not None
        assert candidate.superseded_by == ("id-1", "id-2")

    def test_similarity_rejects_bool(self):
        """bool is an int subclass in Python — must not silently pass as a number."""
        assert normalize_candidate("p", _valid_raw(similarity=True)) is None

    def test_similarity_accepts_int_and_float(self):
        candidate_int = normalize_candidate("p", _valid_raw(similarity=1))
        candidate_float = normalize_candidate("p", _valid_raw(similarity=0.5))
        assert candidate_int.similarity == 1.0
        assert candidate_float.similarity == 0.5

    def test_non_mapping_raw_returns_none(self):
        assert normalize_candidate("p", "not-a-mapping") is None
        assert normalize_candidate("p", None) is None


# ---------------------------------------------------------------------------
# scope_matches — required test 12
# ---------------------------------------------------------------------------


class TestScopeMatches:
    def test_matching_project_id_matches(self):
        request = _request(project_id="proj-1")
        candidate = _candidate(scope_kind="project", project_id="proj-1")
        assert scope_matches(request, candidate) is True

    def test_mismatched_project_id_denied(self):
        request = _request(project_id="proj-1")
        candidate = _candidate(scope_kind="project", project_id="proj-2")
        assert scope_matches(request, candidate) is False

    def test_request_side_none_candidate_side_set_denied(self):
        request = _request(project_id=None)
        candidate = _candidate(scope_kind="project", project_id="proj-1")
        assert scope_matches(request, candidate) is False

    def test_repo_id_dimension_independent_of_project(self):
        request = _request(project_id="proj-1", repo_id=None)
        candidate = _candidate(scope_kind="repo", project_id="proj-1", repo_id="repo-1")
        # project matches, but repo is pinned on the candidate and unset on the request.
        assert scope_matches(request, candidate) is False

    def test_both_dimensions_must_match_independently(self):
        request = _request(project_id="proj-1", repo_id="repo-1")
        candidate = _candidate(scope_kind="repo", project_id="proj-1", repo_id="repo-1")
        assert scope_matches(request, candidate) is True

        candidate_bad_repo = _candidate(scope_kind="repo", project_id="proj-1", repo_id="repo-2")
        assert scope_matches(request, candidate_bad_repo) is False

    def test_cross_agent_with_no_pins_matches(self):
        request = _request(project_id=None, repo_id=None)
        candidate = _candidate(scope_kind="cross_agent", project_id=None, repo_id=None)
        assert scope_matches(request, candidate) is True

    def test_unknown_scope_kind_never_matches(self):
        request = _request(project_id=None, repo_id=None)
        candidate = _candidate(scope_kind="unknown", project_id=None, repo_id=None)
        assert scope_matches(request, candidate) is False

    def test_unknown_scope_kind_denied_even_with_matching_pins(self):
        request = _request(project_id="proj-1")
        candidate = _candidate(scope_kind="unknown", project_id="proj-1")
        assert scope_matches(request, candidate) is False


# ---------------------------------------------------------------------------
# apply_budget — required test 10
# ---------------------------------------------------------------------------


class TestApplyBudget:
    def test_keeps_order(self):
        kept, excluded = apply_budget(["a", "b", "c"], max_items=8, max_chars=6000)
        assert kept == ["a", "b", "c"]
        assert excluded == 0

    def test_drops_items_beyond_max_items(self):
        texts = [f"item-{i}" for i in range(20)]
        kept, excluded = apply_budget(texts, max_items=8, max_chars=6000)
        assert kept == texts[:8]
        assert excluded == 12

    def test_twenty_candidates_stay_within_budget(self):
        """Required test 10: 20 candidates -> at most 8 items and 6000 chars."""
        texts = [f"synthetic-fact-{i}: some recalled detail here" for i in range(20)]
        kept, excluded = apply_budget(texts, DEFAULT_MAX_ITEMS, DEFAULT_MAX_CHARS)
        assert len(kept) <= DEFAULT_MAX_ITEMS
        assert sum(len(t) for t in kept) <= DEFAULT_MAX_CHARS
        assert excluded == len(texts) - len(kept)

    def test_truncates_overlong_single_item_to_max_chars(self):
        long_text = "x" * 10000
        kept, excluded = apply_budget([long_text], max_items=8, max_chars=6000)
        assert kept == ["x" * 6000]
        assert excluded == 0

    def test_excludes_items_once_budget_is_exhausted(self):
        # First item consumes the whole budget; second gets fully excluded.
        kept, excluded = apply_budget(["x" * 6000, "y" * 10], max_items=8, max_chars=6000)
        assert kept == ["x" * 6000]
        assert excluded == 1

    def test_empty_input(self):
        kept, excluded = apply_budget([], max_items=8, max_chars=6000)
        assert kept == []
        assert excluded == 0


class TestApplyBudgetBoundaries:
    """Boundary coverage from the adversarial ABI review."""

    def test_exact_boundary_length_kept_and_budget_zeroed(self):
        kept, excluded = apply_budget(["abcde", "x"], 8, 5)
        assert kept == ["abcde"]
        assert excluded == 1

    def test_empty_string_zero_cost_until_budget_exhausted(self):
        # An empty item is zero-cost while budget remains, but once the
        # cumulative total reaches max_chars, remaining==0 excludes even
        # zero-cost items (documented: "zero remaining budget is excluded").
        kept, excluded = apply_budget(["", "ab", ""], 8, 2)
        assert kept == ["", "ab"]
        assert excluded == 1

    def test_truncation_never_exceeds_max_chars(self):
        kept, _ = apply_budget(["abcdefgh"], 8, 3)
        assert kept == ["abc"]
        assert sum(len(t) for t in kept) <= 3
