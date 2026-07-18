"""Tests for memory.prefetch.* / memory.tools_mode config parsing and validation.

Plan: docs/plans/2026-07-17-governed-memory-compiler-recall-gate.md,
"6. Rendering and budget" (config semantics). Phase 3 Pass B implementation
spec: hermes_cli/config.py gets the memory.prefetch.* defaults dict +
memory.tools_mode, validated/clamped by _normalize_memory_prefetch_config()
at load time.

Each test uses its own tmp_path as HERMES_HOME so load_config()'s
(mtime, size)-keyed cache never collides across tests.
"""

import logging
import os
from unittest.mock import patch

import pytest
import yaml

from hermes_cli.config import DEFAULT_CONFIG, load_config


def _write_config(tmp_path, memory_overrides: dict) -> None:
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"memory": memory_overrides}), encoding="utf-8"
    )


class TestMemoryPrefetchDefaults:
    def test_defaults_present_with_no_user_config(self, tmp_path):
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        prefetch = config["memory"]["prefetch"]
        assert prefetch["structured"] is False
        assert prefetch["gate_mode"] == "off"
        assert prefetch["max_items"] == 8
        assert prefetch["max_chars"] == 6000
        assert prefetch["profile_mode"] == "preferences_only"
        assert prefetch["metrics_sink"] == "private_jsonl"
        assert config["memory"]["tools_mode"] == "legacy"

    def test_default_config_constant_has_no_runtime_policy_id_keys(self):
        """Deliberate deviation from the plan §6 sample block: runtime_policy_id /
        placement_policy_id are code constants (agent.memory_recall), never
        config keys — see the Phase 3B report for the rationale."""
        prefetch_defaults = DEFAULT_CONFIG["memory"]["prefetch"]
        assert "runtime_policy_id" not in prefetch_defaults
        assert "placement_policy_id" not in DEFAULT_CONFIG["memory"]


class TestMemoryPrefetchEnumValidation:
    @pytest.mark.parametrize("bad_value", ["bogus", "", 123, None])
    def test_invalid_gate_mode_resets_to_default_with_warning(self, tmp_path, caplog, bad_value):
        _write_config(tmp_path, {"prefetch": {"gate_mode": bad_value}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["gate_mode"] == "off"
        assert any(
            "memory.prefetch.gate_mode" in rec.message for rec in caplog.records
        )

    def test_valid_gate_mode_shadow_is_preserved(self, tmp_path):
        _write_config(tmp_path, {"prefetch": {"gate_mode": "shadow"}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        assert config["memory"]["prefetch"]["gate_mode"] == "shadow"

    def test_invalid_profile_mode_resets_to_default(self, tmp_path, caplog):
        _write_config(tmp_path, {"prefetch": {"profile_mode": "bogus"}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["profile_mode"] == "preferences_only"

    def test_invalid_metrics_sink_resets_to_default(self, tmp_path, caplog):
        _write_config(tmp_path, {"prefetch": {"metrics_sink": "bogus"}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["metrics_sink"] == "private_jsonl"

    def test_invalid_tools_mode_resets_to_default(self, tmp_path, caplog):
        _write_config(tmp_path, {"tools_mode": "bogus"})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["tools_mode"] == "legacy"
        assert any("memory.tools_mode" in rec.message for rec in caplog.records)

    def test_valid_tools_mode_off_is_preserved(self, tmp_path):
        _write_config(tmp_path, {"tools_mode": "off"})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        assert config["memory"]["tools_mode"] == "off"


class TestMemoryPrefetchClamping:
    @pytest.mark.parametrize("raw,expected", [(0, 1), (-5, 1), (1000, 64), (8, 8)])
    def test_max_items_clamped_to_1_64(self, tmp_path, raw, expected):
        _write_config(tmp_path, {"prefetch": {"max_items": raw}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        assert config["memory"]["prefetch"]["max_items"] == expected

    @pytest.mark.parametrize("raw,expected", [(0, 500), (100, 500), (999999, 50000), (6000, 6000)])
    def test_max_chars_clamped_to_500_50000(self, tmp_path, raw, expected):
        _write_config(tmp_path, {"prefetch": {"max_chars": raw}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        assert config["memory"]["prefetch"]["max_chars"] == expected

    def test_non_integer_max_items_resets_to_default_with_warning(self, tmp_path, caplog):
        _write_config(tmp_path, {"prefetch": {"max_items": "not-a-number"}})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["max_items"] == 8
        assert any("memory.prefetch.max_items" in rec.message for rec in caplog.records)


class TestEnforceRequiresToolsModeOff:
    def test_enforce_with_tools_mode_legacy_forced_back_to_shadow(self, tmp_path, caplog):
        _write_config(tmp_path, {"prefetch": {"gate_mode": "enforce"}, "tools_mode": "legacy"})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["gate_mode"] == "shadow"
        assert config["memory"]["tools_mode"] == "legacy"  # tools_mode itself is untouched
        assert any(
            "gate_mode=enforce requires memory.tools_mode=off" in rec.message
            for rec in caplog.records
        )

    def test_enforce_with_tools_mode_off_is_allowed(self, tmp_path, caplog):
        _write_config(tmp_path, {"prefetch": {"gate_mode": "enforce"}, "tools_mode": "off"})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
                config = load_config()
        assert config["memory"]["prefetch"]["gate_mode"] == "enforce"
        assert config["memory"]["tools_mode"] == "off"
        assert not any(
            "gate_mode=enforce requires" in rec.message for rec in caplog.records
        )

    def test_shadow_with_tools_mode_legacy_is_unaffected(self, tmp_path):
        _write_config(tmp_path, {"prefetch": {"gate_mode": "shadow"}, "tools_mode": "legacy"})
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
            config = load_config()
        assert config["memory"]["prefetch"]["gate_mode"] == "shadow"
        assert config["memory"]["tools_mode"] == "legacy"


def test_structured_quoted_string_false_stays_disabled(tmp_path, monkeypatch):
    """bool('false') is True — the string-aware parse must not enable
    structured prefetch on a quoted-'false' misconfiguration."""
    from hermes_cli.config import _normalize_memory_prefetch_config

    out = _normalize_memory_prefetch_config({"memory": {"prefetch": {"structured": "false"}}})
    assert out["memory"]["prefetch"]["structured"] is False

    out2 = _normalize_memory_prefetch_config({"memory": {"prefetch": {"structured": "true"}}})
    assert out2["memory"]["prefetch"]["structured"] is True
