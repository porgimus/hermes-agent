"""Offline facade-to-auxiliary contracts for opt-in, fail-closed plugin routes.

Only provider-client construction and the SDK response are substituted. Task
ownership, YAML config, trust gates, client cache, request shaping, retries and
fallback selection all run through production code.
"""
from __future__ import annotations

import asyncio
import copy
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent import auxiliary_client as auxiliary
from agent.plugin_llm import PluginLlmTextInput, PluginLlmTrustError
from hermes_cli import config as config_mod
from hermes_cli import plugins


METHODS = ("complete", "acomplete", "complete_structured", "acomplete_structured")
PRIMARY = "primary-provider"
MODEL = "pinned-model"
FALLBACK = "fallback-provider"
FALLBACK_MODEL = "fallback-model"
TASK = "private_review"
PAYLOAD = "private payload must stay on the selected route"
SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string"}},
    "required": ["verdict"],
    "additionalProperties": False,
}


class ProviderError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def _error(kind):
    if kind == "connection":
        return ConnectionError("connection reset by peer")
    status, message = {
        "401": (401, "authentication failed"),
        "402": (402, "payment required"),
        "429": (429, "rate limit exceeded"),
        "model-not-found": (404, "model not found"),
        "parameter": (400, "unsupported parameter: temperature"),
    }[kind]
    return ProviderError(status, message)


@pytest.fixture
def offline_host(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    # Keep the scoped profile distinct from Path.home()/.hermes: the auth
    # store's test guard intentionally refuses that default-home location.
    hermes_home = tmp_path / "profile"
    hermes_home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    for name in ("_client_cache", "_aux_unhealthy_until", "_aux_unhealthy_logged_at"):
        monkeypatch.setattr(auxiliary, name, {})
    monkeypatch.setattr(auxiliary, "_TRANSIENT_RETRY_BACKOFF_BASE", 0)

    def no_network(*args, **kwargs):
        pytest.fail("offline integration test attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    manager = plugins.PluginManager()
    manager._discovered = True
    ctx = plugins.PluginContext(
        plugins.PluginManifest(name="Private Review", key="private-review"), manager
    )
    ctx.register_auxiliary_task(TASK, display_name="Private review", description="Bounded review")
    foreign = plugins.PluginContext(
        plugins.PluginManifest(name="Other", key="other"), manager
    )
    foreign.register_auxiliary_task("foreign_review", display_name="Other review", description="Other")
    monkeypatch.setattr(plugins, "_ensure_plugins_discovered", lambda: manager)

    def configure(method, *, scenario="success", provider=PRIMARY, model=MODEL):
        task_config = {"provider": provider, "fallback_chain": [
            {"provider": FALLBACK, "model": FALLBACK_MODEL}
        ]}
        if model is not None:
            task_config["model"] = model
        if scenario == "body-model":
            task_config["extra_body"] = {"model": FALLBACK_MODEL}
        config = {
            "model": {"provider": "main-provider", "default": "main-model"},
            "auxiliary": {"transient_retries": 1, TASK: task_config},
        }
        (hermes_home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        lookups, requests = [], []
        error_kind = scenario.removeprefix("pool-")
        error = _error(error_kind) if error_kind in {
            "401", "402", "429", "connection", "model-not-found", "parameter"
        } else None
        pool_before = None
        if scenario.startswith("pool-"):
            from hermes_cli.auth import read_credential_pool, write_credential_pool

            write_credential_pool(PRIMARY, [
                {"id": name, "source": "manual", "auth_type": "api_key",
                 "access_token": f"offline-{name}", "priority": priority}
                for priority, name in enumerate(("first", "second"))
            ])
            pool_before = read_credential_pool(PRIMARY)
        clients = {}
        if scenario == "model-not-found":
            def forbidden_healing(**kwargs):
                pytest.fail("strict call attempted model identity healing")
            monkeypatch.setattr(auxiliary, "_refresh_nous_recommended_model", forbidden_healing)

        def resolve(provider, model=None, async_mode=False, **kwargs):
            lookups.append((provider, model))
            if scenario == "missing-auth" and provider == PRIMARY:
                return None, None
            assert provider in {PRIMARY, FALLBACK, "nous", "openai-codex"}, (provider, model)

            def create(**request):
                requests.append((provider, copy.deepcopy(request)))
                primary_attempts = sum(p == provider for p, _ in requests)
                if provider != FALLBACK:
                    if scenario == "transient" and primary_attempts == 1:
                        raise ConnectionError("connection reset by peer")
                    if error is not None and (scenario != "parameter" or primary_attempts == 1):
                        raise error
                text = '{"verdict":"ok"}' if scenario != "invalid-schema" else '{"verdict":42}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text, role="assistant"), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8),
                )

            async def acreate(**request):
                return create(**request)

            # The documented async-safe client capability keeps the real fallback
            # adapter from constructing a network SDK client around this leaf.
            client = SimpleNamespace(
                HERMES_SKIP_ASYNC_WRAP=True,
                base_url=f"https://{provider}.invalid/v1",
                api_key=kwargs.get("explicit_api_key") or "offline-synthetic-key",
                chat=SimpleNamespace(completions=SimpleNamespace(
                    create=acreate if method.startswith("a") else create)),
            )
            clients[provider] = client
            if scenario == "provider-drift":
                client._hermes_aux_effective_provider = FALLBACK
            return client, FALLBACK_MODEL if scenario == "model-drift" else model

        if scenario.startswith("codex-"):
            # Exercise the real explicit Codex branch; only its credential/client
            # construction leaf is offline. No Codex token is read.
            def codex_client(model):
                if scenario == "codex-missing-auth":
                    lookups.append(("openai-codex", model))
                    return None, None
                return resolve("openai-codex", model)
            monkeypatch.setattr(auxiliary, "_build_codex_client", codex_client)
        else:
            monkeypatch.setattr(auxiliary, "resolve_provider_client", resolve)
        return SimpleNamespace(ctx=ctx, lookups=lookups, requests=requests, error=error, clients=clients, pool_before=pool_before)

    return configure


def _invoke(host, method, **kwargs):
    arguments = {"task": TASK, "temperature": 0.2, **kwargs}
    if "structured" in method:
        arguments.update(instructions="Return a verdict", input=[PluginLlmTextInput(text=PAYLOAD)], json_schema=SCHEMA)
    else:
        arguments["messages"] = [{"role": "user", "content": PAYLOAD}]
    result = getattr(host.ctx.llm, method)(**arguments)
    return asyncio.run(result) if method.startswith("a") else result


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scenario", ["401", "402", "429", "connection", "missing-auth"])
@pytest.mark.parametrize("pinned", [True, False], ids=["no-fallback", "default-fallback"])
def test_route_failure_cannot_disclose_to_another_provider(offline_host, method, scenario, pinned):
    host = offline_host(method, scenario=scenario)
    # Existing explicit-provider auth failures already fail closed; capacity
    # errors and an unavailable client are the default fallback regressions.
    if pinned or scenario == "401":
        expected = RuntimeError if scenario == "missing-auth" else type(host.error)
        with pytest.raises(expected) as caught:
            _invoke(host, method, **({"allow_fallback": False} if pinned else {}))
        if host.error is not None:
            assert caught.value is host.error
        assert host.lookups == [(PRIMARY, MODEL)]
        assert all(provider == PRIMARY and request["model"] == MODEL for provider, request in host.requests)
        assert len(host.requests) == (0 if scenario == "missing-auth" else 2 if scenario == "connection" else 1)
    else:
        # Deliberately omit the flag: existing callers must retain fallback.
        result = _invoke(host, method)
        assert (result.provider, result.model) == (FALLBACK, FALLBACK_MODEL)
        assert [provider for provider, _ in host.lookups] == [PRIMARY, FALLBACK]
        assert host.requests[-1][0] == FALLBACK
        assert PAYLOAD in str(host.requests[-1][1]["messages"])
        if "structured" in method:
            assert result.parsed == {"verdict": "ok"}


@pytest.mark.parametrize("method,scenario", [
    (method, scenario)
    for method in METHODS
    for scenario in (
        "success", "transient", "parameter", "auto-provider", "auto-model", "missing-model",
        "foreign-task", "invalid-schema", "model-not-found", "pool-401", "pool-402", "pool-429",
        "custom-unbound", "model-drift", "provider-drift", "body-model", "codex-success", "codex-missing-auth",
    )
    if scenario != "invalid-schema" or "structured" in method
])
def test_pinned_route_validates_before_disclosure_and_keeps_local_recovery(offline_host, method, scenario):
    provider = "auto" if scenario == "auto-provider" else "nous" if scenario == "model-not-found" else PRIMARY
    if scenario == "custom-unbound":
        provider = "custom"
    if scenario.startswith("codex-"):
        provider = "openai-codex"
    model = {"auto-model": "auto", "missing-model": None}.get(scenario, MODEL)
    if scenario == "model-drift":
        model = "vendor/" + MODEL  # exercises the real slash-model compatibility heuristic
    host = offline_host(method, scenario=scenario, provider=provider, model=model)
    if scenario in {"auto-provider", "auto-model", "missing-model", "foreign-task", "custom-unbound"}:
        options = {"task": "foreign_review"} if scenario == "foreign-task" else {}
        expected = PluginLlmTrustError if scenario == "foreign-task" else ValueError
        with pytest.raises(expected):
            _invoke(host, method, allow_fallback=False, **options)
        assert host.lookups == []
        assert host.requests == []
        return
    if scenario in {"model-drift", "provider-drift", "body-model", "codex-missing-auth"}:
        expected = ValueError if scenario == "body-model" else RuntimeError
        with pytest.raises(expected):
            _invoke(host, method, allow_fallback=False)
        assert host.lookups == [(provider, model)]
        assert host.requests == []
        return
    if scenario in {"invalid-schema", "model-not-found"} or scenario.startswith("pool-"):
        expected = ValueError if scenario == "invalid-schema" else ProviderError
        match = "did not match schema" if scenario == "invalid-schema" else str(host.error)
        with pytest.raises(expected, match=match):
            _invoke(host, method, allow_fallback=False)
        if host.pool_before is not None:
            from hermes_cli.auth import read_credential_pool

            assert read_credential_pool(PRIMARY) == host.pool_before
            assert host.clients[PRIMARY].api_key == "offline-first"
    else:
        result = _invoke(host, method, allow_fallback=False)
        assert (result.provider, result.model) == (provider, MODEL)
        assert result.audit["task"] == TASK
        assert result.text == '{"verdict":"ok"}'
        if "structured" in method:
            assert result.parsed == {"verdict": "ok"}
    assert host.lookups == [(provider, MODEL)]
    assert len(host.requests) == (2 if scenario in {"transient", "parameter"} else 1)
    assert all(p == provider and request["model"] == MODEL for p, request in host.requests)
    assert all(PAYLOAD in str(request["messages"]) for _, request in host.requests)
    if scenario == "parameter":
        assert "temperature" in host.requests[0][1]
        assert "temperature" not in host.requests[1][1]
