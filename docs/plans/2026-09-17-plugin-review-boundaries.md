# Opt-in plugin no-fallback calls — implemented, awaiting parent review

## Scope / handoff

- Worktree: `/Users/henrymiell/Code/Worktrees/hermes-learning-review-boundary`
- Branch: `fix/plugin-review-boundaries`; baseline `c712f06dcd`.
- User revised the requirement: **use existing best-effort timeout; enforce no provider fallback**. A total deadline/request-owned cancellation transport rewrite is explicitly out of scope.
- Host code, tests and documentation only. No consumer, live config, commit, merge or push performed.
- Priority: parent inspect/test → commit and independent fresh-context review → local merge/merged verification. Consumer enablement is a separate parent-owned change.

## Implemented public API

All four methods add the keyword `allow_fallback: bool = True`:

- `ctx.llm.complete(messages, *, ..., allow_fallback=True)`
- `ctx.llm.complete_structured(*, instructions, input, ..., allow_fallback=True)`
- `await ctx.llm.acomplete(messages, *, ..., allow_fallback=True)`
- `await ctx.llm.acomplete_structured(*, instructions, input, ..., allow_fallback=True)`

The underlying `agent.auxiliary_client.call_llm` and `async_call_llm` accept the same keyword. Omission/True preserves existing behavior, including intentional explicit-provider capacity fallback from `24c209f1129a0f1f540c049a7b2e7ad7e032385b`.

False contract:

1. Resolve arguments/task config through existing precedence/alias resolution, then require a concrete provider and explicit model. Missing/auto provider or missing/auto model fails with `ValueError` before client discovery. Bare `custom` additionally requires an explicit base URL, because its legacy resolver can discover another API-key provider.
2. Missing/unavailable explicit client fails rather than entering initial configured-chain/auto/vision rescue. Compare resolved client provider and model against the intended route before dispatch; reject incompatible model substitution. Reject request shaping / extra-body model replacement that conflicts with the pin.
3. Keep same-client transient retries and parameter-removal retries. Skip identity-rebuilding recovery: model healing, credential-refresh recovery, credential-pool rotation, configured fallback chains, main-model fallback, and discovery. Conservatively disabling recovery credential refresh avoids rebuilding a client with a changed account/model; initial credential selection still follows existing policy.
4. Existing trust gates remain. False only removes recovery choices and needs no extra trust permission. No profile scope, client-cache key, credential policy, or global config changes.
5. This pins **host-selected routing**, not remote provider serving behavior. Provider-reported result model attribution remains unchanged.

`timeout` is unchanged and **best-effort**. Queue waits, blocked provider work and retries can outlast it. No `total_timeout`, new timer/thread or new cancellation guarantee exists. A delayed successful result is not rejected by a new deadline mechanism.

## Consumer implication (not modified here)

The read-only consumer at `/Users/henrymiell/Code/Lessons-learning-profile/learning-profile/plugin/__init__.py` currently gates calls behind `review_transport_verified=False`. Parent must separately add `allow_fallback=False` to its existing structured call and verify `auxiliary.learning_journal_review` is explicitly pinned to `openai-codex` / `gpt-6-astra` before enabling it. Keep its schema, evidence, current-source and transactional status checks; this host API does not itself certify a review as completed.

## Changed files

- `agent/plugin_llm.py`: four public keywords, forwarding, accurate timeout/routing docstrings.
- `agent/auxiliary_client.py`: shared initial-route guard and recovery-ladder opt-in; no transport rewrite.
- `tests/agent/test_plugin_llm_no_fallback.py`: two parametrized offline behavior invariants, **110 cases**.
- `website/docs/developer-guide/plugin-llm-access.md`: supported API, failure behavior and timeout limitations.
- This plan replaces the obsolete blocked hard-deadline proposal.

## Verification evidence

RED: delegated tests before implementation reported **20 passed, 66 failed**; failures were the absent public `allow_fallback` keyword. Those tests were extended after implementation to cover hidden custom discovery, initial model/provider drift, extra-body override and the real explicit Codex resolver branch.

GREEN final command:

```sh
PATH=/opt/homebrew/bin:$PATH DEVELOPER_DIR=/Library/Developer/CommandLineTools \
  scripts/run_tests.sh tests/agent/test_plugin_llm_no_fallback.py \
  tests/agent/test_aux*.py tests/agent/test_codex_aux*.py \
  tests/agent/test_plugin_llm.py tests/agent/test_plugin_llm_task_routing.py \
  --file-retries 0
```

Actual final result: **41 files, 677 tests passed, 0 failed**. The narrower facade group passed **3 files, 167 tests**, including all 110 new cases. `git diff --check` passes.

New tests use real PluginContext task registration/ownership, YAML config reads, facade, auxiliary planner/cache/request shaping, retries and recovery selection. Only provider-client construction/SDK responses are offline leaves; Codex cases retain the real explicit Codex resolver and replace its credential/client construction leaf. Temporary HOME/HERMES_HOME, synthetic keys, blocked socket connections, no live credentials/provider traffic. They prove:

- All four public methods honor strict success/failure and structured validation.
- 401/402/429/connection failures do not disclose prompts to fallback providers when opted out; missing auth fails before dispatch.
- Default capacity/missing-client fallback remains, and existing default explicit-provider 401 policy remains.
- Model healing is never entered; credential pool contents remain unchanged after strict auth/capacity errors.
- Transient and unsupported-parameter retries remain on the same client/model.
- Auto/missing model, unbound custom, foreign task, initial identity drift, model override, and invalid schema fail as specified.

Profile scoping was not changed, so no new A→B→A claim is made; existing task-routing/profile regression coverage ran in the facade group. Full repository suite and live-provider calls were not run.

## Local test environment issue resolved without network

The shared release interpreter lacked pytest-asyncio and Anthropic test dependencies. Initial broader runs failed on those imports/async test support. Created an ignored worktree-local `.venv` using the existing Python 3.11 interpreter; its `host-test-dependencies.pth` points at the existing release site-packages (read-only reuse). Installed only `pytest-asyncio==1.4.0`, `anthropic==0.121.0`, and `docstring-parser==0.18.0` into that isolated venv from the **offline uv cache**. No shared interpreter/config was modified. The canonical runner now automatically selects this local venv. An earlier disposable `/tmp/hermes-boundary-test-deps` offline dependency target was not used for tests.

## Prior feasibility finding retained as limitation

The earlier hard-deadline investigation found that Codex pre-header sync work and async thread bridges cannot guarantee request-owned cancellation or bounded teardown. That is not fixed or represented as fixed here. The user's explicit requirements change removed that transport work from this lane; automatic-review correctness must not assume a hard wall-clock timeout.
