"""Behaviour tests for the model-execution boundary."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from claude_agent_sdk import (
    AssistantMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    UserMessage,
)

from simple_coding_agent.config import RuntimeConfig
from simple_coding_agent.model_execution import (
    ModelExecutor,
    ModelExecutionStatus,
    SkillEvent,
    publication_guard,
)


class FakeClient:
    def __init__(
        self,
        options: object,
        messages: list[object],
        *,
        followup_messages: list[object] | None = None,
        on_query=None,
    ) -> None:
        self.options = options
        self._messages = messages
        self._followup_messages = followup_messages or []
        self._on_query = on_query
        self.prompt: str | None = None
        self.interrupted = False
        self.queried_prompts: list[str] = []
        self.calls: list[str] = []

    async def disconnect(self) -> None:
        self.calls.append("disconnect")

    async def connect(self, prompt: str) -> None:
        self.calls.append("connect")
        self.prompt = prompt

    async def interrupt(self) -> None:
        self.calls.append("interrupt")
        self.interrupted = True

    async def stop_task(self, task_id: str) -> None:
        self.stopped_tasks = [*getattr(self, 'stopped_tasks', []), task_id]

    async def query(self, prompt: str) -> None:
        self.calls.append("query")
        self.queried_prompts.append(prompt)
        if self._on_query is not None:
            self._on_query()

    async def receive_response(self):
        if self.queried_prompts:
            for message in self._followup_messages:
                yield message
            return
        for message in self._messages:
            yield message


def runtime_config(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        github_token="github-secret",
        meta_api_key="meta-secret",
        target_repo="octo/example",
        data_dir=tmp_path,
        clone_dir=tmp_path / "repo",
        poll_interval=60,
        log_level="INFO",
        model_timeout=60,
        publish_timeout=120,
        max_retries=3,
        max_consecutive_errors=3,
        agent_trust_project_settings=False,
        review_blocking_severities=frozenset({"must-fix"}),
    )


def result(*, is_error: bool = False, stop_reason: str | None = "end_turn") -> object:
    return SimpleNamespace(
        is_error=is_error,
        stop_reason=stop_reason,
        model_usage={"muse-spark-1.3-contributor": {"input_tokens": 12}},
    )


def soft_crossing_messages(*, responses: int = 10, per_response: int = 90_000) -> list[object]:
    """Responses with a realistic ~90k main context that cross 80% of a 1M budget."""

    return [
        AssistantMessage(
            content=[],
            model="muse-spark-1.3-contributor",
            usage={"input_tokens": per_response},
            message_id=f"r{index}",
        )
        for index in range(responses)
    ]


def test_dispatches_the_issue_body_to_the_pinned_sdk_and_returns_execution_evidence(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(model="muse-spark-1.3-contributor"),
                result(),
            ],
        )
        captured.append(client)
        return client

    execution = asyncio.run(
        ModelExecutor(runtime_config(tmp_path), client_factory=client_factory).execute(
            issue_body="Fix the parser.", working_directory=tmp_path / "repo"
        )
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert execution.stop_reason == "end_turn"
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 12}}
    assert execution.observed_models == ("muse-spark-1.3-contributor",)
    assert captured[0].prompt == "/implement\n\nFix the parser."
    options = captured[0].options
    assert options.model == "muse-spark-1.3-contributor"
    assert options.fallback_model is None
    assert options.permission_mode == "bypassPermissions"
    assert options.max_turns == 60
    assert options.max_budget_usd == 20
    assert options.setting_sources == ["user"]
    assert options.skills == ["implement", "tdd", "code-review", "codebase-design", "handoff"]
    assert options.env["SCA_ATTEMPT_ID"]
    assert {
        key: value for key, value in options.env.items() if key != "SCA_ATTEMPT_ID"
    } == {
        "ANTHROPIC_BASE_URL": "https://api.meta.ai",
        "ANTHROPIC_AUTH_TOKEN": "meta-secret",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "muse-spark-1.3-contributor",
        "CLAUDE_CODE_SUBAGENT_MODEL": "muse-spark-1.3-contributor",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "60000",
    }


def test_model_execution_runs_the_verified_bundled_cli(tmp_path: Path) -> None:
    from simple_coding_agent.provenance import ProvenanceEvidence

    cli_path = tmp_path / "claude_agent_sdk" / "_bundled" / "claude"
    evidence = ProvenanceEvidence(
        skill_hashes={},
        sdk_version="0.2.163",
        cli_version="2.1.286",
        cli_path=cli_path,
    )
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(model="muse-spark-1.3-contributor"),
                result(),
            ],
        )
        captured.append(client)
        return client

    execution = asyncio.run(
        ModelExecutor(
            runtime_config(tmp_path),
            client_factory=client_factory,
            cli_path=evidence.cli_path,
        ).execute(
            issue_body="Fix the parser.", working_directory=tmp_path / "repo"
        )
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert captured[0].options.cli_path == evidence.cli_path


def test_default_meta_config_matches_the_legacy_meta_environment_mapping(
    tmp_path: Path,
) -> None:
    from simple_coding_agent.config import load_runtime_config

    config = load_runtime_config(
        {
            "GITHUB_TOKEN": "github-secret",
            "META_API_KEY": "meta-secret",
            "TARGET_REPO": "octo/example",
            "DATA_DIR": str(tmp_path),
        }
    )

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(config, client_factory=client_factory).execute(
            issue_body="Fix it.", working_directory=tmp_path
        )
    )

    # Historical output of ``_meta_environment()`` at HEAD, pinned literally so
    # the test does not depend on the helper it replaces.
    legacy = {
        "ANTHROPIC_BASE_URL": "https://api.meta.ai",
        "ANTHROPIC_AUTH_TOKEN": "meta-secret",
        "ANTHROPIC_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "muse-spark-1.3-contributor",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "muse-spark-1.3-contributor",
        "CLAUDE_CODE_SUBAGENT_MODEL": "muse-spark-1.3-contributor",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "60000",
    }
    assert all(captured[0].options.env[name] == value for name, value in legacy.items())
    # Leak guard: the unused credential variable is pinned to empty so a value
    # inherited from the parent environment cannot reach the CLI.
    assert captured[0].options.env["ANTHROPIC_API_KEY"] == ""


def test_api_key_mode_with_empty_base_url_uses_direct_anthropic_api(
    tmp_path: Path,
) -> None:
    config = replace(
        runtime_config(tmp_path),
        model_base_url="",
        model_api_key="sk-ant-secret",
        model_auth_mode="api_key",
        model="claude-sonnet-5-5",
    )
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(model="claude-sonnet-5-5"),
                SimpleNamespace(
                    is_error=False,
                    stop_reason="end_turn",
                    model_usage={"claude-sonnet-5-5": {"input_tokens": 12}},
                ),
            ],
        )
        captured.append(client)
        return client

    execution = asyncio.run(
        ModelExecutor(config, client_factory=client_factory).execute(
            issue_body="Fix it.", working_directory=tmp_path
        )
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert captured[0].options.env["SCA_ATTEMPT_ID"]
    assert {
        key: value
        for key, value in captured[0].options.env.items()
        if key != "SCA_ATTEMPT_ID"
    } == {
        "ANTHROPIC_AUTH_TOKEN": "",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "ANTHROPIC_MODEL": "claude-sonnet-5-5",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-sonnet-5-5",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5-5",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-sonnet-5-5",
        "CLAUDE_CODE_SUBAGENT_MODEL": "claude-sonnet-5-5",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "60000",
    }
    assert "ANTHROPIC_BASE_URL" not in captured[0].options.env


def test_model_stream_idle_timeout_is_configurable(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(
            replace(runtime_config(tmp_path), model_stream_idle_timeout_ms=120000),
            client_factory=client_factory,
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert captured[0].options.env["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] == "120000"


def test_context_window_override_is_absent_by_default(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(
            runtime_config(tmp_path),
            client_factory=client_factory,
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in captured[0].options.env


def test_context_window_override_is_forwarded_to_cli_env(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(
            replace(runtime_config(tmp_path), claude_code_max_context_tokens=1048576),
            client_factory=client_factory,
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert captured[0].options.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "1048576"


def test_enables_project_settings_only_when_the_operator_explicitly_trusts_them(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(
            replace(runtime_config(tmp_path), agent_trust_project_settings=True),
            client_factory=client_factory,
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert captured[0].options.setting_sources == ["user", "project"]
    assert captured[0].options.strict_mcp_config is True
    assert captured[0].options.extra_args == {"disable-all-hooks": None}


@pytest.mark.parametrize(
    ("terminal", "expected"),
    [
        (result(stop_reason="max_turns_exceeded"), ModelExecutionStatus.MODEL_LIMIT_REACHED),
        (result(stop_reason="aborted_by_user"), ModelExecutionStatus.INFRASTRUCTURE_ERROR),
        (result(stop_reason="timeout"), ModelExecutionStatus.INFRASTRUCTURE_ERROR),
        (result(is_error=True), ModelExecutionStatus.MODEL_LIMIT_REACHED),
    ],
)
def test_classifies_terminal_results_without_claiming_success(
    tmp_path: Path, terminal: object, expected: ModelExecutionStatus
) -> None:
    execution = asyncio.run(
        ModelExecutor(
            runtime_config(tmp_path), client_factory=lambda options: FakeClient(options, [terminal])
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert execution.status is expected


def test_treats_an_observed_model_mismatch_as_an_infrastructure_error(tmp_path: Path) -> None:
    execution = asyncio.run(
        ModelExecutor(
            runtime_config(tmp_path),
            client_factory=lambda options: FakeClient(
                options, [SimpleNamespace(model="unexpected-model"), result()]
            ),
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert "unexpected-model" in execution.explanation


def test_interrupts_and_drains_a_stalled_stream_after_model_timeout(tmp_path: Path) -> None:
    class StalledClient(FakeClient):
        async def receive_response(self):
            if not self.interrupted:
                await asyncio.Event().wait()
            yield result(stop_reason="aborted_by_timeout")

    captured: list[StalledClient] = []

    def client_factory(options: object) -> StalledClient:
        client = StalledClient(options, [])
        captured.append(client)
        return client

    execution = asyncio.run(
        ModelExecutor(
            replace(runtime_config(tmp_path), model_timeout=0), client_factory=client_factory
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert captured[0].interrupted is True


@pytest.mark.parametrize(
    "command",
    [
        "git push origin HEAD",
        "git -C repository push origin HEAD",
        "cd repository && git push origin HEAD",
        "git status; gh issue close 21",
        "gh pr merge 42",
    ],
)
def test_publication_guard_denies_model_publication_commands_in_bypass_mode(command: str) -> None:
    decision = asyncio.run(
        publication_guard(
            {"tool_name": "Bash", "tool_input": {"command": command}}, None, {}
        )
    )

    assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_publication_guard_allows_non_publication_commands() -> None:
    decision = asyncio.run(
        publication_guard(
            {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'work'"}},
            None,
            {},
        )
    )

    assert decision == {}


def test_captures_skill_provenance_from_pre_and_post_tool_hooks(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    asyncio.run(
        pre_hook(
            {"tool_name": "Skill", "tool_input": {"skill": "code-review"}, "agent_id": "review-1"},
            None,
            {},
        )
    )
    asyncio.run(
        post_hook(
            {"tool_name": "Skill", "tool_input": {"skill": "code-review"}, "agent_id": "review-1"},
            None,
            {},
        )
    )

    assert [(event.phase, event.name, event.agent_id) for event in executor.skill_events] == [
        ("PreToolUse", "code-review", "review-1"),
        ("PostToolUse", "code-review", "review-1"),
    ]
    assert all(event.timestamp.endswith("Z") for event in executor.skill_events)


def test_logs_skill_invocations_under_distinct_event_names(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    asyncio.run(
        pre_hook(
            {"tool_name": "Skill", "tool_input": {"skill": "code-review"}, "agent_id": "review-1"},
            None,
            {},
        )
    )
    asyncio.run(
        post_hook(
            {"tool_name": "Skill", "tool_input": {"skill": "code-review"}, "agent_id": "review-1"},
            None,
            {},
        )
    )

    names = [event for event, _ in events]
    assert "tool_call" not in names
    assert "tool_result" not in names
    assert any(name == "skill_call" and "code-review" in detail for name, detail in events)
    assert any(name == "skill_result" and "code-review" in detail for name, detail in events)


class FakeArchive:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self.written: dict[str, str] = {}
        self.metadata: dict[str, dict[str, object]] = {}

    def write_text(self, name: str, content: str) -> Path:
        path = self._directory / name
        path.write_text(content)
        self.written[name] = content
        return path

    def record_evidence_metadata(self, name: str, metadata: dict[str, object]) -> None:
        self.metadata[name] = dict(metadata)


def test_offloads_tool_and_model_response_evidence_to_the_attempt_archive(
    tmp_path: Path,
) -> None:
    events: list[tuple[str, str]] = []
    captured: list[FakeClient] = []
    archive = FakeArchive(tmp_path)

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[TextBlock(text="A" * 5000)],
                    model="muse-spark-1.3-contributor",
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(
        executor.execute(
            issue_body="Fix the parser.", working_directory=tmp_path, archive=archive
        )
    )
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest -q" * 200}}, None, {})
    )
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest -q"},
                "tool_response": {"stdout": "ok" * 500, "interrupted": False, "is_error": False},
            },
            None,
            {},
        )
    )

    call_event = next(detail for name, detail in events if name == "tool_call")
    result_event = next(detail for name, detail in events if name == "tool_result")
    response_event = next(detail for name, detail in events if name == "model_response")

    assert len(call_event) < 200
    assert len(result_event) < 200
    assert len(response_event) < 200
    assert "(ok)" in result_event
    assert "chars=5000" in response_event
    assert any(
        "pytest -q" * 200 in content for content in archive.written.values()
    )
    assert any("A" * 5000 in content for content in archive.written.values())
    # References point at bare filenames so they resolve relative to
    # agent_output.json, which lives in the same attempt directory.
    assert call_event.split("-> ")[1] in archive.written
    assert result_event.split("-> ")[1].split(" (")[0] in archive.written
    assert response_event.split("-> ")[1].split(" (")[0] in archive.written


def test_logs_the_process_even_when_the_attempt_succeeds(tmp_path: Path) -> None:
    events: list[tuple[str, str, int | None]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[TextBlock(text="Looking at the parser now.")],
                    model="muse-spark-1.3-contributor",
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, issue_number)
        ),
    )
    asyncio.run(
        executor.execute(
            issue_body="Fix the parser.", working_directory=tmp_path, issue_number=42
        )
    )
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}}, None, {})
    )
    asyncio.run(
        post_hook(
            {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"},
            None,
            {},
        )
    )

    names = [event for event, _, _ in events]
    assert names[0] == "model_execution_started"
    assert "model_response" in names
    assert "model_execution_finished" in names
    assert any(name == "tool_call" and "pytest" in detail for name, detail, _ in events)
    assert any(name == "tool_result" and "ok" in detail for name, detail, _ in events)
    assert all(issue_number == 42 for _, _, issue_number in events)
    assert any(
        "Looking at the parser now." in detail for name, detail, _ in events if name == "model_response"
    )


def test_blocks_a_third_repair_cycle_after_three_code_reviews(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    review = {"tool_name": "Skill", "tool_input": {"skill": "code-review"}}

    decisions = [asyncio.run(pre_hook(review, None, {})) for _ in range(4)]

    assert decisions[:3] == [{}, {}, {}]
    assert decisions[3]["hookSpecificOutput"]["permissionDecision"] == "deny"


# --- Code-review gate on finishing (issue #178) -------------------------------


def stop_hook_client(tmp_path: Path, captured: list[FakeClient]) -> ModelExecutor:
    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    return ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)


def test_stop_hook_is_registered(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert "Stop" in captured[0].options.hooks
    assert len(captured[0].options.hooks["Stop"][0].hooks) == 1


def test_stop_blocks_finish_once_when_commits_exist_without_review(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]
    executor.set_new_commits_provider(lambda: 1)

    first = asyncio.run(stop_hook({"stop_hook_active": False}, None, {}))
    second = asyncio.run(stop_hook({"stop_hook_active": False}, None, {}))

    assert first["decision"] == "block"
    assert "code-review" in first["reason"]
    assert second == {}


def test_stop_allows_finish_after_review(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    executor.set_new_commits_provider(lambda: 1)
    asyncio.run(pre_hook({"tool_name": "Skill", "tool_input": {"skill": "code-review"}}, None, {}))

    assert asyncio.run(stop_hook({"stop_hook_active": False}, None, {})) == {}


def test_stop_allows_finish_without_new_commits(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]
    executor.set_new_commits_provider(lambda: 0)

    assert asyncio.run(stop_hook({"stop_hook_active": False}, None, {})) == {}


def test_stop_allows_finish_without_a_commit_provider(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]

    assert asyncio.run(stop_hook({"stop_hook_active": False}, None, {})) == {}


def test_stop_nudge_resets_for_each_execution(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]
    executor.set_new_commits_provider(lambda: 1)
    asyncio.run(stop_hook({"stop_hook_active": False}, None, {}))

    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert executor._review_nudge_sent is False


def test_stop_treats_a_failing_commit_provider_as_no_new_commits(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]

    def failing() -> int:
        raise OSError("git is unavailable")

    executor.set_new_commits_provider(failing)

    assert asyncio.run(stop_hook({"stop_hook_active": False}, None, {})) == {}


# --- Resource-aware execution (issue #54) ------------------------------------


def test_crossing_the_soft_cost_threshold_injects_additional_context_once(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [*soft_crossing_messages(), result()],
        )
        captured.append(client)
        return client

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(config, client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    # The crossing during the stream earns exactly one cost follow-up; with no
    # handoff the attempt ends incomplete, never as an ordinary success.
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert len(captured[0].queried_prompts) == 1
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    tool_event = {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}

    first = asyncio.run(post_hook(tool_event, None, {}))
    second = asyncio.run(post_hook(tool_event, None, {}))

    assert first["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "handoff" in first["hookSpecificOutput"]["additionalContext"]
    assert second == {}


def test_cost_below_the_soft_threshold_never_injects_additional_context(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[], model="muse-spark-1.3-contributor", usage={"input_tokens": 100}
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    outcome = asyncio.run(
        post_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}, None, {})
    )

    assert outcome == {}


def test_max_turns_exceeded_gets_a_same_client_handoff_followup_that_succeeds(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []
    holder: dict[str, ModelExecutor] = {}

    def invoke_handoff_skill() -> None:
        holder["executor"]._skill_events.append(
            SkillEvent(phase="PreToolUse", name="handoff", agent_id=None, timestamp="2026-09-22T00:00:00Z")
        )

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(stop_reason="max_turns_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
            on_query=invoke_handoff_skill,
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    holder["executor"] = executor

    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED
    assert len(captured[0].queried_prompts) == 1
    assert not captured[0].interrupted  # the stream already stopped itself; nothing to interrupt


def test_max_turns_exceeded_falls_back_to_model_limit_reached_without_a_handoff(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(stop_reason="max_turns_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert len(captured[0].queried_prompts) == 1


def test_model_timeout_gets_a_same_client_handoff_followup_that_succeeds(
    tmp_path: Path,
) -> None:
    holder: dict[str, ModelExecutor] = {}

    def invoke_handoff_skill() -> None:
        holder["executor"]._skill_events.append(
            SkillEvent(phase="PreToolUse", name="handoff", agent_id=None, timestamp="2026-09-22T00:00:00Z")
        )

    class HangingClient(FakeClient):
        async def receive_response(self):
            if self.queried_prompts:
                for message in self._followup_messages:
                    yield message
                return
            while not self.interrupted:
                await asyncio.sleep(0)
            return

    def client_factory(options: object) -> FakeClient:
        return HangingClient(
            options, [], followup_messages=[result(stop_reason="end_turn")], on_query=invoke_handoff_skill
        )

    config = replace(runtime_config(tmp_path), model_timeout=0)
    executor = ModelExecutor(config, client_factory=client_factory)
    holder["executor"] = executor

    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED


def test_hard_cost_ceiling_gets_a_same_client_handoff_followup_before_falling_back(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(stop_reason="max_budget_usd_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert "hard cost ceiling" in execution.explanation
    assert len(captured[0].queried_prompts) == 1


def test_hard_cost_ceiling_handoff_followup_that_succeeds(tmp_path: Path) -> None:
    holder: dict[str, ModelExecutor] = {}

    def invoke_handoff_skill() -> None:
        holder["executor"]._skill_events.append(
            SkillEvent(phase="PreToolUse", name="handoff", agent_id=None, timestamp="2026-09-22T00:00:00Z")
        )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [result(stop_reason="max_budget_usd_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
            on_query=invoke_handoff_skill,
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    holder["executor"] = executor

    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED


def test_bare_sdk_error_gets_a_same_client_handoff_followup_before_falling_back(
    tmp_path: Path,
) -> None:
    """The 2026-09-22 issue-45 attempt died from a bare SDK error result mid-turn

    with no max_turns/timeout/budget stop reason attached, and the model was
    never given a chance to hand off. Any MODEL_LIMIT_REACHED-shaped result
    must get the same cooperative handoff opportunity as max_turns_exceeded.
    """

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(is_error=True, stop_reason=None)],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert len(captured[0].queried_prompts) == 1


def test_bare_sdk_error_handoff_followup_that_succeeds(tmp_path: Path) -> None:
    holder: dict[str, ModelExecutor] = {}

    def invoke_handoff_skill() -> None:
        holder["executor"]._skill_events.append(
            SkillEvent(phase="PreToolUse", name="handoff", agent_id=None, timestamp="2026-09-22T00:00:00Z")
        )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [result(is_error=True, stop_reason=None)],
            followup_messages=[result(stop_reason="end_turn")],
            on_query=invoke_handoff_skill,
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    holder["executor"] = executor

    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED


def test_bare_sdk_error_explanation_surfaces_stop_reason_and_api_error_status(
    tmp_path: Path,
) -> None:
    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                SimpleNamespace(
                    is_error=True,
                    stop_reason=None,
                    model_usage={"muse-spark-1.3-contributor": {"input_tokens": 12}},
                    api_error_status=529,
                    errors=["overloaded_error"],
                )
            ],
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert "api_error_status=529" in execution.explanation
    assert "overloaded_error" in execution.explanation


def test_model_mismatch_does_not_get_a_handoff_followup(tmp_path: Path) -> None:
    """A mismatched model is an infrastructure/config problem, not a limit the

    model itself can cooperate on, so it must not get the turns/budget-style
    handoff opportunity.
    """

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(
                    is_error=True,
                    stop_reason=None,
                    model_usage={"some-other-model": {"input_tokens": 12}},
                )
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert captured[0].queried_prompts == []


def test_missing_usage_data_never_crosses_the_soft_threshold(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(content=[], model="muse-spark-1.3-contributor", usage=None),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    outcome = asyncio.run(
        post_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}, None, {})
    )
    assert outcome == {}


def test_hard_cost_ceiling_identified_from_sdk_terminal_reason_and_subtype(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(
                    is_error=True,
                    stop_reason="tool_use",
                    terminal_reason="budget_exhausted",
                    subtype="error_max_budget_usd",
                    total_cost_usd=5.09,
                    num_turns=116,
                    model_usage={"muse-spark-1.3-contributor": {}},
                )
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert "hard cost ceiling" in execution.explanation
    assert len(captured[0].queried_prompts) == 1


def test_max_turns_identified_from_sdk_terminal_reason_and_subtype(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(
                    is_error=True,
                    stop_reason="tool_use",
                    terminal_reason="max_turns",
                    subtype="error_max_turns",
                    num_turns=60,
                    model_usage={"muse-spark-1.3-contributor": {}},
                )
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert "reached max_turns" in execution.explanation
    assert len(captured[0].queried_prompts) == 1


def test_zero_usage_stream_crosses_soft_threshold_from_estimates(tmp_path: Path) -> None:
    events: list[tuple[str, str, str]] = []
    captured: list[FakeClient] = []
    big_result = "x" * 40_000  # ~10K estimated tokens per tool result

    def zero_turn(index: int) -> list[object]:
        return [
            AssistantMessage(
                content=[TextBlock(text="working")],
                model="muse-spark-1.3-contributor",
                message_id=f"r{index}",
                usage={"input_tokens": 0, "output_tokens": 0},
            ),
            UserMessage(content=big_result),
        ]

    def client_factory(options: object) -> FakeClient:
        messages: list[object] = []
        for index in range(14):
            messages.extend(zero_turn(index))
        messages.append(result())
        client = FakeClient(
            options, messages, followup_messages=[result(stop_reason="end_turn")]
        )
        captured.append(client)
        return client

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_400_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    degraded = [(d, lvl) for name, d, lvl in events if name == "token_estimate_degraded"]
    assert len(degraded) == 1
    assert degraded[0][1] == "WARNING"
    crossed = [d for name, d, _ in events if name == "token_soft_threshold_crossed"]
    assert len(crossed) == 1
    crossed_budget = int(crossed[0].split("budget_tokens=")[1].split(";")[0])
    # The ~10K context per turn pulls the reserve rule below the 1,120,000
    # percentage rule, so the crossing lands earlier with room to spare.
    assert crossed_budget < config.soft_threshold_tokens
    assert crossed_budget < config.max_budget_tokens
    assert "rule=reserve" in crossed[0]
    assert "reserve_turns=6" in crossed[0]
    assert "main_context_tokens=" in crossed[0]
    assert "reserve_tokens=" in crossed[0]
    assert "thread=main" in crossed[0]
    assert executor._ledger.measured_tokens == 0
    assert any(name == "token_soft_threshold_handoff_followup" for name, _, _ in events)
    assert len(captured[0].queried_prompts) == 1
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED


def test_per_category_token_pricing_discounts_cache_read_tokens(tmp_path: Path) -> None:
    captured: list[FakeClient] = []
    # Kept small on purpose: a multi-million-token context would trip the
    # handoff-reserve rule and steer this pricing test into a handoff.
    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    usage={"cache_read_input_tokens": 250_000, "input_tokens": 10_000},
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    outcome = asyncio.run(
        post_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}, None, {})
    )
    assert outcome == {}


def test_model_execution_logs_configured_limits_and_limits_checked_progress(tmp_path: Path) -> None:
    events: list[tuple[str, str, int | None]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    usage={"input_tokens": 0, "output_tokens": 0},
                ),
                UserMessage(content="ok"),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail, issue_number)),
    )
    execution = asyncio.run(
        executor.execute(issue_body="Fix the tests.", working_directory=tmp_path, issue_number=45)
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED

    # Verify model_execution_started includes limits
    started_event = next(detail for name, detail, _ in events if name == "model_execution_started")
    assert "limits:" in started_event
    assert "max_budget_usd=20.0000" in started_event
    assert "max_budget_tokens=4000000" in started_event
    assert "soft_threshold_tokens=3200000" in started_event
    assert "max_turns=60" in started_event
    assert "timeout_seconds=60" in started_event

    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    tool_event = {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}

    asyncio.run(post_hook(tool_event, None, {}))

    limits_events = [detail for name, detail, num in events if name == "limits_checked"]
    assert len(limits_events) == 1
    assert "thread=main" in limits_events[0]
    assert "soft_threshold_tokens=3200000" in limits_events[0]
    assert "max_budget_tokens=4000000" in limits_events[0]
    assert "usd" not in limits_events[0].lower()
    assert "turns=1" in limits_events[0]
    assert "max_turns=60" in limits_events[0]
    assert "elapsed_seconds=" in limits_events[0]
    assert "timeout_seconds=60" in limits_events[0]


def test_positive_token_usage_logs_limits_checked_progress(tmp_path: Path) -> None:
    events: list[tuple[str, str, int | None]] = []

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    usage={"input_tokens": 100_000, "output_tokens": 5_000},
                ),
                UserMessage(content="ok"),
                result(),
            ],
        )

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail, issue_number)),
    )
    execution = asyncio.run(
        executor.execute(issue_body="Fix the tests.", working_directory=tmp_path, issue_number=45)
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    limits_events = [detail for name, detail, _ in events if name == "limits_checked"]
    assert len(limits_events) == 1
    assert "turns=1" in limits_events[0]
    assert "measured_tokens=105000" in limits_events[0]
    assert "soft_threshold_tokens=3200000" in limits_events[0]
    assert "max_budget_tokens=4000000" in limits_events[0]


# --- Cost soft-threshold handoff guarantee (issue #85) -----------------------


def test_cost_instruction_is_withheld_while_subagents_still_running(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    events: list[tuple[str, str]] = []
    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    # A subagent tool call before the crossing registers it as running.
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Read", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
                None,
                {},
            )
        )
        == {}
    )
    assert executor._running_subagents == {"sub-1"}

    # Crossing flag set without going through the stop path (as in a
    # hand-rolled state): the handoff instruction stays withheld while a
    # subagent is still recorded as running.
    executor._soft_threshold_crossed = True
    subagent_reply = asyncio.run(
        post_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": "src/a.py"},
                "tool_response": "ok",
                "agent_id": "sub-1",
            },
            None,
            {},
        )
    )

    assert subagent_reply == {}
    assert executor._handoff_context_delivered is False

    # Once the running subagents are stopped, a subagent boundary still
    # neither receives the instruction nor marks it delivered: only a
    # main-thread boundary delivers it.
    executor._stop_running_subagents()
    stopped_reply = asyncio.run(
        post_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": "src/a.py"},
                "tool_response": "ok",
                "agent_id": "sub-1",
            },
            None,
            {},
        )
    )

    assert stopped_reply == {}
    assert executor._handoff_context_delivered is False
    assert any(name == "token_soft_threshold_subagents_stopped" for name, _ in events)

    main_reply = asyncio.run(
        post_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": "src/a.py"},
                "tool_response": "ok",
            },
            None,
            {},
        )
    )

    assert "handoff" in main_reply["hookSpecificOutput"]["additionalContext"]
    assert executor._handoff_context_delivered is True
    assert any(name == "token_soft_threshold_handoff_context_injected" for name, _ in events)


def test_cost_crossing_stops_running_subagent_and_denies_later_subagent_calls(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    events: list[tuple[str, str]] = []
    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    # In-flight subagent work registers before the crossing.
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
                None,
                {},
            )
        )
        == {}
    )

    # Crossing the soft threshold via observed cost stops the running
    # subagent and records the cancelled id.
    executor._ledger.start_thread("sub-1", kind="subagent", prompt_chars=0)
    executor._ledger_threads.add("sub-1")
    executor._ledger.observe_response("sub-1", "r-big", 0)
    executor._ledger.observe_usage("sub-1", "r-big", {"input_tokens": 900_000})
    executor._check_limits("sub-1")

    assert executor._soft_threshold_crossed is True
    assert executor._running_subagents == set()
    assert "sub-1" in executor._stopped_subagent_ids
    stopped_events = [detail for name, detail in events if name == "token_soft_threshold_subagents_stopped"]
    assert stopped_events and "sub-1" in stopped_events[0]

    # No subagent tool call is allowed afterwards.
    for hook_input in (
        {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
        {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "agent_id": "sub-1"},
        {"tool_name": "Write", "tool_input": {"file_path": "src/b.py"}, "agent_id": "sub-2"},
    ):
        denied = asyncio.run(pre_hook(hook_input, None, {}))
        assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_cost_handoff_instruction_reaches_main_thread_once_subagents_stopped(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    events: list[tuple[str, str]] = []
    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    asyncio.run(
        pre_hook(
            {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "agent_id": "sub-1"},
            None,
            {},
        )
    )
    executor._ledger.start_thread("sub-1", kind="subagent", prompt_chars=0)
    executor._ledger_threads.add("sub-1")
    executor._ledger.observe_response("sub-1", "r-big", 0)
    executor._ledger.observe_usage("sub-1", "r-big", {"input_tokens": 900_000})
    executor._check_limits("sub-1")
    assert executor._running_subagents == set()

    subagent_reply = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest"},
                "tool_response": "ok",
                "agent_id": "sub-1",
            },
            None,
            {},
        )
    )

    # A subagent boundary never delivers the token handoff instruction, even
    # with no subagent recorded as running.
    assert subagent_reply == {}
    assert executor._handoff_context_delivered is False

    reply = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest"},
                "tool_response": "ok",
            },
            None,
            {},
        )
    )

    assert "handoff" in reply["hookSpecificOutput"]["additionalContext"]
    assert executor._handoff_context_delivered is True
    assert any(name == "token_soft_threshold_handoff_context_injected" for name, _ in events)


def test_cost_guard_stops_in_flight_subagents_and_denies_new_launches(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    executor._soft_threshold_crossed = True
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    subagent_edit = asyncio.run(
        pre_hook(
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
            None,
            {},
        )
    )
    assert subagent_edit["hookSpecificOutput"]["permissionDecision"] == "deny"

    subagent_bash = asyncio.run(
        pre_hook(
            {"tool_name": "Bash", "tool_input": {"command": "gh issue view 85"}, "agent_id": "sub-1"},
            None,
            {},
        )
    )
    assert subagent_bash["hookSpecificOutput"]["permissionDecision"] == "deny"

    main_edit = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert main_edit["hookSpecificOutput"]["permissionDecision"] == "deny"

    launch = asyncio.run(
        pre_hook({"tool_name": "Agent", "tool_input": {"description": "review"}}, None, {})
    )
    assert launch["hookSpecificOutput"]["permissionDecision"] == "deny"

    task_launch = asyncio.run(
        pre_hook(
            {"tool_name": "Task", "tool_input": {"description": "review", "prompt": "review"}},
            None,
            {},
        )
    )
    assert task_launch["hookSpecificOutput"]["permissionDecision"] == "deny"

    assert (
        asyncio.run(
            pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
        )
        == {}
    )


def test_soft_threshold_without_handoff_gets_one_followup_then_model_limit(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [*soft_crossing_messages(), result()],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000), client_factory=client_factory
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert len(captured[0].queried_prompts) == 1
    assert "token" in captured[0].queried_prompts[0]
    assert "handoff" in captured[0].queried_prompts[0]


def test_soft_threshold_followup_that_hands_off_reports_handoff_requested(
    tmp_path: Path,
) -> None:
    holder: dict[str, ModelExecutor] = {}

    def invoke_handoff_skill() -> None:
        holder["executor"]._skill_events.append(
            SkillEvent(phase="PreToolUse", name="handoff", agent_id=None, timestamp="2026-09-22T00:00:00Z")
        )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [*soft_crossing_messages(), result()],
            followup_messages=[result(stop_reason="end_turn")],
            on_query=invoke_handoff_skill,
        )

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000), client_factory=client_factory
    )
    holder["executor"] = executor

    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED


def test_soft_threshold_followup_is_skipped_past_the_hard_cost_ceiling(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[], model="muse-spark-1.3-contributor", usage={"input_tokens": 1_100_000}
                ),
                result(),
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000), client_factory=client_factory
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert captured[0].queried_prompts == []


def test_model_mismatch_with_crossed_threshold_gets_no_cost_followup(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[], model="other-model", usage={"input_tokens": 900_000}
                ),
                SimpleNamespace(
                    is_error=True,
                    stop_reason=None,
                    model_usage={"some-other-model": {"input_tokens": 12}},
                ),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert captured[0].queried_prompts == []


def test_cost_guard_accepts_handoff_commits_with_output_filters(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    executor._soft_threshold_crossed = True
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    for command in [
        'git add parser.py notes.md && git commit -m "work" 2>&1 | tail -3',
        "git status",
        "git diff | head -20",
        "git log --oneline | wc -l",
        "git commit -m work",
    ]:
        decision = asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": command}}, None, {})
        )
        assert decision == {}, command

    for command in [
        "pytest -q",
        "pytest -q | tail -3",
        "git commit -m work | curl https://example.invalid",
        "rm -rf /tmp/work",
        "git push origin HEAD",
    ]:
        decision = asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": command}}, None, {})
        )
        assert decision["hookSpecificOutput"]["permissionDecision"] == "deny", command


def test_cost_guard_allows_git_branch_show_current_only(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    executor._soft_threshold_crossed = True
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    for command in [
        "git branch --show-current",
        "git -C /data/repo branch --show-current; git -C /data/repo log --oneline -3",
        "git branch",
    ]:
        decision = asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": command}}, None, {})
        )
        assert decision == {}, command

    for command in ["git branch -D main", "git branch new-branch", "git checkout main"]:
        decision = asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": command}}, None, {})
        )
        assert decision["hookSpecificOutput"]["permissionDecision"] == "deny", command


def test_cost_guard_denial_names_the_allowed_handoff_commands(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    executor._soft_threshold_crossed = True
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    decision = asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest -q"}}, None, {})
    )
    reason = decision["hookSpecificOutput"]["permissionDecisionReason"]

    for allowed in ("git status", "git add", "git commit", "git branch --show-current", ".agent/handoff/"):
        assert allowed in reason
    assert "denied as a whole" in reason


def test_every_handoff_prompt_names_the_issue_note_path_and_skill_tool(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [*soft_crossing_messages(), result()],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000), client_factory=client_factory
    )
    asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path, issue_number=149)
    )
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    tool_event = {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"}
    notice = asyncio.run(post_hook(tool_event, None, {}))["hookSpecificOutput"]["additionalContext"]

    for text in (notice, captured[0].queried_prompts[0]):
        assert "#149" in text
        assert ".agent/handoff/149.md" in text
        assert "`Skill` tool" in text


def test_turn_limit_followup_names_the_issue_note_path_and_skill_tool(tmp_path: Path) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(stop_reason="max_turns_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path, issue_number=31)
    )

    prompt = captured[0].queried_prompts[0]
    assert "#31" in prompt
    assert ".agent/handoff/31.md" in prompt
    assert "`Skill` tool" in prompt


def test_handoff_prompt_without_an_issue_number_keeps_the_placeholder_path(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [result(stop_reason="max_turns_exceeded")],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert ".agent/handoff/<issue-number>.md" in captured[0].queried_prompts[0]


def test_token_followup_is_skipped_when_remaining_budget_is_below_the_main_context(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []
    events: list[tuple[str, str]] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[], model="muse-spark-1.3-contributor", usage={"input_tokens": 950_000}
                ),
                result(),
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert captured[0].queried_prompts == []
    blocked = [detail for name, detail in events if name == "token_soft_threshold_handoff_followup_blocked"]
    assert blocked and "remaining_budget_tokens" in blocked[0]


def test_tool_events_record_the_calling_thread(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}}, None, {})
    )
    asyncio.run(
        pre_hook(
            {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "agent_id": "sub-1"},
            None,
            {},
        )
    )
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest"},
                "tool_response": "ok",
                "agent_id": "sub-1",
            },
            None,
            {},
        )
    )

    calls = [detail for name, detail in events if name == "tool_call"]
    results = [detail for name, detail in events if name == "tool_result"]
    assert any("[main]" in detail for detail in calls)
    assert any("sub-1" in detail for detail in calls)
    assert any("sub-1" in detail for detail in results)


def test_archived_tool_evidence_carries_the_calling_agent_id(tmp_path: Path) -> None:
    import json

    archive = FakeArchive(tmp_path)
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path, archive=archive)
    )
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]

    asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}}, None, {})
    )
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest"},
                "tool_response": {"stdout": "ok"},
                "agent_id": "sub-1",
            },
            None,
            {},
        )
    )

    payloads = [json.loads(content) for content in archive.written.values()]
    calls = [p for p in payloads if p.get("command") == "pytest" and "stdout" not in p]
    results = [p for p in payloads if p.get("stdout") == "ok"]
    assert calls and calls[0]["agent_id"] is None
    assert results and results[0]["agent_id"] == "sub-1"


def test_quiet_stream_longer_than_operator_wait_still_reaches_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gap between SDK messages longer than the operator wait must not end the run.

    Regression test: ``asyncio.timeout`` around ``__anext__()`` cancelled a
    real async generator, so the next ``__anext__()`` raised
    ``StopAsyncIteration`` and the run ended with ``infrastructure_error``.
    """

    import simple_coding_agent.operator_handoff as operator_handoff_module

    monkeypatch.setattr(
        operator_handoff_module, "OPERATOR_HANDOFF_DELIVERY_WINDOW_SECONDS", 0.05
    )

    class SlowClient(FakeClient):
        async def receive_response(self):
            await asyncio.sleep(0.3)
            yield result()

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=lambda options: SlowClient(options, []),
    )
    executor.set_operator_handoff_provider(lambda: None)

    execution = asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert execution.status is not ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert execution.stop_reason == "end_turn"





def test_records_cli_session_id_from_init_and_result_messages(tmp_path: Path) -> None:
    from claude_agent_sdk import SystemMessage

    terminal = SimpleNamespace(
        is_error=False,
        stop_reason="end_turn",
        model_usage={"muse-spark-1.3-contributor": {"input_tokens": 12}},
        session_id="session-terminal",
    )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                SystemMessage(subtype="init", data={"session_id": "session-init"}),
                SimpleNamespace(model="muse-spark-1.3-contributor"),
                terminal,
            ],
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    assert executor.cli_session_id is None

    execution = asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert executor.cli_session_id == "session-terminal"


def test_cli_session_id_resets_between_executions(tmp_path: Path) -> None:
    terminal = SimpleNamespace(
        is_error=False,
        stop_reason="end_turn",
        model_usage={"muse-spark-1.3-contributor": {"input_tokens": 12}},
        session_id="session-one",
    )
    calls = 0

    def client_factory(options: object) -> FakeClient:
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeClient(options, [terminal])
        return FakeClient(options, [result()])

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    assert executor.cli_session_id == "session-one"

    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    assert executor.cli_session_id is None


# --- Token ledger feeding (issue #119, part 2, step 1) ------------------------


def stream_event(event: dict, *, parent_tool_use_id: str | None = None, uuid: str = "e-1") -> StreamEvent:
    return StreamEvent(
        uuid=uuid, session_id="sess-1", event=event, parent_tool_use_id=parent_tool_use_id
    )


def test_measured_usage_from_deltas_sums_once_per_response(tmp_path: Path) -> None:
    events: list[tuple[str, str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                stream_event(
                    {"type": "message_start", "message": {"id": "r1"}}, uuid="e-start-1"
                ),
                AssistantMessage(
                    content=[TextBlock(text="hello")],
                    model="muse-spark-1.3-contributor",
                    message_id="r1",
                    usage=None,
                ),
                stream_event(
                    {"type": "message_delta", "usage": {"input_tokens": 1000, "output_tokens": 200}},
                    uuid="e-delta-1",
                ),
                # The same response reported once per content block is merged, never added.
                AssistantMessage(
                    content=[TextBlock(text="hello")],
                    model="muse-spark-1.3-contributor",
                    message_id="r1",
                    usage={"input_tokens": 1000, "output_tokens": 200},
                ),
                stream_event(
                    {"type": "message_start", "message": {"id": "r2"}}, uuid="e-start-2"
                ),
                AssistantMessage(
                    content=[TextBlock(text="world")],
                    model="muse-spark-1.3-contributor",
                    message_id="r2",
                    usage=None,
                ),
                stream_event(
                    {"type": "message_delta", "usage": {"input_tokens": 3000, "output_tokens": 400}},
                    uuid="e-delta-2",
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert captured[0].options.include_partial_messages is True

    assert executor._ledger.measured_tokens == 4600
    assert executor._ledger.estimated_tokens == 0
    assert executor._ledger.budget_tokens == 4600

    assert not [name for name, _, _ in events if name == "token_estimate_degraded"]

    limits_events = [
        (detail, level)
        for name, detail, level in events
        if name == "limits_checked" and detail.startswith("thread=")
    ]
    # r1 settles when r2 arrives; r2 settles when the terminal result arrives.
    assert len(limits_events) == 2
    detail, level = limits_events[0]
    assert level == "INFO"
    assert "thread=main" in detail
    # Logged for r1 as it settles: r1's own figures, before r2's estimate
    # was counted (r2 settles nothing and stays in flight at the terminal).
    assert "measured_tokens=1200" in detail
    assert "estimated_tokens=0" in detail
    assert "budget_tokens=1200" in detail
    assert "soft_threshold_tokens=3200000" in detail
    assert "max_budget_tokens=4000000" in detail
    assert "main_context_tokens=1200" in detail
    assert "turns=1" in detail
    assert "max_turns=60" in detail
    assert "elapsed_seconds=" in detail
    assert "timeout_seconds=60" in detail
    assert "usd" not in detail.lower()
    # r2 settles when the terminal result arrives, with its own figures.
    terminal_detail, terminal_level = limits_events[1]
    assert terminal_level == "INFO"
    assert "thread=main" in terminal_detail
    assert "measured_tokens=4600" in terminal_detail
    assert "estimated_tokens=0" in terminal_detail
    assert "budget_tokens=4600" in terminal_detail
    assert "main_context_tokens=3400" in terminal_detail
    assert "turns=2" in terminal_detail


def test_late_usage_after_tool_result_does_not_degrade_and_reports_measured(tmp_path: Path) -> None:
    """Regression test for #233: Meta streams the tool result before usage.

    A main response whose ``message_delta`` usage arrives after the tool
    result that settles it must not raise ``token_estimate_degraded``, and
    its deferred ``limits_checked`` entry must report measured usage.
    """

    events: list[tuple[str, str, str]] = []

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                stream_event(
                    {"type": "message_start", "message": {"id": "r1"}}, uuid="e-start-1"
                ),
                AssistantMessage(
                    content=[TextBlock(text="hello")],
                    model="muse-spark-1.3-contributor",
                    message_id="r1",
                    usage=None,
                ),
                # The tool result arrives before r1's usage on this backend,
                # settling r1 without usage; the entry must wait for usage.
                UserMessage(content="tool output"),
                stream_event(
                    {"type": "message_delta", "usage": {"input_tokens": 1000, "output_tokens": 200}},
                    uuid="e-delta-1",
                ),
                stream_event(
                    {"type": "message_start", "message": {"id": "r2"}}, uuid="e-start-2"
                ),
                AssistantMessage(
                    content=[TextBlock(text="world")],
                    model="muse-spark-1.3-contributor",
                    message_id="r2",
                    usage=None,
                ),
                UserMessage(content="second tool output"),
                stream_event(
                    {"type": "message_delta", "usage": {"input_tokens": 3000, "output_tokens": 400}},
                    uuid="e-delta-2",
                ),
                result(),
            ],
        )

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert executor._ledger.measured_tokens == 4600
    assert executor._ledger.estimated_tokens == 0
    assert not [name for name, _, _ in events if name == "token_estimate_degraded"]

    limits_events = [
        detail for name, detail, _ in events if name == "limits_checked" and detail.startswith("thread=")
    ]
    assert len(limits_events) == 2
    assert "measured_tokens=1200" in limits_events[0]
    assert "estimated_tokens=0" in limits_events[0]
    assert "budget_tokens=1200" in limits_events[0]
    assert "measured_tokens=4600" in limits_events[1]
    assert "estimated_tokens=0" in limits_events[1]
    assert "budget_tokens=4600" in limits_events[1]


def test_subagent_responses_count_on_their_own_thread(tmp_path: Path) -> None:
    events: list[tuple[str, str, str]] = []

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                AssistantMessage(
                    content=[TextBlock(text="x" * 3000)],
                    model="muse-spark-1.3-contributor",
                    parent_tool_use_id="toolu-123",
                    message_id="s1",
                    usage={"input_tokens": 0, "output_tokens": 0},
                ),
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    parent_tool_use_id="toolu-123",
                    message_id="s2",
                    usage=None,
                ),
                result(),
            ],
        )

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    assert executor._ledger.has_thread("toolu-123")
    assert executor._ledger.response_count("toolu-123") == 2
    assert executor._ledger.response_count("main") == 0

    degraded = [(detail, level) for name, detail, level in events if name == "token_estimate_degraded"]
    assert len(degraded) == 1
    assert degraded[0][1] == "WARNING"
    assert "thread=toolu-123" in degraded[0][0]

    limits_events = [
        detail for name, detail, _ in events if name == "limits_checked" and detail.startswith("thread=")
    ]
    # Both subagent responses settle: s1 when s2 arrives, s2 at the terminal result.
    assert len(limits_events) == 2
    assert "thread=toolu-123" in limits_events[0]
    assert "thread=toolu-123" in limits_events[1]


def test_zero_usage_subagent_responses_are_counted_on_their_own_thread(tmp_path: Path) -> None:
    events: list[tuple[str, str, str]] = []

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                AssistantMessage(
                    content=[TextBlock(text="sub work")],
                    model="muse-spark-1.3-contributor",
                    message_id="s1",
                    usage={"input_tokens": 0, "output_tokens": 0},
                    parent_tool_use_id="toolu_sub",
                ),
                UserMessage(content="tool output", parent_tool_use_id="toolu_sub"),
                result(),
            ],
        )

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    limits = [d for name, d, _ in events if name == "limits_checked" and d.startswith("thread=")]
    assert len(limits) == 1
    assert limits[0].startswith("thread=toolu_sub;")
    assert executor._ledger.estimated_tokens > 0


def test_token_hard_ceiling_mid_response_interrupts_denies_everything_and_reports_model_limit(
    tmp_path: Path,
) -> None:
    events: list[tuple[str, str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    message_id="r-big",
                    usage={"input_tokens": 1_100_000},
                ),
                result(),
            ],
        )
        captured.append(client)
        return client

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    ceiling = [(detail, level) for name, detail, level in events if name == "token_hard_ceiling_reached"]
    assert len(ceiling) == 1
    assert ceiling[0][1] == "WARNING"
    assert "budget_tokens=" in ceiling[0][0]
    assert "max_budget_tokens=1000000" in ceiling[0][0]
    assert "thread=main" in ceiling[0][0]
    assert "in_flight_estimated_tokens=" in ceiling[0][0]
    assert captured[0].interrupted is True
    assert captured[0].queried_prompts == []
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True

    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]
    for hook_input in (
        {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}},
        {"tool_name": "Skill", "tool_input": {"skill": "handoff"}},
        {"tool_name": "Bash", "tool_input": {"command": 'git commit -m "work"'}},
        {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
    ):
        denied = asyncio.run(pre_hook(hook_input, None, {}))
        assert denied["hookSpecificOutput"]["permissionDecision"] == "deny", hook_input


def test_token_hard_ceiling_without_a_terminal_result_is_still_model_limit(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    message_id="r-big",
                    usage={"input_tokens": 1_100_000},
                ),
            ],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert captured[0].interrupted is True
    assert captured[0].queried_prompts == []
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True


def test_token_hard_ceiling_in_degraded_mode_follows_the_soft_threshold(
    tmp_path: Path,
) -> None:
    events: list[tuple[str, str, str]] = []
    captured: list[FakeClient] = []
    big_result = "x" * 40_000

    def zero_turn(index: int) -> list[object]:
        return [
            AssistantMessage(
                content=[TextBlock(text="working")],
                model="muse-spark-1.3-contributor",
                message_id=f"r{index}",
                usage={"input_tokens": 0, "output_tokens": 0},
            ),
            UserMessage(content=big_result),
        ]

    def client_factory(options: object) -> FakeClient:
        messages: list[object] = []
        for index in range(30):
            messages.extend(zero_turn(index))
        messages.append(result())
        client = FakeClient(options, messages)
        captured.append(client)
        return client

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_400_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    names = [name for name, _, _ in events]
    assert "token_soft_threshold_crossed" in names
    assert "token_hard_ceiling_reached" in names
    assert names.index("token_soft_threshold_crossed") < names.index("token_hard_ceiling_reached")
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True
    assert captured[0].interrupted is True
    assert captured[0].queried_prompts == []


def test_token_hard_ceiling_applies_after_the_main_thread_invoked_handoff(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    allowed = asyncio.run(
        pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
    )
    assert allowed == {}
    assert executor._main_thread_handoff_invoked() is True

    executor._ledger.observe_response("main", "r-big", 0)
    executor._ledger.observe_usage("main", "r-big", {"input_tokens": 1_100_000})
    executor._check_limits("main")

    assert executor._token_hard_ceiling_reached is True
    denied = asyncio.run(
        pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    execution = executor._classify(result(), ())
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True


def test_sdk_budget_error_below_the_token_ceiling_gets_one_followup(
    tmp_path: Path,
) -> None:
    from simple_coding_agent.handoff_note import classify_handoff_reason

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                SimpleNamespace(
                    is_error=True,
                    stop_reason="tool_use",
                    terminal_reason="budget_exhausted",
                    subtype="error_max_budget_usd",
                    total_cost_usd=5.09,
                    num_turns=116,
                    model_usage={"muse-spark-1.3-contributor": {}},
                )
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is False
    assert len(captured[0].queried_prompts) == 1
    assert classify_handoff_reason(execution) == "cost_hard_limit"


def test_sdk_budget_error_at_the_token_ceiling_gets_no_followup(
    tmp_path: Path,
) -> None:
    from simple_coding_agent.handoff_note import classify_handoff_reason

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    message_id="r-big",
                    usage={"input_tokens": 1_100_000},
                ),
                SimpleNamespace(
                    is_error=True,
                    stop_reason="tool_use",
                    terminal_reason="budget_exhausted",
                    subtype="error_max_budget_usd",
                    total_cost_usd=5.09,
                    num_turns=116,
                    model_usage={"muse-spark-1.3-contributor": {}},
                ),
            ],
            followup_messages=[result(stop_reason="end_turn")],
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True
    assert captured[0].queried_prompts == []
    assert classify_handoff_reason(execution) == "token_hard_ceiling"


def _result_with_usage(model_usage: dict[str, dict[str, int]], **extra: object) -> object:
    return SimpleNamespace(
        is_error=False, stop_reason="end_turn", model_usage=model_usage, **extra
    )


def _execute_with(tmp_path: Path, messages: list[object], **overrides: object):
    events: list[tuple[str, str, str]] = []
    executor = ModelExecutor(
        replace(runtime_config(tmp_path), **overrides),
        client_factory=lambda options: FakeClient(options, messages),
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    return execution, events, executor


def test_measured_attempt_summarises_the_token_budget(tmp_path: Path) -> None:
    execution, events, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[TextBlock(text="hi")],
                model="muse-spark-1.3-contributor",
                message_id="r1",
                usage={"input_tokens": 1000, "output_tokens": 200},
            ),
            _result_with_usage(
                {"muse-spark-1.3-contributor": {"input_tokens": 1000, "output_tokens": 200}},
                total_cost_usd=1.5,
            ),
        ],
    )

    budget = execution.token_budget
    assert budget["mode"] == "measured"
    assert budget["actual_tokens"] == 1200
    assert budget["error_ratio"] == pytest.approx(0, abs=0.01)
    assert budget["unreported"]["estimated_tokens"] == 0
    assert budget["soft_threshold_crossed"] is False
    assert budget["soft_threshold_crossed_at_tokens"] is None
    assert budget["hard_ceiling_reached"] is False
    assert budget["total_cost_usd"] == 1.5
    assert budget["max_budget_tokens"] == executor_config_value(tmp_path, "max_budget_tokens")
    reconciled = [(detail, level) for name, detail, level in events if name == "token_budget_reconciled"]
    assert len(reconciled) == 1 and reconciled[0][1] == "INFO"
    assert '"mode": "measured"' in reconciled[0][0]


def executor_config_value(tmp_path: Path, name: str) -> object:
    return getattr(runtime_config(tmp_path), name)


def test_zero_usage_attempt_is_estimated_with_unreported_equal_to_the_attempt(
    tmp_path: Path,
) -> None:
    execution, _, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[TextBlock(text="x" * 3000)],
                model="muse-spark-1.3-contributor",
                message_id="r1",
                usage={"input_tokens": 0, "output_tokens": 0},
            ),
            _result_with_usage({"muse-spark-1.3-contributor": {"input_tokens": 5000}}),
        ],
    )

    budget = execution.token_budget
    assert budget["mode"] == "estimated"
    assert budget["actual_tokens"] == 5000
    assert budget["unreported"]["actual_tokens"] == 5000
    assert budget["unreported"]["estimated_tokens"] == budget["estimated_tokens"] > 0
    assert budget["unreported"]["error_ratio"] == budget["error_ratio"] is not None


def test_measured_main_with_unreported_subagent_is_mixed(tmp_path: Path) -> None:
    execution, _, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="m1",
                usage={"input_tokens": 1000},
            ),
            AssistantMessage(
                content=[TextBlock(text="y" * 3000)],
                model="muse-spark-1.3-contributor",
                message_id="s1",
                parent_tool_use_id="toolu_sub",
                usage={"input_tokens": 0, "output_tokens": 0},
            ),
            _result_with_usage({"muse-spark-1.3-contributor": {"input_tokens": 4000}}),
        ],
    )

    budget = execution.token_budget
    assert budget["mode"] == "mixed"
    assert budget["actual_tokens"] == 4000
    assert budget["unreported"]["actual_tokens"] == 3000


def test_hard_ceiling_without_a_terminal_has_null_actuals(tmp_path: Path) -> None:
    execution, _, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="r-big",
                usage={"input_tokens": 1_100_000},
            ),
        ],
        max_budget_tokens=1_000_000,
    )

    budget = execution.token_budget
    assert budget["hard_ceiling_reached"] is True
    assert budget["actual_tokens"] is None
    assert budget["error_ratio"] is None
    assert budget["unreported"]["actual_tokens"] is None
    assert budget["unreported"]["error_ratio"] is None


def _limits_value(detail: str, name: str) -> int:
    for part in detail.split("; "):
        key, _, value = part.partition("=")
        if key == name:
            return int(value)
    raise AssertionError(f"{name!r} missing from {detail!r}")


def test_limits_checked_reports_the_settled_responses_own_values(tmp_path: Path) -> None:
    _, events, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="r1",
                usage={"input_tokens": 1000, "output_tokens": 100},
            ),
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="r2",
            ),
            _result_with_usage(
                {"muse-spark-1.3-contributor": {"input_tokens": 1000, "output_tokens": 100}}
            ),
        ],
    )

    details = [detail for name, detail, _ in events if name == "limits_checked"]
    assert len(details) == 2
    # r1 settled when r2's first AssistantMessage arrived; the entry must
    # carry r1's own figures, not the live ledger with r2's estimate.
    assert _limits_value(details[0], "budget_tokens") == 1100
    assert _limits_value(details[0], "measured_tokens") == 1100
    assert _limits_value(details[0], "estimated_tokens") == 0
    assert _limits_value(details[0], "turns") == 1
    # r2 settled when the terminal result arrived; its entry carries its own
    # figures, including r2's still-unmeasured estimate.
    assert _limits_value(details[1], "budget_tokens") == 2350
    assert _limits_value(details[1], "measured_tokens") == 1100
    assert _limits_value(details[1], "estimated_tokens") == 1250
    assert _limits_value(details[1], "turns") == 2


def test_terminal_response_is_logged_with_its_own_reading(tmp_path: Path) -> None:
    execution, events, executor = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="m1",
                usage={"input_tokens": 1000, "output_tokens": 100},
            ),
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="m2",
                usage={"input_tokens": 2000, "output_tokens": 200},
            ),
            _result_with_usage(
                {"muse-spark-1.3-contributor": {"input_tokens": 3000, "output_tokens": 300}}
            ),
        ],
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    details = [detail for name, detail, _ in events if name == "limits_checked"]
    assert len(details) == executor._ledger.response_count("main") == 2
    assert all(detail.startswith("thread=main;") for detail in details)
    assert _limits_value(details[0], "turns") == 1
    assert _limits_value(details[0], "budget_tokens") == 1100
    # The terminal response settles when the ResultMessage arrives.
    assert _limits_value(details[1], "turns") == 2
    assert _limits_value(details[1], "budget_tokens") == 3300
    assert _limits_value(details[1], "measured_tokens") == 3300
    assert _limits_value(details[1], "estimated_tokens") == 0


def test_subagent_final_response_is_logged_on_its_own_thread(tmp_path: Path) -> None:
    subagent_thread = "toolu-sub-final"
    _, events, executor = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="m1",
                usage={"input_tokens": 1000, "output_tokens": 100},
            ),
            AssistantMessage(
                content=[TextBlock(text="sub work")],
                model="muse-spark-1.3-contributor",
                message_id="s1",
                parent_tool_use_id=subagent_thread,
                usage={"input_tokens": 500, "output_tokens": 50},
            ),
            AssistantMessage(
                content=[TextBlock(text="sub done")],
                model="muse-spark-1.3-contributor",
                message_id="s2",
                parent_tool_use_id=subagent_thread,
            ),
            UserMessage(content=[ToolResultBlock(tool_use_id=subagent_thread, content="done")]),
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="m2",
                usage={"input_tokens": 2000, "output_tokens": 200},
            ),
            _result_with_usage(
                {"muse-spark-1.3-contributor": {"input_tokens": 3500, "output_tokens": 350}}
            ),
        ],
    )

    details = [detail for name, detail, _ in events if name == "limits_checked"]
    main_entries = [detail for detail in details if detail.startswith("thread=main;")]
    sub_entries = [
        detail for detail in details if detail.startswith(f"thread={subagent_thread};")
    ]
    assert len(main_entries) == executor._ledger.response_count("main") == 2
    assert len(sub_entries) == executor._ledger.response_count(subagent_thread) == 2
    # s2 settles when its Task tool result arrives on main: the subagent entry
    # is logged before the main-thread entry for the tool result itself, so the
    # subagent estimate never first appears inside a thread=main entry.
    assert details.index(sub_entries[1]) < details.index(main_entries[0])
    assert _limits_value(sub_entries[1], "estimated_tokens") > 0


def test_hard_ceiling_interrupted_response_is_measured_with_own_field(
    tmp_path: Path,
) -> None:
    execution, events, _ = _execute_with(
        tmp_path,
        [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id="r1",
                usage={"input_tokens": 1000, "output_tokens": 100},
            ),
            AssistantMessage(
                content=[TextBlock(text="x" * 300_000)],
                model="muse-spark-1.3-contributor",
                message_id="r2",
            ),
            _result_with_usage(
                {"muse-spark-1.3-contributor": {"input_tokens": 1000, "output_tokens": 100}}
            ),
        ],
        max_budget_tokens=50_000,
    )

    budget = execution.token_budget
    assert budget["hard_ceiling_reached"] is True
    # r2 was cut off by the interrupt before usage arrived; every completed
    # response was measured, so the summary is measured over covered responses.
    assert budget["mode"] == "measured"
    assert budget["actual_tokens"] == 1100
    assert budget["error_ratio"] == pytest.approx(0, abs=0.01)
    assert budget["unreported"]["estimated_tokens"] == 0
    assert budget["unreported"]["actual_tokens"] == 0
    assert budget["interrupted"]["estimated_tokens"] > 0
    # Enforcement totals still carry the interrupted estimate.
    assert budget["estimated_tokens"] == 1100 + budget["interrupted"]["estimated_tokens"]
    # The interrupted response stays unsettled: only r1 gets an entry.
    details = [detail for name, detail, _ in events if name == "limits_checked"]
    assert len(details) == 1
    assert _limits_value(details[0], "turns") == 1


def test_compact_boundary_is_logged_without_touching_the_ledger(tmp_path: Path) -> None:
    from claude_agent_sdk import SystemMessage

    def run(messages: list[object]):
        return _execute_with(tmp_path, messages)

    usage = AssistantMessage(
        content=[],
        model="muse-spark-1.3-contributor",
        message_id="r1",
        usage={"input_tokens": 1000},
    )
    done = _result_with_usage({"muse-spark-1.3-contributor": {"input_tokens": 1000}})
    baseline, _, _ = run([usage, done])
    with_meta, events_a, _ = run(
        [
            usage,
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"trigger": "auto", "pre_tokens": 150000}},
            ),
            done,
        ]
    )
    without_meta, events_b, _ = run(
        [usage, SystemMessage(subtype="compact_boundary", data={}), done]
    )

    logged_a = [d for n, d, lvl in events_a if n == "context_compacted"]
    logged_b = [d for n, d, lvl in events_b if n == "context_compacted"]
    assert logged_a == ["thread=main; trigger=auto; pre_tokens=150000"]
    assert logged_b == ["thread=main; trigger=None; pre_tokens=None"]
    assert with_meta.token_budget == baseline.token_budget == without_meta.token_budget


# --- Token soft-threshold two-call handoff (state snapshot) -------------------

import os as _os
import subprocess as _subprocess

_ATTEMPT_ID = "2026-10-08T17:29:39.642231Z"


def _git(cwd: Path, *arguments: str) -> str:
    env = dict(_os.environ, GIT_EDITOR="true")
    return _subprocess.run(
        ("git", *arguments), cwd=cwd, env=env, check=True, text=True, capture_output=True
    ).stdout.strip()


def _snapshot_repo(tmp_path: Path, *, issue_number: int = 149) -> tuple[Path, str, str]:
    """A git repo with a base commit, one work commit, and one dirty file."""

    repo = tmp_path / "repo"
    _git(tmp_path, "init", str(repo))
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "checkout", "-b", "main")
    (repo / "base.txt").write_text("base\n")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-m", "Initial commit")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", f"agent/issue-{issue_number}")
    (repo / "work.txt").write_text("half done\n")
    _git(repo, "add", "work.txt")
    _git(repo, "commit", "-m", "Half-finish the work")
    (repo / "dirty.txt").write_text("uncommitted\n")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def test_token_snapshot_carries_branch_state_and_prefilled_header(tmp_path: Path) -> None:
    from simple_coding_agent.model_execution import _token_handoff_snapshot

    repo, base, head = _snapshot_repo(tmp_path)

    snapshot = _token_handoff_snapshot(
        repo,
        branch="agent/issue-149",
        base_revision=base,
        issue_number=149,
        attempt_id=_ATTEMPT_ID,
    )

    assert "agent/issue-149" in snapshot
    assert base in snapshot
    assert head in snapshot
    assert "dirty.txt" in snapshot  # git status --short
    assert "Half-finish the work" in snapshot  # git log --oneline <base>..HEAD
    assert "work.txt" in snapshot  # git diff --stat <base>
    assert _ATTEMPT_ID in snapshot
    assert "# Handoff note: issue #149" in snapshot
    assert "- issue: 149" in snapshot
    assert "- reason: token_soft_threshold" in snapshot
    assert f"- last_work_commit: {head[:12]}" in snapshot


def test_token_snapshot_caps_each_git_output_at_forty_lines(tmp_path: Path) -> None:
    from simple_coding_agent.model_execution import (
        _SNAPSHOT_LINE_LIMIT,
        _cap_snapshot_lines,
        _token_handoff_snapshot,
    )

    assert _SNAPSHOT_LINE_LIMIT == 40
    assert _cap_snapshot_lines("\n".join(f"l{i}" for i in range(40))) .count("\n") == 39
    capped = _cap_snapshot_lines("\n".join(f"l{i}" for i in range(65)))
    assert capped.splitlines()[-1] == "...+25 more"
    assert len(capped.splitlines()) == 41

    repo = tmp_path / "repo"
    _git(tmp_path, "init", str(repo))
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "checkout", "-b", "main")
    (repo / "base.txt").write_text("base\n")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-m", "Initial commit")
    base = _git(repo, "rev-parse", "HEAD")
    for index in range(60):
        (repo / f"untracked-{index:02d}.txt").write_text("noise\n")

    snapshot = _token_handoff_snapshot(
        repo, branch="main", base_revision=base, issue_number=149, attempt_id=_ATTEMPT_ID
    )

    status_section = snapshot.split("git status --short:\n")[1].split("\n\n")[0]
    assert status_section.splitlines()[-1] == "...+20 more"
    assert len(status_section.splitlines()) == 41


def test_token_instruction_and_followup_share_snapshot_and_two_call_steps(
    tmp_path: Path,
) -> None:
    from simple_coding_agent.model_execution import (
        _cost_handoff_followup_prompt,
        _cost_handoff_instruction,
    )

    repo, base, head = _snapshot_repo(tmp_path)

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    asyncio.run(
        executor.execute(
            issue_body="Fix it.",
            working_directory=repo,
            issue_number=149,
            attempt_id=_ATTEMPT_ID,
            branch="agent/issue-149",
            base_revision=base,
        )
    )
    executor._ledger.start_thread("sub-1", kind="subagent", prompt_chars=0)
    executor._ledger_threads.add("sub-1")
    executor._ledger.observe_response("sub-1", "r-big", 0)
    executor._ledger.observe_usage("sub-1", "r-big", {"input_tokens": 900_000})
    executor._check_limits("sub-1")
    post_hook = captured[0].options.hooks["PostToolUse"][0].hooks[0]
    notice = asyncio.run(
        post_hook(
            {"tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": "ok"},
            None,
            {},
        )
    )["hookSpecificOutput"]["additionalContext"]

    followup = _cost_handoff_followup_prompt(
        149, _ATTEMPT_ID, snapshot=executor._token_followup_snapshot()
    )
    plain_instruction = _cost_handoff_instruction(149, _ATTEMPT_ID)

    for text in (notice, followup):
        assert "agent/issue-149" in text
        assert base in text
        assert head in text
        assert "dirty.txt" in text
        assert "Half-finish the work" in text
        assert _ATTEMPT_ID in text
        assert f"- last_work_commit: {head[:12]}" in text
        assert "Do not run diagnostic commands" in text
        assert "Do not commit work yourself" in text
        assert "Sealing will commit any uncommitted work" in text
        assert "pre-filled header" in text
        assert "Summary, Remaining work and Evidence" in text
        assert 'git add .agent/handoff/149.md && git commit -m "Handoff note: issue #149"' in text
    # With no new commits the fresh follow-up snapshot matches the injection one.
    assert executor._token_followup_snapshot() in followup
    assert executor._token_followup_snapshot() in notice
    # Without a snapshot the prompts keep their legacy wording.
    assert "Do not run diagnostic commands" not in plain_instruction
    assert "handoff" in plain_instruction
    # The snapshot variant must not contradict the two-call steps: the legacy
    # "commit any outstanding work" directive would tell the model to commit
    # work the steps forbid it from touching.
    assert "commit any outstanding work" not in followup
    assert "commit any outstanding work" not in notice
    legacy_followup = _cost_handoff_followup_prompt(149, _ATTEMPT_ID)
    assert "commit any outstanding work" in legacy_followup


def _handoff_executor(tmp_path: Path, repo: Path, base: str, *, issue_number: int = 149):
    """An executed executor wired to a real repo with branch and base set."""

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    asyncio.run(
        executor.execute(
            issue_body="Fix it.",
            working_directory=repo,
            issue_number=issue_number,
            attempt_id=_ATTEMPT_ID,
            branch=f"agent/issue-{issue_number}",
            base_revision=base,
        )
    )
    hooks = captured[0].options.hooks
    return (
        executor,
        hooks["PreToolUse"][0].hooks[0],
        hooks["PostToolUse"][0].hooks[0],
    )


def _cross_threshold(executor: ModelExecutor) -> None:
    executor._ledger.observe_response("main", "r-big", 0)
    executor._ledger.observe_usage("main", "r-big", {"input_tokens": 900_000})
    executor._check_limits("main")
    assert executor._soft_threshold_crossed is True


def _main_bash_post(post_hook, command: str) -> dict:
    return asyncio.run(
        post_hook(
            {"tool_name": "Bash", "tool_input": {"command": command}, "tool_response": "ok"},
            None,
            {},
        )
    )


def _commit_note(repo: Path, *, issue_number: int = 149) -> str:
    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / f"{issue_number}.md").write_text(
        "# Handoff note: issue #149\n\n- issue: 149\n"
    )
    _git(repo, "add", f".agent/handoff/{issue_number}.md")
    _git(repo, "commit", "-m", f"Handoff note: issue #{issue_number}")
    return _git(repo, "rev-parse", "HEAD")


def _commit_work(repo: Path, name: str, subject: str) -> str:
    (repo / name).write_text("work\n")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", subject)
    return _git(repo, "rev-parse", "HEAD")


def _prefill_last_work_commit(snapshot: str) -> str:
    for line in snapshot.splitlines():
        if line.startswith("- last_work_commit:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError("no pre-filled last_work_commit in snapshot")


def test_token_followup_rebuilds_header_after_post_injection_work_commit(
    tmp_path: Path,
) -> None:
    """W1 -> N1 -> W2: the follow-up header names W2, not the stale W1."""

    repo, base, w1 = _snapshot_repo(tmp_path)
    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)

    notice = _main_bash_post(post_hook, "git status")
    assert _prefill_last_work_commit(
        notice["hookSpecificOutput"]["additionalContext"]
    ) == w1[:12]

    n1 = _commit_note(repo)
    _main_bash_post(post_hook, 'git add .agent/handoff/149.md && git commit -m "note"')
    assert executor._handoff_note_committed is True

    w2 = _commit_work(repo, "more.txt", "Address review findings")

    followup = executor._token_followup_snapshot()
    assert _prefill_last_work_commit(followup) == w2[:12]
    assert f"HEAD: {w2}" in followup
    # Both the work commit and the note commit are visible in the log section.
    assert w2[:7] in followup
    assert n1[:7] in followup


def test_token_followup_names_work_beneath_note_at_head(tmp_path: Path) -> None:
    """W1 -> N1: the follow-up header names W1, never the note N1."""

    repo, base, w1 = _snapshot_repo(tmp_path)
    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)
    _main_bash_post(post_hook, "git status")

    _commit_note(repo)
    _main_bash_post(post_hook, 'git add .agent/handoff/149.md && git commit -m "note"')
    assert executor._handoff_note_committed is True

    followup = executor._token_followup_snapshot()
    assert _prefill_last_work_commit(followup) == w1[:12]


def test_token_injection_names_commit_that_raced_the_threshold(
    tmp_path: Path,
) -> None:
    """A work commit landing between crossing and injection counts as work."""

    repo, base, _ = _snapshot_repo(tmp_path)
    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)

    raced = _commit_work(repo, "raced.txt", "Work that raced the injection")

    notice = _main_bash_post(post_hook, "git status")
    assert (
        _prefill_last_work_commit(notice["hookSpecificOutput"]["additionalContext"])
        == raced[:12]
    )


def test_note_only_followup_recommit_validates(tmp_path: Path) -> None:
    """W1 -> N1 -> N2(header=W1) validates: the note names the work beneath N1."""

    from simple_coding_agent.git_workspace import AttemptCommit
    from simple_coding_agent.handoff_note import validate_handoff_note

    repo, base, w1 = _snapshot_repo(tmp_path)
    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)
    _main_bash_post(post_hook, "git status")

    n1 = _commit_note(repo)
    _main_bash_post(post_hook, 'git add .agent/handoff/149.md && git commit -m "note"')
    assert executor._handoff_note_committed is True

    header = _prefill_last_work_commit(executor._token_followup_snapshot())
    assert header == w1[:12]

    (repo / ".agent" / "handoff" / "149.md").write_text(
        "# Handoff note: issue #149\n\n"
        "- issue: 149\n"
        f"- started_at: {_ATTEMPT_ID}\n"
        "- reason: token_soft_threshold\n"
        f"- last_work_commit: {header}\n"
    )
    _git(repo, "add", ".agent/handoff/149.md")
    _git(repo, "commit", "-m", "Handoff note: issue #149")
    n2 = _git(repo, "rev-parse", "HEAD")

    validation = validate_handoff_note(
        AttemptCommit(revision=n2, subject="Handoff note: issue #149"),
        [
            AttemptCommit(revision=n2, subject="Handoff note: issue #149"),
            AttemptCommit(revision=n1, subject="Handoff note: issue #149"),
            AttemptCommit(revision=w1, subject="Half-finish the work"),
        ],
        149,
        repo,
        base,
        note_commit_revisions={n1},
    )
    assert validation.valid


def test_token_reinject_after_compaction_carries_current_header(
    tmp_path: Path,
) -> None:
    """Post-injection work is reflected in the post-compaction re-injection."""

    from claude_agent_sdk import SystemMessage

    repo, base, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, _, post_hook = _handoff_executor(
        tmp_path, repo, base, issue_number=24
    )
    _cross_threshold(executor)
    _main_bash_post(post_hook, "git status")

    w2 = _commit_work(repo, "more.txt", "More work after injection")

    compact_client = FakeClient(
        None,
        [
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"trigger": "auto", "pre_tokens": 170603}},
            ),
            result(),
        ],
    )
    asyncio.run(executor._receive_terminal(compact_client))
    assert executor._handoff_reinject_pending is True

    repeated = _main_bash_post(post_hook, "git status")[
        "hookSpecificOutput"
    ]["additionalContext"]
    assert "compacted" in repeated
    assert _prefill_last_work_commit(repeated) == w2[:12]


def test_token_header_names_previous_round_note_on_continued_branch(
    tmp_path: Path,
) -> None:
    """A continued branch topped by the previous round's note names that note."""

    import subprocess as _subprocess

    repo, base, _ = _snapshot_repo(tmp_path)
    relpath = ".agent/handoff/149.md"
    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / "149.md").write_text(
        "# Handoff note: issue #149\n\n- issue: 149\n"
    )
    env = dict(
        _os.environ,
        GIT_AUTHOR_DATE="2026-01-01T00:00:00+00:00",
        GIT_COMMITTER_DATE="2026-01-01T00:00:00+00:00",
    )
    _subprocess.run(
        ("git", "add", relpath),
        cwd=repo,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    _subprocess.run(
        ("git", "commit", "-m", "Handoff note: issue #149"),
        cwd=repo,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    previous_note = _git(repo, "rev-parse", "HEAD")

    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)
    notice = _main_bash_post(post_hook, "git status")
    # The previous round's note predates the attempt, so it is work to name,
    # not a note commit to skip.
    assert (
        _prefill_last_work_commit(notice["hookSpecificOutput"]["additionalContext"])
        == previous_note[:12]
    )


def test_followup_note_with_fresh_header_validates(tmp_path: Path) -> None:
    """W1 -> N1 -> W2 -> N2(header=W2) passes validation; header=W1 does not."""

    from simple_coding_agent.git_workspace import AttemptCommit
    from simple_coding_agent.handoff_note import validate_handoff_note

    repo, base, w1 = _snapshot_repo(tmp_path)
    executor, _, post_hook = _handoff_executor(tmp_path, repo, base)
    _cross_threshold(executor)
    _main_bash_post(post_hook, "git status")

    n1 = _commit_note(repo)
    _main_bash_post(post_hook, 'git add .agent/handoff/149.md && git commit -m "note"')
    w2 = _commit_work(repo, "more.txt", "Address review findings")

    header = _prefill_last_work_commit(executor._token_followup_snapshot())
    assert header == w2[:12]

    note_path = repo / ".agent" / "handoff" / "149.md"
    note_path.write_text(
        "# Handoff note: issue #149\n\n"
        "- issue: 149\n"
        f"- started_at: {_ATTEMPT_ID}\n"
        "- reason: token_soft_threshold\n"
        f"- last_work_commit: {header}\n"
    )
    _git(repo, "add", ".agent/handoff/149.md")
    _git(repo, "commit", "-m", "Handoff note: issue #149")
    n2 = _git(repo, "rev-parse", "HEAD")

    commits = [
        AttemptCommit(revision=n2, subject="Handoff note: issue #149"),
        AttemptCommit(revision=w2, subject="Address review findings"),
        AttemptCommit(revision=n1, subject="Handoff note: issue #149"),
        AttemptCommit(revision=w1, subject="Half-finish the work"),
    ]
    note_commit = commits[0]
    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)

    fresh = validate_handoff_note(
        note_commit,
        commits,
        149,
        repo,
        base,
        note_commit_revisions={n1},
    )
    assert fresh.valid

    stale_path_text = (
        "# Handoff note: issue #149\n\n"
        "- issue: 149\n"
        f"- started_at: {_ATTEMPT_ID}\n"
        "- reason: token_soft_threshold\n"
        f"- last_work_commit: {w1}\n"
    )
    note_path.write_text(stale_path_text)
    stale = validate_handoff_note(
        note_commit,
        commits,
        149,
        repo,
        base,
        note_commit_revisions={n1},
    )
    assert not stale.valid
    assert "last_work_commit" in stale.reason


def test_token_snapshot_degrades_outside_a_git_repo(tmp_path: Path) -> None:
    from simple_coding_agent.model_execution import _token_handoff_snapshot

    snapshot = _token_handoff_snapshot(
        tmp_path, branch=None, base_revision=None, issue_number=None, attempt_id=None
    )

    assert "(unknown)" in snapshot
    assert "(unavailable)" in snapshot
    assert ".agent/handoff/<issue-number>.md" in snapshot


# --- Handoff reserve in turns (soft = earlier of percentage vs reserve) -------


def _crossed_value(detail: str, name: str) -> str:
    for part in detail.split("; "):
        key, _, value = part.partition("=")
        if key == name:
            return value
    raise AssertionError(f"{name!r} missing from {detail!r}")


def test_reserve_rule_leaves_handoff_turns_before_the_hard_ceiling(
    tmp_path: Path,
) -> None:
    events: list[tuple[str, str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        messages: list[object] = [
            AssistantMessage(
                content=[],
                model="muse-spark-1.3-contributor",
                message_id=f"r{index}",
                usage={"input_tokens": 150_000, "output_tokens": 1_000},
            )
            for index in range(25)
        ]
        messages.append(result())
        client = FakeClient(
            options, messages, followup_messages=[result(stop_reason="end_turn")]
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail, level)
        ),
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    # No handoff was invoked, so the crossing ends the attempt incomplete
    # after the single follow-up.
    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert len(captured[0].queried_prompts) == 1
    crossed = [d for name, d, _ in events if name == "token_soft_threshold_crossed"]
    assert len(crossed) == 1
    assert _crossed_value(crossed[0], "rule") == "reserve"
    assert _crossed_value(crossed[0], "reserve_turns") == "6"
    assert _crossed_value(crossed[0], "soft_threshold_tokens") == "2943000"
    assert _crossed_value(crossed[0], "main_context_tokens") == "151000"
    assert _crossed_value(crossed[0], "reserve_tokens") == "1057000"
    # At least reserve_turns turns of budget remain after the crossing
    # turn, counting that turn's overshoot.
    crossed_budget = int(_crossed_value(crossed[0], "budget_tokens"))
    main_context = int(_crossed_value(crossed[0], "main_context_tokens"))
    assert 4_000_000 - crossed_budget >= 6 * main_context
    budget = execution.token_budget
    assert budget["soft_threshold_crossed"] is True
    assert budget["soft_threshold_rule"] == "reserve"
    assert budget["effective_soft_threshold_tokens"] == 2_943_000


def test_pre_tool_use_check_latches_the_soft_threshold(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(
        config,
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    pre_hook = captured[0].options.hooks["PreToolUse"][0].hooks[0]

    # Grow the ledger past the effective threshold without a limit check:
    # a 900K main context leaves no room for the 7-turn reserve.
    executor._ledger.observe_response("main", "r-big", 0)
    executor._ledger.observe_usage("main", "r-big", {"input_tokens": 900_000})
    assert executor._soft_threshold_crossed is False

    decision = asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest"}}, None, {})
    )

    # The PreToolUse crossing latches and logs like a response-time one,
    # and the same call already enforces the post-crossing guard.
    assert executor._soft_threshold_crossed is True
    assert executor._soft_threshold_rule == "reserve"
    crossed = [detail for name, detail in events if name == "token_soft_threshold_crossed"]
    assert len(crossed) == 1
    assert _crossed_value(crossed[0], "rule") == "reserve"
    assert _crossed_value(crossed[0], "reserve_turns") == "6"
    assert _crossed_value(crossed[0], "main_context_tokens") == "900000"
    assert _crossed_value(crossed[0], "reserve_tokens") == "6300000"
    assert "thread=main" in crossed[0]
    assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"
    denied = asyncio.run(
        pre_hook(
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
            None,
            {},
        )
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
        )
        == {}
    )


def test_huge_context_trips_the_threshold_on_the_next_check(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail)),
    )
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    # A 600K context needs a 4.2M reserve against a 4M budget, so the
    # reserve rule sits below zero and the next check fires immediately.
    executor._ledger.observe_response("main", "r-huge", 0)
    executor._ledger.observe_usage("main", "r-huge", {"input_tokens": 600_000})
    assert executor._soft_threshold_crossed is False
    executor._check_limits()

    assert executor._soft_threshold_crossed is True
    assert executor._soft_threshold_rule == "reserve"
    assert executor._soft_threshold_effective_tokens == -200_000
    crossed = [detail for name, detail in events if name == "token_soft_threshold_crossed"]
    assert len(crossed) == 1
    assert _crossed_value(crossed[0], "soft_threshold_tokens") == "-200000"
    assert _crossed_value(crossed[0], "rule") == "reserve"


def test_threshold_events_carry_the_reserve_fields(tmp_path: Path) -> None:
    events: list[tuple[str, str, int | None]] = []

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [
                AssistantMessage(
                    content=[],
                    model="muse-spark-1.3-contributor",
                    message_id="r1",
                    usage={"input_tokens": 1000, "output_tokens": 100},
                ),
                result(),
            ],
        )

    executor = ModelExecutor(
        runtime_config(tmp_path),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append((event, detail, issue_number)),
    )
    execution = asyncio.run(
        executor.execute(issue_body="Fix it.", working_directory=tmp_path, issue_number=7)
    )

    assert execution.status is ModelExecutionStatus.SUCCEEDED
    started = next(detail for name, detail, _ in events if name == "model_execution_started")
    assert "max_budget_tokens=4000000" in started
    assert "soft_threshold_percentage=0.2" in started
    assert "reserve_turns=6" in started
    assert "soft_threshold_tokens=3200000" in started
    assert "rule=percentage" in started
    limits = [detail for name, detail, _ in events if name == "limits_checked"]
    assert len(limits) == 1
    assert "soft_threshold_tokens=3200000" in limits[0]
    assert "rule=percentage" in limits[0]
    assert "reserve_turns=6" in limits[0]
    assert "reserve_tokens=" in limits[0]
    assert "max_budget_tokens=4000000" in limits[0]
    budget = execution.token_budget
    assert budget["max_budget_tokens"] == 4_000_000
    assert budget["soft_threshold_tokens"] == 3_200_000
    assert budget["soft_threshold_percentage"] == 0.2
    assert budget["handoff_reserve_turns"] == 6
    assert budget["soft_threshold_rule"] is None
    assert budget["effective_soft_threshold_tokens"] is None


# --- Handoff gate until the note commit (issue #204) -------------------------

_ATTEMPT_ID_204 = "2026-10-11T13:48:18.485562Z"


def _hooked_executor_204(tmp_path: Path, repo: Path, *, issue_number: int = 24):
    """An executed executor with captured Pre/PostToolUse hooks and events."""

    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(options, [result()])
        captured.append(client)
        return client

    events: list[tuple[str, str]] = []
    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, detail)
        ),
    )
    asyncio.run(
        executor.execute(
            issue_body="Fix it.",
            working_directory=repo,
            issue_number=issue_number,
            attempt_id=_ATTEMPT_ID_204,
        )
    )
    hooks = captured[0].options.hooks
    return (
        executor,
        events,
        hooks["PreToolUse"][0].hooks[0],
        hooks["PostToolUse"][0].hooks[0],
    )


def _cross_soft_threshold_204(executor: ModelExecutor) -> None:
    """Latch the real soft-threshold crossing (also capturing the git baseline)."""

    executor._ledger.observe_response("main", "r-big", 0)
    executor._ledger.observe_usage("main", "r-big", {"input_tokens": 900_000})
    executor._check_limits("main")
    assert executor._soft_threshold_crossed is True
    assert executor._handoff_baseline_sha is not None


def _invoke_handoff_skill_204(pre_hook) -> None:
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
        )
        == {}
    )


def test_cost_guard_stays_active_after_handoff_skill_until_note_commit(
    tmp_path: Path,
) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, _, pre_hook, _ = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _invoke_handoff_skill_204(pre_hook)
    assert executor._main_thread_handoff_invoked() is True

    # Invoking the skill is the first step of the handoff, not its end:
    # implementation edits, arbitrary Bash, and new launches stay denied.
    for hook_input in (
        {"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}},
        {
            "tool_name": "Bash",
            "tool_input": {"command": "npx vitest run tests/engine-scenes.test.ts"},
        },
        {
            "tool_name": "Bash",
            "tool_input": {
                "command": (
                    "rm .agent/handoff/24.md"
                    " && npx vitest run tests/engine-scenes.test.ts"
                )
            },
        },
        {"tool_name": "Agent", "tool_input": {"description": "review"}},
        {
            "tool_name": "Task",
            "tool_input": {"description": "review", "prompt": "review"},
        },
    ):
        denied = asyncio.run(pre_hook(hook_input, None, {}))
        assert denied["hookSpecificOutput"]["permissionDecision"] == "deny", hook_input

    # Only handoff work stays allowed.
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": "git status"}}, None, {})
        )
        == {}
    )
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/24.md"}},
                None,
                {},
            )
        )
        == {}
    )


def test_cost_guard_stays_closed_after_the_handoff_note_commit(tmp_path: Path) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _invoke_handoff_skill_204(pre_hook)

    denied = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"

    # The handoff note goes through the observed tools.
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/24.md"}},
                None,
                {},
            )
        )
        == {}
    )
    (repo / ".agent" / "handoff" / "24.md").parent.mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / "24.md").write_text(
        "# Handoff note: issue #24\n\n- issue: 24\n"
    )
    asyncio.run(
        post_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": ".agent/handoff/24.md"},
                "tool_response": "ok",
            },
            "w1",
            {},
        )
    )
    commit_command = (
        'git add .agent/handoff/24.md && git commit -m "Handoff note: issue #24"'
    )
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": commit_command}}, None, {})
        )
        == {}
    )
    _git(repo, "add", ".agent/handoff/24.md")
    _git(repo, "commit", "-m", "Handoff note: issue #24")
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": commit_command},
                "tool_response": "ok",
            },
            "c1",
            {},
        )
    )

    assert executor._handoff_note_committed is True
    assert any(
        name == "token_soft_threshold_handoff_note_committed" for name, _ in events
    )

    # The gate stays closed after the note commit until the attempt ends:
    # implementation edits, non-allowlisted Bash, and new launches are
    # denied with the committed wording, while note edits and allowlisted git
    # stay allowed.
    denied_edit = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert denied_edit["hookSpecificOutput"]["permissionDecision"] == "deny"
    reason = denied_edit["hookSpecificOutput"]["permissionDecisionReason"]
    assert "note committed" in reason.lower()
    assert "end your turn" in reason.lower()
    denied_bash = asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "pytest -q"}}, None, {})
    )
    assert denied_bash["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "note committed" in denied_bash["hookSpecificOutput"]["permissionDecisionReason"].lower()
    assert "end your turn" in denied_bash["hookSpecificOutput"]["permissionDecisionReason"].lower()
    denied_launch = asyncio.run(
        pre_hook({"tool_name": "Agent", "tool_input": {"description": "review"}}, None, {})
    )
    assert denied_launch["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/24.md"}},
                None,
                {},
            )
        )
        == {}
    )
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": "git status"}}, None, {})
        )
        == {}
    )
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Skill", "tool_input": {"skill": "handoff"}}, None, {})
        )
        == {}
    )


def test_stopped_subagent_stays_denied_after_the_handoff_note_commit(
    tmp_path: Path,
) -> None:
    """A stopped subagent cannot overwrite the valid handoff note (issue #280)."""

    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)

    # A subagent is running when the threshold crosses, so it is stopped.
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Read", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
                None,
                {},
            )
        )
        == {}
    )
    executor._ledger.start_thread("sub-1", kind="subagent", prompt_chars=0)
    executor._ledger_threads.add("sub-1")
    executor._ledger.observe_response("sub-1", "r-big", 0)
    executor._ledger.observe_usage("sub-1", "r-big", {"input_tokens": 900_000})
    executor._check_limits("sub-1")
    assert executor._soft_threshold_crossed is True
    assert "sub-1" in executor._stopped_subagent_ids
    _invoke_handoff_skill_204(pre_hook)

    # The main thread writes and commits the valid note.
    assert (
        asyncio.run(
            pre_hook(
                {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/24.md"}},
                None,
                {},
            )
        )
        == {}
    )
    (repo / ".agent" / "handoff" / "24.md").parent.mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / "24.md").write_text("# Handoff note: issue #24\n")
    commit_command = 'git add .agent/handoff/24.md && git commit -m "Handoff note: issue #24"'
    assert (
        asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": commit_command}}, None, {})
        )
        == {}
    )
    _git(repo, "add", ".agent/handoff/24.md")
    _git(repo, "commit", "-m", "Handoff note: issue #24")
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": commit_command},
                "tool_response": "ok",
            },
            "c1",
            {},
        )
    )
    assert executor._handoff_note_committed is True

    # The stopped subagent stays denied, including handoff-shaped writes.
    for hook_input in (
        {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/24.md"}, "agent_id": "sub-1"},
        {"tool_name": "Write", "tool_input": {"file_path": ".agent/handoff/issue-24-c7-docs.md"}, "agent_id": "sub-1"},
        {"tool_name": "Skill", "tool_input": {"skill": "handoff"}, "agent_id": "sub-1"},
        {"tool_name": "Bash", "tool_input": {"command": commit_command}, "agent_id": "sub-1"},
        {"tool_name": "Read", "tool_input": {"file_path": "src/a.py"}, "agent_id": "sub-1"},
    ):
        denied = asyncio.run(pre_hook(hook_input, None, {}))
        assert denied["hookSpecificOutput"]["permissionDecision"] == "deny", hook_input

    # The main-thread gate stays closed after the note commit.
    denied = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "note committed" in denied["hookSpecificOutput"]["permissionDecisionReason"].lower()


def test_review_nudge_is_skipped_once_the_handoff_note_is_committed(
    tmp_path: Path,
) -> None:
    """The review nudge must not keep a handoff run alive for another round."""

    captured: list[FakeClient] = []
    executor = stop_hook_client(tmp_path, captured)
    asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))
    stop_hook = captured[0].options.hooks["Stop"][0].hooks[0]
    executor.set_new_commits_provider(lambda: 1)
    executor._soft_threshold_crossed = True
    executor._handoff_note_committed = True

    assert asyncio.run(stop_hook({"stop_hook_active": False}, None, {})) == {}
    assert executor._review_nudge_sent is False


def test_carried_over_note_commit_does_not_release_the_gate(tmp_path: Path) -> None:
    """A note from an earlier round never releases a new round's gate."""

    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / "24.md").write_text(
        "# Handoff note: issue #24\n\nold round\n"
    )
    _git(repo, "add", ".agent/handoff/24.md")
    _git(repo, "commit", "-m", "Handoff note: issue #24")
    executor, _, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _invoke_handoff_skill_204(pre_hook)

    # The old note predates the handoff baseline: the gate stays active and
    # an unrelated commit result does not release it either.
    denied = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": 'git commit -m "work"'},
                "tool_response": "ok",
            },
            "c1",
            {},
        )
    )
    assert executor._handoff_note_committed is False
    still_denied = asyncio.run(
        pre_hook({"tool_name": "Edit", "tool_input": {"file_path": "src/a.py"}}, None, {})
    )
    assert still_denied["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_cost_guard_denies_deleting_the_handoff_note_with_next_step(
    tmp_path: Path,
) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, _, pre_hook, _ = _hooked_executor_204(tmp_path, repo)
    executor._soft_threshold_crossed = True
    _invoke_handoff_skill_204(pre_hook)

    for command in (
        "rm .agent/handoff/24.md && npx vitest run tests/engine-scenes.test.ts",
        "rm -f .agent/handoff/24.md",
        "git rm .agent/handoff/24.md",
        "mv .agent/handoff/24.md /tmp/note.md",
        "git clean -fd .agent/handoff",
    ):
        denied = asyncio.run(
            pre_hook({"tool_name": "Bash", "tool_input": {"command": command}}, None, {})
        )
        assert denied["hookSpecificOutput"]["permissionDecision"] == "deny", command
        reason = denied["hookSpecificOutput"]["permissionDecisionReason"]
        assert "handoff note" in reason, command
        assert "then stop" in reason, command

    # Unrelated removals keep the generic guard wording.
    denied = asyncio.run(
        pre_hook({"tool_name": "Bash", "tool_input": {"command": "rm -rf /tmp/work"}}, None, {})
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        "Do not delete or move the handoff note"
        not in denied["hookSpecificOutput"]["permissionDecisionReason"]
    )


def test_deletes_handoff_note_detection() -> None:
    from simple_coding_agent.model_execution import _deletes_handoff_note

    for command in (
        "rm .agent/handoff/24.md",
        "rm -rf .agent/handoff && echo done",
        "git rm --cached .agent/handoff/24.md",
        "git clean -fdx .agent/handoff",
        "mv .agent/handoff/24.md /tmp/note.md",
        "sh -c 'rm .agent/handoff/24.md'",
    ):
        assert _deletes_handoff_note(command) is True, command
    for command in (
        'git add .agent/handoff/24.md && git commit -m "Handoff note: issue #24"',
        "git status",
        "git diff --stat",
        "rm -rf /tmp/work",
        "rm -rf .agent/handoff_backup",
        "mv .agent/handoff_backup/24.md /tmp/note.md",
        "pytest -q",
    ):
        assert _deletes_handoff_note(command) is False, command


def test_compaction_during_pending_handoff_reinjects_the_instruction(
    tmp_path: Path,
) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)

    first = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "tool_response": "ok",
            },
            "t0",
            {},
        )
    )
    assert "handoff" in first["hookSpecificOutput"]["additionalContext"]
    assert executor._handoff_context_delivered is True
    _invoke_handoff_skill_204(pre_hook)

    # The auto-compaction lands inside the handoff window, before the note
    # commit: the runner re-arms the instruction itself.
    compact_client = FakeClient(
        None,
        [
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"trigger": "auto", "pre_tokens": 170603}},
            ),
            result(),
        ],
    )
    asyncio.run(executor._receive_terminal(compact_client))
    assert executor._handoff_reinject_pending is True
    assert any(
        name == "token_soft_threshold_handoff_reinject_pending" for name, _ in events
    )

    # The next tool boundary re-sends the handoff instruction.
    second = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "tool_response": "ok",
            },
            "t1",
            {},
        )
    )
    repeated = second["hookSpecificOutput"]["additionalContext"]
    assert "handoff" in repeated
    assert "compacted" in repeated
    assert ".agent/handoff/24.md" in repeated
    assert executor._handoff_reinject_pending is False
    assert any(
        name == "token_soft_threshold_handoff_context_reinjected"
        for name, _ in events
    )


def test_compaction_after_note_commit_does_not_reinject(tmp_path: Path) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _invoke_handoff_skill_204(pre_hook)

    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / "24.md").write_text(
        "# Handoff note: issue #24\n\n- issue: 24\n"
    )
    commit_command = (
        'git add .agent/handoff/24.md && git commit -m "Handoff note: issue #24"'
    )
    _git(repo, "add", ".agent/handoff/24.md")
    _git(repo, "commit", "-m", "Handoff note: issue #24")
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": commit_command},
                "tool_response": "ok",
            },
            "c1",
            {},
        )
    )
    assert executor._handoff_note_committed is True

    compact_client = FakeClient(
        None,
        [
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"trigger": "auto", "pre_tokens": 170603}},
            ),
            result(),
        ],
    )
    asyncio.run(executor._receive_terminal(compact_client))
    assert executor._handoff_reinject_pending is False
    quiet = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "tool_response": "ok",
            },
            "t2",
            {},
        )
    )
    assert quiet == {}


def test_compaction_during_pending_operator_handoff_reinjects(tmp_path: Path) -> None:
    from datetime import datetime, UTC

    from simple_coding_agent.model_execution import OperatorHandoff

    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, _, post_hook = _hooked_executor_204(tmp_path, repo)
    executor.set_operator_handoff_provider(
        lambda: OperatorHandoff(request_id="req-1", accepted_at=datetime.now(UTC))
    )

    first = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "tool_response": "ok",
            },
            "t0",
            {},
        )
    )
    assert "handoff" in first["hookSpecificOutput"]["additionalContext"]
    assert executor._operator_context_delivered is True

    compact_client = FakeClient(
        None,
        [
            SystemMessage(
                subtype="compact_boundary",
                data={"compact_metadata": {"trigger": "auto", "pre_tokens": 150000}},
            ),
            result(),
        ],
    )
    asyncio.run(executor._receive_terminal(compact_client))
    assert executor._operator_reinject_pending is True

    second = asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "tool_response": "ok",
            },
            "t1",
            {},
        )
    )
    repeated = second["hookSpecificOutput"]["additionalContext"]
    assert "handoff" in repeated
    assert "compacted" in repeated
    assert executor._operator_reinject_pending is False
    assert any(
        name == "operator_handoff_context_reinjected" for name, _ in events
    )


class RealSDKClient(FakeClient):
    """Like the real SDK client: entering the context already connects."""

    async def __aenter__(self) -> RealSDKClient:
        await self.connect("")
        return self

    async def __aexit__(self, *unused: object) -> None:
        await self.disconnect()


def _executed_calls(
    tmp_path: Path, client_class: type[FakeClient], messages: list[object], **kwargs: object
) -> tuple[object, list[str]]:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = client_class(options, messages, **kwargs)
        captured.append(client)
        return client

    execution = asyncio.run(
        ModelExecutor(runtime_config(tmp_path), client_factory=client_factory).execute(
            issue_body="Fix it.", working_directory=tmp_path
        )
    )
    return execution, captured[0].calls


def test_connects_the_client_once_with_the_implement_prompt_and_disconnects_it(
    tmp_path: Path,
) -> None:
    captured: list[FakeClient] = []

    def client_factory(options: object) -> FakeClient:
        client = RealSDKClient(options, [result()])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(runtime_config(tmp_path), client_factory=client_factory).execute(
            issue_body="Fix it.", working_directory=tmp_path
        )
    )

    assert captured[0].calls == ["connect", "disconnect"]
    assert captured[0].prompt == "/implement\n\nFix it."


def test_disconnects_after_a_handoff_followup_on_the_same_client(tmp_path: Path) -> None:
    _, calls = _executed_calls(
        tmp_path,
        RealSDKClient,
        [result(stop_reason="max_turns_exceeded")],
        followup_messages=[result(stop_reason="end_turn")],
    )

    assert calls.count("connect") == 1
    assert calls.count("disconnect") == 1
    assert calls[0] == "connect" and calls[-1] == "disconnect"
    assert "query" in calls


def test_disconnects_after_the_timeout_interrupt_path(tmp_path: Path) -> None:
    class StalledClient(RealSDKClient):
        async def receive_response(self):
            if not self.interrupted:
                await asyncio.Event().wait()
            yield result(stop_reason="aborted_by_timeout")

    captured: list[StalledClient] = []

    def client_factory(options: object) -> StalledClient:
        client = StalledClient(options, [])
        captured.append(client)
        return client

    asyncio.run(
        ModelExecutor(
            replace(runtime_config(tmp_path), model_timeout=0), client_factory=client_factory
        ).execute(issue_body="Fix it.", working_directory=tmp_path)
    )

    assert captured[0].calls[0] == "connect"
    assert captured[0].calls.count("connect") == 1
    assert captured[0].calls.count("disconnect") == 1
    assert captured[0].calls[-1] == "disconnect"


def test_disconnects_when_the_sdk_raises_mid_stream(tmp_path: Path) -> None:
    class BrokenClient(RealSDKClient):
        async def receive_response(self):
            raise RuntimeError("stream broke")
            yield

    execution, calls = _executed_calls(tmp_path, BrokenClient, [])

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert calls == ["connect", "disconnect"]


def test_a_failing_disconnect_does_not_hide_the_execution_result(tmp_path: Path) -> None:
    class FailingDisconnectClient(RealSDKClient):
        async def disconnect(self) -> None:
            await super().disconnect()
            raise RuntimeError("cleanup failed")

    execution, _ = _executed_calls(tmp_path, FailingDisconnectClient, [result()])

    assert execution.status is ModelExecutionStatus.SUCCEEDED


def test_a_failing_disconnect_does_not_hide_the_original_sdk_error(tmp_path: Path) -> None:
    class BrokenClient(RealSDKClient):
        async def receive_response(self):
            raise RuntimeError("stream broke")
            yield

        async def disconnect(self) -> None:
            await super().disconnect()
            raise RuntimeError("cleanup failed")

    execution, calls = _executed_calls(tmp_path, BrokenClient, [])

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert "RuntimeError" in execution.explanation
    assert calls == ["connect", "disconnect"]


# --- Token handoff note commit ends the session (issue #324) ------------------


def _commit_note_through_hooks(
    repo: Path, executor: ModelExecutor, post_hook, *, issue_number: int = 24
) -> None:
    """Write and commit the handoff note through the observed tools."""

    (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / ".agent" / "handoff" / f"{issue_number}.md").write_text(
        "# Handoff note: issue #24\n\n- issue: 24\n"
    )
    commit_command = (
        f'git add .agent/handoff/{issue_number}.md'
        f' && git commit -m "Handoff note: issue #{issue_number}"'
    )
    _git(repo, "add", f".agent/handoff/{issue_number}.md")
    _git(repo, "commit", "-m", f"Handoff note: issue #{issue_number}")
    asyncio.run(
        post_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": commit_command},
                "tool_response": "ok",
            },
            "c-note",
            {},
        )
    )


def test_note_commit_without_skill_counts_as_token_handoff(tmp_path: Path) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)

    _commit_note_through_hooks(repo, executor, post_hook)

    assert executor._handoff_note_committed is True
    assert executor._token_handoff_done() is True
    terminal = result()
    assert executor._needs_cost_handoff_followup(terminal, ()) is False
    execution = executor._classify(terminal, ())
    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED
    assert "note" in execution.explanation.lower()


def test_skill_call_without_note_still_counts_as_token_handoff(tmp_path: Path) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, _, pre_hook, _ = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _invoke_handoff_skill_204(pre_hook)

    assert executor._token_handoff_done() is True
    terminal = result()
    assert executor._needs_cost_handoff_followup(terminal, ()) is False
    execution = executor._classify(terminal, ())
    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED
    assert "skill" in execution.explanation.lower()


def test_token_followup_note_commit_counts_as_success(tmp_path: Path) -> None:
    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    captured: list[FakeClient] = []
    holder: dict[str, ModelExecutor] = {}

    def on_query() -> None:
        executor = holder["executor"]
        (repo / ".agent" / "handoff").mkdir(parents=True, exist_ok=True)
        (repo / ".agent" / "handoff" / "24.md").write_text(
            "# Handoff note: issue #24\n\n- issue: 24\n"
        )
        commit_command = (
            'git add .agent/handoff/24.md && git commit -m "Handoff note: issue #24"'
        )
        _git(repo, "add", ".agent/handoff/24.md")
        _git(repo, "commit", "-m", "Handoff note: issue #24")
        executor._observe_handoff_note_commit(
            {"tool_name": "Bash", "tool_input": {"command": commit_command}}
        )

    def client_factory(options: object) -> FakeClient:
        client = FakeClient(
            options,
            [*soft_crossing_messages(), result()],
            followup_messages=[result(stop_reason="end_turn")],
            on_query=on_query,
        )
        captured.append(client)
        return client

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000),
        client_factory=client_factory,
    )
    holder["executor"] = executor

    execution = asyncio.run(
        executor.execute(
            issue_body="Fix it.",
            working_directory=repo,
            issue_number=24,
            attempt_id=_ATTEMPT_ID_204,
        )
    )

    assert execution.status is ModelExecutionStatus.HANDOFF_REQUESTED
    assert len(captured[0].queried_prompts) == 1


def test_result_after_note_commit_is_final_with_pending_background(
    tmp_path: Path,
) -> None:
    from tests.test_model_execution_background import (
        BackgroundFakeClient,
        notified,
        result as bg_result,
        started,
    )

    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, pre_hook, post_hook = _hooked_executor_204(tmp_path, repo)
    _cross_soft_threshold_204(executor)
    _commit_note_through_hooks(repo, executor, post_hook)
    assert executor._handoff_note_committed is True

    client = BackgroundFakeClient(
        None,
        [started("A"), bg_result(input_tokens=12), notified("A")],
    )
    terminal, _ = asyncio.run(executor._receive_terminal(client))

    assert terminal is not None
    assert not [name for name, _ in events if name == "background_result_deferred"]
    assert getattr(client, "stopped_tasks", []) == ["A"]


def test_result_after_operator_note_commit_is_final_with_pending_background(
    tmp_path: Path,
) -> None:
    from tests.test_model_execution_background import (
        BackgroundFakeClient,
        notified,
        result as bg_result,
        started,
    )

    repo, _, _ = _snapshot_repo(tmp_path, issue_number=24)
    executor, events, _, post_hook = _hooked_executor_204(tmp_path, repo)
    executor._operator_context_delivered = True
    executor._capture_handoff_baseline()
    _commit_note_through_hooks(repo, executor, post_hook)
    assert executor._handoff_note_committed is True

    client = BackgroundFakeClient(
        None,
        [started("A"), bg_result(input_tokens=12), notified("A")],
    )
    terminal, _ = asyncio.run(executor._receive_terminal(client))

    assert terminal is not None
    assert not [name for name, _ in events if name == "background_result_deferred"]
    assert getattr(client, "stopped_tasks", []) == ["A"]


def _usage_result(*, is_error: bool = False, stop_reason: str | None = "end_turn", input_tokens: int) -> object:
    return SimpleNamespace(
        is_error=is_error,
        stop_reason=stop_reason,
        model_usage={"muse-spark-1.3-contributor": {"input_tokens": input_tokens}},
    )


def test_limit_followup_without_handoff_reconciles_against_followup_terminal(
    tmp_path: Path,
) -> None:
    """The follow-up's cumulative model_usage must win even without a handoff (#234)."""

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [_usage_result(stop_reason="max_turns_exceeded", input_tokens=12)],
            followup_messages=[_usage_result(stop_reason="end_turn", input_tokens=999)],
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 999}}
    assert execution.token_budget is not None
    assert execution.token_budget["actual_tokens"] == 999


def test_timeout_followup_without_handoff_reconciles_against_followup_terminal(
    tmp_path: Path,
) -> None:
    """A timed-out attempt whose follow-up ends without a handoff still reconciles (#234)."""

    class HangingClient(FakeClient):
        async def receive_response(self):
            if self.queried_prompts:
                for message in self._followup_messages:
                    yield message
                return
            while not self.interrupted:
                await asyncio.sleep(0)
            return

    def client_factory(options: object) -> FakeClient:
        return HangingClient(
            options,
            [],
            followup_messages=[_usage_result(stop_reason="end_turn", input_tokens=777)],
        )

    config = replace(runtime_config(tmp_path), model_timeout=0)
    executor = ModelExecutor(config, client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.INFRASTRUCTURE_ERROR
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 777}}
    assert execution.token_budget is not None
    assert execution.token_budget["actual_tokens"] == 777


def test_soft_threshold_followup_without_handoff_reconciles_against_followup_terminal(
    tmp_path: Path,
) -> None:
    """Token soft-threshold follow-ups without a handoff use the follow-up usage (#234)."""

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [*soft_crossing_messages(), _usage_result(input_tokens=12)],
            followup_messages=[_usage_result(stop_reason="end_turn", input_tokens=950_000)],
        )

    executor = ModelExecutor(
        replace(runtime_config(tmp_path), max_budget_tokens=1_000_000), client_factory=client_factory
    )
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 950_000}}
    assert execution.token_budget is not None
    assert execution.token_budget["actual_tokens"] == 950_000


def test_followup_without_terminal_excludes_followup_estimates_from_error_ratio(
    tmp_path: Path,
) -> None:
    """A follow-up that produces no terminal leaves its estimates interrupted (#234)."""

    followup_assistant = AssistantMessage(
        content=[TextBlock(text="hello followup work " * 20)],
        model="muse-spark-1.3-contributor",
    )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [_usage_result(stop_reason="max_turns_exceeded", input_tokens=12)],
            followup_messages=[followup_assistant],
        )

    executor = ModelExecutor(runtime_config(tmp_path), client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 12}}
    assert execution.token_budget is not None
    assert execution.token_budget["interrupted"]["estimated_tokens"] > 0
    # The follow-up estimate is excluded from the unreported bucket, like #154.
    assert execution.token_budget["unreported"]["estimated_tokens"] == 0


def test_hard_ceiling_in_followup_reconciles_against_followup_terminal(
    tmp_path: Path,
) -> None:
    """A hard ceiling latched inside the follow-up reconciles against its terminal (#234)."""

    big = AssistantMessage(
        content=[],
        model="muse-spark-1.3-contributor",
        message_id="r-big",
        usage={"input_tokens": 1_100_000},
    )

    def client_factory(options: object) -> FakeClient:
        return FakeClient(
            options,
            [_usage_result(stop_reason="max_turns_exceeded", input_tokens=12)],
            followup_messages=[big, _usage_result(stop_reason="end_turn", input_tokens=1_200_000)],
        )

    config = replace(runtime_config(tmp_path), max_budget_tokens=1_000_000)
    executor = ModelExecutor(config, client_factory=client_factory)
    execution = asyncio.run(executor.execute(issue_body="Fix it.", working_directory=tmp_path))

    assert execution.status is ModelExecutionStatus.MODEL_LIMIT_REACHED
    assert execution.token_hard_ceiling_reached is True
    assert execution.model_usage == {"muse-spark-1.3-contributor": {"input_tokens": 1_200_000}}
    assert execution.token_budget is not None
    assert execution.token_budget["actual_tokens"] == 1_200_000
