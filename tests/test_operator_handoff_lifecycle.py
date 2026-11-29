"""Operator-handoff tests above the model boundary: runner, lifecycle, store, CLI."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_coding_agent.agentctl import build_parser, format_status, run_handoff
from simple_coding_agent.attempt_state import AttemptPhase, AttemptStateStore
from simple_coding_agent.attempt_workspace import handoff_note_relpath
from simple_coding_agent.completion import (
    AttemptOutcome,
    CompletionDecision,
    CompletionEvaluator,
    PublicationPath,
)
from simple_coding_agent.control import (
    CommandAcknowledgement,
    ControlStore,
    HandoffRejectedError,
    IntakeState,
    RecoveryHold,
    RequestIdError,
)
from simple_coding_agent.control_server import ControlServer, send_request
from simple_coding_agent.github_tracker import Assignment, Claim, TrackerIssue
from simple_coding_agent.git_workspace import PreparedAttempt
from simple_coding_agent.lifecycle import (
    AgentLifecycle,
    AttemptEvidence,
    LifecycleStatus,
    ModelAttemptRunner,
)
from simple_coding_agent.model_execution import (
    ModelExecution,
    ModelExecutionStatus,
    SkillEvent,
)
from tests.fakes import FakePublisher, FakeTracker, InMemoryWorkspace


ISSUE_NUMBER = 24
WORK_REV = "c" * 40
NOTE_REV = "a" * 40


def issue(number: int = ISSUE_NUMBER, assignee_logins: tuple[str, ...] = ()) -> TrackerIssue:
    return TrackerIssue(
        id=f"issue-{number}",
        number=number,
        title="Implement lifecycle",
        body="Connect boundaries.",
        created_at=datetime(2026, 9, 20, tzinfo=UTC),
        state="OPEN",
        labels=frozenset({"ready-for-agent"}),
        assignee_logins=assignee_logins,
        blocked_by=0,
        author_login="reporter",
    )


def claim(number: int = ISSUE_NUMBER) -> Claim:
    return Claim(issue(number), Assignment(f"issue-{number}", "agent-id"))


def profile() -> object:
    return SimpleNamespace(
        setup=(),
        check=("true",),
        base_branch="main",
        timeout=30,
        env={},
        model_instructions="",
    )


def write_operator_note(
    working_directory: Path,
    *,
    reason: str = "operator_request",
    last_work_commit: str = WORK_REV,
) -> None:
    note_dir = working_directory / ".agent" / "handoff"
    note_dir.mkdir(parents=True, exist_ok=True)
    (note_dir / f"{ISSUE_NUMBER}.md").write_text(
        f"# Handoff note: issue #{ISSUE_NUMBER}\n\n"
        f"- issue: {ISSUE_NUMBER}\n"
        "- started_at: 2026-09-22T00:00:00Z\n"
        f"- reason: {reason}\n"
        f"- last_work_commit: {last_work_commit}\n\n"
        "## Summary\n\nHalfway done.\n\n"
        "## Remaining work\n\nFinish the parser.\n\n"
        "## Evidence\n\nParser tests.\n"
    )


def seeded_workspace(
    working_directory: Path,
    *,
    note: bool = False,
    work_subject: str | None = None,
) -> InMemoryWorkspace:
    """Build the shared workspace double with pre-existing attempt commits.

    ``note=True`` records a handoff-note commit touching the note path (so
    path-based note detection finds it); ``work_subject`` records an ordinary
    work commit underneath. Oldest first, like the model would leave them.
    """

    workspace = InMemoryWorkspace(working_directory)
    if work_subject is not None:
        workspace.model_commit(work_subject, files=("work.py",))
    if note:
        workspace.model_commit(
            f"Handoff note: issue #{ISSUE_NUMBER}",
            files=(handoff_note_relpath(ISSUE_NUMBER),),
        )
    return workspace


def work_revision(workspace: InMemoryWorkspace) -> str:
    """Oldest attempt commit: the work commit a valid note must point at."""

    commits = workspace.commits_added(prepared())
    assert commits, "seeded workspace has no commits"
    return commits[-1].revision


def accepted_snapshot(request_id: str) -> dict:
    return {
        "request_id": request_id,
        "accepted_at": "2026-09-22T00:00:00Z",
        "begun": False,
        "phase": "accepted",
        "acknowledgement": "accepted",
        "detail": "handoff requested",
    }


# --- runner fakes ------------------------------------------------------------


class ScriptedOperatorExecutor:
    """An executor double that wires the operator provider/reporter like the real one."""

    def __init__(
        self,
        *,
        status: ModelExecutionStatus,
        deliver: bool = False,
        begun: bool = False,
    ) -> None:
        self._status = status
        self._deliver = deliver
        self._begun = begun
        self.provider = None
        self.reporter = None
        self.provider_calls = 0
        self._latched: str | None = None

    def set_operator_handoff_provider(self, provider) -> None:
        self.provider = provider

    def set_operator_handoff_reporter(self, reporter) -> None:
        self.reporter = reporter

    @property
    def operator_request_id(self) -> str | None:
        return self._latched

    async def execute(self, **kwargs: object) -> ModelExecution:
        request = None
        if self.provider is not None:
            self.provider_calls += 1
            request = self.provider()
        if request is not None:
            self._latched = request.request_id
            if self._deliver and self.reporter is not None:
                self.reporter("delivered", request.request_id)
            if self._begun and self.reporter is not None:
                self.reporter("begun", request.request_id)
        return ModelExecution(
            status=self._status,
            explanation="scripted",
            stop_reason="end_turn",
            model_usage=None,
            observed_models=(),
            skill_events=(
                SkillEvent(
                    phase="PreToolUse",
                    name="handoff",
                    agent_id=None,
                    timestamp="2026-09-22T00:00:00Z",
                ),
            )
            if self._begun
            else (),
        )


class FakeOperatorControl:
    def __init__(self, snapshot: dict | None = None, *, hide_while_executing: bool = False) -> None:
        self._snapshot = snapshot
        self.hide_while_executing = hide_while_executing
        self.executing = False
        self.marks: list[tuple[str, str]] = []
        self.completed: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []

    def snapshot(self) -> dict | None:
        if self.hide_while_executing and self.executing:
            return None
        return dict(self._snapshot) if self._snapshot is not None else None

    def mark_delivering(self, request_id: str) -> bool:
        self.marks.append(("delivering", request_id))
        return True

    def mark_begun(self, request_id: str) -> bool:
        self.marks.append(("begun", request_id))
        return True

    def complete(self, request_id: str, detail: str) -> None:
        self.completed.append((request_id, detail))

    def fail(self, request_id: str, reason: str) -> None:
        self.failed.append((request_id, reason))


class RunnerVerifier:
    def prepare(self, profile: object, working_directory: Path, **kwargs: object):
        setup = SimpleNamespace(succeeded=True, commands=())
        baseline = SimpleNamespace(succeeded=True, commands=(), exit_code=0)
        return SimpleNamespace(setup=setup, baseline=baseline)

    def mark_review_complete(self, **kwargs: object) -> None:
        return None

    def final_check(self, profile: object, working_directory: Path):
        return SimpleNamespace(succeeded=True, commands=(), exit_code=0)


def build_runner(
    tmp_path: Path,
    *,
    executor: ScriptedOperatorExecutor,
    workspace: InMemoryWorkspace,
    operator: FakeOperatorControl | None,
) -> ModelAttemptRunner:
    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    attempt_state.transition(AttemptPhase.SETUP)
    return ModelAttemptRunner(
        attempt_state=attempt_state,
        workspace=workspace,
        verifier=RunnerVerifier(),
        evaluator=CompletionEvaluator(frozenset()),
        model_executor=executor,
        operator_handoff=operator,
    )


def prepared() -> PreparedAttempt:
    return PreparedAttempt(
        branch=f"agent/issue-{ISSUE_NUMBER}", base_revision="b" * 40
    )


# --- runner: served requests -------------------------------------------------


def test_setup_failure_settles_the_pending_request_with_its_reason(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    executor = ScriptedOperatorExecutor(status=ModelExecutionStatus.SUCCEEDED)
    operator = FakeOperatorControl(accepted_snapshot("req-1"))

    class SetupFailingVerifier(RunnerVerifier):
        def prepare(self, profile: object, working_directory: Path, **kwargs: object):
            setup = SimpleNamespace(succeeded=False, commands=())
            return SimpleNamespace(setup=setup, baseline=None)

    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    attempt_state.transition(AttemptPhase.SETUP)
    runner = ModelAttemptRunner(
        attempt_state=attempt_state,
        workspace=seeded_workspace(working_directory),
        verifier=SetupFailingVerifier(),
        evaluator=CompletionEvaluator(frozenset()),
        model_executor=executor,
        operator_handoff=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
    assert executor.operator_request_id is None
    assert len(operator.failed) == 1
    request_id, reason = operator.failed[0]
    assert request_id == "req-1"
    assert "infrastructure_error" in reason
    assert "Setup" in reason


def test_setup_phase_request_waits_for_and_is_served_by_model_execution(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(
        working_directory, note=True, work_subject="Half-finish the parser"
    )
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    executor = ScriptedOperatorExecutor(
        status=ModelExecutionStatus.HANDOFF_REQUESTED, deliver=True, begun=True
    )
    operator = FakeOperatorControl(accepted_snapshot("req-1"))
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=workspace,
        operator=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert executor.provider is not None
    assert executor.provider_calls >= 1
    assert executor.operator_request_id == "req-1"
    assert operator.marks == [("delivering", "req-1"), ("begun", "req-1")]
    assert evidence.decision.outcome is AttemptOutcome.HANDOFF
    # Completion waits for the durable publication boundary, not the runner.
    assert operator.completed == []
    assert operator.failed == []


def test_verification_phase_request_keeps_the_ordinary_outcome_and_is_not_fulfilled(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    executor = ScriptedOperatorExecutor(status=ModelExecutionStatus.SUCCEEDED)
    operator = FakeOperatorControl(
        accepted_snapshot("req-late"), hide_while_executing=True
    )
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=seeded_workspace(working_directory, work_subject="Implement"),
        operator=operator,
    )
    original_execute = executor.execute

    async def execute(**kwargs: object) -> ModelExecution:
        operator.executing = True
        try:
            return await original_execute(**kwargs)
        finally:
            operator.executing = False

    executor.execute = execute  # type: ignore[method-assign]

    evidence = runner(claim(), profile(), prepared())

    assert executor.operator_request_id is None
    assert evidence.decision.outcome is AttemptOutcome.INCOMPLETE
    assert len(operator.failed) == 1
    request_id, reason = operator.failed[0]
    assert request_id == "req-late"
    assert "incomplete" in reason


def test_served_handoff_with_an_invalid_note_is_incomplete_not_infrastructure_error(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    write_operator_note(working_directory, reason="bogus_reason")
    executor = ScriptedOperatorExecutor(
        status=ModelExecutionStatus.HANDOFF_REQUESTED, deliver=True, begun=True
    )
    operator = FakeOperatorControl(accepted_snapshot("req-1"))
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser"),
        operator=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.INCOMPLETE
    assert evidence.decision.publication_path is PublicationPath.PARTIAL
    assert len(operator.failed) == 1
    assert operator.failed[0][0] == "req-1"


def test_served_handoff_with_a_wrong_reason_still_publishes_but_fails_the_request(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(
        working_directory, note=True, work_subject="Half-finish the parser"
    )
    write_operator_note(working_directory, reason="cost_soft_threshold", last_work_commit=work_revision(workspace))
    executor = ScriptedOperatorExecutor(
        status=ModelExecutionStatus.HANDOFF_REQUESTED, deliver=True, begun=True
    )
    operator = FakeOperatorControl(accepted_snapshot("req-1"))
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=workspace,
        operator=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.HANDOFF
    assert len(operator.failed) == 1
    assert operator.failed[0][0] == "req-1"
    assert "operator_request" in operator.failed[0][1]


def test_served_handoff_with_a_token_soft_threshold_reason_still_publishes_but_fails_the_request(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(
        working_directory, note=True, work_subject="Half-finish the parser"
    )
    write_operator_note(working_directory, reason="token_soft_threshold", last_work_commit=work_revision(workspace))
    executor = ScriptedOperatorExecutor(
        status=ModelExecutionStatus.HANDOFF_REQUESTED, deliver=True, begun=True
    )
    operator = FakeOperatorControl(accepted_snapshot("req-1"))
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=workspace,
        operator=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.HANDOFF
    assert len(operator.failed) == 1
    assert operator.failed[0][0] == "req-1"
    assert "operator_request" in operator.failed[0][1]


def test_served_handoff_without_handoff_outcome_fails_with_the_ordinary_outcome(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    executor = ScriptedOperatorExecutor(
        status=ModelExecutionStatus.OPERATOR_HANDOFF_EXPIRED, deliver=True, begun=False
    )
    operator = FakeOperatorControl(accepted_snapshot("req-1"))
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=seeded_workspace(working_directory, work_subject="Implement"),
        operator=operator,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.INCOMPLETE
    assert len(operator.failed) == 1
    assert operator.failed[0][0] == "req-1"


def test_runner_without_operator_control_behaves_as_before(tmp_path: Path) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    executor = ScriptedOperatorExecutor(status=ModelExecutionStatus.SUCCEEDED)
    runner = build_runner(
        tmp_path,
        executor=executor,
        workspace=seeded_workspace(working_directory),
        operator=None,
    )

    evidence = runner(claim(), profile(), prepared())

    assert evidence.decision.outcome is AttemptOutcome.NO_CHANGES
    assert executor.provider is None


# --- lifecycle helpers ---------------------------------------------------------


def make_lifecycle(
    tmp_path: Path,
    *,
    next_claim: Claim | None,
    workspace: InMemoryWorkspace,
    attempt_runner,
):
    tracker = FakeTracker(
        {ISSUE_NUMBER: issue(ISSUE_NUMBER, assignee_logins=("agent",))},
        next_claim=next_claim,
    )
    store = ControlStore(tmp_path)
    lifecycle = AgentLifecycle(
        tracker=tracker,
        attempt_state=AttemptStateStore(tmp_path),
        workspace=workspace,
        profile_loader=lambda _: SimpleNamespace(base_branch="main"),
        publisher=FakePublisher(),
        attempt_runner=attempt_runner,
        control_store=store,
        sleeper=lambda seconds: None,
    )
    return lifecycle, tracker, store


def make_clocked_lifecycle(
    tmp_path: Path,
    *,
    next_claim: Claim | None,
    workspace: InMemoryWorkspace,
    attempt_runner,
    now: list,
    store_now: list | None = None,
    publisher=None,
):
    """Build a lifecycle over mutable clocks for handoff-deadline tests.

    ``now`` is a single-element list holding the lifecycle's current time;
    ``store_now`` (defaulting to ``now``) drives the control-store commit
    clock, so acceptance can be aged by moving it before ``submit_handoff``.
    """


    tracker = FakeTracker(
        {ISSUE_NUMBER: issue(ISSUE_NUMBER, assignee_logins=("agent",))},
        next_claim=next_claim,
    )
    store_clock = store_now if store_now is not None else now
    store = ControlStore(tmp_path, clock=lambda: store_clock[0])
    lifecycle = AgentLifecycle(
        tracker=tracker,
        attempt_state=AttemptStateStore(tmp_path),
        workspace=workspace,
        profile_loader=lambda _: SimpleNamespace(base_branch="main"),
        publisher=publisher if publisher is not None else FakePublisher(),
        attempt_runner=attempt_runner,
        control_store=store,
        sleeper=lambda seconds: None,
        clock=lambda: now[0],
    )
    return lifecycle, tracker, store


def handoff_evidence() -> AttemptEvidence:
    return AttemptEvidence(
        decision=CompletionDecision(
            AttemptOutcome.HANDOFF, False, PublicationPath.PARTIAL, ("handoff note",)
        ),
        check_command="not run",
        check_exit_code=None,
        review_cycles=0,
        review_findings="not run",
        details="handoff note",
        note_commit_sha=NOTE_REV,
    )


# --- lifecycle: submit + finalize --------------------------------------------


def test_handoff_without_an_active_attempt_is_rejected(tmp_path: Path) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )

    with pytest.raises(HandoffRejectedError):
        lifecycle.submit_handoff("req-1")

    assert store.intake_state() is IntakeState.RUNNING
    assert store.handoff_snapshot() is None


def test_failed_handoff_retains_everything_and_blocks_claims_until_recovery(
    tmp_path: Path,
) -> None:
    """An unserved handoff publishes the ordinary outcome but holds the rest.

    The result comment is still posted (truthful terminal acknowledgement)
    and the command is ``not fulfilled`` with intake stopped, but the branch,
    checkpoint, and working tree are retained: no issue release, no ledger
    accounting, and no new claim until ``recovery retry`` or
    ``recovery release`` resolves the hold without duplicating the comment.
    """

    from simple_coding_agent.control import ResumeBlockedError

    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory)
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return AttemptEvidence(
            decision=CompletionDecision(
                AttemptOutcome.COMPLETE, True, PublicationPath.COMPLETE, ("ready",)
            ),
            check_command="pytest",
            check_exit_code=0,
            review_cycles=1,
            review_findings="all clear",
            details="Implemented.",
        )

    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=claim(), workspace=workspace, attempt_runner=blocking_workflow
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    record = lifecycle.submit_handoff("req-handoff")
    assert record.acknowledgement is CommandAcknowledgement.ACCEPTED
    release.set()
    worker.join(timeout=30)

    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert store.intake_state() is IntakeState.STOPPED
    # The ordinary outcome was still published truthfully ...
    assert len(lifecycle._publisher.requests) == 1
    # ... but nothing released, finalized, or discarded:
    assert tracker.cleanup == []
    assert AttemptStateStore(tmp_path).read() is not None
    assert AttemptStateStore(tmp_path).read().issue_number == ISSUE_NUMBER
    with pytest.raises(ResumeBlockedError):
        lifecycle.submit_resume("req-resume")
    assert store.intake_state() is IntakeState.STOPPED
    # The production publisher marks the attempt publishing before it opens
    # the pull request of a complete verdict; the fake publisher does not.
    _mark_publishing(AttemptStateStore(tmp_path))
    # Recovery can still finish the retained attempt exactly once.
    retry = lifecycle.submit_recovery_retry(
        "req-retry", AttemptStateStore(tmp_path).read().started_at
    )
    assert retry.acknowledgement is CommandAcknowledgement.COMPLETED
    assert AttemptStateStore(tmp_path).read() is None


def test_valid_handoff_past_its_absolute_deadline_is_not_fulfilled_and_held(
    tmp_path: Path,
) -> None:
    """Original deadlines survive the wait: a valid note past 360 seconds fails."""

    from datetime import timedelta

    now = [datetime(2026, 9, 22, 12, 0, 0, tzinfo=UTC)]
    store_now = [now[0]]
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return handoff_evidence()

    lifecycle, tracker, store = make_clocked_lifecycle(
        tmp_path,
        next_claim=claim(),
        workspace=workspace,
        attempt_runner=blocking_workflow,
        now=now,
        store_now=store_now,
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    # Age the acceptance 400 seconds: the 360-second budget is already spent.
    store_now[0] = now[0] - timedelta(seconds=400)
    lifecycle.submit_handoff("req-handoff")
    store_now[0] = now[0]
    assert store.mark_handoff_begun("req-handoff") is True
    release.set()
    worker.join(timeout=30)

    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "360" in stored.detail
    assert store.intake_state() is IntakeState.STOPPED
    assert AttemptStateStore(tmp_path).read() is not None


def test_publication_past_its_allowance_is_not_fulfilled_and_held(
    tmp_path: Path,
) -> None:
    """At most 120 seconds after the valid local handoff may confirm publication."""

    from datetime import timedelta

    now = [datetime(2026, 9, 22, 12, 0, 0, tzinfo=UTC)]
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return handoff_evidence()

    publisher = FakePublisher()
    original_publish = publisher.publish

    def slow_publish(request: object, *, timeout: float | None = None):
        # Remote publication drags 130 seconds past the local handoff.
        now[0] = now[0] + timedelta(seconds=130)
        return original_publish(request, timeout=timeout)

    publisher.publish = slow_publish  # type: ignore[method-assign]
    lifecycle, tracker, store = make_clocked_lifecycle(
        tmp_path,
        next_claim=claim(),
        workspace=workspace,
        attempt_runner=blocking_workflow,
        now=now,
        publisher=publisher,
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    lifecycle.submit_handoff("req-handoff")
    assert store.mark_handoff_begun("req-handoff") is True
    release.set()
    worker.join(timeout=30)

    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "120" in stored.detail
    assert store.intake_state() is IntakeState.STOPPED
    assert AttemptStateStore(tmp_path).read() is not None


def test_handoff_publication_is_bounded_by_the_remaining_acceptance_budget(
    tmp_path: Path,
) -> None:
    """The driver gets min(120s, 360s-elapsed) to confirm publication."""

    from datetime import timedelta

    now = [datetime(2026, 9, 22, 12, 0, 0, tzinfo=UTC)]
    store_now = [now[0]]
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return handoff_evidence()

    publisher = FakePublisher()
    lifecycle, tracker, store = make_clocked_lifecycle(
        tmp_path,
        next_claim=claim(),
        workspace=workspace,
        attempt_runner=blocking_workflow,
        now=now,
        store_now=store_now,
        publisher=publisher,
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    # 300 seconds already elapsed since acceptance: 60 seconds remain.
    store_now[0] = now[0] - timedelta(seconds=300)
    lifecycle.submit_handoff("req-handoff")
    store_now[0] = now[0]
    assert store.mark_handoff_begun("req-handoff") is True
    release.set()
    worker.join(timeout=30)

    assert publisher.timeouts != []
    assert publisher.timeouts[-1] is not None
    assert abs(publisher.timeouts[-1] - 60) < 5


def test_unserved_handoff_reports_the_ordinary_outcome_as_not_fulfilled(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory)
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return AttemptEvidence(
            decision=CompletionDecision(
                AttemptOutcome.COMPLETE, True, PublicationPath.COMPLETE, ("ready",)
            ),
            check_command="pytest",
            check_exit_code=0,
            review_cycles=1,
            review_findings="all clear",
            details="Implemented.",
        )

    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=claim(), workspace=workspace, attempt_runner=blocking_workflow
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    record = lifecycle.submit_handoff("req-handoff")
    assert record.acknowledgement is CommandAcknowledgement.ACCEPTED
    assert store.intake_state() is IntakeState.STOPPING
    release.set()
    worker.join(timeout=30)

    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "complete" in stored.detail
    assert store.intake_state() is IntakeState.STOPPED
    # The failed handoff is held for operator recovery: the issue stays
    # assigned and the checkpoint stays until retry or release resolves it.
    assert tracker.cleanup == []
    assert AttemptStateStore(tmp_path).read() is not None


def test_served_valid_handoff_completes_after_durable_finalization(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return handoff_evidence()

    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=claim(), workspace=workspace, attempt_runner=blocking_workflow
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    lifecycle.submit_handoff("req-handoff")
    # The model observed the handoff skill before finalization.
    assert store.mark_handoff_begun("req-handoff") is True
    release.set()
    worker.join(timeout=30)

    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.COMPLETED
    assert store.intake_state() is IntakeState.STOPPED
    assert tracker.cleanup == [(ISSUE_NUMBER, "round-finished", "agent-id")]


def test_restart_with_an_invalid_recovered_note_reports_incomplete_not_infrastructure_error(
    tmp_path: Path,
) -> None:
    """A crash replay keeps the ordinary outcome for an invalid handoff note.

    The recovered note cites the wrong reason, so the handoff cannot complete;
    the attempt still publishes its preserved partial work as ``incomplete``
    (not ``infrastructure_error``) with the validation reason attached.
    """

    working_directory = tmp_path / "work"
    working_directory.mkdir()
    write_operator_note(working_directory, reason="bogus_reason")
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    attempt_state.transition(AttemptPhase.SETUP)
    attempt_state.transition(AttemptPhase.MODEL_RUNNING)
    attempt_state.transition(AttemptPhase.PUSHING)

    result = lifecycle.run_once()

    assert result.status is LifecycleStatus.ATTEMPTED
    assert result.outcome is AttemptOutcome.INCOMPLETE
    assert len(lifecycle._publisher.requests) == 1
    decision = lifecycle._publisher.requests[0].decision
    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_path is PublicationPath.PARTIAL
    assert "reason" in decision.reasons[0].lower()


def test_a_handoff_interrupted_by_a_crash_is_not_fulfilled_and_recovery_finalizes(
    tmp_path: Path,
) -> None:
    """``handoff now`` in progress, crash: ``not_fulfilled``, work retained (spec §14).

    The process died after the valid operator note was committed but before
    publication. Recovery still finishes the interrupted attempt's recorded
    effects (publishing the handoff and its partial work), but the handoff
    command was interrupted, so it ends ``not_fulfilled`` instead of being
    completed by the next process.
    """

    working_directory = tmp_path / "work"
    working_directory.mkdir()
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    attempt_state.transition(AttemptPhase.SETUP)
    attempt_state.transition(AttemptPhase.MODEL_RUNNING)
    store.submit_handoff("req-crash", has_active_attempt=True)
    store.mark_handoff_delivering("req-crash")
    store.mark_handoff_begun("req-crash")
    attempt_state.transition(AttemptPhase.PUSHING)

    result = lifecycle.run_once()

    assert result.outcome is AttemptOutcome.HANDOFF
    stored = store.get_command("req-crash")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "process ended" in stored.detail
    assert store.intake_state() is IntakeState.STOPPED
    # Recovery finalized the attempt: the checkpoint is gone, the issue released.
    assert attempt_state.read() is None
    assert tracker.cleanup == [(ISSUE_NUMBER, "round-finished", "agent-id")]


def _retained_note_attempt(root: Path, *, valid: bool):
    """A lifecycle over a PUSHING attempt whose branch holds a handoff note."""

    working_directory = root / "work"
    working_directory.mkdir(parents=True)
    workspace = seeded_workspace(working_directory, note=True, work_subject="Half-finish the parser")
    if valid:
        write_operator_note(working_directory, last_work_commit=work_revision(workspace))
    else:
        write_operator_note(working_directory, reason="bogus_reason")
    lifecycle, _, _ = make_lifecycle(
        root, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    attempt_state = AttemptStateStore(root)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    attempt_state.transition(AttemptPhase.SETUP)
    attempt_state.transition(AttemptPhase.MODEL_RUNNING)
    attempt_state.transition(AttemptPhase.PUSHING)
    checkpoint = attempt_state.read()
    assert checkpoint is not None
    return lifecycle, checkpoint


def test_retry_with_an_invalid_recovered_note_reports_incomplete_not_infrastructure_error(
    tmp_path: Path,
) -> None:
    """Recovery retry replays an invalid note as ordinary incomplete work."""

    lifecycle, checkpoint = _retained_note_attempt(tmp_path, valid=False)

    lifecycle.submit_recovery_retry("req-invalid-note", checkpoint.started_at)

    assert len(lifecycle._publisher.requests) == 1
    decision = lifecycle._publisher.requests[0].decision
    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_path is PublicationPath.PARTIAL
    assert decision.reasons == ("Handoff note is missing a valid `reason` field.",)


@pytest.mark.parametrize("valid", [True, False])
def test_startup_and_retry_validate_a_recovered_note_alike(
    tmp_path: Path, valid: bool
) -> None:
    """Both entries run the same note validation and infer the same decision."""

    startup, _ = _retained_note_attempt(tmp_path / "startup", valid=valid)
    startup.run_once()
    retry, checkpoint = _retained_note_attempt(tmp_path / "retry", valid=valid)
    retry.submit_recovery_retry("req-note", checkpoint.started_at)

    startup_request = startup._publisher.requests[0]
    retry_request = retry._publisher.requests[0]
    for field in ("decision", "details", "note_commit_sha"):
        assert getattr(retry_request, field) == getattr(startup_request, field)
    expected = AttemptOutcome.HANDOFF if valid else AttemptOutcome.INCOMPLETE
    assert startup_request.decision.outcome is expected


def test_hold_ignores_a_handoff_failure_owned_by_an_earlier_attempt(
    tmp_path: Path,
) -> None:
    """A stale `not fulfilled` record never wedges a later attempt.

    Only a failure naming this attempt's ID in its hold reason holds
    finalization; a foreign failure (e.g. settled by the runner before a
    restart) finalizes normally so intake can proceed after resume.
    """

    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    foreign_id = "2026-09-22T00:00:01Z"
    store.submit_handoff("req-old", has_active_attempt=True)
    store.fail_handoff(
        "req-old",
        "Operator handoff req-old is not fulfilled: the attempt finalized"
        " with the ordinary outcome incomplete.",
    )

    assert lifecycle._hold_failed_handoff(
        issue_number=ISSUE_NUMBER,
        attempt_id=foreign_id,
        outcome=AttemptOutcome.INCOMPLETE,
        prepared=None,
    ) is False

    own_id = "2026-09-22T00:00:02Z"
    store.submit_handoff("req-hold", has_active_attempt=True)
    store.fail_handoff(
        "req-hold",
        "Operator handoff req-hold is not fulfilled: model execution never"
        " began the handoff skill; the branch, checkpoint, and working tree"
        f" are retained for recovery of attempt {own_id}.",
    )

    assert lifecycle._hold_failed_handoff(
        issue_number=ISSUE_NUMBER,
        attempt_id=own_id,
        outcome=AttemptOutcome.COMPLETE,
        prepared=None,
    ) is True


def test_orphan_handoff_with_no_checkpoint_fails_and_stops_intake(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    # A live attempt owns the checkpoint at acceptance time; it is gone by
    # the time the loop observes the orphaned handoff.
    lifecycle._attempt_processing = True  # noqa: SLF001 - test seam
    lifecycle.submit_handoff("req-handoff")
    lifecycle._attempt_processing = False  # noqa: SLF001 - test seam
    assert store.intake_state() is IntakeState.STOPPING
    attempt_state.delete()

    result = lifecycle.run_once()

    assert result.status is LifecycleStatus.IDLE
    stored = store.get_command("req-handoff")
    assert stored is not None
    assert stored.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert store.intake_state() is IntakeState.STOPPED


def test_resume_after_a_fulfilled_handoff_permits_intake_without_requeueing(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, tracker, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    attempt_state = AttemptStateStore(tmp_path)
    attempt_state.start(issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}")
    # A live attempt owns the checkpoint at acceptance time; it has
    # finalized by the time resume runs.
    lifecycle._attempt_processing = True  # noqa: SLF001 - test seam
    lifecycle.submit_handoff("req-handoff")
    lifecycle._attempt_processing = False  # noqa: SLF001 - test seam
    store.complete_handoff("req-handoff", "operator handoff fulfilled for issue #24")
    attempt_state.delete()

    record = lifecycle.submit_resume("req-resume")

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert store.intake_state() is IntakeState.RUNNING
    assert lifecycle.run_once().status is LifecycleStatus.IDLE
    assert tracker.claimed == []


def test_status_and_format_include_the_tracked_handoff(tmp_path: Path) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    started = threading.Event()
    release = threading.Event()

    def blocking_workflow(received_claim: Claim, profile: object, prepared: object):
        started.set()
        assert release.wait(timeout=30)
        return handoff_evidence()

    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=claim(), workspace=workspace, attempt_runner=blocking_workflow
    )
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert started.wait(timeout=30)

    lifecycle.submit_handoff("req-handoff")
    try:
        snapshot = lifecycle.control_status()
        assert snapshot["handoff"] is not None
        assert snapshot["handoff"]["request_id"] == "req-handoff"
        assert snapshot["handoff"]["acknowledgement"] == "accepted"
        text = format_status(snapshot)
        assert "req-handoff" in text
    finally:
        release.set()
        worker.join(timeout=30)


# --- store -------------------------------------------------------------------


def test_store_handoff_snapshot_carries_the_original_deadlines(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    store.submit_handoff("req-1", has_active_attempt=True)

    snapshot = store.handoff_snapshot()

    assert snapshot is not None
    assert snapshot["accepted_at"] == "2026-09-22T00:00:00Z" or snapshot["accepted_at"]
    accepted = snapshot["accepted_at"]
    assert snapshot["model_deadline_at"] != accepted
    assert snapshot["publication_deadline_at"] != accepted
    # 240 seconds of model work, then 120 seconds of publication: 360 total.
    from datetime import datetime

    def parse(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    assert (parse(snapshot["model_deadline_at"]) - parse(accepted)).total_seconds() == 240
    assert (parse(snapshot["publication_deadline_at"]) - parse(accepted)).total_seconds() == 360


def test_store_rejects_handoff_without_an_active_attempt(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)

    with pytest.raises(HandoffRejectedError):
        store.submit_handoff("req-1", has_active_attempt=False)

    assert store.intake_state() is IntakeState.RUNNING
    assert store.pending_command_id() is None
    assert store.handoff_snapshot() is None


def test_store_handoff_replaces_the_pending_stop_plan(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    store.submit_stop("req-stop", has_active_attempt=True)

    record = store.submit_handoff("req-handoff", has_active_attempt=True)

    assert record.acknowledgement is CommandAcknowledgement.ACCEPTED
    assert store.pending_command_id() == "req-handoff"
    assert store.get_command("req-stop").acknowledgement is CommandAcknowledgement.SUPERSEDED
    snapshot = store.handoff_snapshot()
    assert snapshot is not None
    assert snapshot["request_id"] == "req-handoff"
    assert snapshot["begun"] is False
    assert snapshot["phase"] == "accepted"


def test_store_second_handoff_after_begun_is_rejected(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    store.submit_handoff("req-1", has_active_attempt=True)
    assert store.mark_handoff_begun("req-1") is True

    with pytest.raises(HandoffRejectedError):
        store.submit_handoff("req-2", has_active_attempt=True)

    assert store.pending_command_id() == "req-1"


def test_store_stop_replaces_a_handoff_only_before_it_begins(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    store.submit_handoff("req-handoff", has_active_attempt=True)

    store.submit_stop("req-stop", has_active_attempt=True)

    assert store.pending_command_id() == "req-stop"

    store2 = ControlStore(tmp_path / "second")
    store2.submit_handoff("req-handoff", has_active_attempt=True)
    assert store2.mark_handoff_begun("req-handoff") is True
    with pytest.raises(HandoffRejectedError):
        store2.submit_handoff("req-other", has_active_attempt=True)


def test_store_complete_and_fail_close_intake(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    store.submit_handoff("req-1", has_active_attempt=True)

    completed = store.complete_handoff("req-1", "note published for issue #24")

    assert completed is not None
    assert completed.acknowledgement is CommandAcknowledgement.COMPLETED
    assert store.intake_state() is IntakeState.STOPPED
    assert store.handoff_snapshot()["phase"] == "completed"

    store = ControlStore(tmp_path / "second")
    store.submit_handoff("req-2", has_active_attempt=True)
    failed = store.fail_handoff("req-2", "model outcome incomplete without a note")

    assert failed is not None
    assert failed.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert store.intake_state() is IntakeState.STOPPED
    assert store.handoff_snapshot()["phase"] == "not_fulfilled"


def test_store_handoff_retry_with_the_identical_payload_is_idempotent(
    tmp_path: Path,
) -> None:
    store = ControlStore(tmp_path)
    first = store.submit_handoff("req-1", has_active_attempt=True)

    second = store.submit_handoff("req-1", has_active_attempt=True)

    assert second.sequence == first.sequence
    assert second.acknowledgement is CommandAcknowledgement.ACCEPTED


def _hold_for_issue(reason: str = "attempt finalization is unresolved") -> RecoveryHold:
    return RecoveryHold(
        issue_number=ISSUE_NUMBER,
        attempt_id="2026-09-22T00:00:00Z",
        branch=f"agent/issue-{ISSUE_NUMBER}",
        phase="model_running",
        reason=reason,
    )


def test_store_rejects_handoff_under_a_recovery_hold(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)

    with pytest.raises(HandoffRejectedError, match="recovery hold"):
        store.submit_handoff(
            "req-1", has_active_attempt=True, recovery_hold=_hold_for_issue()
        )

    with pytest.raises(HandoffRejectedError, match="agentctl recovery"):
        store.submit_handoff(
            "req-2", has_active_attempt=True, recovery_hold=_hold_for_issue()
        )

    assert store.get_command("req-1") is None
    assert store.get_command("req-2") is None
    assert store.intake_state() is IntakeState.RUNNING
    assert store.pending_command_id() is None
    assert store.handoff_snapshot() is None


def test_store_rejects_handoff_while_reconciliation_runs(tmp_path: Path) -> None:
    store = ControlStore(tmp_path)
    hold = RecoveryHold(
        issue_number=None,
        attempt_id=None,
        branch=None,
        phase=None,
        reason="startup reconciliation is still running",
    )

    with pytest.raises(HandoffRejectedError, match="reconciliation"):
        store.submit_handoff(
            "req-1", has_active_attempt=True, recovery_hold=hold
        )

    assert store.get_command("req-1") is None
    assert store.handoff_snapshot() is None


def test_store_handoff_retry_with_identical_payload_wins_over_a_later_hold(
    tmp_path: Path,
) -> None:
    store = ControlStore(tmp_path)
    first = store.submit_handoff("req-1", has_active_attempt=True)

    second = store.submit_handoff(
        "req-1", has_active_attempt=True, recovery_hold=_hold_for_issue()
    )

    assert second.sequence == first.sequence
    assert second.acknowledgement is CommandAcknowledgement.ACCEPTED
    assert store.pending_command_id() == "req-1"


def test_handoff_rejected_while_startup_reconciliation_runs(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    AttemptStateStore(tmp_path).start(
        issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}"
    )
    lifecycle._recovering = True  # noqa: SLF001 - test seam

    with pytest.raises(HandoffRejectedError, match="reconciliation"):
        lifecycle.submit_handoff("req-1")

    assert store.get_command("req-1") is None
    assert store.handoff_snapshot() is None
    assert store.intake_state() is IntakeState.RUNNING
    assert store.pending_command_id() is None


def test_handoff_rejected_while_retained_finalization_is_unresolved(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    AttemptStateStore(tmp_path).start(
        issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}"
    )

    with pytest.raises(HandoffRejectedError, match="recovery hold"):
        lifecycle.submit_handoff("req-1")

    with pytest.raises(HandoffRejectedError, match="agentctl recovery"):
        lifecycle.submit_handoff("req-2")

    assert store.get_command("req-1") is None
    assert store.get_command("req-2") is None
    assert store.handoff_snapshot() is None
    assert store.intake_state() is IntakeState.RUNNING
    assert store.pending_command_id() is None


def test_handoff_rejected_while_a_recovery_command_executes(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    AttemptStateStore(tmp_path).start(
        issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}"
    )
    lifecycle._attempt_processing = True  # noqa: SLF001 - test seam
    lifecycle._recovery_executing = True  # noqa: SLF001 - test seam

    with pytest.raises(HandoffRejectedError, match="recovery hold"):
        lifecycle.submit_handoff("req-1")

    assert store.get_command("req-1") is None
    assert store.handoff_snapshot() is None
    assert store.intake_state() is IntakeState.RUNNING


def test_handoff_with_an_unreadable_checkpoint_is_rejected_cleanly(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    checkpoint_path = tmp_path / "state" / "attempt.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text("{not valid json")

    with pytest.raises(HandoffRejectedError, match="checkpoint"):
        lifecycle.submit_handoff("req-1")

    assert store.get_command("req-1") is None
    assert store.handoff_snapshot() is None
    assert store.intake_state() is IntakeState.RUNNING
    assert lifecycle._startup_hold_detail is not None  # noqa: SLF001 - test seam


def test_handoff_retry_with_identical_payload_survives_a_later_hold(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    AttemptStateStore(tmp_path).start(
        issue_number=ISSUE_NUMBER, branch=f"agent/issue-{ISSUE_NUMBER}"
    )
    lifecycle._attempt_processing = True  # noqa: SLF001 - test seam
    first = lifecycle.submit_handoff("req-handoff")
    assert first.acknowledgement is CommandAcknowledgement.ACCEPTED

    # Finalization later stalls, holding intake: the identical retry still
    # returns the stored acceptance instead of the hold rejection.
    lifecycle._attempt_processing = False  # noqa: SLF001 - test seam
    second = lifecycle.submit_handoff("req-handoff")

    assert second.sequence == first.sequence
    assert second.acknowledgement is CommandAcknowledgement.ACCEPTED
    assert store.pending_command_id() == "req-handoff"


def test_handoff_dirty_tree_without_a_checkpoint_stays_no_active_attempt(
    tmp_path: Path,
) -> None:
    workspace = seeded_workspace(tmp_path / "work")
    lifecycle, _, store = make_lifecycle(
        tmp_path, next_claim=None, workspace=workspace, attempt_runner=lambda c, p, r: None
    )
    workspace.make_dirty("work.txt")

    with pytest.raises(HandoffRejectedError, match="without an active attempt"):
        lifecycle.submit_handoff("req-1")

    assert store.get_command("req-1") is None
    assert store.handoff_snapshot() is None


# --- CLI + socket -------------------------------------------------------------


def test_handoff_now_parses_with_an_optional_request_id() -> None:
    args = build_parser().parse_args(["handoff", "now"])

    assert args.command == "handoff"
    assert args.handoff_command == "now"
    assert args.request_id is None

    args = build_parser().parse_args(
        ["handoff", "now", "--request-id", "req-1"]
    )
    assert args.request_id == "req-1"


class StubControl:
    def __init__(self) -> None:
        self.repository = "octo/example"
        self.submitted: list[str] = []
        self.status_snapshot = {"repository": "octo/example", "handoff": None}

    def submit_handoff(self, request_id: str):
        if not isinstance(request_id, str) or not request_id:
            raise RequestIdError("A request ID is required.")
        self.submitted.append(request_id)
        if request_id == "req-bad":
            raise HandoffRejectedError("handoff now is rejected without an active attempt")
        return SimpleNamespace(
            request_id=request_id,
            sequence=1,
            kind="handoff",
            acknowledgement=SimpleNamespace(value="accepted"),
            detail="handoff requested",
            created_at="2026-09-25T00:00:00Z",
            updated_at="2026-09-25T00:00:00Z",
        )

    def control_status(self, repository=None) -> dict:
        return dict(self.status_snapshot)


def test_handoff_roundtrip_over_the_socket(tmp_path: Path) -> None:
    socket_path = tmp_path / "control.sock"
    server = ControlServer(socket_path, StubControl())
    server.start()
    try:
        reply = run_handoff(socket_path, "req-1")
        assert reply["ok"] is True
        assert reply["request_id"] == "req-1"

        rejected = run_handoff(socket_path, "req-bad")
        assert rejected["ok"] is False
        assert "rejected" in rejected["error"]
    finally:
        server.stop()


def test_unknown_handoff_request_lookup_reports_no_command(tmp_path: Path) -> None:
    socket_path = tmp_path / "control.sock"
    server = ControlServer(socket_path, StubControl())
    server.start()
    try:
        reply = send_request(socket_path, {"op": "handoff"})
        assert reply["ok"] is False
    finally:
        server.stop()


def test_format_status_renders_a_tracked_handoff() -> None:
    text = format_status(
        {
            "repository": "octo/example",
            "intake": "stopping",
            "active_attempt": None,
            "pending_command": None,
            "stop_plan": None,
            "pending_next_issue": None,
            "recovery": None,
            "handoff": {
                "request_id": "req-1",
                "accepted_at": "2026-09-22T00:00:00Z",
                "begun": True,
                "phase": "model_work",
                "acknowledgement": "accepted",
                "detail": "handoff requested",
            },
            "commands": {},
        }
    )

    assert "req-1" in text
    assert "model_work" in text


def test_format_status_renders_the_original_handoff_deadlines() -> None:
    text = format_status(
        {
            "repository": "octo/example",
            "intake": "stopping",
            "active_attempt": None,
            "pending_command": None,
            "stop_plan": None,
            "pending_next_issue": None,
            "recovery": None,
            "handoff": {
                "request_id": "req-1",
                "accepted_at": "2026-09-22T12:00:00Z",
                "begun": True,
                "phase": "model_work",
                "acknowledgement": "accepted",
                "detail": "handoff requested",
                "model_deadline_at": "2026-09-22T12:04:00Z",
                "publication_deadline_at": "2026-09-22T12:06:00Z",
            },
            "commands": {},
        }
    )

    assert "2026-09-22T12:00:00Z" in text
    assert "2026-09-22T12:04:00Z" in text
    assert "2026-09-22T12:06:00Z" in text


def _mark_publishing(state: AttemptStateStore) -> None:
    """Advance the retained checkpoint to publishing, as publication would."""

    order = list(AttemptPhase)
    checkpoint = state.read()
    assert checkpoint is not None
    for phase in order[order.index(checkpoint.phase) + 1 :]:
        state.transition(phase)
