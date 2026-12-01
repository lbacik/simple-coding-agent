"""Operator recovery: retry and release retained attempts (issue #84)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from simple_coding_agent.attempt_state import (
    AttemptPhase,
    AttemptStateError,
    AttemptStateStore,
)
from simple_coding_agent.completion import AttemptOutcome
from simple_coding_agent.control import CommandAcknowledgement, ControlStore
from simple_coding_agent.finalization import AttemptCompletionStore
from simple_coding_agent.github_tracker import Assignment, Claim, TrackerIssue
from simple_coding_agent.lifecycle import AgentLifecycle, LifecycleStatus
from simple_coding_agent.observability import AttemptArchive
from simple_coding_agent.recovery import (
    RecoveryAttemptNotFoundError,
    RecoveryRejectedError,
    parse_attempt_id,
    parse_saved_at,
    release_comment_body,
)
from tests.fakes import FakePublisher, FakeTracker, InMemoryWorkspace


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _issue(number: int, assignees: tuple[str, ...] = ()) -> TrackerIssue:
    return TrackerIssue(
        id=f"issue-{number}",
        number=number,
        title="Implement recovery",
        body="Recover retained work.",
        created_at=datetime(2026, 9, 20, tzinfo=UTC),
        state="OPEN",
        labels=frozenset({"ready-for-agent"}),
        assignee_logins=assignees,
        blocked_by=0,
        author_login="reporter",
    )


def _claim(number: int) -> Claim:
    return Claim(_issue(number), Assignment(f"issue-{number}", "agent-id"))


def _default_tracker() -> FakeTracker:
    # Self-assigned so the retry conflict probe passes on success paths;
    # the conflicting-human-changes test covers the unassigned case.
    return FakeTracker(issues={24: _issue(24, assignees=("agent",))})


def make_lifecycle(
    tmp_path: Path,
    *,
    tracker=None,
    workspace=None,
    publisher=None,
    store=None,
    attempt_state=None,
    **extra,
):
    tracker = tracker or _default_tracker()
    workspace = workspace or InMemoryWorkspace(tmp_path / "workspace", issue_number=24)
    publisher = publisher or FakePublisher()
    store = store or ControlStore(tmp_path)
    lifecycle = AgentLifecycle(
        tracker=tracker,
        attempt_state=attempt_state or AttemptStateStore(tmp_path),
        workspace=workspace,
        profile_loader=lambda _: type("Profile", (), {"base_branch": "main"})(),
        publisher=publisher,
        attempt_runner=lambda c, p, pr: None,
        control_store=store,
        completion_store=AttemptCompletionStore(tmp_path),
        sleeper=lambda seconds: None,
        repository="owner/repo",
        **extra,
    )
    return lifecycle, tracker, workspace, publisher, store


def start_checkpoint(tmp_path: Path, phase: AttemptPhase = AttemptPhase.CLAIMED):
    state = AttemptStateStore(tmp_path)
    state.start(issue_number=24, branch="agent/issue-24")
    order = (AttemptPhase.SETUP, AttemptPhase.MODEL_RUNNING, AttemptPhase.PUSHING, AttemptPhase.PUBLISHING)
    for next_phase in order:
        current = state.read()
        assert current is not None
        if current.phase is phase:
            break
        state.transition(next_phase)
    return state.read()


# ---------------------------------------------------------------------------
# acceptance: restart reports recovering and blocks intake
# ---------------------------------------------------------------------------


def test_status_reports_recovery_hold_with_attempt_identity_and_next_action(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, _ = make_lifecycle(tmp_path)

    snapshot = lifecycle.control_status("owner/repo")

    recovery = snapshot["recovery"]
    assert recovery is not None
    assert recovery["attempt_id"] == checkpoint.started_at
    assert recovery["issue_number"] == 24
    assert recovery["phase"] == checkpoint.phase.value
    assert recovery["branch"] == "agent/issue-24"
    assert recovery["workspace"]
    assert recovery["checkpoint"] is True
    assert "issue #24" in recovery["hold_reason"]
    assert checkpoint.started_at in recovery["hold_reason"]
    assert "recovery retry" in recovery["next_action"]
    assert "recovery release" in recovery["next_action"]
    assert recovery["publication"]["phase"] == checkpoint.phase.value


def test_status_reports_recovering_during_startup_reconciliation(tmp_path: Path) -> None:
    start_checkpoint(tmp_path)
    lifecycle, tracker, _, _, _ = make_lifecycle(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original = tracker.recover_claim

    def blocking_recover(issue_number: int):
        entered.set()
        assert release.wait(timeout=30)
        return original(issue_number)

    tracker.recover_claim = blocking_recover  # type: ignore[method-assign]
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert entered.wait(timeout=30)
    try:
        snapshot = lifecycle.control_status("owner/repo")
    finally:
        release.set()
        worker.join(timeout=30)

    assert snapshot["recovering"] is True
    assert snapshot["intake"] == "recovering"
    assert snapshot["recovery"] is not None
    assert snapshot["recovery"]["attempt_id"] is not None


def test_reconcile_startup_runs_once_without_reaching_a_claim_boundary(
    tmp_path: Path,
) -> None:
    start_checkpoint(tmp_path)
    lifecycle, tracker, _, _, _ = make_lifecycle(tmp_path)
    tracker.next_claim = _claim(99)
    recovered: list[int] = []
    original = tracker.recover_claim

    def recording_recover(issue_number: int):
        recovered.append(issue_number)
        return original(issue_number)

    tracker.recover_claim = recording_recover  # type: ignore[method-assign]

    lifecycle.reconcile_startup()

    assert recovered == [24]
    assert tracker.claimed == []  # reconciliation alone never claims new work

    # The first engine cycle does not reconcile a second time.
    assert lifecycle.reconcile_startup() is None
    lifecycle.run_once()
    assert recovered == [24]


def test_retained_checkpoint_blocks_new_claims_until_recovery(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, _, _, _ = make_lifecycle(tmp_path)
    tracker.next_claim = _claim(99)
    # Simulate an already-reconciled hold: startup reconciliation ran, the
    # retained checkpoint survived, and intake must sleep instead of
    # claiming new work (which would collide with the checkpoint).
    lifecycle._startup_reconciled = True

    result = lifecycle.run_once()

    assert result.status is LifecycleStatus.IDLE
    assert result.outcome is None
    assert tracker.claimed == []
    assert AttemptStateStore(tmp_path).read() is not None

    # After the operator clears the hold, intake resumes on the next cycle.
    lifecycle.submit_recovery_retry("req-retry", checkpoint.started_at)
    lifecycle.run_once()
    assert tracker.claimed == [99]


def test_resume_stays_rejected_while_a_recovery_command_runs(tmp_path: Path) -> None:
    from simple_coding_agent.control import ResumeBlockedError

    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUSHING)
    assert checkpoint is not None
    entered = threading.Event()
    proceed = threading.Event()
    outcomes: list[object] = []

    class BlockingPublisher(FakePublisher):
        def publish(self, request: object):
            self.requests.append(request)
            entered.set()
            assert proceed.wait(timeout=30)
            return type(
                "Published",
                (),
                {
                    "outcome": AttemptOutcome.INFRASTRUCTURE_ERROR,
                    "branch_url": None,
                    "comment_posted": True,
                },
            )()

    lifecycle, _, _, _, store = make_lifecycle(tmp_path, publisher=BlockingPublisher())

    def run_retry() -> None:
        try:
            outcomes.append(lifecycle.submit_recovery_retry("req-retry", checkpoint.started_at))
        except Exception as error:  # pragma: no cover - surfaced below
            outcomes.append(error)

    worker = threading.Thread(target=run_retry)
    worker.start()
    assert entered.wait(timeout=30)
    try:
        # The retained checkpoint is owned by the running recovery command:
        # resume must stay rejected instead of slipping through the gap.
        with pytest.raises(ResumeBlockedError, match=checkpoint.started_at):
            lifecycle.submit_resume("req-resume-race")
    finally:
        proceed.set()
        worker.join(timeout=30)
    assert store.get_command("req-resume-race") is None
    assert len(outcomes) == 1 and not isinstance(outcomes[0], Exception)
    assert outcomes[0].acknowledgement is CommandAcknowledgement.COMPLETED


def test_resume_cannot_bypass_the_recovery_hold(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, store = make_lifecycle(tmp_path)

    from simple_coding_agent.control import ResumeBlockedError

    with pytest.raises(ResumeBlockedError, match=checkpoint.started_at):
        lifecycle.submit_resume("req-resume")

    assert store.get_command("req-resume") is None


# ---------------------------------------------------------------------------
# acceptance: retry checks evidence; ambiguity/conflict/failure keeps the hold
# ---------------------------------------------------------------------------


def test_retry_clears_the_hold_and_finalizes_once(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUSHING)
    assert checkpoint is not None
    lifecycle, tracker, _, publisher, store = make_lifecycle(tmp_path)

    record = lifecycle.submit_recovery_retry("req-retry", checkpoint.started_at)

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert AttemptStateStore(tmp_path).read() is None
    assert AttemptCompletionStore(tmp_path).is_finalized(checkpoint.started_at)
    assert tracker.cleanup != []
    assert publisher.requests != []
    # idempotent retry with the same ID returns the terminal record.
    retry = lifecycle.submit_recovery_retry("req-retry", checkpoint.started_at)
    assert retry.sequence == record.sequence
    assert retry.acknowledgement is CommandAcknowledgement.COMPLETED
    assert len(AttemptCompletionStore(tmp_path).read_all()) == 1


def _empty_lifecycle(root: Path) -> AgentLifecycle:
    """A lifecycle with no retained attempt and an empty completion ledger."""

    return AgentLifecycle(
        tracker=_default_tracker(),
        attempt_state=AttemptStateStore(root),
        workspace=InMemoryWorkspace(root / "workspace", issue_number=24),
        profile_loader=lambda _: type("Profile", (), {"base_branch": "main"})(),
        publisher=FakePublisher(),
        control_store=ControlStore(root),
        completion_store=AttemptCompletionStore(root),
        sleeper=lambda seconds: None,
    )


def _leftover_finalized_checkpoint(tmp_path: Path):
    """A checkpoint whose ID is already in the ledger.

    Simulates a crash between finalization and checkpoint removal.
    """

    leftover = AttemptStateStore(tmp_path).start(issue_number=24, branch="agent/issue-24")
    AttemptCompletionStore(tmp_path).record(
        attempt_id=leftover.started_at,
        issue_number=24,
        branch="agent/issue-24",
        outcome=AttemptOutcome.INFRASTRUCTURE_ERROR,
    )
    return leftover


def test_recovery_answers_not_found_for_ids_no_attempt_ever_had(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, store = make_lifecycle(tmp_path)

    # An ID that differs from the retained attempt and is in no ledger.
    with pytest.raises(RecoveryAttemptNotFoundError, match="does not match"):
        lifecycle.submit_recovery_retry("req-bad", "mismatched-id")
    with pytest.raises(RecoveryAttemptNotFoundError, match="does not match"):
        lifecycle.submit_recovery_release("req-bad-release", "mismatched-id", "s3://b/w")
    # No retained attempt at all.
    empty_root = tmp_path.parent / "empty"
    empty = _empty_lifecycle(empty_root)
    with pytest.raises(RecoveryAttemptNotFoundError, match="unknown attempt"):
        empty.submit_recovery_retry("req-unknown", "no-such-attempt")
    with pytest.raises(RecoveryAttemptNotFoundError, match="unknown attempt"):
        empty.submit_recovery_release("req-unknown-release", "no-such-attempt", "s3://b/w")

    # Nothing is stored, so every request ID stays reusable.
    assert store.get_command("req-bad") is None
    assert store.get_command("req-bad-release") is None
    empty_store = ControlStore(empty_root)
    assert empty_store.get_command("req-unknown") is None
    assert empty_store.get_command("req-unknown-release") is None
    assert AttemptStateStore(tmp_path).read() == checkpoint


def test_retry_on_a_finalized_attempt_completes_without_changing_anything(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUSHING)
    assert checkpoint is not None
    lifecycle, tracker, _, publisher, store = make_lifecycle(tmp_path)
    lifecycle.submit_recovery_retry("req-finalize", checkpoint.started_at)
    ledger = AttemptCompletionStore(tmp_path)
    recorded = ledger.read_all()
    assert list(recorded) == [checkpoint.started_at]
    cleanup = list(tracker.cleanup)
    requests = list(publisher.requests)
    comments = {number: list(rows) for number, rows in tracker.comments.items()}
    intake = store.intake_state()

    record = lifecycle.submit_recovery_retry("req-noop", checkpoint.started_at)

    assert record.kind == "recovery_retry"
    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "nothing remained to retry" in record.detail
    stored = store.get_command_with_payload("req-noop")
    assert stored is not None
    assert stored[1] == {"attempt_id": checkpoint.started_at}
    # The recorded outcome and every side effect stay as they were.
    assert ledger.read_all() == recorded
    assert tracker.cleanup == cleanup
    assert publisher.requests == requests
    assert tracker.comments == comments
    assert store.intake_state() is intake
    assert AttemptStateStore(tmp_path).read() is None

    replay = lifecycle.submit_recovery_retry("req-noop", checkpoint.started_at)

    assert replay.sequence == record.sequence
    assert replay.acknowledgement is CommandAcknowledgement.COMPLETED
    assert replay.detail == record.detail
    assert ledger.read_all() == recorded


def test_retry_on_a_finalized_attempt_completes_beside_another_retained_attempt(
    tmp_path: Path,
) -> None:
    lifecycle, _, _, _, store = make_lifecycle(tmp_path)
    AttemptCompletionStore(tmp_path).record(
        attempt_id="finished-earlier",
        issue_number=23,
        branch="agent/issue-23",
        outcome=AttemptOutcome.COMPLETE,
    )
    retained = start_checkpoint(tmp_path)

    record = lifecycle.submit_recovery_retry("req-earlier", "finished-earlier")

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert AttemptStateStore(tmp_path).read() == retained
    assert store.get_command("req-earlier") is not None


def test_retry_on_a_leftover_finalized_checkpoint_completes_as_a_no_op(
    tmp_path: Path,
) -> None:
    lifecycle, tracker, _, publisher, store = make_lifecycle(tmp_path)
    leftover = _leftover_finalized_checkpoint(tmp_path)

    record = lifecycle.submit_recovery_retry("req-again", leftover.started_at)

    # Finalized: completed as a no-op, never re-executed.
    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "nothing remained to retry" in record.detail
    # The leftover checkpoint is untouched and the detail says it still holds.
    assert "leftover checkpoint still holds intake" in record.detail
    assert AttemptStateStore(tmp_path).read() == leftover
    assert publisher.requests == []
    assert tracker.cleanup == []
    assert len(AttemptCompletionStore(tmp_path).read_all()) == 1
    assert store.get_command("req-again") is not None


def test_retry_resolves_an_accepted_record_whose_attempt_finalized_meanwhile(
    tmp_path: Path,
) -> None:
    lifecycle, tracker, _, publisher, store = make_lifecycle(tmp_path)
    AttemptCompletionStore(tmp_path).record(
        attempt_id="finished-meanwhile",
        issue_number=24,
        branch="agent/issue-24",
        outcome=AttemptOutcome.COMPLETE,
    )
    # A previous process accepted the retry and stopped before finishing it.
    accepted = store.submit_recovery_retry("req-accepted", "finished-meanwhile")
    assert accepted.acknowledgement is CommandAcknowledgement.ACCEPTED

    record = lifecycle.submit_recovery_retry("req-accepted", "finished-meanwhile")

    assert record.sequence == accepted.sequence
    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "nothing remained to retry" in record.detail
    assert "leftover checkpoint" not in record.detail
    assert publisher.requests == []
    assert tracker.cleanup == []


def test_release_of_a_finalized_attempt_stays_rejected(tmp_path: Path) -> None:
    lifecycle, tracker, _, _, store = make_lifecycle(tmp_path)
    leftover = _leftover_finalized_checkpoint(tmp_path)

    with pytest.raises(RecoveryRejectedError, match="already finalized") as leftover_error:
        lifecycle.submit_recovery_release("req-rel", leftover.started_at, "s3://b/w")
    assert not isinstance(leftover_error.value, RecoveryAttemptNotFoundError)

    # The same holds once no checkpoint remains for the finalized attempt.
    AttemptStateStore(tmp_path).delete()
    with pytest.raises(RecoveryRejectedError, match="already finalized") as gone_error:
        lifecycle.submit_recovery_release("req-rel-gone", leftover.started_at, "s3://b/w")
    assert not isinstance(gone_error.value, RecoveryAttemptNotFoundError)

    assert store.get_command("req-rel") is None
    assert store.get_command("req-rel-gone") is None
    assert tracker.comments == {}


def test_retry_rejected_while_reconciliation_is_running(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, _, _, store = make_lifecycle(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original = tracker.recover_claim

    def blocking_recover(issue_number: int):
        entered.set()
        assert release.wait(timeout=30)
        return original(issue_number)

    tracker.recover_claim = blocking_recover  # type: ignore[method-assign]
    worker = threading.Thread(target=lifecycle.run_once)
    worker.start()
    assert entered.wait(timeout=30)
    try:
        with pytest.raises(RecoveryRejectedError, match="still running|concurrently"):
            lifecycle.submit_recovery_retry("req-race", checkpoint.started_at)
    finally:
        release.set()
        worker.join(timeout=30)
    assert store.get_command("req-race") is None


def test_retry_keeps_the_hold_on_ambiguous_remote_state(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUSHING)
    assert checkpoint is not None

    class AmbiguousPublisher(FakePublisher):
        def publish(self, request: object):
            self.requests.append(request)
            return type(
                "Published", (), {"outcome": AttemptOutcome.INFRASTRUCTURE_ERROR, "branch_url": None, "comment_posted": False}
            )()

    lifecycle, _, _, _, store = make_lifecycle(tmp_path, publisher=AmbiguousPublisher())

    record = lifecycle.submit_recovery_retry("req-amb", checkpoint.started_at)

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "unconfirmed" in record.detail
    assert AttemptStateStore(tmp_path).read() is not None
    assert AttemptCompletionStore(tmp_path).read_all() == {}


def test_retry_keeps_the_hold_on_conflicting_human_changes(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None

    class ConflictingTracker(FakeTracker):
        def __init__(self) -> None:
            super().__init__(issues={24: _issue(24, assignees=("agent",))})

        def fetch_issue(self, number: int):
            return _issue(number, assignees=("human",))

        def is_self_assigned(self, found: TrackerIssue) -> bool:
            return False

    lifecycle, _, _, publisher, _ = make_lifecycle(tmp_path, tracker=ConflictingTracker())

    record = lifecycle.submit_recovery_retry("req-conflict", checkpoint.started_at)

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "conflicting" in record.detail
    assert publisher.requests == []
    assert AttemptStateStore(tmp_path).read() is not None


def test_retry_never_invokes_the_model_or_renews_state(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.MODEL_RUNNING)
    assert checkpoint is not None
    calls: list[object] = []

    def attempt_runner(claim: Claim, profile: object, prepared: object):
        calls.append(claim)
        raise AssertionError("retry must never invoke the model")

    lifecycle, _, _, publisher, _ = make_lifecycle(tmp_path)
    lifecycle.set_attempt_runner(attempt_runner)

    record = lifecycle.submit_recovery_retry("req-nomodel", checkpoint.started_at)

    assert calls == []
    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert publisher.requests != []


# ---------------------------------------------------------------------------
# acceptance: release records saved work, confirms comment, never claims handoff
# ---------------------------------------------------------------------------


def test_release_confirms_comment_before_labels_and_records_saved_at(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUBLISHING)
    assert checkpoint is not None
    events: list[str] = []

    class OrderedTracker(FakeTracker):
        def release_attempt(self, issue_number: int, label: str, assignee_id: str) -> None:
            events.append("release")
            super().release_attempt(issue_number, label, assignee_id)

    class CommentVerifyingTransport:
        def __init__(self) -> None:
            self.present = False
            self.bodies: list[str] = []

        def find_attempt_comment(self, repository: str, issue_number: int, marker: str) -> bool:
            events.append("find")
            assert checkpoint.started_at in marker
            return self.present

        def add_comment(self, repository: str, issue_number: int, body: str) -> None:
            events.append("comment")
            assert checkpoint.started_at in body
            assert "/tmp/secured-work" in body
            self.bodies.append(body)
            self.present = True

    transport = CommentVerifyingTransport()

    class GithubPublisher(FakePublisher):
        _repository = "owner/repo"

        def __init__(self) -> None:
            super().__init__()
            self._github = transport

        def publish(self, request: object):  # pragma: no cover - release bypasses publish
            raise AssertionError("release must use the comment transport, not publish")

    tracker = OrderedTracker(issues={24: _issue(24, assignees=("agent",))})
    lifecycle, _, _, _, store = make_lifecycle(
        tmp_path, tracker=tracker, publisher=GithubPublisher()
    )

    record = lifecycle.submit_recovery_release(
        "req-release", checkpoint.started_at, "/tmp/secured-work"
    )

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "/tmp/secured-work" in record.detail
    assert AttemptOutcome.INFRASTRUCTURE_ERROR.value in record.detail or "released" in record.detail
    assert events.index("comment") < events.index("release")
    assert tracker.cleanup == [(24, "ready-for-agent", "agent-id")]
    assert AttemptStateStore(tmp_path).read() is None
    assert AttemptCompletionStore(tmp_path).is_finalized(checkpoint.started_at)
    # The saved-work reference remains visible in the command record.
    stored = store.get_command("req-release")
    assert stored is not None
    assert "/tmp/secured-work" in stored.detail


def test_release_never_claims_a_successful_handoff(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUBLISHING)
    assert checkpoint is not None
    bodies: list[str] = []

    class Transport:
        def __init__(self) -> None:
            self.present = False

        def find_attempt_comment(self, repository: str, issue_number: int, marker: str) -> bool:
            assert checkpoint.started_at in marker
            return self.present

        def add_comment(self, repository: str, issue_number: int, body: str) -> None:
            bodies.append(body)
            self.present = True

    class GithubPublisher(FakePublisher):
        _repository = "owner/repo"

        def __init__(self) -> None:
            super().__init__()
            self._github = Transport()

        def publish(self, request: object):  # pragma: no cover
            raise AssertionError("release must not publish a handoff")

    class HandoffTracker(FakeTracker):
        def release_handoff(self, issue_number: int, assignee_id: str) -> None:
            raise AssertionError("release must never take the handoff label path")

    lifecycle, tracker, _, _, _ = make_lifecycle(
        tmp_path,
        tracker=HandoffTracker(issues={24: _issue(24, assignees=("agent",))}),
        publisher=GithubPublisher(),
    )

    record = lifecycle.submit_recovery_release("req-rel", checkpoint.started_at, "s3://bucket/work")

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert bodies, "a release comment must be posted"
    first_line = bodies[0].splitlines()[0]
    assert "handoff" not in first_line.lower() or "infrastructure_error" in first_line
    assert "not published as a success" in bodies[0]
    assert "does not" in bodies[0] or "not fulfilled" in bodies[0].lower() or "never" in bodies[0].lower()
    assert tracker.cleanup == [(24, "ready-for-agent", "agent-id")]
    assert "round-finished" not in str(tracker.cleanup)


def test_release_keeps_the_hold_when_the_comment_cannot_be_confirmed(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None

    class FailingTransport:
        def find_attempt_comment(self, repository: str, issue_number: int, marker: str) -> bool:
            return False

        def add_comment(self, repository: str, issue_number: int, body: str) -> None:
            raise OSError("GitHub unavailable")

    class GithubPublisher(FakePublisher):
        _repository = "owner/repo"

        def __init__(self) -> None:
            super().__init__()
            self._github = FailingTransport()

        def publish(self, request: object):  # pragma: no cover
            raise AssertionError("release uses the comment transport")

    lifecycle, tracker, _, _, _ = make_lifecycle(tmp_path, publisher=GithubPublisher())

    record = lifecycle.submit_recovery_release("req-fail", checkpoint.started_at, "/tmp/work")

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert tracker.cleanup == []
    assert AttemptStateStore(tmp_path).read() is not None
    assert AttemptCompletionStore(tmp_path).read_all() == {}


def test_release_rejects_invalid_saved_at_without_a_control_change(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, store = make_lifecycle(tmp_path)

    with pytest.raises(RecoveryRejectedError, match="saved-at"):
        lifecycle.submit_recovery_release("req-bad", checkpoint.started_at, "  ")

    assert store.get_command("req-bad") is None
    assert AttemptStateStore(tmp_path).read() is not None


def test_release_does_not_requeue_the_issue(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, _, _, _ = make_lifecycle(tmp_path)

    lifecycle.submit_recovery_release("req-rel", checkpoint.started_at, "/tmp/work")

    assert tracker.claimed == []


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def test_parse_attempt_id_and_saved_at_validation() -> None:
    assert parse_attempt_id("  attempt-1 ") == "attempt-1"
    with pytest.raises(RecoveryRejectedError):
        parse_attempt_id("  ")
    with pytest.raises(RecoveryRejectedError):
        parse_attempt_id("")
    assert parse_saved_at("/tmp/work") == "/tmp/work"
    with pytest.raises(RecoveryRejectedError):
        parse_saved_at("  ")


# ---------------------------------------------------------------------------
# socket + CLI
# ---------------------------------------------------------------------------


def test_recovery_commands_travel_over_the_live_socket(tmp_path: Path) -> None:
    from simple_coding_agent.control_server import ControlServer

    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUSHING)
    assert checkpoint is not None
    lifecycle, _, _, _, _ = make_lifecycle(tmp_path)
    socket_path = tmp_path / "run" / "control.sock"
    server = ControlServer(socket_path, lifecycle)
    server.start()
    try:
        from simple_coding_agent.agentctl import run_recovery_retry, run_status

        reply = run_recovery_retry(socket_path, "req-sock", checkpoint.started_at)
        assert reply["ok"] is True
        assert reply["acknowledgement"] == "completed"

        status = run_status(socket_path)
        assert status["recovery"] is None
    finally:
        server.stop()


def test_agentctl_recovery_cli_parses_retry_and_release(tmp_path: Path, capsys) -> None:
    from simple_coding_agent import agentctl
    from simple_coding_agent.control_server import ControlServer

    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, _ = make_lifecycle(tmp_path)
    socket_path = tmp_path / "run" / "control.sock"
    server = ControlServer(socket_path, lifecycle)
    server.start()
    try:
        code = agentctl.main(
            ["--socket", str(socket_path), "recovery", "retry", checkpoint.started_at]
        )
        assert code == 0
        assert "completed" in capsys.readouterr().out
    finally:
        server.stop()


def test_status_format_shows_recovery_hold(tmp_path: Path) -> None:
    from simple_coding_agent import agentctl

    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, _, _, _ = make_lifecycle(tmp_path)

    rendered = agentctl.format_status(lifecycle.control_status("owner/repo"))

    assert f"attempt {checkpoint.started_at}" in rendered
    assert "hold_reason" in rendered
    assert "next_action" in rendered
    assert "agentctl recovery retry" in rendered


# ---------------------------------------------------------------------------
# acceptance: release comments carry the attempt and requeue-source markers
# ---------------------------------------------------------------------------


def release_body(**overrides: object) -> str:
    fields: dict[str, object] = {
        "issue_number": 24,
        "attempt_id": "2026-09-20T13:00:00Z",
        "actual_outcome": "incomplete",
        "failure_reason": "The operator secured the retained work.",
        "saved_at": "/tmp/secured",
        "branch": "agent/issue-24",
    }
    fields.update(overrides)
    return release_comment_body(**fields)  # type: ignore[arg-type]


def test_release_comment_records_a_human_requeue_source_by_default() -> None:
    body = release_body()

    assert "<!-- agent-attempt: 2026-09-20T13:00:00Z -->" in body
    assert "<!-- requeue-source: human -->" in body
    assert "<!-- requeue-source: automatic -->" not in body


def test_release_comment_records_an_automatic_requeue_source_when_requested() -> None:
    body = release_body(requeue_source="automatic")

    assert "<!-- agent-attempt: 2026-09-20T13:00:00Z -->" in body
    assert "<!-- requeue-source: automatic -->" in body
    assert "<!-- requeue-source: human -->" not in body


# ---------------------------------------------------------------------------
# stale-head notice marker: one comment per state, transparent to budgets
# ---------------------------------------------------------------------------


def _stale_notice() -> str:
    from simple_coding_agent.recovery import pr_head_stale_notice_body

    return pr_head_stale_notice_body(
        repository="octo/example",
        branch="agent/issue-7",
        pr_number=42,
        head_sha="abc123",
        branch_tip="def456",
    )


def test_stale_marker_round_trip() -> None:
    from simple_coding_agent.recovery import (
        is_pr_head_stale_notice,
        parse_pr_head_stale,
        pr_head_stale_marker,
    )

    marker = pr_head_stale_marker(42, "abc123", "def456")

    assert marker == "<!-- pr-head-stale: pr=42 head=abc123 tip=def456 -->"
    assert parse_pr_head_stale(f"prose\n\n{marker}") == {
        "pr": "42",
        "head": "abc123",
        "tip": "def456",
    }
    assert is_pr_head_stale_notice(f"prose\n\n{marker}") is True
    assert is_pr_head_stale_notice("ordinary comment") is False


def test_stale_marker_rejects_invalid_values() -> None:
    from simple_coding_agent.recovery import pr_head_stale_marker

    with pytest.raises(ValueError):
        pr_head_stale_marker(42, "abc 123", "def456")
    with pytest.raises(ValueError):
        pr_head_stale_marker(42, "abc123", "")
    with pytest.raises(ValueError):
        pr_head_stale_marker(0, "abc123", "def456")


def test_stale_notice_names_both_shas_links_the_pr_and_gives_guidance() -> None:
    body = _stale_notice()

    assert "## Pull request head out of sync" in body
    assert "`abc123`" in body and "`def456`" in body
    assert "[#42](https://github.com/octo/example/pull/42)" in body
    assert "`agent/issue-7`" in body
    assert "Do not close and reopen" in body
    assert "422" in body
    assert "replacement pull request" in body
    assert "same `agent/issue-7` branch" in body


def test_stale_notice_is_transparent_to_the_conflict_streak() -> None:
    from simple_coding_agent.recovery import (
        conflict_attempt_marker,
        count_conflict_failures,
    )

    failure = (
        "## Conflict Attempt Result: rebase_conflict\n\n"
        "<!-- agent-attempt: 2026-10-11T10:00:00Z -->\n"
        f"{conflict_attempt_marker('rebase_conflict')}"
    )

    assert count_conflict_failures([failure, _stale_notice(), failure]) == 2
    assert count_conflict_failures([_stale_notice(), failure]) == 1


def test_stale_notice_is_transparent_to_the_continuation_count() -> None:
    from simple_coding_agent.recovery import (
        count_automatic_continuations,
        requeue_source_marker,
    )

    automatic = (
        "## Agent Attempt Result: handoff\n\nHalf done.\n\n"
        "<!-- agent-attempt: 2026-10-11T10:00:00Z -->\n"
        f"{requeue_source_marker('automatic')}"
    )

    assert count_automatic_continuations([automatic, _stale_notice(), automatic]) == 2


# ---------------------------------------------------------------------------
# acceptance: a lost claim with a dirty attempt workspace keeps the attempt
# ---------------------------------------------------------------------------


def _make_lost_claim_lifecycle(tmp_path: Path, *, issues):
    """Wire a Worker lifecycle whose retained claim is lost, capturing events."""

    from simple_coding_agent.lifecycle import AgentLifecycle

    events: list[tuple[str, str, str]] = []
    tracker = FakeTracker(issues=issues, worker_id="worker-a")
    workspace = InMemoryWorkspace(tmp_path / "workspace", issue_number=24)
    lifecycle = AgentLifecycle(
        tracker=tracker,
        attempt_state=AttemptStateStore(tmp_path),
        workspace=workspace,
        profile_loader=lambda _: type("Profile", (), {"base_branch": "main"})(),
        publisher=FakePublisher(),
        attempt_runner=lambda claim, profile, prepared: None,
        control_store=ControlStore(tmp_path),
        completion_store=AttemptCompletionStore(tmp_path),
        sleeper=lambda seconds: None,
        repository="owner/repo",
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            (event, level, detail)
        ),
        attempt_archive_factory=lambda issue_number, started_at: (
            __import__(
                "simple_coding_agent.observability", fromlist=["AttemptArchive"]
            ).AttemptArchive(tmp_path, issue_number=issue_number, started_at=started_at)
        ),
    )
    return lifecycle, tracker, workspace, events


def _seed_unsealed_archive(tmp_path: Path, checkpoint):
    from simple_coding_agent.observability import AttemptArchive

    archive = AttemptArchive(
        tmp_path, issue_number=checkpoint.issue_number, started_at=checkpoint.started_at
    )
    archive.write_attempt(
        {
            "started_at": checkpoint.started_at,
            "issue_number": checkpoint.issue_number,
            "issue_title": "Implement recovery",
            "outcome": "infrastructure_error",
        }
    )
    return archive


def _lost_claim_events(events):
    return [(event, level) for event, level, _ in events]


def test_release_lost_claim_with_untracked_work_stays_not_fulfilled(tmp_path: Path) -> None:
    from simple_coding_agent.attempt_history import read_sealing_record

    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )
    archive = _seed_unsealed_archive(tmp_path, checkpoint)
    dirty_path = workspace.make_dirty("docs/adr/0031-follow-up.md")
    branch_before = workspace.current_branch

    record = lifecycle.submit_recovery_release(
        "req-dirty", checkpoint.started_at, "s3://bucket/work"
    )

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "no longer claimed" in record.detail
    assert "docs/adr/0031-follow-up.md" in record.detail
    assert "hold remains" in record.detail
    assert "no work was discarded" in record.detail
    assert AttemptStateStore(tmp_path).read() is not None
    assert tracker.removed_labels == []
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]
    assert read_sealing_record(archive.directory) is None
    assert workspace.current_branch == branch_before
    assert dirty_path.exists()
    assert "docs/adr/0031-follow-up.md" in workspace.dirty_paths()


def test_release_lost_claim_with_a_tracked_modification_stays_not_fulfilled(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )
    workspace.make_dirty("src/main.py")

    record = lifecycle.submit_recovery_release(
        "req-dirty-tracked", checkpoint.started_at, "s3://bucket/work"
    )

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "no longer claimed" in record.detail
    assert "src/main.py" in record.detail
    assert "hold remains" in record.detail
    assert AttemptStateStore(tmp_path).read() is not None
    assert tracker.removed_labels == []
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]


def test_release_lost_claim_with_a_clean_workspace_still_completes(tmp_path: Path) -> None:
    from dataclasses import replace

    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    owned = replace(
        _issue(24),
        labels=frozenset({"ready-for-agent", "claimed-by:worker-a"}),
    )
    lifecycle, tracker, _, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: owned}
    )

    record = lifecycle.submit_recovery_release(
        "req-clean", checkpoint.started_at, "s3://bucket/work"
    )

    assert record.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "the hold is cleared" in record.detail
    assert AttemptStateStore(tmp_path).read() is None
    assert ("issue-24", "claimed-by:worker-a") in tracker.removed_labels
    assert ("claim_lost", "WARNING") in _lost_claim_events(events)


def test_release_lost_claim_completes_after_the_tree_is_cleaned(tmp_path: Path) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, _ = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )
    workspace.make_dirty("docs/adr/0031-follow-up.md")

    first = lifecycle.submit_recovery_release(
        "req-dirty-first", checkpoint.started_at, "s3://bucket/work"
    )
    assert first.acknowledgement is CommandAcknowledgement.NOT_FULFILLED

    workspace.dirty.clear()

    second = lifecycle.submit_recovery_release(
        "req-clean-second", checkpoint.started_at, "s3://bucket/work"
    )
    assert second.acknowledgement is CommandAcknowledgement.COMPLETED
    assert "the hold is cleared" in second.detail
    assert AttemptStateStore(tmp_path).read() is None


def test_release_missing_issue_with_a_dirty_workspace_stays_unavailable(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={}
    )
    workspace.make_dirty("docs/adr/0031-follow-up.md")

    record = lifecycle.submit_recovery_release(
        "req-gone", checkpoint.started_at, "s3://bucket/work"
    )

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "unavailable for recovery" in record.detail
    assert AttemptStateStore(tmp_path).read() is not None
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]


def test_release_lost_claim_with_an_unreadable_workspace_fails_closed(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )

    def _unreadable():
        raise OSError("working tree unreadable")

    workspace.is_clean = _unreadable  # type: ignore[method-assign]
    workspace.dirty_paths = _unreadable  # type: ignore[method-assign]

    record = lifecycle.submit_recovery_release(
        "req-unreadable", checkpoint.started_at, "s3://bucket/work"
    )

    assert record.acknowledgement is CommandAcknowledgement.NOT_FULFILLED
    assert "no longer claimed" in record.detail
    assert "hold remains" in record.detail
    assert AttemptStateStore(tmp_path).read() is not None
    assert tracker.removed_labels == []
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]


def test_startup_reconciliation_with_lost_claim_and_dirty_workspace_retains_attempt(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )
    workspace.make_dirty("docs/adr/0031-follow-up.md")

    lifecycle.run_once()

    assert AttemptStateStore(tmp_path).read() is not None
    assert tracker.removed_labels == []
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]
    dirty_warnings = [
        detail for event, level, detail in events
        if event == "lost_claim_workspace_dirty" and level == "WARNING"
    ]
    assert len(dirty_warnings) == 1
    assert checkpoint.started_at in dirty_warnings[0]
    assert "no longer claimed" in dirty_warnings[0]
    assert "docs/adr/0031-follow-up.md" in dirty_warnings[0]
    held = [
        detail for event, level, detail in events
        if event == "intake_held_for_recovery"
    ]
    assert held, "the next poll must hold on the retained attempt"
    assert "working_tree_dirty" not in [event for event, _ in _lost_claim_events(events)]
    lifecycle.run_once()
    assert "working_tree_dirty" not in [event for event, _ in _lost_claim_events(events)]
    still_held = [
        detail for event, level, detail in events
        if event == "intake_held_for_recovery"
    ]
    assert len(still_held) >= 2, "intake must keep holding on the retained attempt"
    snapshot = lifecycle.control_status("owner/repo")
    assert snapshot["recovery"] is not None
    assert snapshot["recovery"]["attempt_id"] == checkpoint.started_at
    assert snapshot["recovery"]["issue_number"] == 24
    assert checkpoint.started_at in snapshot["recovery"]["hold_reason"]
    assert "docs/adr/0031-follow-up.md" in snapshot["recovery"]["hold_reason"]


def test_startup_reconciliation_with_lost_claim_and_unreadable_workspace_retains_attempt(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, tracker, workspace, events = _make_lost_claim_lifecycle(
        tmp_path, issues={24: _issue(24)}
    )

    def _unreadable():
        raise OSError("working tree unreadable")

    workspace.is_clean = _unreadable  # type: ignore[method-assign]
    workspace.dirty_paths = _unreadable  # type: ignore[method-assign]

    lifecycle.run_once()

    assert AttemptStateStore(tmp_path).read() is not None
    assert tracker.removed_labels == []
    assert "claim_lost" not in [event for event, _ in _lost_claim_events(events)]
    assert any(
        event == "lost_claim_workspace_dirty" and level == "WARNING"
        for event, level, _ in events
    )


def test_startup_reconciliation_with_a_missing_issue_stays_fatal_despite_dirt(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path)
    assert checkpoint is not None
    lifecycle, _, workspace, _ = _make_lost_claim_lifecycle(tmp_path, issues={})
    workspace.make_dirty("docs/adr/0031-follow-up.md")

    with pytest.raises(RuntimeError, match="unavailable for recovery"):
        lifecycle.run_once()

    assert AttemptStateStore(tmp_path).read() is not None


# ---------------------------------------------------------------------------
# issue #111: startup reconciliation and recovery retry infer alike
# ---------------------------------------------------------------------------


class _RecordingPublisher(FakePublisher):
    """Records the event count and checkpoint phase seen at publication."""

    def __init__(self, root: Path, events: list[str]) -> None:
        super().__init__()
        self._root = root
        self._events = events
        self.seen: list[tuple[int, AttemptPhase | None]] = []
        self.archive_reads_before: list[int] = []

    def publish(self, request: object):
        current = AttemptStateStore(self._root).read()
        self.seen.append((len(self._events), current.phase if current else None))
        self.archive_reads_before.append(len(_CountingArchive.reads))
        return super().publish(request)


class _CountingArchive(AttemptArchive):
    reads: list[str] = []

    def read_attempt(self) -> dict[str, object]:
        _CountingArchive.reads.append(self.started_at)
        return super().read_attempt()


class _CountingWorkspace(InMemoryWorkspace):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.commit_reads = 0

    def commits_added(self, prepared):
        self.commit_reads += 1
        return super().commits_added(prepared)


class _FailingAdvanceState(AttemptStateStore):
    """An attempt state whose advance to PUSHING fails after seeding."""

    def transition(self, phase: AttemptPhase):
        if phase is AttemptPhase.PUSHING:
            raise AttemptStateError("injected transition failure")
        return super().transition(phase)


def _inference_lifecycle(root: Path, *, commits: int, attempt_state=None):
    """A lifecycle over a retained attempt in ``root``, recording effects."""

    root.mkdir()
    events: list[str] = []
    workspace = _CountingWorkspace(root / "workspace", issue_number=24)
    for index in range(commits):
        workspace.model_commit(f"work {index}")
    publisher = _RecordingPublisher(root, events)
    lifecycle, _, _, _, _ = make_lifecycle(
        root,
        workspace=workspace,
        publisher=publisher,
        attempt_state=attempt_state,
        event_log=lambda event, detail="", level="INFO", issue_number=None: events.append(
            event
        ),
        attempt_archive_factory=lambda issue_number, started_at: _CountingArchive(
            root, issue_number=issue_number, started_at=started_at
        ),
    )
    return lifecycle, publisher, events, workspace


def _retain(root: Path, phase: AttemptPhase, *, final_check_started: bool = False):
    checkpoint = start_checkpoint(root, phase)
    assert checkpoint is not None
    if final_check_started:
        AttemptArchive(root, issue_number=24, started_at=checkpoint.started_at).write_attempt(
            {"final_check_started": "2026-09-24T08:15:00Z"}
        )
    return checkpoint


def _infer_via(entry: str, root: Path, phase: AttemptPhase, *, commits: int,
               final_check_started: bool = False, attempt_state=None):
    """Run startup reconciliation or ``recovery retry`` on one retained attempt."""

    lifecycle, publisher, events, workspace = _inference_lifecycle(
        root, commits=commits, attempt_state=attempt_state
    )
    checkpoint = _retain(root, phase, final_check_started=final_check_started)
    if entry == "startup":
        lifecycle.run_once()
    else:
        lifecycle.submit_recovery_retry(f"req-{entry}", checkpoint.started_at)
    return publisher, events, workspace


@pytest.mark.parametrize(
    ("phase", "commits", "final_check_started"),
    [
        (AttemptPhase.MODEL_RUNNING, 1, True),
        (AttemptPhase.MODEL_RUNNING, 1, False),
        (AttemptPhase.MODEL_RUNNING, 0, False),
        (AttemptPhase.MODEL_RUNNING, 0, True),
        (AttemptPhase.PUSHING, 1, False),
        (AttemptPhase.PUBLISHING, 0, False),
        (AttemptPhase.CLAIMED, 0, False),
        (AttemptPhase.SETUP, 0, False),
    ],
)
def test_startup_and_retry_publish_the_same_inferred_request(
    tmp_path: Path, phase: AttemptPhase, commits: int, final_check_started: bool
) -> None:
    startup, _, _ = _infer_via(
        "startup", tmp_path / "startup", phase,
        commits=commits, final_check_started=final_check_started,
    )
    retry, _, _ = _infer_via(
        "retry", tmp_path / "retry", phase,
        commits=commits, final_check_started=final_check_started,
    )

    assert startup.requests, "startup published nothing"
    assert retry.requests, "retry published nothing"
    for field in ("decision", "details", "note_commit_sha"):
        assert getattr(retry.requests[0], field) == getattr(startup.requests[0], field)


def test_only_startup_reports_an_interrupted_final_check(tmp_path: Path) -> None:
    """The shared inference emits nothing; the event stays a startup effect."""

    startup, startup_events, _ = _infer_via(
        "startup", tmp_path / "startup", AttemptPhase.MODEL_RUNNING,
        commits=1, final_check_started=True,
    )
    _, retry_events, _ = _infer_via(
        "retry", tmp_path / "retry", AttemptPhase.MODEL_RUNNING,
        commits=1, final_check_started=True,
    )

    assert "final_check_interrupted" in startup_events
    # Reported before publication, never after it.
    published_after = startup.seen[0][0]
    assert startup_events.index("final_check_interrupted") < published_after
    assert "final_check_interrupted" not in retry_events
    # An interrupted final check never advances the checkpoint to pushing.
    assert "attempt_phase_transitioned" not in startup_events
    assert "attempt_phase_transitioned" not in retry_events


@pytest.mark.parametrize("entry", ["startup", "retry"])
def test_preserved_model_commits_advance_the_checkpoint_before_publication(
    tmp_path: Path, entry: str
) -> None:
    publisher, events, _ = _infer_via(
        entry, tmp_path / entry, AttemptPhase.MODEL_RUNNING, commits=1
    )

    published_after, phase_at_publication = publisher.seen[0]
    assert events.index("attempt_phase_transitioned") < published_after
    assert phase_at_publication is AttemptPhase.PUSHING


def test_a_failed_advance_to_pushing_fails_the_startup_replay(tmp_path: Path) -> None:
    """Startup does not swallow the failed advance: the replay ends as an error."""

    publisher, events, _ = _infer_via(
        "startup", tmp_path / "startup", AttemptPhase.MODEL_RUNNING, commits=1,
        attempt_state=_FailingAdvanceState(tmp_path / "startup"),
    )

    assert "attempt_exception" in events
    assert "attempt_phase_transitioned" not in events
    assert publisher.outcomes == [AttemptOutcome.INFRASTRUCTURE_ERROR]


def test_a_failed_advance_to_pushing_does_not_stop_retry(tmp_path: Path) -> None:
    publisher, events, _ = _infer_via(
        "retry", tmp_path / "retry", AttemptPhase.MODEL_RUNNING, commits=1,
        attempt_state=_FailingAdvanceState(tmp_path / "retry"),
    )

    assert publisher.requests[0].decision.outcome is AttemptOutcome.INCOMPLETE
    assert publisher.seen[0][1] is AttemptPhase.MODEL_RUNNING
    assert "attempt_exception" not in events
    assert "attempt_phase_transitioned" not in events


@pytest.mark.parametrize("phase", [AttemptPhase.CLAIMED, AttemptPhase.SETUP])
def test_only_retry_reads_commits_before_model_execution(
    tmp_path: Path, phase: AttemptPhase
) -> None:
    _, _, startup_workspace = _infer_via(
        "startup", tmp_path / "startup", phase, commits=1
    )
    _, _, retry_workspace = _infer_via("retry", tmp_path / "retry", phase, commits=1)

    assert startup_workspace.commit_reads == 0
    assert retry_workspace.commit_reads >= 1


@pytest.mark.parametrize("entry", ["startup", "retry"])
def test_inference_reads_the_archive_only_when_commits_exist(
    tmp_path: Path, entry: str
) -> None:
    _CountingArchive.reads = []
    publisher, _, _ = _infer_via(entry, tmp_path / entry, AttemptPhase.MODEL_RUNNING, commits=0)

    # Finalization reads the archive later; inference happens before publication.
    assert publisher.archive_reads_before == [0]


class _UnknownProbeGitHub:
    def find_attempt_comment(self, repository: str, issue_number: int, marker: str) -> bool:
        raise RuntimeError("probe unavailable")

    def find_pull_request(self, repository: str, branch: str):
        raise RuntimeError("probe unavailable")


def test_an_unknown_publication_probe_never_finalizes_or_releases_the_hold(
    tmp_path: Path,
) -> None:
    checkpoint = start_checkpoint(tmp_path, AttemptPhase.PUBLISHING)
    assert checkpoint is not None
    publisher = FakePublisher()
    publisher._github = _UnknownProbeGitHub()  # type: ignore[attr-defined]
    lifecycle, _, _, _, _ = make_lifecycle(tmp_path, publisher=publisher)

    recovery = lifecycle.control_status("owner/repo")["recovery"]

    assert recovery["publication"] == {
        "phase": "publishing",
        "comment_confirmed": None,
        "pull_request": None,
    }
    assert recovery["outcome"] is None
    assert "recovery retry" in recovery["next_action"]
    assert publisher.requests == []
    assert AttemptStateStore(tmp_path).read() == checkpoint
    assert AttemptCompletionStore(tmp_path).read_all() == {}


def _release_outcome_via(root: Path, phase: AttemptPhase, *, commits: int,
                         final_check_started: bool = False):
    """Run ``recovery release`` on one retained attempt and return its outcome."""

    lifecycle, _, _, _ = _inference_lifecycle(root, commits=commits)
    checkpoint = _retain(root, phase, final_check_started=final_check_started)
    record = lifecycle.submit_recovery_release(
        f"req-release-{root.name}", checkpoint.started_at, "s3://bucket/work"
    )
    assert record.acknowledgement is CommandAcknowledgement.COMPLETED, record.detail
    stored = AttemptCompletionStore(root).read_all()[checkpoint.started_at]
    return stored.outcome


@pytest.mark.parametrize(
    ("phase", "commits", "final_check_started"),
    [
        (AttemptPhase.MODEL_RUNNING, 1, False),
        (AttemptPhase.MODEL_RUNNING, 0, False),
        (AttemptPhase.CLAIMED, 0, False),
        (AttemptPhase.SETUP, 0, False),
        (AttemptPhase.PUSHING, 1, False),
        (AttemptPhase.PUBLISHING, 0, False),
    ],
)
def test_startup_retry_and_release_share_the_same_retained_evidence(
    tmp_path: Path, phase: AttemptPhase, commits: int, final_check_started: bool
) -> None:
    """Caller parity including release: same evidence, same inference.

    Startup and retry publish the same request; release records the same
    outcome except for its intended differences (it never claims a
    successful handoff/completion and it stays best-effort when the final
    check was interrupted).
    """

    startup, _, _ = _infer_via(
        "startup", tmp_path / "startup", phase,
        commits=commits, final_check_started=final_check_started,
    )
    retry, _, _ = _infer_via(
        "retry", tmp_path / "retry", phase,
        commits=commits, final_check_started=final_check_started,
    )
    release_outcome = _release_outcome_via(
        tmp_path / "release", phase,
        commits=commits, final_check_started=final_check_started,
    )

    assert startup.requests, "startup published nothing"
    assert retry.requests, "retry published nothing"
    for field in ("decision", "details", "note_commit_sha"):
        assert getattr(retry.requests[0], field) == getattr(startup.requests[0], field)

    retry_outcome = retry.requests[0].decision.outcome
    retry_eligible = retry.requests[0].decision.publication_eligible
    if retry_outcome is None and retry_eligible:
        # Intended difference: release never reports an unpublished branch
        # as a success; it secures the work as incomplete/infra instead.
        assert release_outcome in (
            AttemptOutcome.INCOMPLETE,
            AttemptOutcome.INFRASTRUCTURE_ERROR,
        )
    elif final_check_started:
        # Intended difference: retry blames the interrupted final check
        # while release stays best-effort and secures the work as incomplete.
        assert retry_outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
        assert release_outcome is AttemptOutcome.INCOMPLETE
    else:
        assert release_outcome is retry_outcome

