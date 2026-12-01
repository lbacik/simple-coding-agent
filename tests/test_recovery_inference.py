"""Retained-attempt inference owned by recovery (issue #111).

Decision-table tests through the public recovery interface: checkpoint
phase + workspace evidence -> what happened, what may safely be redone.
No lifecycle construction; the lifecycle delegates to these functions.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from simple_coding_agent.attempt_state import AttemptPhase
from simple_coding_agent.completion import AttemptOutcome, PublicationPath
from simple_coding_agent.recovery import (
    ConflictEvidence,
    Evidence,
    HandoffNoteEvidence,
    ReleaseEvidence,
    RetainedEvidence,
    RetryEvidence,
    SharedRecordEvidence,
    dirty_tree_snapshot,
    final_check_interrupted,
    infer_conflict_reason,
    infer_release_outcome,
    infer_retained_attempt,
    infer_retry_decision,
    infer_shared_hold,
    publication_progress,
    retained_snapshot,
    startup_unreadable_snapshot,
)


# Reason texts are pinned literally (not imported from recovery) so any
# rewording fails here: they must stay byte-for-byte stable.
MODEL_INTERRUPTED_WITH_COMMITS = "Model execution was interrupted; preserved committed work."
MODEL_INTERRUPTED_NO_COMMITS = "Model execution was interrupted without commits."
FINAL_CHECK_INTERRUPTED = (
    "Final check was interrupted before completing;"
    " committed work is preserved on the branch."
)
RECOVERED_EVIDENCE = "Recovered previously completed local evidence for publication."
RECOVERED_HANDOFF = "Recovered a previously committed handoff note for publication."
BEFORE_MODEL = "Attempt was interrupted before model execution."

VALID_NOTE = HandoffNoteEvidence(revision="abc123", valid=True, details="the note body")
INVALID_NOTE = HandoffNoteEvidence(
    revision="abc123", valid=False, reason="the validation reason"
)


@pytest.mark.parametrize(
    ("evidence", "outcome", "eligible", "path", "reason", "details", "note_sha", "advance"),
    [
        pytest.param(
            RetryEvidence(phase=AttemptPhase.MODEL_RUNNING, has_commits=True),
            AttemptOutcome.INCOMPLETE, False, PublicationPath.PARTIAL,
            MODEL_INTERRUPTED_WITH_COMMITS, MODEL_INTERRUPTED_WITH_COMMITS, None, True,
            id="model-running-commits",
        ),
        pytest.param(
            RetryEvidence(
                phase=AttemptPhase.MODEL_RUNNING,
                has_commits=True,
                final_check_interrupted=True,
            ),
            AttemptOutcome.INFRASTRUCTURE_ERROR, False, PublicationPath.PARTIAL,
            FINAL_CHECK_INTERRUPTED, FINAL_CHECK_INTERRUPTED, None, False,
            id="model-running-commits-final-check-interrupted",
        ),
        pytest.param(
            RetryEvidence(phase=AttemptPhase.MODEL_RUNNING, has_commits=False),
            AttemptOutcome.INFRASTRUCTURE_ERROR, False, PublicationPath.NONE,
            MODEL_INTERRUPTED_NO_COMMITS, MODEL_INTERRUPTED_NO_COMMITS, None, False,
            id="model-running-no-commits",
        ),
        pytest.param(
            RetryEvidence(
                phase=AttemptPhase.MODEL_RUNNING,
                has_commits=False,
                final_check_interrupted=True,
            ),
            AttemptOutcome.INFRASTRUCTURE_ERROR, False, PublicationPath.NONE,
            MODEL_INTERRUPTED_NO_COMMITS, MODEL_INTERRUPTED_NO_COMMITS, None, False,
            id="model-running-no-commits-ignores-final-check",
        ),
        *(
            pytest.param(
                RetryEvidence(phase=phase, has_commits=True, note=VALID_NOTE),
                AttemptOutcome.HANDOFF, False, PublicationPath.PARTIAL,
                RECOVERED_HANDOFF, "the note body", "abc123", False,
                id=f"{phase.value}-valid-note",
            )
            for phase in (AttemptPhase.PUSHING, AttemptPhase.PUBLISHING)
        ),
        *(
            pytest.param(
                RetryEvidence(phase=phase, has_commits=True, note=INVALID_NOTE),
                AttemptOutcome.INCOMPLETE, False, PublicationPath.PARTIAL,
                "the validation reason", "the validation reason", None, False,
                id=f"{phase.value}-invalid-note",
            )
            for phase in (AttemptPhase.PUSHING, AttemptPhase.PUBLISHING)
        ),
        *(
            pytest.param(
                RetryEvidence(phase=phase, has_commits=has_commits),
                None, True, PublicationPath.COMPLETE,
                RECOVERED_EVIDENCE, RECOVERED_EVIDENCE, None, False,
                id=f"{phase.value}-no-note-commits-{has_commits}",
            )
            for phase in (AttemptPhase.PUSHING, AttemptPhase.PUBLISHING)
            for has_commits in (True, False)
        ),
        *(
            pytest.param(
                RetryEvidence(phase=phase, has_commits=has_commits),
                AttemptOutcome.INFRASTRUCTURE_ERROR, False, PublicationPath.NONE,
                BEFORE_MODEL, BEFORE_MODEL, None, False,
                id=f"{phase.value}-commits-{has_commits}",
            )
            for phase in (AttemptPhase.CLAIMED, AttemptPhase.SETUP)
            for has_commits in (True, False)
        ),
    ],
)
def test_retry_decision_table(
    evidence: RetryEvidence,
    outcome: AttemptOutcome | None,
    eligible: bool,
    path: PublicationPath,
    reason: str,
    details: str,
    note_sha: str | None,
    advance: bool,
) -> None:
    inference = infer_retry_decision(evidence)

    assert inference.decision.outcome is outcome
    assert inference.decision.publication_eligible is eligible
    assert inference.decision.publication_path is path
    assert inference.decision.reasons == (reason,)
    assert inference.details == details
    assert inference.note_sha == note_sha
    assert inference.has_commits is evidence.has_commits
    assert inference.advance_to_pushing is advance


def test_retry_handoff_details_are_the_note_text_verbatim() -> None:
    """An empty note body is published as is, never replaced by the reason."""

    inference = infer_retry_decision(
        RetryEvidence(
            phase=AttemptPhase.PUSHING,
            has_commits=True,
            note=HandoffNoteEvidence(revision="abc123", valid=True, details=""),
        )
    )

    assert inference.details == ""


def test_release_prefers_valid_handoff_note() -> None:
    inference = infer_release_outcome(
        ReleaseEvidence(
            phase=AttemptPhase.PUBLISHING, has_commits=True, note_valid=True
        )
    )

    assert inference.outcome is AttemptOutcome.HANDOFF
    assert "not fulfilled" in inference.reason
    assert "phase publishing" in inference.reason


def test_release_with_commits_is_incomplete() -> None:
    inference = infer_release_outcome(
        ReleaseEvidence(phase=AttemptPhase.PUSHING, has_commits=True)
    )

    assert inference.outcome is AttemptOutcome.INCOMPLETE
    assert "secured the retained work" in inference.reason


def test_release_before_model_execution() -> None:
    inference = infer_release_outcome(
        ReleaseEvidence(phase=AttemptPhase.SETUP, has_commits=False)
    )

    assert inference.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
    assert "before model execution" in inference.reason


def test_release_after_model_without_commits_is_finalization_hold() -> None:
    inference = infer_release_outcome(
        ReleaseEvidence(phase=AttemptPhase.PUBLISHING, has_commits=False)
    )

    assert inference.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
    assert "completion boundary" in inference.reason


def test_conflict_fetch_failure_is_ambiguous() -> None:
    reason = infer_conflict_reason(
        ConflictEvidence(issue_number=24, fetch_error="ValueError: boom")
    )

    assert reason is not None
    assert "ambiguous" in reason
    assert "ValueError: boom" in reason


def test_conflict_missing_issue_holds() -> None:
    reason = infer_conflict_reason(
        ConflictEvidence(issue_number=24, missing=True)
    )

    assert reason == (
        "issue #24 is unavailable on GitHub;"
        " the retry must not replay a side effect it cannot verify."
    )


def test_conflict_with_holders_names_them() -> None:
    reason = infer_conflict_reason(
        ConflictEvidence(
            issue_number=24,
            self_assigned=False,
            holders=("other",),
            foreign_marker="",
        )
    )

    assert reason is not None
    assert "assigned to another assignee: other" in reason


def test_conflict_without_holders_keeps_agent_detail() -> None:
    reason = infer_conflict_reason(
        ConflictEvidence(issue_number=24, self_assigned=False)
    )

    assert reason is not None
    assert "no longer this agent" in reason


def test_no_conflict_when_self_assigned() -> None:
    assert (
        infer_conflict_reason(
            ConflictEvidence(issue_number=24, self_assigned=True)
        )
        is None
    )


def test_final_check_interrupted_table() -> None:
    assert final_check_interrupted(None) is False
    assert final_check_interrupted({}) is False
    assert (
        final_check_interrupted(
            {"final_check_started": True, "final_check_finished": True}
        )
        is False
    )
    assert (
        final_check_interrupted(
            {"final_check_started": True, "final_check_finished": False}
        )
        is True
    )


def test_publication_progress_shape() -> None:
    assert publication_progress(
        "pushing", comment_confirmed=True, pull_request={"number": 1, "url": "u"}
    ) == {
        "phase": "pushing",
        "comment_confirmed": True,
        "pull_request": {"number": 1, "url": "u"},
    }


SNAPSHOT_KEYS = {
    "attempt_id",
    "issue_number",
    "phase",
    "outcome",
    "branch",
    "workspace",
    "workspace_dirty",
    "checkpoint",
    "publication",
    "hold_reason",
    "next_action",
}
NO_PUBLICATION = {"phase": None, "comment_confirmed": None, "pull_request": None}


def _retained(**overrides: object) -> dict:
    params: dict[str, object] = {
        "attempt_id": "attempt-1",
        "issue_number": 24,
        "phase": "pushing",
        "outcome": None,
        "branch": "agent/issue-24",
        "workspace": "/work",
        "workspace_dirty": False,
        "publication": publication_progress(
            "pushing", comment_confirmed=None, pull_request=None
        ),
        "hold_reason": "the hold",
        "recovering": False,
        "finalized": False,
    }
    params.update(overrides)
    return retained_snapshot(**params)


def test_retained_snapshot_shape_and_next_action() -> None:
    snapshot = _retained()

    assert set(snapshot) == SNAPSHOT_KEYS
    assert snapshot["checkpoint"] is True
    assert snapshot["attempt_id"] == "attempt-1"
    assert "attempt-1" in snapshot["hold_reason"]
    assert "the hold" in snapshot["hold_reason"]
    assert "agentctl recovery retry" in snapshot["next_action"]
    assert "agentctl recovery release" in snapshot["next_action"]


@pytest.mark.parametrize("finalized", [False, True])
def test_retained_snapshot_recovering_wins_over_finalized(finalized: bool) -> None:
    snapshot = _retained(recovering=True, finalized=finalized)

    assert snapshot["next_action"].startswith("Wait for startup reconciliation")
    assert "agentctl recovery" not in snapshot["next_action"]


def test_retained_snapshot_finalized_waits_for_checkpoint_removal() -> None:
    snapshot = _retained(outcome="incomplete", finalized=True)

    assert snapshot["outcome"] == "incomplete"
    assert snapshot["next_action"].startswith("The attempt is finalized in the ledger")
    assert "agentctl recovery" not in snapshot["next_action"]


def test_unknown_publication_probe_never_reads_as_progress() -> None:
    """An unknown probe result stays unknown and never finalizes the hold."""

    unknown = publication_progress("publishing", comment_confirmed=None, pull_request=None)
    snapshot = _retained(phase="publishing", publication=unknown)

    assert snapshot["publication"] == {
        "phase": "publishing",
        "comment_confirmed": None,
        "pull_request": None,
    }
    assert snapshot["outcome"] is None
    assert "agentctl recovery retry" in snapshot["next_action"]


@pytest.mark.parametrize("workspace_dirty", [True, False, None])
def test_startup_unreadable_snapshot(workspace_dirty: bool | None) -> None:
    unreadable = startup_unreadable_snapshot(
        workspace="/work", workspace_dirty=workspace_dirty, reason="bad state"
    )

    assert set(unreadable) == SNAPSHOT_KEYS
    assert unreadable["checkpoint"] is False
    assert unreadable["attempt_id"] is None
    assert unreadable["workspace_dirty"] is workspace_dirty
    assert unreadable["publication"] == NO_PUBLICATION
    assert unreadable["hold_reason"] == "bad state"
    assert "unreadable state file" in unreadable["next_action"]


def test_dirty_tree_snapshot() -> None:
    dirty = dirty_tree_snapshot(workspace="/work", reason="dirty")

    assert set(dirty) == SNAPSHOT_KEYS
    assert dirty["checkpoint"] is False
    assert dirty["workspace_dirty"] is True
    assert dirty["publication"] == NO_PUBLICATION
    assert dirty["hold_reason"] == "dirty"
    assert "unexplained changes" in dirty["next_action"]


A1 = "2026-09-20T13:00:00Z"
A2 = "2026-09-20T14:00:00Z"
SHARED_REPO = "octo/example"
SHARED_BASE = SharedRecordEvidence(
    issue_number=24,
    attempt_id=A1,
    repository=SHARED_REPO,
    outcome=AttemptOutcome.HANDOFF,
)


def _shared_evidence(**overrides: object) -> SharedRecordEvidence:
    return replace(SHARED_BASE, **overrides)


def test_shared_hold_missing_record_proceeds() -> None:
    assert infer_shared_hold(_shared_evidence(record_missing=True)) is None


def test_shared_hold_fetch_error_is_ambiguous() -> None:
    hold = infer_shared_hold(_shared_evidence(fetch_error="boom"))
    assert hold is not None
    assert "ambiguous" in hold


def test_shared_hold_unreadable_record_retains() -> None:
    hold = infer_shared_hold(_shared_evidence(record_unreadable=True))
    assert hold is not None
    assert "unreadable" in hold


def test_shared_hold_record_without_attempt_id_is_unreadable() -> None:
    hold = infer_shared_hold(
        _shared_evidence(record_issue_number=24, record_repository=SHARED_REPO)
    )
    assert hold is not None
    assert "unreadable" in hold


def test_shared_hold_wrong_issue_or_repo_retains() -> None:
    hold = infer_shared_hold(
        _shared_evidence(record_issue_number=25, record_repository=SHARED_REPO,
                         record_attempt_id=A1)
    )
    assert hold is not None
    assert "different issue or repository" in hold

    hold = infer_shared_hold(
        _shared_evidence(record_issue_number=24, record_repository="other/repo",
                         record_attempt_id=A1)
    )
    assert hold is not None
    assert "different issue or repository" in hold


def test_shared_hold_newer_attempt_owns_record() -> None:
    hold = infer_shared_hold(
        _shared_evidence(record_issue_number=24, record_repository=SHARED_REPO,
                         record_attempt_id=A2)
    )
    assert hold is not None
    assert "newer attempt" in hold


def test_shared_hold_same_attempt_non_handoff_retains() -> None:
    hold = infer_shared_hold(
        _shared_evidence(outcome=AttemptOutcome.INCOMPLETE,
                         record_issue_number=24, record_repository=SHARED_REPO,
                         record_attempt_id=A1)
    )
    assert hold is not None
    assert "must not change it" in hold


def test_shared_hold_same_attempt_handoff_proceeds() -> None:
    assert (
        infer_shared_hold(
            _shared_evidence(record_issue_number=24, record_repository=SHARED_REPO,
                             record_attempt_id=A1)
        )
        is None
    )


def test_shared_hold_older_record_proceeds() -> None:
    assert (
        infer_shared_hold(
            _shared_evidence(attempt_id=A2, record_issue_number=24,
                             record_repository=SHARED_REPO, record_attempt_id=A1)
        )
        is None
    )


def _retained_base(**overrides: object) -> RetainedEvidence:
    params: dict[str, object] = {
        "phase": AttemptPhase.MODEL_RUNNING,
        "commits": Evidence.present(True),
        "final_check": Evidence.not_requested(),
        "note": Evidence.not_requested(),
        "recorded": Evidence.absent(),
        "conflict": Evidence.not_requested(),
        "shared": Evidence.not_requested(),
        "is_conflict_attempt": False,
    }
    params.update(overrides)
    return RetainedEvidence(**params)  # type: ignore[arg-type]


def test_retained_matches_retry_and_release_tables_without_recorded() -> None:
    evidence = _retained_base(
        phase=AttemptPhase.MODEL_RUNNING,
        commits=Evidence.present(True),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is None
    assert decision.retry.decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.retry.decision.reasons == (MODEL_INTERRUPTED_WITH_COMMITS,)
    assert decision.retry.advance_to_pushing is True
    assert decision.release.outcome is AttemptOutcome.INCOMPLETE
    assert "secured the retained work" in decision.release.reason


def test_retained_recorded_incomplete_steers_retry_and_release() -> None:
    evidence = _retained_base(
        phase=AttemptPhase.PUBLISHING,
        commits=Evidence.present(False),
        recorded=Evidence.present((AttemptOutcome.INCOMPLETE, "tests failed")),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is None
    assert decision.retry.decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.retry.details == "tests failed"
    assert decision.release.outcome is AttemptOutcome.INCOMPLETE
    assert "Publication recorded the verdict incomplete" in decision.release.reason
    assert "tests failed" in decision.release.reason


def test_retained_recorded_handoff_without_note_holds() -> None:
    evidence = _retained_base(
        phase=AttemptPhase.MODEL_RUNNING,
        commits=Evidence.present(False),
        recorded=Evidence.present((AttemptOutcome.HANDOFF, None)),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "recorded verdict handoff" in decision.hold
    assert decision.release.outcome is AttemptOutcome.HANDOFF
    assert "Publication recorded the verdict handoff" in decision.release.reason


def test_retained_recorded_complete_without_publishing_holds() -> None:
    evidence = _retained_base(
        phase=AttemptPhase.MODEL_RUNNING,
        commits=Evidence.present(False),
        recorded=Evidence.present((AttemptOutcome.COMPLETE, None)),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "recorded verdict complete" in decision.hold
    assert decision.release.outcome is AttemptOutcome.COMPLETE
    assert "Publication recorded the verdict complete" in decision.release.reason


def test_retained_conflict_probe_holds_retry_but_release_stays_best_effort() -> None:
    evidence = _retained_base(
        conflict=Evidence.present(
            ConflictEvidence(issue_number=24, fetch_error="ValueError: boom")
        ),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "ambiguous" in decision.hold
    # Release ignores the retry-only guard and still infers from the branch.
    assert decision.release.outcome is AttemptOutcome.INCOMPLETE


def test_retained_shared_newer_record_holds() -> None:
    shared = SharedRecordEvidence(
        issue_number=24,
        attempt_id=A1,
        repository=SHARED_REPO,
        outcome=AttemptOutcome.HANDOFF,
        record_issue_number=24,
        record_repository=SHARED_REPO,
        record_attempt_id=A2,
    )
    evidence = _retained_base(
        phase=AttemptPhase.PUSHING,
        commits=Evidence.present(True),
        shared=Evidence.present(shared),
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "newer attempt" in decision.hold


def test_retained_unreadable_commits_hold_retry_but_release_best_effort() -> None:
    evidence = _retained_base(commits=Evidence.unreadable("OSError: down"))
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "missing or invalid" in decision.hold
    assert decision.retry.has_commits is False
    # Release treats the unreadable read as absent and still infers.
    assert decision.release.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR


def test_retained_not_requested_before_model_matches_absent() -> None:
    requested = _retained_base(
        phase=AttemptPhase.CLAIMED,
        commits=Evidence.present(False),
    )
    skipped = _retained_base(
        phase=AttemptPhase.CLAIMED,
        commits=Evidence.not_requested(),
    )
    for evidence in (requested, skipped):
        decision = infer_retained_attempt(evidence)
        assert decision.hold is None
        assert decision.retry.decision.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
        assert decision.retry.decision.reasons == (BEFORE_MODEL,)
        assert decision.release.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR


def test_retained_conflict_attempt_with_recorded_non_infra_holds() -> None:
    evidence = _retained_base(
        phase=AttemptPhase.MODEL_RUNNING,
        commits=Evidence.present(True),
        recorded=Evidence.present((AttemptOutcome.INCOMPLETE, "tests failed")),
        is_conflict_attempt=True,
    )
    decision = infer_retained_attempt(evidence)

    assert decision.hold is not None
    assert "conflict attempt" in decision.hold
    assert "recorded verdict incomplete" in decision.hold
