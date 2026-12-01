from __future__ import annotations

from pathlib import Path

import pytest

from simple_coding_agent.command_runner import CommandExecution, CommandResult, CommandStatus
from simple_coding_agent.completion import (
    AttemptOutcome,
    CompletionEvaluator,
    PublicationPath,
    ReviewEvidence,
    ReviewFinding,
    VerificationRunner,
    VerificationOrderError,
    is_resolved_finding_summary,
    parse_review_findings,
)
from simple_coding_agent.config import ProfileError, RepositoryProfile
from simple_coding_agent.model_execution import ModelExecutionStatus


def command_result(status: CommandStatus = CommandStatus.SUCCEEDED) -> CommandResult:
    exit_code = 0 if status is CommandStatus.SUCCEEDED else 1
    return CommandResult(status, (CommandExecution("check", exit_code, "", "", False),), 0.1)


def test_verification_runs_setup_then_an_uncached_baseline_then_final_check(tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []

    class Runner:
        def run(self, commands, **kwargs):
            calls.append(commands)
            return command_result()

    profile = RepositoryProfile(("setup",), ("check",), "main", 30, 20, {})
    verifier = VerificationRunner(Runner())

    preparation = verifier.prepare(profile, tmp_path)
    with pytest.raises(VerificationOrderError, match="requires completed model review"):
        verifier.final_check(profile, tmp_path)
    verifier.mark_review_complete(
        model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1,
        review=ReviewEvidence((), 0),
    )
    final_check = verifier.final_check(profile, tmp_path)

    assert preparation.setup.succeeded
    assert preparation.baseline.succeeded
    assert final_check.succeeded
    assert calls == [("setup",), ("check",), ("check",)]


def test_setup_failure_is_an_infrastructure_error_and_skips_baseline(tmp_path: Path) -> None:
    class Runner:
        def run(self, commands, **kwargs):
            return command_result(CommandStatus.FAILED)

    profile = RepositoryProfile(("setup",), ("check",), "main", 30, 20, {})
    preparation = VerificationRunner(Runner()).prepare(profile, tmp_path)

    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=preparation.setup,
        baseline=preparation.baseline,
        model_status=None,
        commit_count=0,
        acceptance_criteria_satisfied=False,
        review=ReviewEvidence((), 0),
        final_check=None,
    )
    assert preparation.baseline is None
    assert decision.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR


def test_new_preparation_discards_the_previous_attempts_review_gate(tmp_path: Path) -> None:
    class Runner:
        def run(self, commands, **kwargs):
            return command_result()

    profile = RepositoryProfile(("setup",), ("check",), "main", 30, 20, {})
    verifier = VerificationRunner(Runner())
    verifier.prepare(profile, tmp_path)
    verifier.mark_review_complete(
        model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1,
        review=ReviewEvidence((), 0),
    )
    verifier.prepare(profile, tmp_path)

    with pytest.raises(VerificationOrderError, match="requires completed model review"):
        verifier.final_check(profile, tmp_path)


def test_profile_error_is_structured_as_an_infrastructure_error() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=None,
        baseline=None,
        model_status=None,
        commit_count=0,
        acceptance_criteria_satisfied=False,
        review=ReviewEvidence((), 0),
        final_check=None,
        profile_error=ProfileError("Repository profile could not be read"),
    )

    assert decision.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
    assert decision.reasons == ("Repository profile could not be loaded.",)


def test_baseline_failure_is_incomplete_before_model_execution() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(CommandStatus.FAILED), model_status=None,
        commit_count=0, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )
    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_eligible is False


def test_baseline_failure_on_continuation_allows_successful_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    common = dict(
        setup=command_result(),
        baseline=command_result(CommandStatus.FAILED),
        model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1,
        acceptance_criteria_satisfied=True,
        review=ReviewEvidence((), 0),
        final_check=command_result(CommandStatus.SUCCEEDED),
        continuation=True,
    )
    eligible = evaluator.evaluate(**common)
    complete = evaluator.evaluate(**common, push_succeeded=True, pr_exists=True)
    assert eligible.outcome is None
    assert eligible.publication_eligible is True
    assert complete.outcome is AttemptOutcome.COMPLETE


def test_verification_allows_baseline_failure_on_continuation(tmp_path: Path) -> None:
    class Runner:
        def __init__(self) -> None:
            self.calls = []

        def run(self, commands, **kwargs):
            self.calls.append(commands)
            if len(self.calls) == 2:  # baseline check
                return command_result(CommandStatus.FAILED)
            return command_result(CommandStatus.SUCCEEDED)

    profile = RepositoryProfile(("setup",), ("check",), "main", 30, 20, {})
    runner = Runner()
    verifier = VerificationRunner(runner)

    preparation = verifier.prepare(profile, tmp_path, continuation=True)
    assert preparation.setup.succeeded
    assert not preparation.baseline.succeeded

    verifier.mark_review_complete(
        model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1,
        review=ReviewEvidence((), 0),
    )
    final_check = verifier.final_check(profile, tmp_path)
    assert final_check.succeeded


def test_zero_commit_successful_skill_run_is_no_changes() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(), model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=0, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )
    assert decision.outcome is AttemptOutcome.NO_CHANGES


def test_expired_operator_handoff_with_committed_progress_is_incomplete() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(),
        model_status=ModelExecutionStatus.OPERATOR_HANDOFF_EXPIRED,
        commit_count=1, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.PARTIAL
    assert "deadline" in decision.reasons[0]


def test_expired_operator_handoff_without_preserved_work_downgrades_to_no_changes() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(),
        model_status=ModelExecutionStatus.OPERATOR_HANDOFF_EXPIRED,
        commit_count=0, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )

    assert decision.outcome is AttemptOutcome.NO_CHANGES
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.NONE


def test_handoff_request_with_committed_progress_is_a_handoff_eligible_for_partial_publication() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(),
        model_status=ModelExecutionStatus.HANDOFF_REQUESTED,
        commit_count=1, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )

    assert decision.outcome is AttemptOutcome.HANDOFF
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.PARTIAL


def test_handoff_request_without_preserved_work_downgrades_to_no_changes() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(),
        model_status=ModelExecutionStatus.HANDOFF_REQUESTED,
        commit_count=0, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0), final_check=None,
    )

    assert decision.outcome is AttemptOutcome.NO_CHANGES
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.NONE


def test_local_success_is_only_eligible_until_push_and_pr_are_observed() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    arguments = dict(
        setup=command_result(), baseline=command_result(), model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1, acceptance_criteria_satisfied=True, review=ReviewEvidence((), 2), final_check=command_result(),
    )

    eligible = evaluator.evaluate(**arguments)
    complete = evaluator.evaluate(**arguments, push_succeeded=True, pr_exists=True)

    assert eligible.outcome is None
    assert eligible.publication_eligible is True
    assert complete.outcome is AttemptOutcome.COMPLETE


def test_unsatisfied_acceptance_criteria_block_publication_eligibility() -> None:
    decision = CompletionEvaluator({"must-fix"}).evaluate(
        setup=command_result(), baseline=command_result(), model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1, acceptance_criteria_satisfied=False, review=ReviewEvidence((), 0),
        final_check=command_result(),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.PARTIAL


def test_review_threshold_and_model_limit_block_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    common = dict(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
    )

    review_blocked = evaluator.evaluate(
        **common, model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence((ReviewFinding("must-fix", "Fix this"),), 3),
    )
    limited = evaluator.evaluate(
        **common, model_status=ModelExecutionStatus.MODEL_LIMIT_REACHED,
        review=ReviewEvidence((), 0),
    )

    assert review_blocked.outcome is AttemptOutcome.INCOMPLETE
    assert limited.outcome is AttemptOutcome.INCOMPLETE


def test_model_and_publication_infrastructure_errors_are_not_reported_complete() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    common = dict(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0), final_check=command_result(),
    )

    model_error = evaluator.evaluate(**common, model_status=ModelExecutionStatus.INFRASTRUCTURE_ERROR)
    push_error = evaluator.evaluate(
        **common, model_status=ModelExecutionStatus.SUCCEEDED, push_succeeded=False
    )

    assert model_error.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR
    assert push_error.outcome is AttemptOutcome.INFRASTRUCTURE_ERROR


def test_dirtied_workspace_after_a_successful_final_check_is_incomplete() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    common = dict(
        setup=command_result(), baseline=command_result(), commit_count=2,
        acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0), final_check=command_result(),
    )

    decision = evaluator.evaluate(
        **common,
        model_status=ModelExecutionStatus.SUCCEEDED,
        final_check_dirty_paths=("next-env.d.ts", "tsconfig.json"),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.PARTIAL
    reason = "; ".join(decision.reasons)
    assert "next-env.d.ts" in reason
    assert "tsconfig.json" in reason
    assert "No re-implementation is needed" in reason
    # Paths are reported in a stable order regardless of input order.
    assert reason.index("next-env.d.ts") < reason.index("tsconfig.json")


def test_failed_final_check_keeps_its_reason_when_the_tree_is_also_dirty() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0),
        final_check=command_result(CommandStatus.FAILED),
        model_status=ModelExecutionStatus.SUCCEEDED,
        final_check_dirty_paths=("tsconfig.json",),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.reasons == ("Final authoritative check did not succeed.",)


def test_clean_final_check_leaves_the_existing_contract_unchanged() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    arguments = dict(
        setup=command_result(), baseline=command_result(), model_status=ModelExecutionStatus.SUCCEEDED,
        commit_count=1, acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0),
        final_check=command_result(),
    )

    assert evaluator.evaluate(**arguments, final_check_dirty_paths=()).publication_eligible is True
    assert evaluator.evaluate(**arguments, final_check_dirty_paths=None).publication_eligible is True
    assert evaluator.evaluate(**arguments).publication_eligible is True


def _red_baseline() -> CommandResult:
    return CommandResult(
        CommandStatus.FAILED,
        (CommandExecution("pytest", 1, "1 failed", "assertion error", False),),
        0.1,
    )


def _succeeded_arguments(**overrides: object) -> dict:
    # Deferred preparation always runs as a continuation (the branch is
    # retained), so the red baseline is tolerated there and reaches the
    # deferred-baseline branch instead of the pre-model early return.
    arguments: dict = dict(
        setup=command_result(), baseline=_red_baseline(),
        model_status=ModelExecutionStatus.SUCCEEDED, commit_count=2,
        acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0),
        final_check=None, continuation=True,
    )
    arguments.update(overrides)
    return arguments


def test_deferred_baseline_failure_after_conflict_resolution_is_incomplete() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    decision = evaluator.evaluate(**_succeeded_arguments(deferred_baseline_failed=True))

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.publication_eligible is False
    assert decision.publication_path is PublicationPath.PARTIAL
    reason = "; ".join(decision.reasons)
    assert "conflicts were resolved" in reason
    assert "must start by making the check pass" in reason
    assert "Baseline check failure" in reason
    assert "pytest" in reason
    assert "exit 1" in reason
    assert "1 failed" in reason
    assert "assertion error" in reason


def test_deferred_baseline_reason_differs_from_final_check_and_acceptance_reasons() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    decision = evaluator.evaluate(**_succeeded_arguments(deferred_baseline_failed=True))

    assert decision.reasons != ("Final authoritative check did not succeed.",)
    assert decision.reasons != ("Acceptance criteria are not satisfied.",)
    assert decision.reasons != ("Baseline check failed before model execution.",)


def test_deferred_baseline_failure_wins_over_missing_acceptance_criteria() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    decision = evaluator.evaluate(
        **_succeeded_arguments(
            deferred_baseline_failed=True, acceptance_criteria_satisfied=False
        )
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert "conflicts were resolved" in "; ".join(decision.reasons)


def test_deferred_baseline_flag_leaves_other_model_statuses_unchanged() -> None:
    evaluator = CompletionEvaluator({"must-fix"})

    handoff = evaluator.evaluate(
        **_succeeded_arguments(
            deferred_baseline_failed=True,
            model_status=ModelExecutionStatus.HANDOFF_REQUESTED,
        )
    )
    assert handoff.outcome is AttemptOutcome.HANDOFF

    limited = evaluator.evaluate(
        **_succeeded_arguments(
            deferred_baseline_failed=True,
            model_status=ModelExecutionStatus.MODEL_LIMIT_REACHED,
        )
    )
    assert limited.reasons == ("Model execution reached its limit.",)

    unchanged = evaluator.evaluate(
        **_succeeded_arguments(deferred_baseline_failed=True, commit_count=0)
    )
    assert unchanged.outcome is AttemptOutcome.NO_CHANGES


def test_deferred_baseline_flag_defaults_to_the_existing_contract() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    arguments = dict(
        setup=command_result(), baseline=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED, commit_count=1,
        acceptance_criteria_satisfied=True, review=ReviewEvidence((), 0),
        final_check=command_result(),
    )

    assert evaluator.evaluate(**arguments, deferred_baseline_failed=False).publication_eligible is True
    assert evaluator.evaluate(**arguments).publication_eligible is True


def test_parse_review_findings_returns_none_without_a_block() -> None:
    assert parse_review_findings(None) is None
    assert parse_review_findings("") is None
    assert parse_review_findings("fixed the bug, review looks good") is None


def test_parse_review_findings_collects_an_explicit_all_clear() -> None:
    assert parse_review_findings("```review-findings\nnone\n```") == ()
    assert parse_review_findings("```review-findings\nAll Clear\n```") == ()


def test_parse_review_findings_captures_severity_and_summary() -> None:
    parsed = parse_review_findings(
        "done\n```review-findings\n"
        "- must-fix: data race in the ledger\n"
        "- suggestion: rename for clarity\n"
        "```"
    )

    assert parsed == (
        ReviewFinding("must-fix", "data race in the ledger"),
        ReviewFinding("suggestion", "rename for clarity"),
    )


def test_parse_review_findings_uses_the_last_block_and_normalizes_severity() -> None:
    parsed = parse_review_findings(
        "```review-findings\n- suggestion: stale\n```\n"
        "after re-review\n"
        "```review-findings\n- Must_Fix: trailing whitespace\n```"
    )

    assert parsed == (ReviewFinding("must-fix", "trailing whitespace"),)


def test_parse_review_findings_ignores_an_unparseable_block() -> None:
    assert parse_review_findings("```review-findings\njust some prose\n```") is None


def test_collected_must_fix_blocks_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings("```review-findings\n- must-fix: data race\n```")
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.reasons == ("Final review has blocking findings.",)


def test_collected_suggestion_does_not_block_by_default() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings("```review-findings\n- suggestion: rename\n```")
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.publication_eligible is True


def test_resolved_must_fix_does_not_block_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings(
        "```review-findings\n"
        "- must-fix: duplicated call_id reported as awaiting result (fixed: lone-call check added)\n"
        "- suggestion: rename for clarity\n"
        "```"
    )
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.publication_eligible is True


def test_resolved_note_variants_do_not_block_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings(
        "```review-findings\n"
        "- must-fix: fallback rows dropped the tag (resolved: set conversation from thread)\n"
        "- must-fix: preview cap label said 256 KB (Fixed across contract and transcript routes)\n"
        "```"
    )
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.publication_eligible is True


def test_unresolved_must_fix_still_blocks_completion() -> None:
    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings(
        "```review-findings\n"
        "- must-fix: data race in the ledger (fixed: unrelated typo)\n"
        "- must-fix: data race in the ledger\n"
        "```"
    )
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE
    assert decision.reasons == ("Final review has blocking findings.",)


def test_fixed_mention_away_from_the_end_still_blocks() -> None:
    assert not is_resolved_finding_summary("fixed latch still races under load")
    assert not is_resolved_finding_summary("(fixed: typo) data race remains")
    assert not is_resolved_finding_summary("data race (fixed: typo) still reproduces")
    assert is_resolved_finding_summary("data race (fixed: guarded ledger)")
    assert is_resolved_finding_summary("tag dropped (Resolved: set tag)")
    assert is_resolved_finding_summary("label said 256 KB (Fixed across routes)")

    evaluator = CompletionEvaluator({"must-fix"})
    parsed = parse_review_findings(
        "```review-findings\n- must-fix: fixed latch still races under load\n```"
    )
    assert parsed is not None
    decision = evaluator.evaluate(
        setup=command_result(), baseline=command_result(), commit_count=1,
        acceptance_criteria_satisfied=True, final_check=command_result(),
        model_status=ModelExecutionStatus.SUCCEEDED,
        review=ReviewEvidence(parsed, 0, True),
    )

    assert decision.outcome is AttemptOutcome.INCOMPLETE


def test_resolved_findings_stay_in_review_evidence() -> None:
    parsed = parse_review_findings(
        "```review-findings\n- must-fix: data race (fixed: guarded ledger)\n```"
    )
    assert parsed is not None
    assert parsed[0].summary == "data race (fixed: guarded ledger)"
    assert is_resolved_finding_summary(parsed[0].summary)
