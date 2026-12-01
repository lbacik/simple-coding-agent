"""Claude SDK boundary for one bounded implementation attempt."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import functools
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import time
from types import MappingProxyType
from typing import Any, Protocol
import uuid

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    ResultMessage,
    SystemMessage,
    StreamEvent,
    TaskNotificationMessage,
    TaskStartedMessage,
    TaskUpdatedMessage,
    TERMINAL_TASK_STATUSES,
    TextBlock,
    UserMessage,
)

from simple_coding_agent.attempt_processes import (
    ATTEMPT_PROCESS_GRACE_SECONDS,
    ATTEMPT_PROCESS_MARKER,
    reap_marked_processes,
)
from simple_coding_agent.config import RuntimeConfig
from simple_coding_agent.telemetry import CONTEXT_WINDOW_BASES
from simple_coding_agent.telemetry import (
    MAX_CONTEXT_SUBAGENTS as _MAX_CONTEXT_SUBAGENTS,
)
from simple_coding_agent.telemetry import _as_int as _telemetry_as_int
from simple_coding_agent.telemetry import format_timestamp as _format_timestamp
from simple_coding_agent.token_ledger import (
    USAGE_CATEGORIES,
    TokenLedger,
    hit_rate_of,
    usage_by_category,
)
from simple_coding_agent.operator_handoff import (
    HANDOFF_MODEL_DEADLINE_SECONDS as _OPERATOR_HANDOFF_MODEL_DEADLINE_SECONDS,
    OperatorHandoff,
    OperatorHandoffProvider,
    OperatorHandoffReporter,
    operator_due_action,
    operator_stream_wait_seconds,
)


_SKILLS = ["implement", "tdd", "code-review", "codebase-design", "handoff"]

# The per-attempt token ledger (``token_ledger.TokenLedger``) is the live
# budget reading: every streamed ``AssistantMessage`` counts its response as
# an estimate on first sight, ``StreamEvent`` ``message_delta`` usage and
# non-zero ``AssistantMessage.usage`` replace the estimate with the measured
# categories, and tool results / user messages grow the thread context. The
# effective soft threshold (the percentage rule vs the handoff reserve at
# the main thread's latest context size) is evaluated against
# ``ledger.budget_tokens`` on every ledger update and in the PreToolUse
# hook; only ``limits_checked`` logging waits for a response to settle.
_HANDOFF_FOLLOWUP_TIMEOUT = 300
# One-time ``prompt_cache_ineffective`` diagnostic: evaluated when the main
# thread's K-th measured response settles. Observational only.
PROMPT_CACHE_MIN_MEASURED_RESPONSES = 20
PROMPT_CACHE_HIT_RATE_THRESHOLD = 0.5

#: Operator override that marks the telemetry context window as configured.
#: When set, the CLI uses it as the context window, so the SDK reading's
#: basis is ``configured`` instead of ``sdk_assumed``.
CONTEXT_WINDOW_OVERRIDE_ENV_VAR = "CLAUDE_CODE_MAX_CONTEXT_TOKENS"

#: Upper bound of telemetry subagent entries in one published view, shared
#: with the reporter so both caps stay a single source of truth.
MAX_TELEMETRY_SUBAGENTS = _MAX_CONTEXT_SUBAGENTS


def _context_window_basis_for(config: object) -> str:
    """Basis for a successful context-usage window reading from operator config.

    ``configured`` when the operator set ``CLAUDE_CODE_MAX_CONTEXT_TOKENS``
    (the value forwarded to the CLI); otherwise the window is whatever the
    SDK assumes for the model (``sdk_assumed``).
    """

    window = getattr(config, "claude_code_max_context_tokens", None)
    return "configured" if window is not None else "sdk_assumed"


def _as_non_negative_int(value: object) -> int | None:
    """An int figure from an SDK payload, or ``None`` when untrustworthy."""

    coerced = _telemetry_as_int(value)
    return coerced if coerced is not None and coerced >= 0 else None

def _handoff_target(issue_number: int | None) -> str:
    """Name the issue and the exact note path every handoff instruction must carry."""

    if issue_number is None:
        return (
            "The handoff note path is `.agent/handoff/<issue-number>.md` (use the"
            " number of the issue you are working on)."
        )
    return (
        f"You are working on issue #{issue_number}; the handoff note path is exactly"
        f" `.agent/handoff/{issue_number}.md`."
    )


_HANDOFF_SKILL_TOOL_HINT = (
    "Invoke it with the `Skill` tool (skill name `handoff`); do not just read"
    " `SKILL.md`, because reading it does not register the handoff."
)

#: How the handoff note itself is produced while a handoff guard is active.
#: Shared by the cost, limit and operator handoff prompts so the model never
#: reads a Bash denial as "no writes at all": the note goes through the
#: ``Write`` (or ``Edit``) tool, ``git add``/``git commit`` run in Bash, and
#: Bash itself cannot create or modify files until the note commit lands.
_HANDOFF_NOTE_TOOL_HINT = (
    "Create or edit the handoff note with the `Write` (or `Edit`) tool, then"
    " commit it with `git add` + `git commit` in Bash. Bash cannot create or"
    " modify files while the handoff is pending. The `Write` tool is always"
    " loaded: call it directly and never look it up with `ToolSearch`."
)


def _attempt_id_sentence(attempt_id: str | None) -> str:
    """Name the attempt id every handoff instruction must carry.

    The value is the ``started_at`` the model must write verbatim into the
    handoff note. When the driving process supplied no attempt id, the
    sentence says so and tells the model to leave the field out: the field
    is informational and never blocks the handoff.
    """

    if attempt_id is not None:
        return (
            f" Your attempt id is `{attempt_id}`; write it verbatim as the"
            " `started_at` field in the handoff note."
        )
    return (
        " No attempt id was given in this instruction; leave the `started_at`"
        " field out of the handoff note (it is informational and never blocks"
        " the handoff)."
    )


#: How many lines of each git output the token soft-threshold snapshot
#: carries before capping it with a ``+N more`` line. Forty lines fit the
#: branch state the model needs (short status, oneline log, diff stat)
#: without spending the reserve the handoff itself must write in.
_SNAPSHOT_LINE_LIMIT = 40


def _cap_snapshot_lines(text: str, limit: int = _SNAPSHOT_LINE_LIMIT) -> str:
    """Cap ``text`` at ``limit`` lines, appending a ``+N more`` line on overflow."""

    lines = text.splitlines()
    if len(lines) <= limit:
        return text
    kept = lines[:limit]
    return "\n".join([*kept, f"...+{len(lines) - limit} more"])


def _run_snapshot_git(working_directory: Path, *arguments: str) -> str | None:
    """Best-effort git output for the handoff snapshot; ``None`` when unavailable."""

    try:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=working_directory,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _snapshot_section(title: str, output: str | None, empty: str) -> str:
    """Render one capped git section of the handoff snapshot."""

    if output is None:
        return f"{title}:\n(unavailable)"
    body = output.strip() or empty
    return f"{title}:\n{_cap_snapshot_lines(body)}"


def expected_handoff_last_work_commit(
    commit_revisions_newest_first: Sequence[str],
    note_revisions: Collection[str],
    base_revision: str,
    *,
    start: int = 0,
) -> str:
    """The work commit a handoff note at ``start`` must name.

    Newest-first ``commit_revisions_newest_first`` is walked from ``start``,
    skipping the unbroken run of this attempt's note-only ``note_revisions``;
    the first revision outside the run is the expected ``last_work_commit``,
    or ``base_revision`` when the run reaches the base. The walk is the same
    rule ``lifecycle._validate_handoff_note`` applies beneath the newest note
    commit (there ``start`` is the note's index plus one); the snapshot
    pre-fill calls it with ``start=0`` for a note that would sit on top of
    HEAD, so the prompt and the validator cannot disagree.
    """

    notes = set(note_revisions)
    cursor = start
    while (
        cursor < len(commit_revisions_newest_first)
        and commit_revisions_newest_first[cursor] in notes
    ):
        cursor += 1
    if cursor < len(commit_revisions_newest_first):
        return commit_revisions_newest_first[cursor]
    return base_revision


def _attempt_start_epoch_seconds(attempt_id: str | None) -> int | None:
    """The attempt start as whole epoch seconds, or ``None`` when unknown.

    Mirrors ``git_workspace.attempt_start_epoch`` without importing it (that
    module imports this one for ``ModelExecutionStatus``): author dates
    survive rebases while revisions do not, so only commits authored at or
    after the attempt start count as this attempt's note commits. An
    unparseable or missing id applies no time bound, exactly like the
    workspace helper.
    """

    if attempt_id is None:
        return None
    try:
        started = datetime.fromisoformat(attempt_id.replace("Z", "+00:00"))
    except ValueError:
        return None
    if started.tzinfo is None:
        return None
    return int(started.timestamp())


def _token_note_relpath(issue_number: int) -> str:
    """The repository-relative handoff note path (mirrors ``handoff_note_relpath``)."""

    return f".agent/handoff/{issue_number}.md"


def _token_this_attempt_note_revisions(
    working_directory: Path,
    base_revision: str,
    issue_number: int,
    attempt_id: str | None,
) -> set[str]:
    """Revisions of this attempt's note-only commits for the snapshot pre-fill.

    The same notion ``lifecycle`` passes to ``_validate_handoff_note`` as
    ``note_commit_revisions``: note-touching commits of this attempt (authored
    at or after the attempt start) that do not carry work. A note-touching
    commit that deletes the note while changing other files is work that
    dropped a stale note, not a note commit, so it is excluded from the run
    and the header names it. Anything git cannot report fails closed to work
    (it is not skipped), matching validation strictness; an unreadable note
    log degrades to an empty set so the header falls back to HEAD.
    """

    relpath = _token_note_relpath(issue_number)
    output = _run_snapshot_git(
        working_directory,
        "log",
        "--format=%H%x00%at",
        f"{base_revision}..HEAD",
        "--",
        relpath,
    )
    if output is None:
        return set()
    started = _attempt_start_epoch_seconds(attempt_id)
    revisions: set[str] = set()
    for line in output.splitlines():
        revision, separator, authored = line.partition("\x00")
        if not separator or not revision or not authored.strip().isdigit():
            continue
        if started is not None and int(authored.strip()) < started:
            continue
        files_raw = _run_snapshot_git(
            working_directory,
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            "--root",
            revision,
            "--",
        )
        if files_raw is None:
            continue
        files = [path.strip() for path in files_raw.splitlines() if path.strip()]
        touches_other_files = any(path != relpath for path in files)
        if not touches_other_files:
            revisions.add(revision)
            continue
        present = _run_snapshot_git(working_directory, "cat-file", "-e", f"{revision}:{relpath}")
        if present is None:
            # ``cat-file -e`` reports absence via a non-zero exit (``None``
            # here), which also covers an unreadable object: either way the
            # commit deleted the note alongside real work, so it is work.
            continue
        revisions.add(revision)
    return revisions


def _token_expected_last_work_commit(
    working_directory: Path | None,
    *,
    base_revision: str | None,
    issue_number: int | None,
    attempt_id: str | None,
    head_sha: str | None,
) -> str | None:
    """The ``last_work_commit`` the validator will expect, read fresh from git.

    ``None`` when even HEAD is unknown. Otherwise the newest commit on the
    branch that is not one of this attempt's note-only commits (the unbroken
    run of this attempt's note commits at the top skipped), or the base
    revision when no such commit exists. Earlier rounds' note commits are
    never skipped, matching the validator. Degraded git output falls back to
    HEAD (or the base revision when the branch holds no attempt commits) so
    the handoff stays writable.
    """

    if head_sha is None:
        return None
    if working_directory is None or base_revision is None or issue_number is None:
        return head_sha
    output = _run_snapshot_git(
        working_directory, "log", "--format=%H", f"{base_revision}..HEAD"
    )
    if output is None:
        return head_sha
    revisions = [line.strip() for line in output.splitlines() if line.strip()]
    if not revisions:
        return base_revision
    note_revisions = _token_this_attempt_note_revisions(
        working_directory, base_revision, issue_number, attempt_id
    )
    return expected_handoff_last_work_commit(revisions, note_revisions, base_revision)


def _token_handoff_prefill(
    issue_number: int | None, attempt_id: str | None, head_sha: str | None
) -> str:
    """The note header the model must copy verbatim into its handoff note."""

    issue_label = str(issue_number) if issue_number is not None else "<issue-number>"
    lines = [
        f"# Handoff note: issue #{issue_label}",
        "",
        f"- issue: {issue_label}",
    ]
    if attempt_id is not None:
        lines.append(f"- started_at: {attempt_id}")
    lines.append("- reason: token_soft_threshold")
    # A 12-character short SHA: fewer characters to mistranscribe, and the
    # validator already accepts any prefix of 7 or more characters.
    lines.append(f"- last_work_commit: {head_sha[:12] if head_sha else '(unknown)'}")
    return "\n".join(lines)


def _token_handoff_snapshot(
    working_directory: Path | None,
    *,
    branch: str | None,
    base_revision: str | None,
    issue_number: int | None,
    attempt_id: str | None,
) -> str:
    """Collect the branch state the two-call token handoff needs.

    Collected fresh every time a handoff prompt is handed to the model (the
    initial injection, the single follow-up, and any post-compaction
    re-injection) so the model never spends its remaining turns on
    orientation commands: the current branch, the base revision, the
    current HEAD SHA, ``git status --short``, ``git log --oneline
    <base>..HEAD`` and ``git diff --stat <base>`` (each capped at
    ``_SNAPSHOT_LINE_LIMIT`` lines), the attempt's ``started_at``, and a
    pre-filled note header whose ``last_work_commit`` is the last work
    commit per the validator's rule (the newest commit that is not one of
    this attempt's note-only commits, or the base revision when there is no
    such commit). Anything git cannot report degrades to ``(unavailable)``
    instead of failing: the handoff must still be writable.
    """

    if working_directory is None:
        head_sha: str | None = None
        status = log = diff_stat = None
        current_branch = branch or "(unknown)"
    else:
        shown_branch = _run_snapshot_git(working_directory, "branch", "--show-current")
        current_branch = (shown_branch or "").strip() or branch or "(unknown)"
        head_raw = _run_snapshot_git(working_directory, "rev-parse", "HEAD")
        head_sha = (head_raw or "").strip() or None
        status = _run_snapshot_git(working_directory, "status", "--short")
        if base_revision:
            log = _run_snapshot_git(
                working_directory, "log", "--oneline", f"{base_revision}..HEAD"
            )
            diff_stat = _run_snapshot_git(
                working_directory, "diff", "--stat", base_revision
            )
        else:
            log = diff_stat = None
    note_label = str(issue_number) if issue_number is not None else "<issue-number>"
    started = attempt_id if attempt_id is not None else "(none given; omit started_at)"
    parts = [
        f"Branch: {current_branch}",
        f"Base revision: {base_revision or '(unknown)'}",
        f"HEAD: {head_sha or '(unavailable)'}",
        _snapshot_section("git status --short", status, "(clean)"),
        (
            "git log --oneline <base>..HEAD:\n(unknown base revision; log unavailable)"
            if base_revision is None
            else _snapshot_section("git log --oneline <base>..HEAD", log, "(no commits)")
        ),
        (
            "git diff --stat <base>:\n(unknown base revision; diff unavailable)"
            if base_revision is None
            else _snapshot_section("git diff --stat <base>", diff_stat, "(no differences)")
        ),
        f"started_at: {started}",
        (
            f"Pre-filled note header (copy verbatim, then fill in Summary,"
            f" Remaining work and Evidence):\n"
            f"{_token_handoff_prefill(issue_number, attempt_id, _token_expected_last_work_commit(working_directory, base_revision=base_revision, issue_number=issue_number, attempt_id=attempt_id, head_sha=head_sha))}"
        ),
        f"The handoff note path is exactly `.agent/handoff/{note_label}.md`.",
    ]
    return "\n\n".join(parts)


def _token_handoff_steps(issue_number: int | None) -> str:
    """The only five steps the token soft-threshold handoff may take."""

    note_label = str(issue_number) if issue_number is not None else "<issue-number>"
    return (
        "Do exactly the following and nothing else:\n"
        "1. Do not run diagnostic commands; the state above is current.\n"
        "2. Do not commit work yourself. Sealing will commit any uncommitted"
        " work after the attempt.\n"
        "3. Create or edit the handoff note at"
        f" `.agent/handoff/{note_label}.md` with the `Write` (or `Edit`) tool,"
        " using the pre-filled header above verbatim, and fill in Summary,"
        " Remaining work and Evidence. Bash cannot create or modify files"
        " while the handoff is pending. The `Write` tool is always loaded:"
        " call it directly and never look it up with `ToolSearch`.\n"
        f"4. If a rebase is in progress, finish the paused rebase first with"
        " `git rebase --continue` (repeat until it completes), then in one"
        f" `Bash` call, run `git add .agent/handoff/{note_label}.md"
        f" && git commit -m \"Handoff note: issue #{note_label}\"`.\n"
        "5. Stop."
    )


def _cost_handoff_instruction(
    issue_number: int | None,
    attempt_id: str | None = None,
    *,
    snapshot: str | None = None,
) -> str:
    base = (
        "This attempt is approaching its token budget. Invoke the `handoff` skill now "
        "to preserve your progress cooperatively instead of continuing further work. "
        f"{_HANDOFF_SKILL_TOOL_HINT} {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )
    if snapshot is None:
        return base
    return f"{base}\n\n{snapshot}\n\n{_token_handoff_steps(issue_number)}"


def _cost_handoff_followup_prompt(
    issue_number: int | None,
    attempt_id: str | None = None,
    *,
    snapshot: str | None = None,
) -> str:
    base = (
        "This attempt crossed its token soft threshold and must now end by handing off. "
        "Invoke the `handoff` skill now to preserve your progress: commit any outstanding "
        "work, then write and commit the handoff note. If a rebase is in progress, "
        "finish the paused rebase with `git rebase --continue` before committing "
        "the handoff note. Do not attempt further implementation "
        f"work. {_HANDOFF_SKILL_TOOL_HINT} {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )
    if snapshot is None:
        return base
    token_base = (
        "This attempt crossed its token soft threshold and must now end by handing off. "
        "Invoke the `handoff` skill now and use the current branch state below: "
        "write and commit the handoff note, leaving any uncommitted work alone. "
        "If a rebase is in progress, finish the paused rebase with "
        "`git rebase --continue` before committing the handoff note. "
        "Do not attempt further implementation "
        f"work. {_HANDOFF_SKILL_TOOL_HINT} {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )
    return f"{token_base}\n\n{snapshot}\n\n{_token_handoff_steps(issue_number)}"


def _operator_handoff_instruction(
    issue_number: int | None, attempt_id: str | None = None
) -> str:
    return (
        "The operator requested a handoff (`agentctl handoff now`). Invoke the"
        " `handoff` skill now to preserve your progress cooperatively instead of"
        " continuing further work: commit any outstanding work in ordinary work"
        " commits, then write the handoff note with `reason: operator_request` and"
        " commit it separately as the final commit. Do not start another"
        f" implementation step. {_HANDOFF_SKILL_TOOL_HINT}"
        f" {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )


def _limit_handoff_followup_prompt(
    issue_number: int | None, attempt_id: str | None = None
) -> str:
    return (
        "Execution reached its turn or time limit. Invoke the `handoff` skill now to "
        "preserve your progress: commit any outstanding work, then write and commit "
        f"the handoff note. Do not attempt further implementation work. {_HANDOFF_SKILL_TOOL_HINT}"
        f" {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )


def _operator_handoff_followup_prompt(
    issue_number: int | None, attempt_id: str | None = None
) -> str:
    return (
        "The operator requested a handoff (`agentctl handoff now`) and the safe"
        " boundary was missed. Invoke the `handoff` skill now to preserve your"
        " progress: commit any outstanding work in ordinary work commits, then write"
        " the handoff note with `reason: operator_request` and commit it separately"
        " as the final commit. Do not attempt further implementation work."
        f" {_HANDOFF_SKILL_TOOL_HINT} {_handoff_target(issue_number)}"
        f"{_attempt_id_sentence(attempt_id)} {_HANDOFF_NOTE_TOOL_HINT}"
    )


#: Appended to every soft-threshold denial so the model knows what stays allowed.
_COST_ALLOWED_COMMANDS = (
    "Still allowed: `git status`, `git diff`, `git add`, `git commit`, `git log`,"
    " `git rev-parse`, `git rev-list`, `git branch --show-current`,"
    " `git rebase --continue` (run as `git -c core.editor=true rebase --continue`"
    " so no editor opens) to finish a paused rebase before committing the handoff"
    " note, and committing"
    " a handoff note created with the `Write` (or `Edit`) tool under"
    " `.agent/handoff/`. The `Write` tool is always loaded: call it directly"
    " and never look it up with `ToolSearch`. `git rebase --skip`, `--abort`,"
    " `--quit`, `-i`, and any other `rebase` form stay denied. Bash cannot"
    " create or modify files after the threshold:"
    " write the note with the `Write`/`Edit` tool, then run `git add` +"
    " `git commit`. A compound command (`&&`, `;`, `|`) is"
    " denied as a whole if any part of it is not allowed, so split it up."
)

#: Observability event for the first paused-rebase reminder of a run.
_REBASE_PAUSED_REMINDER_EVENT = "rebase_paused_reminder"


def _read_rebase_pick_number(path: Path) -> int | None:
    """One git rebase counter file as an int, or ``None`` when unreadable."""

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        value = int(text.strip().split()[0])
    except (ValueError, IndexError):
        return None
    return value if value >= 1 else None


def _paused_rebase_state(working_directory: Path | None) -> tuple[bool, int | None, int | None]:
    """Whether a rebase is paused in ``working_directory``, with pick counts.

    Mirrors the rebase part of ``GitWorkspace.has_unresolved_conflicts`` /
    ``GitWorkspace._rebase_in_progress`` (``.git/rebase-merge`` or
    ``.git/rebase-apply`` exists). A direct ``GitWorkspace`` import would be
    circular (that module imports ``ModelExecutionStatus`` from here), so the
    directory check stays filesystem-local and git-specific state (unmerged
    paths, ``MERGE_HEAD``) is out of scope. Returns ``(paused, remaining,
    total)``; the counts are ``None`` when git does not expose them. Never
    raises: an unreadable workspace reports ``(False, None, None)`` so the
    hook falls back to today's behaviour.
    """

    try:
        if working_directory is None:
            return (False, None, None)
        git_dir = Path(working_directory) / ".git"
        if not git_dir.is_dir():
            return (False, None, None)
        if (git_dir / "rebase-merge").is_dir():
            state_dir = git_dir / "rebase-merge"
        elif (git_dir / "rebase-apply").is_dir():
            state_dir = git_dir / "rebase-apply"
        else:
            return (False, None, None)
    except Exception:
        return (False, None, None)
    for current_name, total_name in (("msgnum", "end"), ("next", "last")):
        current = _read_rebase_pick_number(state_dir / current_name)
        total = _read_rebase_pick_number(state_dir / total_name)
        if current is not None and total is not None and current <= total:
            return (True, total - current + 1, total)
    return (True, None, None)


def _paused_rebase_reminder(remaining: int | None, total: int | None = None) -> str:
    """The steering text sent while a rebase is paused."""

    if remaining is not None and total is not None:
        count_sentence = f" {remaining} of {total} picks remaining."
    else:
        count_sentence = ""
    return (
        "A git rebase is still paused in this workspace."
        f"{count_sentence} Finish it now before any issue work: resolve the"
        " conflicts, stage the resolutions with `git add`, and run"
        " `git rebase --continue` until the rebase completes."
        " Do not start or continue issue work until the rebase has completed."
    )


class ModelExecutionStatus(StrEnum):
    """Status of the SDK stream; the evaluator maps it to an attempt outcome."""

    SUCCEEDED = "succeeded"
    MODEL_LIMIT_REACHED = "model_limit_reached"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    HANDOFF_REQUESTED = "handoff_requested"
    OPERATOR_HANDOFF_EXPIRED = "operator_handoff_expired"


# ``OperatorHandoff``, ``OperatorHandoffProvider`` and
# ``OperatorHandoffReporter`` live in the Operator handoff module (issue #112);
# they are imported above and re-exported here so existing imports keep working.

#: Commits added by this run, as seen by the driving process. The lifecycle
#: wires this to the attempt workspace before dispatch; without it the
#: review gate cannot tell a no-change run apart from unfinished work and
#: stays silent.
NewCommitsProvider = Callable[[], int]

#: Corrective message blocking the first finish attempt when the branch holds
#: commits added by this run but no ``code-review`` invocation was observed.
#: Sent at most once per run; a model that still finishes without a review is
#: classified ``incomplete`` with the evaluator's reason reported elsewhere.
_CODE_REVIEW_NUDGE = (
    "Invoke the `code-review` skill on your changes before finishing: "
    "completion requires at least one `code-review` invocation in this run, "
    "even when the checks pass and the change is small (for example formatting)."
)


@dataclass(frozen=True)
class SkillEvent:
    """An auditable invocation of an installed skill."""

    phase: str
    name: str
    agent_id: str | None
    timestamp: str


@dataclass(frozen=True)
class ToolCallRecord:
    """One model tool invocation with its short target and ok/error outcome.

    ``target`` is a short human-readable target (a file path, a command
    snippet, a skill name); ``command`` carries the full Bash command for
    check-command matching (empty for non-Bash tools). ``outcome`` is one of
    ``"ok"``, ``"error"``, or ``"unknown"`` (no tool result was observed,
    e.g. the attempt was stopped mid-call).
    """

    tool: str
    target: str
    outcome: str
    command: str = ""


@dataclass(frozen=True)
class ModelExecution:
    """Structured execution evidence; publication remains outside this boundary."""

    status: ModelExecutionStatus
    explanation: str
    stop_reason: str | None
    model_usage: Mapping[str, Any] | None
    observed_models: tuple[str, ...]
    skill_events: tuple[SkillEvent, ...]
    terminal_reason: str | None = None
    token_hard_ceiling_reached: bool = False
    token_budget: Mapping[str, Any] | None = None
    last_assistant_text: str | None = None
    edited_files: tuple[str, ...] = ()
    tool_calls: tuple[ToolCallRecord, ...] = ()
    bash_calls: tuple[ToolCallRecord, ...] = ()


class SDKClient(Protocol):
    """The subset of streaming client behaviour used by this boundary."""

    async def connect(self, prompt: str) -> None: ...

    async def disconnect(self) -> None: ...

    async def interrupt(self) -> None: ...

    async def stop_task(self, task_id: str) -> None: ...

    async def query(self, prompt: str) -> None: ...

    def receive_response(self) -> Any: ...

    def receive_messages(self) -> Any: ...


class EvidenceWriter(Protocol):
    """Durable per-attempt storage; the screen log gets a reference, not the payload."""

    def write_text(self, name: str, content: str) -> Path: ...

    def record_evidence_metadata(self, name: str, metadata: Mapping[str, object]) -> None:
        """Record manifest link metadata for one archived evidence file.

        The per-attempt index beside the evidence files; read back by both
        manifest builders. Implementations must never raise: an index
        failure leaves the entry without the new fields.
        """
        ...


#: Background task types that hold a result back. Mirrors the SDK's
#: ``DEFERRING_TASK_TYPES``: shells and monitors run indefinitely by design,
#: so deferring on them would withhold the result forever.
DEFERRING_TASK_TYPES = frozenset({"local_agent", "local_workflow"})

ClientFactory = Callable[[ClaudeAgentOptions], SDKClient]
Clock = Callable[[], datetime]
EventLog = Callable[..., None]

#: Live attempt figures published for telemetry after every limit check.
#: The mapping is immutable; a raising publisher must not affect the
#: attempt, so the executor logs ``telemetry_publish_failed`` and carries
#: on. The driving process wires this to the telemetry reporter before
#: dispatch (like ``event_log``); ``None`` disables publication.
AttemptPublisher = Callable[[Mapping[str, Any]], None]

_MAX_LOG_DETAIL = 2000
# Bounded in-memory activity record for the emergency handoff note: the
# recent tool trail keeps the last 15 calls, Bash history keeps the last 50
# (so a check command stays findable even when it falls off the short
# trail), and the last assistant text is truncated to ~1,500 chars at
# render time.
_MAX_TOOL_TRAIL = 15
_MAX_BASH_HISTORY = 50
_MAX_SHORT_TARGET = 100


class ModelExecutor:
    """Run the approved upstream skills and retain terminal stream evidence.

    Token soft-threshold policy: once the ledger budget crosses the soft
    threshold, every running subagent (including background ones) is
    stopped: subsequent subagent tool calls are denied for the rest of the
    run -- including after the handoff note commit is observed -- and the
    cancelled ids are recorded in a
    ``token_soft_threshold_subagents_stopped`` event.
    Only the main thread is steered toward the ``handoff`` skill after the
    crossing; new subagent launches from the main thread are denied. The
    handoff instruction is delivered only at a main-thread tool boundary;
    a subagent boundary neither receives it nor marks it delivered.
    A ``handoff`` skill invocation counts only when observed in the main
    thread (``agent_id is None``) and actually ran (denied calls are never
    recorded). Partial subagent output already written
    to the working tree is left as is for the normal dirty-work
    preservation.

    The main-thread tool gate stays active until the attempt ends, including
    after the handoff note commit is observed on the branch, not just until
    the ``handoff`` skill is invoked: invoking the skill is the first step of
    the handoff, and an auto-compaction inside the remaining window must not
    reopen implementation work. While the gate is active only handoff work
    stays allowed (the ``handoff`` skill, ``Write``/``Edit`` under
    ``.agent/handoff/``, and ``_is_handoff_command`` Bash). Deleting or
    moving the note while the handoff is pending is denied with a message
    naming the next step; denials after the note commit say the handoff note
    is committed and the attempt is over, telling the model to end its turn
    without further tool calls. A compaction during a pending handoff
    re-arms the handoff instruction so it is re-sent at the next tool
    boundary. Stopped subagents stay denied after the note commit so a late
    subagent boundary cannot overwrite the valid note. Once a handoff note
    commit (token or operator path) is observed, the next main-thread result
    ends the session even when background tasks are still pending.
    """

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        client_factory: ClientFactory = ClaudeSDKClient,
        clock: Clock = lambda: datetime.now(UTC),
        event_log: EventLog = lambda event, detail="", level="INFO", issue_number=None: None,
        cli_path: str | Path | None = None,
        attempt_publisher: AttemptPublisher | None = None,
    ) -> None:
        self._config = config
        self._cli_path = Path(cli_path).expanduser() if cli_path is not None else None
        self._client_factory = client_factory
        self._clock = clock
        self._event_log = event_log
        self._attempt_publisher = attempt_publisher
        self._skill_events: list[SkillEvent] = []
        self._review_count = 0
        self._review_nudge_sent = False
        self._new_commits_provider: NewCommitsProvider | None = None
        self._issue_number: int | None = None
        self._attempt_id: str | None = None
        self._archive: EvidenceWriter | None = None
        self._event_sequence = 0
        self._started_at = self._clock()
        self._soft_threshold_crossed = False
        self._soft_threshold_crossed_at_tokens: float | None = None
        self._soft_threshold_crossed_at: datetime | None = None
        self._soft_threshold_rule: str | None = None
        self._soft_threshold_effective_tokens: int | None = None
        self._total_cost_usd: float | None = None
        self._handoff_context_delivered = False
        self._handoff_note_committed = False
        self._handoff_baseline_sha: str | None = None
        self._handoff_reinject_pending = False
        self._operator_reinject_pending = False
        self._working_directory: Path | None = None
        self._attempt_branch: str | None = None
        self._attempt_base_revision: str | None = None
        self._token_handoff_snapshot: str | None = None
        self._running_subagents: set[str] = set()
        self._stopped_subagent_ids: list[str] = []
        self._task_tool_links: dict[str, str] = {}
        self._agent_to_tool: dict[str, str] = {}
        self._usage_shape_logged = False
        self._operator_handoff_provider: OperatorHandoffProvider | None = None
        self._operator_handoff_reporter: OperatorHandoffReporter | None = None
        self._operator_handoff: OperatorHandoff | None = None
        self._operator_context_delivered = False
        self._operator_delivery_via: str | None = None
        self._operator_fallback_used = False
        self._operator_fallback_was_blocked = False
        self._operator_begun = False
        self._operator_deadline_expired = False
        self._cli_session_id: str | None = None
        self._rebase_paused_reminder_logged = False
        self._token_hard_ceiling_reached = False
        self._last_assistant_text: str | None = None
        self._edited_files: list[str] = []
        self._tool_trail: list[dict[str, Any]] = []
        self._tool_pending: dict[str, dict[str, Any]] = {}
        self._bash_history: list[dict[str, Any]] = []
        self._bash_pending: dict[str, dict[str, Any]] = {}
        self._reset_ledger_state()

    def _reset_ledger_state(self) -> None:
        """Start a fresh per-attempt ledger (hooks may run without ``execute``)."""

        self._ledger = TokenLedger()
        self._ledger_threads: set[str] = set()
        self._stream_response_ids: dict[str, str] = {}
        self._pending_usage: dict[tuple[str, str], dict[str, int]] = {}
        self._counted_response_ids: set[tuple[str, str]] = set()
        self._limits_logged: set[tuple[str, str]] = set()
        self._degraded_logged = False
        self._cache_warning_evaluated = False
        self._auto_response_seq = 0
        self._reset_context_state()

    def _reset_context_state(self) -> None:
        """Start fresh per-attempt telemetry context figures.

        The window/threshold stay ``unavailable`` until the session-start
        context-usage reading lands; compactions and subagents start empty.
        """

        self._context_window: int | None = None
        self._context_window_basis: str = "unavailable"
        self._context_window_reason: str | None = "not yet read"
        self._auto_compact_threshold: int | None = None
        self._auto_compact_threshold_basis: str = "unavailable"
        self._auto_compact_threshold_reason: str | None = "not yet read"
        self._compaction_count = 0
        self._compaction_last: dict[str, Any] | None = None
        self._subagent_info: dict[str, dict[str, Any]] = {}
        self._subagent_order: list[str] = []
        self._task_tool_links = {}
        self._agent_to_tool = {}

    def set_operator_handoff_provider(
        self, provider: OperatorHandoffProvider | None
    ) -> None:
        """Observe ``handoff now`` requests accepted while the model runs.

        The provider is polled at every safe SDK boundary (after an
        in-flight tool finishes) and while waiting for stream messages, so a
        request accepted during setup or mid-execution is picked up without
        interrupting an in-flight tool early. ``None`` clears the provider.
        """

        self._operator_handoff_provider = provider

    def set_new_commits_provider(self, provider: NewCommitsProvider | None) -> None:
        """Observe commits added by this run for the end-of-turn review gate.

        The driving process wires this before dispatch (and only real
        executors carry the seam; older fakes are left alone). ``None``
        clears the provider and disables the gate.
        """

        self._new_commits_provider = provider

    def set_attempt_publisher(self, publisher: AttemptPublisher | None) -> None:
        """Publish immutable live attempt views for telemetry after every limit check.

        The driving process wires this before dispatch (and only real
        executors carry the seam; older fakes are left alone). ``None``
        clears the publisher and disables publication.
        """

        self._attempt_publisher = publisher

    @property
    def review_nudge_sent(self) -> bool:
        """Whether the once-per-run review nudge was already delivered."""

        return self._review_nudge_sent

    def set_operator_handoff_reporter(
        self, reporter: OperatorHandoffReporter | None
    ) -> None:
        """Report ``(event, request_id)`` for ``delivered`` and ``begun``.

        ``delivered`` fires once the handoff instruction reaches the model;
        ``begun`` fires once invocation of the project-owned ``handoff``
        skill is observed (delivery alone never counts as begun). ``None``
        clears the reporter.
        """

        self._operator_handoff_reporter = reporter

    @property
    def operator_request_id(self) -> str | None:
        """The operator ``handoff now`` request latched for this execution, if any."""

        latched = self._operator_handoff
        return latched.request_id if latched is not None else None

    @property
    def cli_session_id(self) -> str | None:
        """The CLI session id latched during this execution, if any."""

        return self._cli_session_id

    def _log_context_compacted(self, message: SystemMessage) -> None:
        """Log a CLI context compaction.

        The budget is left alone; the ledger only learns of the compaction so
        the next response is excluded from cache-miss accounting. SDK 0.2.163
        has no typed message for it and ``compact_metadata`` is unverified,
        so ``trigger`` and ``pre_tokens`` are read best-effort. The telemetry
        compaction count and last-compaction record are updated here; the
        post-compaction tokens are filled from the next context-usage
        reading (or from ``post_tokens`` metadata when the CLI provides it).
        """

        data = getattr(message, "data", None)
        data = data if isinstance(data, Mapping) else {}
        metadata = data.get("compact_metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        thread = _thread_label_from(getattr(message, "parent_tool_use_id", None))
        self._ledger.notify_compaction(thread)
        self._log(
            "context_compacted",
            f"thread={thread}; trigger={metadata.get('trigger')}; "
            f"pre_tokens={metadata.get('pre_tokens')}",
        )
        trigger = metadata.get("trigger")
        trigger = trigger if isinstance(trigger, str) and trigger else "unknown"
        pre_tokens = _as_non_negative_int(metadata.get("pre_tokens"))
        post_tokens = _as_non_negative_int(metadata.get("post_tokens"))
        self._compaction_count += 1
        self._compaction_last = {
            "at": _format_timestamp(self._clock()),
            "trigger": trigger,
            "pre_tokens": pre_tokens,
            "post_tokens": post_tokens,
        }

    async def _refresh_context_usage(self, client: Any, *, reason: str) -> None:
        """Refresh the telemetry window from the SDK's context-usage call.

        Runs only at session start and after each compaction, on the
        attempt's event loop — never per turn. A failure marks the window
        and threshold ``unavailable`` with a reason and never affects the
        attempt. A successful reading also fills a pending compaction
        post-tokens value from the live total.
        """

        read = getattr(client, "get_context_usage", None)
        if not callable(read):
            self._mark_context_usage_unavailable("context usage not supported")
            return
        try:
            usage = await read()
        except Exception as error:
            self._mark_context_usage_unavailable(f"context usage failed: {type(error).__name__}")
            self._log(
                "telemetry_context_usage_failed",
                f"reason={reason}; error={type(error).__name__}",
                level="WARNING",
            )
            return
        if not isinstance(usage, Mapping):
            self._mark_context_usage_unavailable("context usage failed: bad response")
            return
        basis = _context_window_basis_for(self._config)
        raw_max = _as_non_negative_int(usage.get("rawMaxTokens"))
        max_tokens = _as_non_negative_int(usage.get("maxTokens"))
        window = raw_max if raw_max is not None else max_tokens
        threshold = _as_non_negative_int(usage.get("autoCompactThreshold"))
        if window is None:
            self._context_window = None
            self._context_window_basis = "unavailable"
            self._context_window_reason = "context usage missing window"
        else:
            self._context_window = window
            self._context_window_basis = basis
            self._context_window_reason = None
        if threshold is None:
            self._auto_compact_threshold = None
            self._auto_compact_threshold_basis = "unavailable"
            self._auto_compact_threshold_reason = "context usage missing threshold"
        else:
            self._auto_compact_threshold = threshold
            self._auto_compact_threshold_basis = basis
            self._auto_compact_threshold_reason = None
        total = _as_non_negative_int(usage.get("totalTokens"))
        if (
            total is not None
            and self._compaction_last is not None
            and self._compaction_last.get("post_tokens") is None
        ):
            self._compaction_last["post_tokens"] = total

    def _mark_context_usage_unavailable(self, reason: str) -> None:
        """Mark the window and threshold unavailable without touching the attempt.

        A previous successful reading is kept: a failed re-read after a
        compaction must not discard the window the session start observed.
        """

        if self._context_window_basis not in CONTEXT_WINDOW_BASES:
            self._context_window = None
            self._context_window_basis = "unavailable"
            self._context_window_reason = reason
        if self._auto_compact_threshold_basis not in CONTEXT_WINDOW_BASES:
            self._auto_compact_threshold = None
            self._auto_compact_threshold_basis = "unavailable"
            self._auto_compact_threshold_reason = reason

    def _record_cli_session_id(self, message: object) -> None:
        """Latch the CLI session id from the init message or any sessioned message.

        The pinned SDK exposes ``session_id`` directly on ``ResultMessage``
        (and on ``AssistantMessage``); the init ``SystemMessage`` carries it
        inside ``data`` instead, so both shapes are read. Every message in one
        execution belongs to the same CLI session, so later messages may
        overwrite earlier ones.
        """

        session_id = getattr(message, "session_id", None)
        if not isinstance(session_id, str) or not session_id:
            session_id = None
            if isinstance(message, SystemMessage) and message.subtype == "init":
                data = getattr(message, "data", None)
                if isinstance(data, Mapping):
                    candidate = data.get("session_id")
                    if isinstance(candidate, str) and candidate:
                        session_id = candidate
        if session_id is not None:
            self._cli_session_id = session_id

    def _poll_operator_handoff(self) -> None:
        """Latch the newest operator handoff request that may still be served.

        Before the instruction is delivered the newest pending request wins
        (an earlier one may already have been superseded); once delivered or
        begun the latched request is pinned so a replacement cannot undo the
        handoff mid-flight. Provider failures never disturb the stream.
        """

        provider = self._operator_handoff_provider
        if provider is None:
            return
        try:
            current = provider()
        except Exception:
            return
        if current is None:
            return
        latched = self._operator_handoff
        if latched is not None and (
            latched.request_id == current.request_id
            or self._operator_context_delivered
            or self._operator_begun
        ):
            return
        self._operator_handoff = current

    def _report_operator(self, event: str) -> None:
        """Report ``delivered``/``begun`` without ever breaking execution."""

        reporter = self._operator_handoff_reporter
        latched = self._operator_handoff
        if reporter is None or latched is None:
            return
        try:
            reporter(event, latched.request_id)
        except Exception:
            self._log(
                "operator_handoff_report_failed",
                f"event={event}; request={latched.request_id}",
            )

    def _operator_due_action(self) -> str | None:
        """Return ``fallback``/``expire`` when an operator boundary is due now.

        Narrow port onto the Operator handoff module: the executor sees
        only whether a handoff is due, never the deadline arithmetic.
        """

        self._poll_operator_handoff()
        latched = self._operator_handoff
        if latched is None:
            return None
        return operator_due_action(
            accepted_at=latched.accepted_at,
            now=self._clock(),
            context_delivered=self._operator_context_delivered,
            begun=self._operator_begun,
            fallback_used=self._operator_fallback_used,
            deadline_expired=self._operator_deadline_expired,
        )

    def _operator_stream_wait(self) -> float | None:
        """How long the stream may wait before the next operator boundary.

        ``None`` waits indefinitely (no provider is watching). Otherwise the
        wait ends at the next due action — the single fallback or the model
        deadline — or at the delivery-window cadence that re-polls the
        provider, so a request accepted mid-stream is picked up within 60
        seconds even on an idle stream.
        """

        self._poll_operator_handoff()
        latched = self._operator_handoff
        return operator_stream_wait_seconds(
            accepted_at=latched.accepted_at if latched is not None else None,
            now=self._clock(),
            provider_present=self._operator_handoff_provider is not None,
            context_delivered=self._operator_context_delivered,
            begun=self._operator_begun,
            fallback_used=self._operator_fallback_used,
        )

    def _hard_token_limit_reached(self) -> bool:
        return (
            self._token_hard_ceiling_reached
            or self._ledger.budget_tokens >= self._config.max_budget_tokens
        )

    def _operator_fallback_blocked(self) -> bool:
        """Whether the single fallback query would bypass the hard token limit."""

        return self._hard_token_limit_reached()

    def _operator_delivery_label(self) -> str:
        """How the handoff instruction reached the model, if it did.

        Only a main-thread tool boundary or the fallback follow-up counts as
        delivered: a subagent boundary can never perform the handoff.
        """

        if not self._operator_context_delivered:
            return "no"
        if self._operator_delivery_via == "fallback":
            return "fallback"
        return "main-thread tool boundary"

    def _operator_fallback_label(self) -> str:
        """Whether the single fallback follow-up was consumed, and how."""

        if self._operator_fallback_was_blocked:
            return "blocked"
        if self._operator_fallback_used:
            return "fired"
        return "not due"

    def _operator_step_trail(self) -> str:
        """One-line delivered/fallback/begun trail for expiry evidence."""

        begun = "yes" if self._operator_begun else "no"
        return (
            f"delivered={self._operator_delivery_label()}; "
            f"fallback={self._operator_fallback_label()}; "
            f"begun={begun}"
        )

    def _operator_expired_explanation(self) -> str:
        """Explain an operator handoff expiry without misstating the steps.

        The old wording always claimed the model never invoked the handoff
        skill, even when it had begun but not finished before the deadline.
        """

        latched = self._operator_handoff
        request_id = latched.request_id if latched is not None else None
        steps = self._operator_step_trail()
        if self._operator_begun:
            return (
                f"Operator handoff {request_id} reached its"
                f" {_OPERATOR_HANDOFF_MODEL_DEADLINE_SECONDS}-second model"
                " deadline after the model invoked the handoff skill but before"
                f" it finished ({steps})."
            )
        return (
            f"Operator handoff {request_id} reached its"
            f" {_OPERATOR_HANDOFF_MODEL_DEADLINE_SECONDS}-second model"
            " deadline without the model invoking the handoff skill"
            f" ({steps})."
        )

    def _operator_expired_evidence(
        self, observed_models: tuple[str, ...]
    ) -> ModelExecution:
        """Build the ``OPERATOR_HANDOFF_EXPIRED`` evidence for the latched request."""

        return self._evidence(
            ModelExecutionStatus.OPERATOR_HANDOFF_EXPIRED,
            self._operator_expired_explanation(),
            None,
            None,
            observed_models,
        )

    async def _run_operator_fallback(
        self, client: SDKClient, observed_models: list[str]
    ) -> tuple[ResultMessage | None, tuple[str, ...]] | None:
        """Interrupt, drain, and issue the single follow-up handoff query.

        Returns the follow-up terminal result (and merged models) to
        propagate, or ``None`` to keep reading the original stream. A blocked
        fallback (hard token limit) consumes the single attempt without
        querying: the stream's own terminal result then decides the outcome.
        """

        latched = self._operator_handoff
        self._operator_fallback_used = True
        if latched is None:
            return None
        if self._operator_fallback_blocked():
            self._operator_fallback_was_blocked = True
            self._log(
                "operator_handoff_fallback_blocked",
                f"request={latched.request_id}; token budget reached the hard"
                " token limit, so no follow-up query is issued and the stream's"
                " own terminal result decides the outcome",
            )
            return None
        self._operator_context_delivered = True
        self._operator_delivery_via = "fallback"
        self._capture_handoff_baseline()
        self._report_operator("delivered")
        self._log(
            "operator_handoff_fallback",
            f"request={latched.request_id}; the safe boundary was missed, so the"
            " single follow-up handoff prompt is issued",
        )
        await client.interrupt()
        await self._drain(client)
        try:
            await client.query(
                _operator_handoff_followup_prompt(self._issue_number, self._attempt_id)
            )
            followup_terminal, followup_models = await self._receive_terminal(client)
        except Exception:
            return None
        return followup_terminal, tuple([*observed_models, *followup_models])

    @property
    def skill_events(self) -> tuple[SkillEvent, ...]:
        """Return the skill provenance recorded during this execution."""

        return tuple(self._skill_events)

    def _log(self, event: str, detail: str = "", level: str = "INFO") -> None:
        self._event_log(event, detail, level=level, issue_number=self._issue_number)

    def _start_launch_thread(self, hook_input: Any, tool_use_id: str | None) -> None:
        """Start a subagent ledger thread at launch, seeded with its prompt."""

        if tool_use_id is None:
            return
        tool_name = _hook_field(hook_input, "tool_name")
        if tool_name != "Agent" and not (
            tool_name == "Task" and _is_subagent_launch(hook_input)
        ):
            return
        tool_input = _hook_field(hook_input, "tool_input", {})
        prompt = ""
        subagent_type = None
        if isinstance(tool_input, Mapping):
            raw_prompt = tool_input.get("prompt", tool_input.get("description", ""))
            prompt = raw_prompt if isinstance(raw_prompt, str) else ""
            raw_type = tool_input.get("subagent_type")
            subagent_type = raw_type if isinstance(raw_type, str) else None
        self._ensure_ledger_thread(
            tool_use_id, subagent_type=subagent_type, prompt_chars=len(prompt)
        )
        info = self._subagent_info.get(tool_use_id)
        if info is None:
            self._subagent_info[tool_use_id] = {
                "type": subagent_type if isinstance(subagent_type, str) and subagent_type else "unknown",
                "running": True,
            }
            self._subagent_order.append(tool_use_id)
        else:
            info["running"] = True
            if isinstance(subagent_type, str) and subagent_type:
                info["type"] = subagent_type

    def _track_subagent_seen(self, hook_input: Any) -> None:
        """Remember a subagent id seen before the soft-threshold crossing.

        Only pre-crossing ids count as running: after the crossing every
        subagent is stopped, so later ids are recorded as stopped instead
        of re-populating the running set.
        """

        agent_id = _hook_agent_id(hook_input)
        if agent_id is None:
            return
        if agent_id in self._stopped_subagent_ids:
            return
        self._running_subagents.add(agent_id)

    def _stop_running_subagents(self) -> None:
        """Cancel every running subagent and record the cancelled ids."""

        stopped = sorted(self._running_subagents)
        for agent_id in stopped:
            if agent_id not in self._stopped_subagent_ids:
                self._stopped_subagent_ids.append(agent_id)
        self._running_subagents.clear()
        ids_detail = ",".join(stopped)
        self._log(
            "token_soft_threshold_subagents_stopped",
            f"stopped_agent_ids={ids_detail}; count={len(stopped)}; "
            "in-flight subagent tools are denied after the token soft-threshold crossing "
            "and only handoff-related main-thread commands stay allowed.",
        )
        for agent_id in stopped:
            tool_use_id = self._agent_to_tool.get(agent_id)
            if tool_use_id is not None:
                self._finish_subagent(tool_use_id)
        for tool_use_id, info in self._subagent_info.items():
            if info.get("running"):
                self._finish_subagent(tool_use_id)

    def _finish_subagent(self, tool_use_id: str) -> None:
        """Mark one subagent entry finished and settle its ledger thread."""

        info = self._subagent_info.get(tool_use_id)
        if info is not None:
            info["running"] = False
        if self._ledger.has_thread(tool_use_id):
            self._settle_thread_and_log(tool_use_id)

    def _finish_subagent_for_task(self, task_id: str | None) -> None:
        """Finish the subagent entry linked to a background task id, if any."""

        if not isinstance(task_id, str) or not task_id:
            return
        tool_use_id = self._task_tool_links.get(task_id)
        if tool_use_id is None:
            return
        self._finish_subagent(tool_use_id)

    def _mark_all_subagents_finished(self) -> None:
        """Mark every tracked subagent finished at the end of the run.

        Each entry's ledger thread is settled too, so the final telemetry
        view reports no running subagents and every thread has its closing
        ``limits_checked`` entry.
        """

        for tool_use_id in list(self._subagent_info.keys()):
            self._finish_subagent(tool_use_id)

    def _archive_evidence(
        self,
        kind: str,
        content: str,
        *,
        extension: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Write full evidence to the attempt archive; return a reference or None.

        The reference is the bare filename: every archived file, including
        agent_output.json, lives in the same attempt directory, so a
        relative-to-itself path is just the name. ``metadata`` carries the
        contract 1.2 manifest link fields recorded in the per-attempt index
        beside the evidence files (never inside them, so names, bytes and
        ``sha256`` stay unchanged).
        """

        if self._archive is None:
            return None
        self._event_sequence += 1
        filename = f"{self._event_sequence:04d}_{kind}.{extension}"
        self._archive.write_text(filename, content)
        if metadata:
            record = getattr(self._archive, "record_evidence_metadata", None)
            if callable(record):
                try:
                    record(filename, dict(metadata))
                except Exception as error:
                    self._log(
                        "evidence_index_failed",
                        f"{filename}: {type(error).__name__}",
                    )
        return filename

    @staticmethod
    def _evidence_metadata(
        clock: Callable[[], datetime],
        *,
        origin: str,
        conversation: str,
        tool: str | None = None,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        """Build the contract 1.2 manifest link metadata for one evidence file."""

        metadata: dict[str, Any] = {
            "at": _timestamp(clock()),
            "origin": origin,
            "conversation": conversation,
        }
        if isinstance(tool, str) and tool:
            metadata["tool"] = tool
        if isinstance(call_id, str) and call_id:
            metadata["call_id"] = call_id
        return metadata

    async def execute(
        self,
        *,
        issue_body: str,
        working_directory: Path,
        issue_number: int | None = None,
        archive: EvidenceWriter | None = None,
        attempt_id: str | None = None,
        branch: str | None = None,
        base_revision: str | None = None,
    ) -> ModelExecution:
        """Dispatch ``/implement`` and classify its one terminal SDK result."""

        self._skill_events.clear()
        self._review_count = 0
        self._review_nudge_sent = False
        self._issue_number = issue_number
        self._attempt_id = attempt_id
        self._archive = archive
        self._event_sequence = 0
        self._started_at = self._clock()
        self._soft_threshold_crossed = False
        self._soft_threshold_crossed_at_tokens = None
        self._soft_threshold_crossed_at = None
        self._soft_threshold_rule = None
        self._soft_threshold_effective_tokens = None
        self._total_cost_usd = None
        self._token_hard_ceiling_reached = False
        self._handoff_context_delivered = False
        self._handoff_note_committed = False
        self._handoff_baseline_sha = None
        self._handoff_reinject_pending = False
        self._operator_reinject_pending = False
        self._working_directory = working_directory
        self._attempt_branch = branch
        self._attempt_base_revision = base_revision
        self._token_handoff_snapshot = None
        self._running_subagents = set()
        self._stopped_subagent_ids = []
        self._usage_shape_logged = False
        self._reset_ledger_state()
        self._ensure_ledger_thread("main", prompt_chars=len(issue_body))
        self._operator_handoff = None
        self._operator_context_delivered = False
        self._rebase_paused_reminder_logged = False
        self._operator_delivery_via = None
        self._operator_fallback_used = False
        self._operator_fallback_was_blocked = False
        self._operator_begun = False
        self._operator_deadline_expired = False
        self._cli_session_id = None
        self._last_assistant_text = None
        self._edited_files = []
        self._tool_trail = []
        self._tool_pending = {}
        self._bash_history = []
        self._bash_pending = {}
        threshold, rule, reserve_tokens = self._effective_threshold()
        self._log(
            "model_execution_started",
            f"issue_body_length={len(issue_body)}; limits: "
            f"max_budget_usd={self._config.max_budget_usd:.4f}; "
            f"max_budget_tokens={self._config.max_budget_tokens}; "
            f"soft_threshold_tokens={threshold}; "
            f"soft_threshold_percentage={self._config.soft_threshold_percentage}; "
            f"reserve_turns={self._config.handoff_reserve_turns}; "
            f"rule={rule}; "
            f"main_context_tokens={self._latest_main_context_tokens():.0f}; "
            f"reserve_tokens={reserve_tokens}; "
            f"max_turns={self._config.max_turns}; "
            f"timeout_seconds={self._config.model_timeout}",
        )
        # Per-session process marker: child processes inherit it through the
        # CLI environment, so the post-session reap finds them even after
        # reparenting to PID 1 or ``setsid``. The attempt id is stable for
        # the attempt; without one (ad-hoc runs) mint a fresh token so two
        # concurrent sessions never share a marker value.
        session_marker = attempt_id if attempt_id else uuid.uuid4().hex
        client = self._client_factory(
            self._options(working_directory, attempt_marker=session_marker)
        )
        followup_terminal_for_reconciliation: object | None = None
        followup_observed_for_reconciliation: tuple[str, ...] | None = None
        try:
            try:
                await client.connect(f"/implement\n\n{issue_body}")
                await self._refresh_context_usage(client, reason="session_start")
                try:
                    async with asyncio.timeout(self._config.model_timeout):
                        terminal, observed_models = await self._receive_terminal(client)
                except TimeoutError:
                    self._ledger.mark_interrupted()
                    await client.interrupt()
                    await self._drain(client)
                    if self._token_hard_ceiling_reached:
                        return self._hard_ceiling_evidence(None, ())
                    outcome = await self._attempt_handoff_followup(client, ())
                    if outcome.evidence is not None:
                        return outcome.evidence
                    if outcome.terminal is not None:
                        return self._evidence(
                            ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                            "Model execution exceeded MODEL_TIMEOUT and was interrupted.",
                            None,
                            getattr(outcome.terminal, "model_usage", None),
                            outcome.observed_models,
                        )
                    return self._evidence(
                        ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                        "Model execution exceeded MODEL_TIMEOUT and was interrupted.",
                        None,
                        None,
                        outcome.observed_models,
                    )
                if self._token_hard_ceiling_reached:
                    return self._classify(terminal, observed_models)
                if terminal is not None and self._is_model_limit(terminal, observed_models):
                    outcome = await self._attempt_handoff_followup(client, observed_models)
                    if outcome.evidence is not None:
                        return outcome.evidence
                    if outcome.terminal is not None:
                        followup_terminal_for_reconciliation = outcome.terminal
                        followup_observed_for_reconciliation = outcome.observed_models
                elif terminal is not None and self._needs_cost_handoff_followup(
                    terminal, observed_models
                ):
                    self._log(
                        "token_soft_threshold_handoff_followup",
                        "Terminal result arrived after the token soft-threshold"
                        " crossing without a main-thread handoff; issuing the"
                        " single token follow-up handoff prompt.",
                    )
                    outcome = await self._attempt_handoff_followup(
                        client,
                        observed_models,
                        prompt=_cost_handoff_followup_prompt(
                            self._issue_number,
                            self._attempt_id,
                            snapshot=self._token_followup_snapshot(),
                        ),
                        success_explanation=(
                            "Model invoked the handoff skill after a token"
                            " soft-threshold instruction."
                        ),
                        allow_note_commit=True,
                    )
                    if outcome.evidence is not None:
                        return outcome.evidence
                    if outcome.terminal is not None:
                        followup_terminal_for_reconciliation = outcome.terminal
                        followup_observed_for_reconciliation = outcome.observed_models
            finally:
                await self._disconnect_client(client)
                await self._reap_attempt_processes(session_marker)
        except Exception as error:
            return self._evidence(
                ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                f"Claude SDK execution failed: {type(error).__name__}.",
                None,
                None,
                (),
            )

        if terminal is None:
            if self._operator_deadline_expired and self._operator_handoff is not None:
                return self._operator_expired_evidence(observed_models)
            return self._evidence(
                ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                "Claude SDK stream ended without a terminal ResultMessage.",
                None,
                None,
                observed_models,
            )
        if followup_terminal_for_reconciliation is not None:
            return self._classify(
                terminal,
                observed_models,
                followup_terminal=followup_terminal_for_reconciliation,
                followup_observed_models=followup_observed_for_reconciliation,
            )
        return self._classify(terminal, observed_models)

    async def _disconnect_client(self, client: SDKClient) -> None:
        """Disconnect the client without letting a failure mask the attempt's outcome."""

        try:
            await client.disconnect()
        except Exception as error:
            self._log(
                "client_disconnect_failed",
                f"Claude SDK client disconnect failed: {type(error).__name__}.",
            )

    async def _reap_attempt_processes(self, marker_value: str) -> None:
        """Terminate processes this session started, identified by its marker.

        Runs after the client disconnects on every exit path (the ``finally``
        in :meth:`execute`). A failure here is logged and never changes the
        attempt's classified outcome, following the ``_disconnect_client``
        rule. Silence when nothing was left running keeps the event stream
        free of per-attempt noise.
        """

        try:
            reaped = await asyncio.to_thread(
                functools.partial(
                    reap_marked_processes,
                    ATTEMPT_PROCESS_MARKER,
                    marker_value,
                    grace_seconds=ATTEMPT_PROCESS_GRACE_SECONDS,
                )
            )
        except Exception as error:
            self._log(
                "attempt_process_reap_failed",
                f"marker_value={marker_value}; error={error!r}",
                level="WARNING",
            )
            return
        if not reaped:
            return
        sigkill_pids = sorted(entry.pid for entry in reaped if entry.sigkill)
        self._log(
            "attempt_processes_reaped",
            f"reaped={len(reaped)}; "
            f"pids={','.join(str(entry.pid) for entry in reaped)}; "
            f"sigkill_pids={','.join(str(pid) for pid in sigkill_pids) or 'none'}; "
            f"commands={' | '.join(entry.cmdline for entry in reaped)}",
        )

    def _is_model_limit(
        self, terminal: ResultMessage, observed_models: tuple[str, ...]
    ) -> bool:
        """Mirror ``_classify``'s MODEL_LIMIT_REACHED predicate ahead of time.

        Every path that would otherwise classify as MODEL_LIMIT_REACHED
        (turns exceeded, hard budget ceiling, or a bare SDK error result)
        deserves one cooperative handoff attempt before that classification
        is finalised; a model/config mismatch or a plain
        timeout/aborted_* stop reason is an infrastructure problem, not a
        limit the model can hand off from, so those are excluded.
        """

        model_usage = getattr(terminal, "model_usage", None)
        result_models = tuple(model_usage.keys()) if isinstance(model_usage, Mapping) else ()
        all_models = tuple(dict.fromkeys((*observed_models, *result_models)))
        if any(model != self._config.model for model in all_models):
            return False
        stop_reason = getattr(terminal, "stop_reason", None)
        terminal_reason = getattr(terminal, "terminal_reason", None)
        subtype = getattr(terminal, "subtype", None)
        total_cost_usd = getattr(terminal, "total_cost_usd", None)
        if (
            stop_reason == "timeout"
            or (isinstance(stop_reason, str) and stop_reason.startswith("aborted_"))
            or terminal_reason in ("aborted_streaming", "aborted_tools")
        ):
            return False
        if (
            terminal_reason in ("max_turns", "budget_exhausted")
            or subtype in ("error_max_turns", "error_max_budget_usd")
            or stop_reason in ("max_turns_exceeded", "max_budget_usd_exceeded")
            or (
                getattr(terminal, "is_error", False)
                and total_cost_usd is not None
                and total_cost_usd >= self._config.max_budget_usd
            )
        ):
            return True
        return bool(getattr(terminal, "is_error", False))

    def _main_thread_handoff_invoked(self) -> bool:
        """Whether the ``handoff`` skill was invoked in the main thread.

        Subagent skill invocations cannot perform the handoff (they share
        neither the main transcript nor the terminal classification), so only
        main-thread invocations (``agent_id is None``) count.
        """

        return any(
            event.name == "handoff" and event.agent_id is None
            for event in self._skill_events
        )

    def _handoff_note_relpath(self) -> str | None:
        """The issue's handoff note path, or ``None`` when the issue is unknown."""

        if self._issue_number is None:
            return None
        return f".agent/handoff/{self._issue_number}.md"

    def _token_handoff_done(self) -> bool:
        """Whether the token path has handed off: skill invoked or note committed.

        On the token path the main thread has handed off when either it called
        the ``handoff`` skill or a main-thread note commit newer than the
        handoff baseline has been observed. There is no condition on commits
        above the note: the gate stays closed after the note commit, so
        anything above it can only be work that was already uncommitted before
        the threshold (the same as a seal commit), which the note validator
        already accepts.
        """

        if not self._soft_threshold_crossed:
            return False
        return self._main_thread_handoff_invoked() or self._handoff_note_committed

    def _capture_handoff_baseline(self) -> None:
        """Remember HEAD while a handoff is pending so the note commit is detectable.

        Only a note commit newer than this baseline counts (and closes the
        session), so a note carried over from an earlier round of a continued
        branch never counts. Best-effort: when git cannot report HEAD the
        baseline stays ``None`` and the gate fails closed until it can.
        """

        if self._handoff_baseline_sha is not None or self._working_directory is None:
            return
        self._handoff_baseline_sha = (
            _run_snapshot_git(self._working_directory, "rev-parse", "HEAD") or None
        )

    def _confirmed_handoff_note_revision(self) -> str | None:
        """The newest note-touching commit since the handoff baseline, if any.

        Position check only (the path gained a commit newer than the
        baseline); content validation stays with finalization. ``None`` when
        the issue, the working directory, or the baseline is unknown, or when
        git reports no such commit: the gate fails closed in every case.
        """

        relpath = self._handoff_note_relpath()
        if (
            relpath is None
            or self._working_directory is None
            or self._handoff_baseline_sha is None
        ):
            return None
        output = _run_snapshot_git(
            self._working_directory,
            "log",
            "--format=%H",
            f"{self._handoff_baseline_sha}..HEAD",
            "--",
            relpath,
        )
        if not output:
            return None
        return output.splitlines()[0].strip() or None

    def _arm_handoff_reinject_after_compaction(self) -> None:
        """Re-send a pending handoff instruction at the next tool boundary.

        A compaction inside the handoff window erases the instruction from
        the model's context while the runner's flags survive: without a
        re-send the model resumes implementing (or deletes its own
        uncommitted note) under a gate it no longer understands. Arming here
        covers both the not-yet-delivered case (harmless: the ordinary
        delivery is still pending) and the delivered-but-uncommitted case.
        """

        if self._handoff_note_committed:
            return
        if self._soft_threshold_crossed and self._handoff_context_delivered:
            if not self._handoff_reinject_pending:
                self._handoff_reinject_pending = True
                self._log(
                    "token_soft_threshold_handoff_reinject_pending",
                    "context compacted while the token handoff note was still"
                    " uncommitted; the handoff instruction will be re-sent at"
                    " the next tool boundary",
                )
        if self._operator_context_delivered and not self._operator_begun:
            if not self._operator_reinject_pending:
                self._operator_reinject_pending = True
                self._log(
                    "operator_handoff_reinject_pending",
                    "context compacted while the operator handoff note was still"
                    " uncommitted; the handoff instruction will be re-sent at"
                    " the next main-thread tool boundary",
                )

    def _observe_handoff_note_commit(self, hook_input: Any) -> None:
        """Record the handoff note commit once it lands on the branch.

        Every model commit goes through the observed ``Bash`` tool, so a
        main-thread command mentioning ``commit`` while a handoff is pending
        is the only moment the runner needs to re-check git. The branch state
        (not the command text) decides: only a commit touching the note path
        newer than the handoff baseline counts. The gate stays closed after
        the commit until the attempt ends, and the next main-thread result
        ends the session. Recording the commit also clears any armed
        re-injection.
        """

        if self._handoff_note_committed:
            return
        if not self._soft_threshold_crossed and not self._operator_context_delivered:
            return
        if not _is_main_thread(hook_input):
            return
        if _hook_field(hook_input, "tool_name") != "Bash":
            return
        tool_input = _hook_field(hook_input, "tool_input", {})
        command = tool_input.get("command") if isinstance(tool_input, Mapping) else None
        if not isinstance(command, str) or "commit" not in command:
            return
        revision = self._confirmed_handoff_note_revision()
        if revision is None:
            return
        self._handoff_note_committed = True
        self._handoff_reinject_pending = False
        self._operator_reinject_pending = False
        self._log(
            "token_soft_threshold_handoff_note_committed"
            if self._soft_threshold_crossed
            else "operator_handoff_note_committed",
            f"revision={revision}; note={self._handoff_note_relpath()}",
        )

    def _maybe_rebase_paused_context(self) -> str | None:
        """The paused-rebase reminder, or ``None`` when no reminder is due.

        Sent after every tool call (main thread and subagents) while the
        attempt workspace holds a paused rebase, so a model that staged its
        resolution cannot drift into issue work with the rebase still paused.
        Suppressed once the soft threshold has crossed or an Operator Handoff
        context was delivered: those gates' handoff allowlist does not permit
        ``git rebase``, so the reminder would contradict them, and finishing
        the rebase is then the runtime's job (ADR 0011). The first reminder
        of a run emits one observability event; later ones are silent. Never
        raises: a workspace state that cannot be read falls back to no
        reminder.
        """

        if self._soft_threshold_crossed or self._operator_context_delivered:
            return None
        paused, remaining, total = _paused_rebase_state(self._working_directory)
        if not paused:
            return None
        if not self._rebase_paused_reminder_logged:
            self._rebase_paused_reminder_logged = True
            if remaining is not None:
                detail = f"remaining_picks={remaining}"
                if total is not None:
                    detail += f"; total_picks={total}"
            else:
                detail = "remaining_picks=unknown"
            self._log(_REBASE_PAUSED_REMINDER_EVENT, detail)
        return _paused_rebase_reminder(remaining, total)

    def _build_token_snapshot(self) -> str:
        """Collect the branch state for the two-call token handoff, now."""

        return _token_handoff_snapshot(
            self._working_directory,
            branch=self._attempt_branch,
            base_revision=self._attempt_base_revision,
            issue_number=self._issue_number,
            attempt_id=self._attempt_id,
        )

    def _token_followup_snapshot(self) -> str:
        """The branch state for the single token follow-up, collected fresh.

        Every snapshot handed to the model reflects the branch at the moment
        it is sent: a commit that landed alongside the injection is already
        on the branch when the follow-up header is computed, so naming it is
        right (the note sits on top of it), and work the model committed
        after the injection is named instead of the stale injection-time
        HEAD. The stored injection snapshot is refreshed as a side effect so
        late readers still see the latest state.
        """

        self._token_handoff_snapshot = self._build_token_snapshot()
        return self._token_handoff_snapshot

    def _cost_followup_blocked(self) -> bool:
        """Whether the cost follow-up would bypass the hard token limit."""

        return self._hard_token_limit_reached()

    def _cost_followup_cannot_fit(self) -> bool:
        """Whether one more main-thread response would overrun the hard ceiling.

        The follow-up's first response is estimated at no less than the main
        context, so a remaining budget below it would trip the hard ceiling
        before the model could act; the system-written handoff is used instead.
        """

        if not self._ledger.has_thread("main"):
            return False
        remaining = self._config.max_budget_tokens - self._ledger.budget_tokens
        main_context = self._ledger.context_tokens("main")
        if remaining >= main_context:
            return False
        self._log(
            "token_soft_threshold_handoff_followup_blocked",
            f"remaining_budget_tokens={remaining:.0f} is below"
            f" main_context_tokens={main_context:.0f}, so the follow-up could not"
            " complete one response; the system-written handoff is used instead",
        )
        return True

    def _needs_cost_handoff_followup(
        self, terminal: ResultMessage, observed_models: tuple[str, ...]
    ) -> bool:
        """Whether a clean terminal result after the crossing deserves one handoff chance.

        Only ordinary successful-looking results qualify: limits already got
        their follow-up above (``elif``), errors/timeouts/aborts and model
        mismatches are not handoff-able successes, and a follow-up past the
        hard token limit would itself bypass the budget.
        """

        if self._token_handoff_done():
            return False
        if not self._soft_threshold_crossed:
            return False
        if self._cost_followup_blocked():
            self._log(
                "token_soft_threshold_handoff_followup_blocked",
                "token budget reached the hard token limit, so no token"
                " follow-up query is issued and the terminal result decides"
                " the outcome",
            )
            return False
        if self._cost_followup_cannot_fit():
            return False
        if getattr(terminal, "is_error", False):
            return False
        stop_reason = getattr(terminal, "stop_reason", None)
        if stop_reason == "timeout" or (
            isinstance(stop_reason, str) and stop_reason.startswith("aborted_")
        ):
            return False
        if getattr(terminal, "terminal_reason", None) in (
            "aborted_streaming",
            "aborted_tools",
        ):
            return False
        model_usage = getattr(terminal, "model_usage", None)
        result_models = (
            tuple(model_usage.keys()) if isinstance(model_usage, Mapping) else ()
        )
        all_models = tuple(dict.fromkeys((*observed_models, *result_models)))
        if any(model != self._config.model for model in all_models):
            return False
        return True

    @dataclass
    class _HandoffFollowupOutcome:
        """Result of the single same-client handoff follow-up query.

        ``evidence`` is the HANDOFF_REQUESTED evidence when the model handed
        off during the follow-up, otherwise ``None``. ``terminal`` is the
        follow-up's terminal ``ResultMessage`` when one was produced,
        regardless of whether a handoff happened: its ``model_usage`` is the
        cumulative session usage and must be used for reconciliation even
        when the outcome classification still comes from the pre-follow-up
        terminal. ``observed_models`` merges the pre-follow-up observed
        models with the follow-up's. When no terminal was produced the
        ledger's follow-up estimates are flagged interrupted so they are
        excluded from ``mode``/``error_ratio`` like other interrupted
        responses.
        """

        evidence: ModelExecution | None
        terminal: object | None
        observed_models: tuple[str, ...]

    async def _attempt_handoff_followup(
        self,
        client: SDKClient,
        observed_models: tuple[str, ...],
        *,
        prompt: str | None = None,
        success_explanation: str = (
            "Model invoked the handoff skill after reaching a turns/timeout limit."
        ),
        allow_note_commit: bool = False,
    ) -> _HandoffFollowupOutcome:
        """Best-effort same-client follow-up after a turns/timeout/token limit.

        ``evidence`` is HANDOFF_REQUESTED only when the model actually handed
        off in the main thread during the follow-up (the ``handoff`` skill
        invocation; on the token path a note commit made during the follow-up
        counts as success too when ``allow_note_commit`` holds); otherwise it
        is ``None`` and the caller falls back to its ordinary limit
        classification. ``terminal`` is still the follow-up's terminal
        ``ResultMessage`` whenever one was produced, so the caller can
        reconcile against its cumulative ``model_usage``. This never retries:
        a follow-up that fails or times out is itself evidence that handoff is
        not achievable right now.
        """

        if prompt is None:
            prompt = _limit_handoff_followup_prompt(self._issue_number, self._attempt_id)
        try:
            await client.query(prompt)
            async with asyncio.timeout(_HANDOFF_FOLLOWUP_TIMEOUT):
                followup_terminal, followup_models = await self._receive_terminal(client)
        except Exception:
            self._ledger.mark_interrupted()
            return self._HandoffFollowupOutcome(None, None, observed_models)
        if followup_terminal is None:
            self._ledger.mark_interrupted()
            return self._HandoffFollowupOutcome(
                None, None, tuple(dict.fromkeys((*observed_models, *followup_models)))
            )
        all_models = tuple(dict.fromkeys((*observed_models, *followup_models)))
        skill_invoked = self._main_thread_handoff_invoked()
        note_committed = allow_note_commit and self._handoff_note_committed
        if not (skill_invoked or note_committed):
            self._note_terminal(followup_terminal)
            return self._HandoffFollowupOutcome(None, followup_terminal, all_models)
        self._note_terminal(followup_terminal)
        if note_committed and not skill_invoked:
            explanation = (
                "Model committed the handoff note after a token"
                " soft-threshold instruction."
            )
        else:
            explanation = success_explanation
        evidence = self._evidence(
            ModelExecutionStatus.HANDOFF_REQUESTED,
            explanation,
            followup_terminal.stop_reason,
            getattr(followup_terminal, "model_usage", None),
            all_models,
        )
        return self._HandoffFollowupOutcome(evidence, followup_terminal, all_models)

    def _options(
        self, working_directory: Path, *, attempt_marker: str | None = None
    ) -> ClaudeAgentOptions:
        settings_sources = ["user"]
        if self._config.agent_trust_project_settings:
            settings_sources.append("project")
        return ClaudeAgentOptions(
            model=self._config.model,
            fallback_model=None,
            permission_mode="bypassPermissions",
            max_turns=self._config.max_turns,
            max_budget_usd=self._config.max_budget_usd,
            include_partial_messages=True,
            cwd=working_directory,
            cli_path=self._cli_path,
            env=_model_environment(self._config, attempt_marker),
            setting_sources=settings_sources,
            strict_mcp_config=self._config.agent_trust_project_settings,
            extra_args={"disable-all-hooks": None}
            if self._config.agent_trust_project_settings
            else {},
            skills=_SKILLS,
            hooks={
                "PreToolUse": [
                    HookMatcher(hooks=[self._guard_and_record_pre_tool_use])
                ],
                "PostToolUse": [HookMatcher(hooks=[self._record_post_tool_use])],
                "Stop": [HookMatcher(hooks=[self._gate_review_on_stop])],
            },
        )

    async def _receive_terminal(
        self, client: SDKClient
    ) -> tuple[ResultMessage | None, tuple[str, ...]]:
        observed_models: list[str] = []
        stream = _message_stream(client)
        # Background subagents (``Agent`` tool calls run asynchronously by
        # default) keep the execution open: a ``ResultMessage`` that arrives
        # while any are still active is deferred, not terminal. Task ids join
        # on ``TaskStartedMessage`` and leave on a terminal status from either
        # a ``TaskNotificationMessage`` or a ``TaskUpdatedMessage`` — either
        # message can be the only terminal signal for a task.
        background_pending: dict[str, dict[str, str | None]] = {}
        background_finished: list[dict[str, str | None]] = []
        deferred_results = 0
        model_turn_after_defer = False
        background_followup_sent = False
        shell_followup_sent = False
        deferred_result: Any = None
        grace_started: float | None = None
        # One pending ``__anext__()`` shared across loop iterations: waiting
        # for it with ``asyncio.wait`` (instead of ``asyncio.timeout``) lets
        # operator boundaries pass without cancelling the generator, which
        # would close it and end the stream with ``StopAsyncIteration``.
        pending: asyncio.Task | None = None
        try:
            while True:
                action = self._operator_due_action()
                if action == "fallback":
                    await _cancel_stream_wait(pending)
                    pending = None
                    outcome = await self._run_operator_fallback(client, observed_models)
                    if outcome is not None:
                        return outcome
                    continue
                if action == "expire":
                    await _cancel_stream_wait(pending)
                    pending = None
                    self._ledger.mark_interrupted()
                    await client.interrupt()
                    await self._drain(client)
                    self._operator_deadline_expired = True
                    self._log(
                        "operator_handoff_model_deadline_expired",
                        f"request={self._operator_handoff.request_id if self._operator_handoff else None}; "
                        f"deadline_seconds={_OPERATOR_HANDOFF_MODEL_DEADLINE_SECONDS}; "
                        f"{self._operator_step_trail()}",
                    )
                    self._mark_all_subagents_finished()
                    return None, tuple(observed_models)
                if (
                    grace_started is not None
                    and self._deferring_task_ids(background_pending)
                    and time.monotonic() - grace_started
                    >= self._config.background_task_grace_seconds
                ):
                    await _cancel_stream_wait(pending)
                    pending = None
                    await self._stop_background_tasks(
                        client,
                        self._deferring_task_ids(background_pending),
                        f"grace of {self._config.background_task_grace_seconds}s expired "
                        "with deferring tasks still pending",
                        waited=time.monotonic() - grace_started,
                    )
                    for task_id in self._deferring_task_ids(background_pending):
                        background_pending.pop(task_id, None)
                    resumed = await self._maybe_background_followup(
                        client,
                        self._deferring_pending(background_pending),
                        background_finished,
                        deferred_results,
                        model_turn_after_defer,
                        background_followup_sent,
                    )
                    if resumed is not None:
                        stream = resumed
                        background_followup_sent = True
                        continue
                    await self._stop_background_tasks(
                        client,
                        sorted(background_pending),
                        "result is terminal; background tasks still running",
                    )
                    self._mark_all_subagents_finished()
                    return deferred_result, tuple(observed_models)
                wait = self._operator_stream_wait()
                if grace_started is not None and self._deferring_task_ids(background_pending):
                    remaining = max(
                        self._config.background_task_grace_seconds
                        - (time.monotonic() - grace_started),
                        0.0,
                    )
                    wait = remaining if wait is None else min(wait, remaining)
                if pending is None:
                    pending = asyncio.ensure_future(stream.__anext__())
                if wait is None:
                    try:
                        message = await pending
                    except StopAsyncIteration:
                        pending = None
                        resumed = await self._maybe_background_followup(
                            client,
                            self._deferring_pending(background_pending),
                            background_finished,
                            deferred_results,
                            model_turn_after_defer,
                            background_followup_sent,
                        )
                        if resumed is None:
                            self._mark_all_subagents_finished()
                            return None, tuple(observed_models)
                        stream = resumed
                        background_followup_sent = True
                        continue
                    pending = None
                else:
                    done, _ = await asyncio.wait({pending}, timeout=wait)
                    if not done:
                        # Operator boundary reached; the generator stays alive.
                        continue
                    task, pending = pending, None
                    try:
                        message = task.result()
                    except StopAsyncIteration:
                        resumed = await self._maybe_background_followup(
                            client,
                            self._deferring_pending(background_pending),
                            background_finished,
                            deferred_results,
                            model_turn_after_defer,
                            background_followup_sent,
                        )
                        if resumed is None:
                            self._mark_all_subagents_finished()
                            return None, tuple(observed_models)
                        stream = resumed
                        background_followup_sent = True
                        continue
                self._record_cli_session_id(message)
                if isinstance(message, SystemMessage) and message.subtype == "compact_boundary":
                    self._log_context_compacted(message)
                    self._arm_handoff_reinject_after_compaction()
                    await self._refresh_context_usage(client, reason="compaction")
                    self._publish_attempt_view()
                had_pending_background = bool(background_pending)
                if self._observe_background_task(
                    message, background_pending, background_finished
                ):
                    if (
                        had_pending_background
                        and not background_pending
                        and deferred_results
                    ):
                        self._log(
                            "background_tasks_settled",
                            f"pending_task_ids=none; finished_task_ids="
                            f"{','.join(sorted(entry['task_id'] for entry in background_finished if entry['task_id']))}; "
                            "every background task reached a terminal status",
                        )
                elif isinstance(message, ResultMessage) or _looks_like_result(message):
                    deferring = self._deferring_task_ids(background_pending)
                    if deferring and not self._handoff_note_committed:
                        self._settle_all_threads_and_log()
                        deferred_results += 1
                        deferred_result = message
                        if grace_started is None:
                            grace_started = time.monotonic()
                        self._log(
                            "background_result_deferred",
                            f"pending_task_ids={','.join(deferring)}; "
                            f"deferred_results={deferred_results}; the result is not "
                            "terminal while background tasks are still running",
                        )
                        continue
                    self._settle_all_threads_and_log()
                    resumed = await self._maybe_background_shell_followup(
                        client,
                        background_pending,
                        message,
                        tuple(observed_models),
                        shell_followup_sent,
                        background_followup_sent,
                    )
                    if resumed is not None:
                        stream = resumed
                        shell_followup_sent = True
                        continue
                    await self._stop_background_tasks(
                        client,
                        sorted(background_pending),
                        "result is terminal; background tasks still running",
                    )
                    self._mark_all_subagents_finished()
                    return message, tuple(observed_models)
                elif isinstance(message, AssistantMessage):
                    if deferred_results:
                        model_turn_after_defer = True
                    response_origin, response_conversation = self._invocation_thread(
                        getattr(message, "parent_tool_use_id", None)
                    )
                    for block in message.content:
                        if isinstance(block, TextBlock) and block.text.strip():
                            self._log(
                                "model_response",
                                self._model_response_detail(
                                    block.text,
                                    origin=response_origin,
                                    conversation=response_conversation,
                                ),
                            )
                    self._observe_assistant_message(message)
                elif isinstance(message, StreamEvent):
                    self._observe_stream_event(message)
                elif isinstance(message, UserMessage):
                    self._observe_user_message(message)
                if self._token_hard_ceiling_reached:
                    self._ledger.mark_interrupted()
                    await client.interrupt()
                    drained = await self._drain(client)
                    self._settle_all_threads_and_log()
                    self._mark_all_subagents_finished()
                    return drained, tuple(observed_models)
                model = getattr(message, "model", None)
                if isinstance(model, str):
                    observed_models.append(model)
        finally:
            # The outer model-timeout/follow-up timeout may cancel this method
            # while a ``__anext__()`` is still pending; never leave it dangling.
            await _cancel_stream_wait(pending)

    @classmethod
    def _deferring_pending(
        cls, pending: dict[str, dict[str, str | None]]
    ) -> dict[str, dict[str, str | None]]:
        return {task_id: pending[task_id] for task_id in cls._deferring_task_ids(pending)}

    @staticmethod
    def _deferring_task_ids(pending: dict[str, dict[str, str | None]]) -> list[str]:
        return sorted(
            task_id
            for task_id, detail in pending.items()
            if detail.get("task_type") in DEFERRING_TASK_TYPES
        )

    async def _stop_background_tasks(
        self,
        client: SDKClient,
        task_ids: list[str],
        reason: str,
        *,
        waited: float | None = None,
    ) -> None:
        """Stop the given background tasks; a failing stop never fails the attempt."""

        if not task_ids:
            return
        stopped: list[str] = []
        for task_id in task_ids:
            try:
                await client.stop_task(task_id)
                stopped.append(task_id)
            except Exception as error:
                self._log(
                    "background_task_stop_failed",
                    f"task_id={task_id}; error={error!r}",
                    level="WARNING",
                )
        waited_detail = f"; waited_seconds={waited:.1f}" if waited is not None else ""
        self._log(
            "background_tasks_stopped",
            f"task_ids={','.join(stopped)}{waited_detail}; reason={reason}",
        )
        for task_id in stopped:
            self._finish_subagent_for_task(task_id)

    def _observe_background_task(
        self,
        message: object,
        pending: dict[str, dict[str, str | None]],
        finished: list[dict[str, str | None]],
    ) -> bool:
        """Track one background-task lifecycle message; True when handled.

        ``pending`` maps active task ids to their (initially empty) detail;
        ``finished`` accumulates one summary entry per settled task for the
        wake-up follow-up prompt. A terminal status on either a
        ``TaskNotificationMessage`` or a ``TaskUpdatedMessage`` settles the
        task; anything else leaves the sets untouched.
        """

        if isinstance(message, TaskStartedMessage):
            if message.task_id:
                detail: dict[str, str | None] = {"task_type": message.task_type}
                description = getattr(message, "description", None)
                if isinstance(description, str) and description:
                    detail["description"] = description
                pending.setdefault(message.task_id, detail)
                tool_use_id = getattr(message, "tool_use_id", None)
                if isinstance(tool_use_id, str) and tool_use_id:
                    self._task_tool_links[message.task_id] = tool_use_id
            return True
        if isinstance(message, TaskNotificationMessage):
            if message.status in TERMINAL_TASK_STATUSES:
                self._record_background_finished(
                    finished, message.task_id, message.summary, message.output_file
                )
                pending.pop(message.task_id, None)
                tool_use_id = getattr(message, "tool_use_id", None)
                if (
                    isinstance(message.task_id, str)
                    and message.task_id
                    and isinstance(tool_use_id, str)
                    and tool_use_id
                ):
                    self._task_tool_links[message.task_id] = tool_use_id
                    self._finish_subagent(tool_use_id)
                else:
                    self._finish_subagent_for_task(message.task_id)
            return True
        if isinstance(message, TaskUpdatedMessage):
            status = message.status
            if status is None:
                patch = message.patch
                if isinstance(patch, Mapping):
                    candidate = patch.get("status")
                    status = candidate if isinstance(candidate, str) else None
            if status is not None and status in TERMINAL_TASK_STATUSES:
                self._record_background_finished(finished, message.task_id, None, None)
                pending.pop(message.task_id, None)
                self._finish_subagent_for_task(message.task_id)
            return True
        return False

    @staticmethod
    def _record_background_finished(
        finished: list[dict[str, str | None]],
        task_id: str | None,
        summary: str | None,
        output_file: str | None,
    ) -> None:
        """Append one settled-task entry, keeping one entry per task id."""

        if not task_id:
            return
        if any(entry.get("task_id") == task_id for entry in finished):
            return
        finished.append(
            {"task_id": task_id, "summary": summary, "output_file": output_file}
        )

    async def _maybe_background_followup(
        self,
        client: SDKClient,
        pending: dict[str, dict[str, str | None]],
        finished: list[dict[str, str | None]],
        deferred_results: int,
        model_turn_after_defer: bool,
        followup_sent: bool,
    ) -> Any | None:
        """Send the single wake-up follow-up after settled background tasks.

        Returns a fresh message stream when the follow-up is issued (the
        caller keeps reading from it), else ``None`` to end the execution.
        The follow-up fires at most once per receive loop, only after at
        least one result was deferred, every pending task settled, and the
        stream then ended without the model starting a new turn on its own.
        """

        if (
            followup_sent
            or pending
            or not finished
            or not deferred_results
            or model_turn_after_defer
        ):
            return None
        prompt = _background_tasks_followup_prompt(finished)
        self._log(
            "background_tasks_followup",
            f"task_ids={','.join(sorted(entry['task_id'] for entry in finished if entry['task_id']))}; "
            "no new model turn followed the settled background tasks, so a "
            "single wake-up prompt is issued",
        )
        await client.query(prompt)
        return _message_stream(client)

    async def _maybe_background_shell_followup(
        self,
        client: SDKClient,
        pending: dict[str, dict[str, str | None]],
        terminal: Any,
        observed_models: tuple[str, ...],
        shell_followup_sent: bool,
        deferring_followup_sent: bool,
    ) -> Any | None:
        """Send the single wake-up follow-up for still-running background shells.

        Shells and monitors (anything outside ``DEFERRING_TASK_TYPES``) never
        defer a terminal result, so without this the execution would stop them
        at once and the model — which expects a wake-up notification that never
        comes — would leave review and the final gates undone. The follow-up
        names the pending tasks and tells the model plainly that they will not
        report back, so it must wait for them in the foreground and then finish
        the workflow. Returns a fresh message stream when issued (the caller
        keeps reading from it), else ``None`` to end the execution as today.
        Fires at most once per receive loop.
        """

        if shell_followup_sent or deferring_followup_sent:
            return None
        non_deferring = sorted(
            task_id
            for task_id, detail in pending.items()
            if detail.get("task_type") not in DEFERRING_TASK_TYPES
        )
        if not non_deferring:
            return None
        if sorted(pending) != non_deferring:
            return None
        if self._review_count > 0:
            return None
        if self._handoff_note_committed:
            return None
        if self._soft_threshold_crossed:
            return None
        if self._hard_token_limit_reached():
            return None
        if (
            self._operator_handoff is not None
            or self._operator_begun
            or self._operator_context_delivered
        ):
            return None
        if self._is_model_limit(terminal, observed_models):
            return None
        prompt = _background_shells_followup_prompt(
            {task_id: pending[task_id] for task_id in non_deferring}
        )
        self._log(
            "background_shells_followup",
            f"task_ids={','.join(non_deferring)}; "
            "a terminal result arrived while only non-deferring background "
            "tasks were still running, so a single wake-up prompt is issued",
        )
        await client.query(prompt)
        return _message_stream(client)

    def _log_usage_shape(self, usage: Any) -> None:
        if not self._usage_shape_logged:
            self._usage_shape_logged = True
            self._log("model_usage_shape", f"usage={usage!r}")

    def _ensure_ledger_thread(
        self, thread_id: str, *, subagent_type: str | None = None, prompt_chars: int = 0
    ) -> None:
        """Start a ledger thread on first sight (``main`` or ``parent_tool_use_id``)."""

        if thread_id in self._ledger_threads:
            return
        self._ledger.start_thread(
            thread_id,
            kind="main" if thread_id == "main" else "subagent",
            prompt_chars=prompt_chars,
            subagent_type=subagent_type,
        )
        self._ledger_threads.add(thread_id)

    def _assistant_response_id(self, message: AssistantMessage, thread_id: str) -> str:
        """Stable response id: the API message id, else one id per message."""

        message_id = getattr(message, "message_id", None)
        if isinstance(message_id, str) and message_id:
            return message_id
        uuid = getattr(message, "uuid", None)
        if isinstance(uuid, str) and uuid:
            return uuid
        self._auto_response_seq += 1
        return f"auto-{thread_id}-{self._auto_response_seq}"

    def _observe_assistant_message(self, message: AssistantMessage) -> None:
        """Feed one streamed assistant message into the token ledger.

        The response is counted as an estimate on first sight; reported
        usage (here or stashed from an earlier ``message_delta``) replaces
        the estimate per category by max, keyed by response id.
        """

        thread_id = getattr(message, "parent_tool_use_id", None) or "main"
        self._ensure_ledger_thread(thread_id)
        response_id = self._assistant_response_id(message, thread_id)
        content = getattr(message, "content", [])
        usage = getattr(message, "usage", None)
        if thread_id == "main":
            self._record_last_assistant_text(content)
        self._ledger.observe_response(thread_id, response_id, _content_chars(content))
        self._counted_response_ids.add((thread_id, response_id))
        if isinstance(usage, Mapping):
            self._ledger.observe_usage(thread_id, response_id, usage)
        pending = self._pending_usage.pop((thread_id, response_id), None)
        if pending:
            self._ledger.observe_usage(thread_id, response_id, pending)
        self._log_usage_shape(usage)
        self._after_ledger_update(thread_id)

    def _observe_stream_event(self, message: StreamEvent) -> None:
        """Merge streamed ``message_delta`` usage into the ledger.

        The response id comes from that stream's ``message_start``. A delta
        for a response not yet counted (it arrives just after PreToolUse,
        before the response's ``AssistantMessage``) is stashed until the
        response is counted; a delta with no ``message_start`` is ignored.
        """

        event = getattr(message, "event", None)
        if not isinstance(event, Mapping):
            return
        event_type = event.get("type")
        thread_id = getattr(message, "parent_tool_use_id", None) or "main"
        self._ensure_ledger_thread(thread_id)
        if event_type == "message_start":
            inner = event.get("message")
            if isinstance(inner, Mapping):
                response_id = inner.get("id")
                if isinstance(response_id, str) and response_id:
                    self._stream_response_ids[thread_id] = response_id
        elif event_type == "message_delta":
            usage = event.get("usage")
            if not isinstance(usage, Mapping):
                return
            response_id = self._stream_response_ids.get(thread_id)
            if response_id is None:
                return
            if (thread_id, response_id) in self._counted_response_ids:
                self._ledger.observe_usage(thread_id, response_id, usage)
            else:
                pending = self._pending_usage.setdefault(
                    (thread_id, response_id),
                    {category: 0 for category in USAGE_CATEGORIES},
                )
                for category in USAGE_CATEGORIES:
                    reported = usage.get(category, 0)
                    pending[category] = max(
                        pending[category], int(reported or 0)
                    )
            self._after_ledger_update(thread_id)

    def _observe_user_message(self, message: UserMessage) -> None:
        """Grow the thread context with a streamed tool result / user message."""

        thread_id = getattr(message, "parent_tool_use_id", None) or "main"
        self._ensure_ledger_thread(thread_id)
        for tool_use_id, raw_content in _tool_results(getattr(message, "content", "")):
            is_async, agent_id = _parse_async_ack(raw_content)
            if is_async:
                # A background launch acknowledgement is not the subagent's
                # final answer: keep it running and leave its ledger thread
                # open so later streaming keeps updating its reading.
                info = self._subagent_info.get(tool_use_id)
                if info is not None:
                    info["running"] = True
                    if agent_id is not None:
                        info["agent_id"] = agent_id
                        self._agent_to_tool[agent_id] = tool_use_id
                continue
            # A Task tool result ends its subagent thread: settle the
            # subagent's final response before the main-thread event is
            # applied, so its entry carries the subagent thread (not main)
            # with its own reading.
            if tool_use_id != thread_id and self._ledger.has_thread(tool_use_id):
                self._settle_thread_and_log(tool_use_id)
            info = self._subagent_info.get(tool_use_id)
            if info is not None:
                info["running"] = False
        self._ledger.observe_input(thread_id, _content_chars(getattr(message, "content", "")))
        self._after_ledger_update(thread_id)

    def _after_ledger_update(self, thread_id: str) -> None:
        """Check the soft threshold and log settled responses after any ledger mutation."""

        self._check_limits(thread_id)

        notice = self._ledger.first_settled_without_usage
        if notice is not None and not self._degraded_logged:
            self._degraded_logged = True
            self._log(
                "token_estimate_degraded",
                f"thread={notice.thread}; subagent_type={notice.subagent_type}; "
                f"estimated_tokens={self._ledger.estimated_tokens:.0f}",
                level="WARNING",
            )
        self._log_newly_settled(thread_id, self._ledger.settled_response_ids(thread_id))
        self._check_prompt_cache()

    def _settle_thread_and_log(self, thread_id: str) -> None:
        """Settle one thread's in-flight response and log its entry."""

        self._log_newly_settled(thread_id, self._ledger.settle_thread(thread_id))

    def _settle_all_threads_and_log(self) -> None:
        """Settle every thread's in-flight response at the terminal result.

        Each thread's last response would otherwise never see another event
        on its thread (main's terminal response; each subagent's final
        response). Interrupted in-flight responses stay unsettled and get no
        entry. Only ``limits_checked`` logging runs here: settling changes no
        budget figure, so thresholds, degradation and reconciliation are
        untouched.
        """

        for settled_thread_id, response_ids in self._ledger.settle_all_threads().items():
            self._log_newly_settled(settled_thread_id, response_ids)

    def _log_newly_settled(self, thread_id: str, response_ids: Iterable[str]) -> None:
        """Log one ``limits_checked`` entry per newly settled response, once."""

        for response_id in response_ids:
            if (thread_id, response_id) not in self._limits_logged:
                self._limits_logged.add((thread_id, response_id))
                self._log("limits_checked", self._token_limits_detail(thread_id, response_id))

    def _token_limits_detail(self, thread_id: str, response_id: str) -> str:
        # Report the settled response's own figures, captured before the
        # event that settled it was applied. The live ledger already carries
        # the next response's estimate (or tool-input growth) at log time.
        reading = self._ledger.settled_reading(thread_id, response_id)
        if reading is not None:
            budget = reading.budget_tokens
            measured = reading.measured_tokens
            estimated = reading.estimated_tokens
            main_context = reading.main_context_tokens
            turns = reading.main_response_count
        else:
            budget = self._ledger.budget_tokens
            measured = self._ledger.measured_tokens
            estimated = self._ledger.estimated_tokens
            if self._ledger.has_thread("main"):
                main_context = self._ledger.context_tokens("main")
                turns = self._ledger.response_count("main")
            else:
                main_context = 0.0
                turns = 0
        effective, rule, reserve_tokens = self._config.effective_soft_threshold(main_context)
        detail = (
            f"thread={thread_id}; "
            f"budget_tokens={budget:.0f}; "
            f"measured_tokens={measured:.0f}; "
            f"estimated_tokens={estimated:.0f}; "
            f"soft_threshold_tokens={effective}; "
            f"rule={rule}; "
            f"reserve_turns={self._config.handoff_reserve_turns}; "
            f"reserve_tokens={reserve_tokens}; "
            f"max_budget_tokens={self._config.max_budget_tokens}; "
            f"main_context_tokens={main_context:.0f}; "
            f"turns={turns}; "
            f"max_turns={self._config.max_turns}; "
            f"elapsed_seconds={self._elapsed_seconds()}; "
            f"timeout_seconds={self._config.model_timeout}"
        )
        metrics = self._ledger.response_cache_metrics(thread_id, response_id)
        if metrics is None:
            return detail
        miss = "excluded" if metrics.miss_tokens is None else metrics.miss_tokens
        return (
            f"{detail}; input_tokens={metrics.input_tokens}; "
            f"cache_read_tokens={metrics.cache_read_tokens}; "
            f"cache_creation_tokens={metrics.cache_creation_tokens}; "
            f"cache_hit_rate={_round_ratio(metrics.hit_rate)}; "
            f"cache_miss_tokens={miss}"
        )

    def _check_prompt_cache(self) -> None:
        """Warn once if the cache is ineffective over the first K measured main responses."""

        k = PROMPT_CACHE_MIN_MEASURED_RESPONSES
        if self._cache_warning_evaluated or self._ledger.main_measured_settled_count < k:
            return
        self._cache_warning_evaluated = True
        hit_rate = self._ledger.main_hit_rate(k)
        if hit_rate is None or hit_rate >= PROMPT_CACHE_HIT_RATE_THRESHOLD:
            return
        totals = self._ledger.main_measured_by_category(k)
        self._log(
            "prompt_cache_ineffective",
            f"measured_responses={k}; main_hit_rate={_round_ratio(hit_rate)}; "
            f"hit_rate_threshold={PROMPT_CACHE_HIT_RATE_THRESHOLD}; "
            f"input_tokens={totals['input_tokens']}; "
            f"cache_read_tokens={totals['cache_read_input_tokens']}; "
            f"cache_creation_tokens={totals['cache_creation_input_tokens']}",
            level="WARNING",
        )

    def _elapsed_seconds(self) -> int:
        delta = (self._clock() - self._started_at).total_seconds()
        return max(0, int(delta))

    def _latest_main_context_tokens(self) -> float:
        """The main thread's latest context size (0 before it starts).

        The effective soft threshold is computed from this latest reading,
        not the peak: a compaction that shrinks the context moves the
        reserve rule later again, but a latched crossing stays crossed.
        """

        if self._ledger.has_thread("main"):
            return self._ledger.context_tokens("main")
        return 0.0

    def _effective_threshold(self) -> tuple[int, str, int]:
        """Effective threshold, rule, and reserve size at the live context."""

        return self._config.effective_soft_threshold(self._latest_main_context_tokens())

    def _check_limits(self, thread_id: str = "main") -> None:
        """Latch one-time soft-threshold and hard-ceiling crossings from the ledger.

        The soft threshold is the effective one: the earlier of the
        percentage rule and the handoff reserve at the main thread's
        latest context size. It is evaluated on every counted response
        (via ``_after_ledger_update``) and in the PreToolUse hook; once
        crossed it stays crossed, even if a compaction later shrinks the
        context.
        """

        budget = self._ledger.budget_tokens
        main_context = self._latest_main_context_tokens()
        threshold, rule, reserve_tokens = self._config.effective_soft_threshold(main_context)
        if not self._soft_threshold_crossed and budget >= threshold:
            self._soft_threshold_crossed = True
            self._soft_threshold_crossed_at_tokens = budget
            self._soft_threshold_crossed_at = self._clock()
            self._soft_threshold_rule = rule
            self._soft_threshold_effective_tokens = threshold
            self._log(
                "token_soft_threshold_crossed",
                f"budget_tokens={budget:.0f}; soft_threshold_tokens={threshold}; "
                f"rule={rule}; "
                f"reserve_turns={self._config.handoff_reserve_turns}; "
                f"main_context_tokens={main_context:.0f}; "
                f"reserve_tokens={reserve_tokens}; "
                f"thread={thread_id}",
            )
            self._capture_handoff_baseline()
            self._stop_running_subagents()
        ceiling = self._config.max_budget_tokens
        if not self._token_hard_ceiling_reached and budget >= ceiling:
            self._token_hard_ceiling_reached = True
            self._log(
                "token_hard_ceiling_reached",
                f"budget_tokens={budget:.0f}; max_budget_tokens={ceiling}; "
                f"thread={thread_id}; "
                f"in_flight_estimated_tokens={self._ledger.estimated_tokens:.0f}",
                level="WARNING",
            )
        self._publish_attempt_view()

    def _live_attempt_view(self) -> dict[str, Any]:
        """Raw live readings for one telemetry publication (JSON-safe).

        Built from the token ledger without mutating it: budget totals,
        the effective soft threshold at the main thread's latest context,
        measured per-category tokens over all threads, main-thread turns,
        the main-thread cache hit rate with its measured-response count,
        context-window/compaction/subagent figures, elapsed seconds, and
        the SDK-reported USD cost (``total_cost_usd`` once the terminal
        result reports it; absent mid-run). The result is deeply immutable:
        nested mappings are frozen too, so the caller only needs the
        top-level ``MappingProxyType`` wrap before publishing.
        """

        threshold, rule, _reserve_tokens = self._effective_threshold()
        crossed_at = self._soft_threshold_crossed_at
        return {
            "budget_tokens": self._ledger.budget_tokens,
            "measured_tokens": self._ledger.measured_tokens,
            "estimated_tokens": self._ledger.estimated_tokens,
            "hard_ceiling_reached": self._token_hard_ceiling_reached,
            "soft_threshold_value": threshold,
            "soft_threshold_rule": rule,
            "soft_threshold_percentage": self._config.soft_threshold_percentage,
            "soft_threshold_reserve_turns": self._config.handoff_reserve_turns,
            "soft_threshold_crossed": self._soft_threshold_crossed,
            "soft_threshold_crossed_at_tokens": (
                None
                if self._soft_threshold_crossed_at_tokens is None
                else int(round(self._soft_threshold_crossed_at_tokens))
            ),
            "soft_threshold_crossed_at": (
                None if crossed_at is None else _format_timestamp(crossed_at)
            ),
            "main_context_basis": self._ledger.main_context_basis(),
            "main_context_tokens": self._latest_main_context_tokens(),
            "main_peak_context_tokens": float(self._ledger.peak_main_context_tokens),
            "main_peak_context_basis": self._ledger.peak_main_context_basis(),
            "tokens_by_category": MappingProxyType(dict(self._ledger.measured_by_category)),
            "turns": (
                self._ledger.response_count("main")
                if self._ledger.has_thread("main")
                else 0
            ),
            "cache_hit_rate": self._ledger.main_hit_rate(),
            "cache_counted": self._ledger.main_measured_response_count,
            "cost_usd": self._total_cost_usd,
            "cost_usd_basis": (
                "measured" if self._total_cost_usd is not None else "unavailable"
            ),
            "cost_usd_reason": (
                None
                if self._total_cost_usd is not None
                else "cost is reported only in the final result"
            ),
            "elapsed_seconds": self._elapsed_seconds(),
            "context_window": self._context_window,
            "context_window_basis": self._context_window_basis,
            "context_window_reason": self._context_window_reason,
            "auto_compact_threshold": self._auto_compact_threshold,
            "auto_compact_threshold_basis": self._auto_compact_threshold_basis,
            "auto_compact_threshold_reason": self._auto_compact_threshold_reason,
            "compaction_count": self._compaction_count,
            "compaction_last": (
                None
                if self._compaction_last is None
                else MappingProxyType(dict(self._compaction_last))
            ),
            "subagents": tuple(
                MappingProxyType(dict(entry)) for entry in self._telemetry_subagents()
            ),
        }

    def _telemetry_subagents(self) -> list[dict[str, Any]]:
        """Live subagent readings for one telemetry publication, running first.

        Each entry carries the ledger thread's current context with its
        running flag; the reporter tags the context ``estimated`` and caps
        the list at 20. Newest launches come first within each running
        group so a fresh running subagent is never trimmed before an old
        finished one.
        """

        try:
            contexts = self._ledger.thread_contexts()
        except Exception:
            contexts = {}
        running: list[dict[str, Any]] = []
        finished: list[dict[str, Any]] = []
        for thread_id in reversed(self._subagent_order):
            info = self._subagent_info.get(thread_id)
            if info is None:
                continue
            entry = {
                "id": thread_id,
                "type": info.get("type", "unknown"),
                "context": float(contexts.get(thread_id, 0.0)),
                "running": bool(info.get("running", False)),
            }
            (running if entry["running"] else finished).append(entry)
        ordered = running + finished
        return ordered[:MAX_TELEMETRY_SUBAGENTS]

    def _publish_attempt_view(self) -> None:
        """Publish one immutable attempt view; a failure never affects the attempt.

        Only the executor thread builds the view (the listener thread never
        reads the ledger); the reporter swaps the reference under a lock
        held just for the swap.
        """

        publisher = self._attempt_publisher
        if publisher is None:
            return
        try:
            publisher(MappingProxyType(self._live_attempt_view()))
        except Exception as error:
            self._log(
                "telemetry_publish_failed",
                f"attempt view publish failed: {error}; continuing without telemetry",
                level="WARNING",
            )

    async def _drain(self, client: SDKClient) -> ResultMessage | None:
        """Consume buffered messages after interrupting before client teardown.

        A terminal ``ResultMessage`` that arrives while draining is returned
        so its ``model_usage`` stays available for reconciliation; every other
        message is discarded.
        """

        terminal: ResultMessage | None = None
        try:
            async with asyncio.timeout(10):
                async for message in client.receive_response():
                    if terminal is None and (
                        isinstance(message, ResultMessage)
                        or _looks_like_result(message)
                    ):
                        terminal = message
        except Exception:
            # Client teardown still runs; drain evidence is secondary to avoiding an orphan.
            pass
        return terminal

    def _classify(
        self,
        terminal: ResultMessage | None,
        observed_models: tuple[str, ...],
        *,
        followup_terminal: object | None = None,
        followup_observed_models: tuple[str, ...] | None = None,
    ) -> ModelExecution:
        self._note_terminal(terminal)
        if followup_terminal is not None:
            self._note_terminal(followup_terminal)
        if self._token_hard_ceiling_reached:
            if followup_terminal is not None:
                return self._hard_ceiling_evidence(
                    getattr(followup_terminal, "model_usage", None),
                    followup_observed_models
                    if followup_observed_models is not None
                    else observed_models,
                    stop_reason=getattr(terminal, "stop_reason", None),
                    terminal_reason=getattr(terminal, "terminal_reason", None),
                )
            return self._hard_ceiling_evidence(
                getattr(terminal, "model_usage", None),
                observed_models,
                stop_reason=getattr(terminal, "stop_reason", None),
                terminal_reason=getattr(terminal, "terminal_reason", None),
            )
        # SDK 0.2.163 exposes these runtime fields, unlike the current reference
        # documentation's terminal_reason/total_cost_usd/input_tokens examples.
        # When a follow-up produced a terminal, its cumulative ``model_usage``
        # is the reconciliation source even though the outcome classification
        # still comes from the pre-follow-up terminal.
        if followup_terminal is not None:
            reconciliation_usage = getattr(followup_terminal, "model_usage", None)
            effective_observed = (
                followup_observed_models
                if followup_observed_models is not None
                else observed_models
            )
            result_models = (
                tuple(reconciliation_usage.keys())
                if isinstance(reconciliation_usage, Mapping)
                else ()
            )
            all_models = tuple(dict.fromkeys((*effective_observed, *result_models)))
            evidence_usage = reconciliation_usage
            evidence_models = all_models
        else:
            model_usage = getattr(terminal, "model_usage", None)
            result_models = tuple(model_usage.keys()) if isinstance(model_usage, Mapping) else ()
            all_models = tuple(dict.fromkeys((*observed_models, *result_models)))
            evidence_usage = model_usage
            evidence_models = all_models
        mismatches = tuple(model for model in all_models if model != self._config.model)
        stop_reason = getattr(terminal, "stop_reason", None)
        terminal_reason = getattr(terminal, "terminal_reason", None)
        subtype = getattr(terminal, "subtype", None)
        total_cost_usd = getattr(terminal, "total_cost_usd", None)

        if self._operator_context_delivered and self._main_thread_handoff_invoked():
            return self._evidence(
                ModelExecutionStatus.HANDOFF_REQUESTED,
                "Model invoked the handoff skill after an operator handoff request.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if self._token_handoff_done():
            if self._main_thread_handoff_invoked():
                explanation = (
                    "Model invoked the handoff skill after a token"
                    " soft-threshold instruction."
                )
            else:
                explanation = (
                    "Model committed the handoff note after a token"
                    " soft-threshold instruction."
                )
            return self._evidence(
                ModelExecutionStatus.HANDOFF_REQUESTED,
                explanation,
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if mismatches:
            return self._evidence(
                ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                f"Observed model mismatch: {', '.join(mismatches)}.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if (
            terminal_reason == "max_turns"
            or subtype == "error_max_turns"
            or stop_reason == "max_turns_exceeded"
        ):
            return self._evidence(
                ModelExecutionStatus.MODEL_LIMIT_REACHED,
                "Model execution reached max_turns.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if (
            stop_reason == "timeout"
            or (isinstance(stop_reason, str) and stop_reason.startswith("aborted_"))
            or terminal_reason in ("aborted_streaming", "aborted_tools")
        ):
            reason_name = terminal_reason or stop_reason
            return self._evidence(
                ModelExecutionStatus.INFRASTRUCTURE_ERROR,
                f"Model execution stopped with {reason_name}.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if (
            terminal_reason == "budget_exhausted"
            or subtype == "error_max_budget_usd"
            or stop_reason == "max_budget_usd_exceeded"
            or (
                getattr(terminal, "is_error", False)
                and total_cost_usd is not None
                and total_cost_usd >= self._config.max_budget_usd
            )
        ):
            return self._evidence(
                ModelExecutionStatus.MODEL_LIMIT_REACHED,
                "Model execution reached the hard cost ceiling "
                f"(total_cost_usd={total_cost_usd}, "
                f"num_turns={getattr(terminal, 'num_turns', None)}); no further implementation "
                "work was permitted.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if getattr(terminal, "is_error", True):
            return self._evidence(
                ModelExecutionStatus.MODEL_LIMIT_REACHED,
                "Claude SDK returned an error result "
                f"(stop_reason={stop_reason!r}, "
                f"terminal_reason={terminal_reason!r}, "
                f"subtype={subtype!r}, "
                f"api_error_status={getattr(terminal, 'api_error_status', None)!r}, "
                f"errors={getattr(terminal, 'errors', None)!r}).",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        if self._soft_threshold_crossed and not self._token_handoff_done():
            # The crossing was never converted into a handoff (the instruction
            # may have gone unseen or the follow-up failed), so this must not
            # read as an ordinary success: the attempt ends incomplete.
            return self._evidence(
                ModelExecutionStatus.MODEL_LIMIT_REACHED,
                "Token soft threshold was crossed without a main-thread handoff, "
                "so the attempt ends incomplete instead of succeeding.",
                stop_reason,
                evidence_usage,
                evidence_models,
                terminal_reason=terminal_reason,
            )
        return self._evidence(
            ModelExecutionStatus.SUCCEEDED,
            "Claude SDK completed the implementation workflow.",
            stop_reason,
            evidence_usage,
            evidence_models,
            terminal_reason=terminal_reason,
        )

    def _hard_ceiling_evidence(
        self,
        model_usage: Mapping[str, Any] | None,
        observed_models: tuple[str, ...],
        *,
        stop_reason: str | None = None,
        terminal_reason: str | None = None,
    ) -> ModelExecution:
        """Classify a latched token hard-ceiling stop as ``MODEL_LIMIT_REACHED``.

        The flag alone decides: a missing terminal ``ResultMessage`` after the
        interrupt is not an infrastructure error, and no follow-up of any
        kind is issued. ``model_usage`` from a terminal that arrived while
        draining is kept for reconciliation.
        """

        return self._evidence(
            ModelExecutionStatus.MODEL_LIMIT_REACHED,
            "Token budget reached the hard ceiling "
            f"(budget_tokens={self._ledger.budget_tokens:.0f}; "
            f"max_budget_tokens={self._config.max_budget_tokens}); "
            "the attempt was stopped unconditionally and no further "
            "implementation work was permitted.",
            stop_reason,
            model_usage,
            observed_models,
            terminal_reason=terminal_reason,
        )

    def _evidence(
        self,
        status: ModelExecutionStatus,
        explanation: str,
        stop_reason: str | None,
        model_usage: Mapping[str, Any] | None,
        observed_models: tuple[str, ...],
        terminal_reason: str | None = None,
    ) -> ModelExecution:
        token_budget = self._reconcile_token_budget(model_usage)
        self._log("model_execution_finished", f"status={status}; {explanation}")
        try:
            self._publish_attempt_view()
        except Exception:
            pass
        return ModelExecution(
            status=status,
            explanation=explanation,
            stop_reason=stop_reason,
            model_usage=model_usage,
            observed_models=observed_models,
            skill_events=self.skill_events,
            terminal_reason=terminal_reason,
            token_hard_ceiling_reached=self._token_hard_ceiling_reached,
            token_budget=token_budget,
            last_assistant_text=self._last_assistant_text,
            edited_files=tuple(self._edited_files),
            tool_calls=tuple(_freeze_trail(self._tool_trail)),
            bash_calls=tuple(_freeze_trail(self._bash_history)),
        )

    def _note_terminal(self, terminal: object) -> None:
        cost = getattr(terminal, "total_cost_usd", None)
        if isinstance(cost, bool):
            return
        if isinstance(cost, int):
            if cost >= 0:
                self._total_cost_usd = float(cost)
            return
        if isinstance(cost, float):
            if math.isfinite(cost) and cost >= 0:
                self._total_cost_usd = cost
            return

    def _reconcile_token_budget(
        self, model_usage: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """Reconcile the ledger with ``model_usage`` and log ``token_budget_reconciled``."""

        usage = model_usage if isinstance(model_usage, Mapping) else None
        reconciliation = self._ledger.reconcile(usage)
        actual_totals = _sum_usage_by_category(usage) if usage is not None else None
        main_stats = self._ledger.main_cache_stats()
        all_threads_hit_rate = None if actual_totals is None else hit_rate_of(actual_totals)
        summary: dict[str, Any] = {
            "mode": reconciliation.mode,
            "max_budget_tokens": self._config.max_budget_tokens,
            "soft_threshold_tokens": self._config.soft_threshold_tokens,
            "soft_threshold_percentage": self._config.soft_threshold_percentage,
            "handoff_reserve_turns": self._config.handoff_reserve_turns,
            "soft_threshold_rule": self._soft_threshold_rule,
            "effective_soft_threshold_tokens": self._soft_threshold_effective_tokens,
            "estimated_tokens": round(reconciliation.estimated_tokens),
            "actual_tokens": reconciliation.actual_tokens,
            "error_ratio": _round_ratio(reconciliation.error_ratio),
            "unreported": {
                "estimated_tokens": round(reconciliation.unreported_estimated_tokens),
                "actual_tokens": reconciliation.unreported_actual_tokens,
                "error_ratio": _round_ratio(reconciliation.unreported_error_ratio),
            },
            "interrupted": {
                "estimated_tokens": round(reconciliation.interrupted_estimated_tokens),
            },
            "measured_by_category": _short_categories(self._ledger.measured_by_category),
            "actual_by_category": (
                None if actual_totals is None else _short_categories(actual_totals)
            ),
            "prompt_cache": {
                "main_hit_rate": _round_ratio(main_stats.hit_rate),
                "all_threads_hit_rate": _round_ratio(all_threads_hit_rate),
                "main_cache_miss_tokens": main_stats.miss_tokens,
                "main_miss_responses_counted": main_stats.counted,
                "main_miss_responses_excluded": main_stats.excluded,
            },
            "soft_threshold_crossed": self._soft_threshold_crossed,
            "soft_threshold_crossed_at_tokens": (
                None
                if self._soft_threshold_crossed_at_tokens is None
                else round(self._soft_threshold_crossed_at_tokens)
            ),
            "hard_ceiling_reached": self._token_hard_ceiling_reached,
            "peak_main_context_tokens": round(self._ledger.peak_main_context_tokens),
            "total_cost_usd": self._total_cost_usd,
            "budget_tokens": round(self._ledger.budget_tokens),
            "turns": (
                self._ledger.response_count("main")
                if self._ledger.has_thread("main")
                else 0
            ),
            "elapsed_seconds": self._elapsed_seconds(),
        }
        self._log("token_budget_reconciled", json.dumps(summary, sort_keys=True))
        return summary

    def _log_pre_tool_denied(self, hook_input: Any) -> None:
        """Log a denied PreToolUse call as denied, not as a skill run.

        Denied calls are still logged via ``_log_tool_use`` before the guard
        decides; this distinct event makes the denial visible instead of
        leaving a plain ``skill_call``/``tool_call`` line that looks like the
        tool ran.
        """

        tool_name = _hook_field(hook_input, "tool_name")
        if not isinstance(tool_name, str):
            return
        skill_name = _skill_name(hook_input) if tool_name == "Skill" else None
        label = f"skill:{skill_name}" if skill_name else tool_name
        thread = _thread_label(hook_input)
        event_name = "skill_call_denied" if skill_name else "tool_call_denied"
        self._log(event_name, f"{label}{thread}: denied")

    async def _guard_and_record_pre_tool_use(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        # The soft threshold is evaluated here as well as on every counted
        # response: the ledger reading is unchanged since the last update,
        # but the effective threshold moves with the main context, and a
        # crossing here latches exactly like a response-time crossing.
        self._check_limits(_hook_agent_id(hook_input) or "main")
        if self._token_hard_ceiling_reached:
            self._log_tool_use("tool_call", hook_input, tool_use_id=tool_use_id)
            self._record_tool_call(hook_input, tool_use_id)
            self._log_pre_tool_denied(hook_input)
            return _deny(
                "Token budget reached the hard ceiling "
                f"(max_budget_tokens={self._config.max_budget_tokens}); "
                "the attempt was stopped unconditionally and no further tool"
                " use is allowed, including the handoff skill and git commands."
            )
        self._log_tool_use("tool_call", hook_input, tool_use_id=tool_use_id)
        self._record_tool_call(hook_input, tool_use_id)
        self._start_launch_thread(hook_input, tool_use_id)
        if _skill_name(hook_input) == "code-review":
            self._review_count += 1
            if self._review_count > 3:
                self._log_pre_tool_denied(hook_input)
                return _deny("At most two code-review repair cycles are allowed.")
        if not self._soft_threshold_crossed:
            self._track_subagent_seen(hook_input)
        # Stopped subagents stay denied for the rest of the run once the
        # threshold has crossed, including after the handoff note commit is
        # observed: a late subagent boundary must not overwrite the valid
        # note. The main-thread gate below stays closed until the attempt
        # ends. Denied subagent calls get their own wording: only the main
        # thread performs the handoff.
        if self._soft_threshold_crossed and not _is_main_thread(hook_input):
            agent_id = _hook_agent_id(hook_input)
            if agent_id is not None and agent_id not in self._stopped_subagent_ids:
                self._stopped_subagent_ids.append(agent_id)
            self._log_pre_tool_denied(hook_input)
            return _subagent_deny()
        # The gate stays active until the attempt ends, including after the
        # handoff note commit: invoking the skill is the first step of the
        # handoff, not its end, and an auto-compaction inside the remaining
        # window must not reopen implementation work.
        if self._soft_threshold_crossed:
            committed = self._handoff_note_committed
            tool_name = _hook_field(hook_input, "tool_name")
            if tool_name == "Skill" and _skill_name(hook_input) == "handoff":
                pass
            elif tool_name == "Agent" or (
                tool_name == "Task" and _is_subagent_launch(hook_input)
            ):
                self._log_pre_tool_denied(hook_input)
                if committed:
                    return _cost_committed_deny(
                        "New subagent launches are disabled.", self._issue_number
                    )
                return _cost_deny(
                    "New subagent launches are disabled.", self._issue_number
                )
            elif tool_name in ("Edit", "Write"):
                file_path = str(_hook_field(hook_input, "tool_input", {}).get("file_path", ""))
                if ".agent/handoff" not in file_path:
                    self._log_pre_tool_denied(hook_input)
                    if committed:
                        return _cost_committed_deny(
                            "Further implementation work is disabled.",
                            self._issue_number,
                        )
                    return _cost_deny(
                        "Further implementation work is disabled.",
                        self._issue_number,
                    )
            elif tool_name == "Bash":
                command = str(_hook_field(hook_input, "tool_input", {}).get("command", ""))
                if _deletes_handoff_note(command):
                    self._log_pre_tool_denied(hook_input)
                    if committed:
                        return _note_delete_committed_deny(self._issue_number)
                    return _note_delete_deny(self._issue_number)
                if not _is_handoff_command(command):
                    self._log_pre_tool_denied(hook_input)
                    if committed:
                        return _cost_committed_deny(
                            "Further implementation work is disabled.",
                            self._issue_number,
                        )
                    return _cost_deny(
                        "Further implementation work is disabled.",
                        self._issue_number,
                    )
        # Subagents never perform the operator handoff: while a request is
        # pending (latched and not yet begun) a subagent `handoff` call is
        # denied with the subagent wording, even before delivery. The
        # delivered gate below keeps main-thread behaviour unchanged.
        if (
            self._operator_handoff is not None
            and not self._operator_begun
            and not _is_main_thread(hook_input)
            and _hook_field(hook_input, "tool_name") == "Skill"
            and _skill_name(hook_input) == "handoff"
        ):
            self._log_pre_tool_denied(hook_input)
            return _subagent_deny()
        if self._operator_context_delivered:
            committed = self._handoff_note_committed
            tool_name = _hook_field(hook_input, "tool_name")
            if tool_name == "Skill":
                if _skill_name(hook_input) != "handoff":
                    self._log_pre_tool_denied(hook_input)
                    if not _is_main_thread(hook_input):
                        return _subagent_deny()
                    if committed:
                        return _operator_committed_deny(
                            "Only the `handoff` skill stays allowed.",
                            self._issue_number,
                        )
                    return _operator_deny(
                        "Only the `handoff` skill stays allowed.",
                        self._issue_number,
                    )
            elif tool_name in ("Edit", "Write"):
                file_path = str(_hook_field(hook_input, "tool_input", {}).get("file_path", ""))
                if ".agent/handoff" not in file_path:
                    self._log_pre_tool_denied(hook_input)
                    if not _is_main_thread(hook_input):
                        return _subagent_deny()
                    if committed:
                        return _operator_committed_deny(
                            "Further implementation work is disabled.",
                            self._issue_number,
                        )
                    return _operator_deny(
                        "Further implementation work is disabled.",
                        self._issue_number,
                    )
            elif tool_name == "Bash":
                command = str(_hook_field(hook_input, "tool_input", {}).get("command", ""))
                if _deletes_handoff_note(command):
                    self._log_pre_tool_denied(hook_input)
                    if not _is_main_thread(hook_input):
                        return _subagent_deny()
                    if committed:
                        return _operator_note_delete_committed_deny(self._issue_number)
                    return _operator_note_delete_deny(self._issue_number)
                if not _is_handoff_command(command):
                    self._log_pre_tool_denied(hook_input)
                    if not _is_main_thread(hook_input):
                        return _subagent_deny()
                    if committed:
                        return _operator_committed_deny(
                            "Further implementation work is disabled.",
                            self._issue_number,
                        )
                    return _operator_deny(
                        "Further implementation work is disabled.",
                        self._issue_number,
                    )
        publication_decision = await publication_guard(hook_input, tool_use_id, context)
        if publication_decision:
            self._log_pre_tool_denied(hook_input)
            return publication_decision
        # Only calls that actually run are recorded as skill invocations:
        # every deny above returns before reaching here, so a denied
        # `handoff` (or any denied Skill) never enters `skill_events` and
        # never marks the operator handoff begun.
        await self._record_skill_event("PreToolUse", hook_input, tool_use_id, context)
        return publication_decision

    async def _gate_review_on_stop(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        """Block the first finish attempt when new commits lack a review.

        Completion requires at least one ``code-review`` invocation in the
        run, but nothing else enforces that before the turn ends — scoped-down
        continuation runs ("just fix formatting") are especially likely to
        skip it and then end ``incomplete`` with no visible reason. When the
        branch holds commits added by this run and no review was observed,
        the stop is blocked once with a corrective message; afterwards the
        model may still finish without a review and the attempt is classified
        ``incomplete`` with the evaluator's reason reported. Runs with no new
        commits (or no commit provider) are never nudged. A handoff run whose
        note is already committed is never nudged: the nudge must not keep a
        handoff run alive for another round after the handoff is done.
        """

        if self._soft_threshold_crossed and self._handoff_note_committed:
            return {}
        if self._review_nudge_sent or self._review_count > 0:
            return {}
        if self._new_commits_count() <= 0:
            return {}
        self._review_nudge_sent = True
        self._log(
            "code_review_nudge",
            "The model tried to finish with commits added by this run and no"
            " `code-review` invocation; the stop was blocked once with a"
            " corrective message.",
        )
        return {"decision": "block", "reason": _CODE_REVIEW_NUDGE}

    def _new_commits_count(self) -> int:
        """Commits added by this run, or 0 when unknown or unreadable."""

        provider = self._new_commits_provider
        if provider is None:
            return 0
        try:
            return max(0, int(provider()))
        except Exception:
            return 0

    async def _record_post_tool_use(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        self._log_tool_use(
            "tool_result",
            hook_input,
            response=_hook_field(hook_input, "tool_response"),
            tool_use_id=tool_use_id,
        )
        self._record_tool_result(hook_input, tool_use_id)
        await self._record_skill_event("PostToolUse", hook_input, tool_use_id, context)
        if not self._soft_threshold_crossed:
            self._track_subagent_seen(hook_input)
        self._poll_operator_handoff()
        self._observe_handoff_note_commit(hook_input)
        contexts: list[str] = []
        if self._soft_threshold_crossed and not self._handoff_context_delivered:
            if _is_main_thread(hook_input):
                # Only the main thread can perform the handoff, so a subagent
                # boundary neither receives the instruction nor marks it
                # delivered; the existing single token follow-up covers the
                # case where the main thread reaches its final result without
                # another boundary.
                self._handoff_context_delivered = True
                self._log("token_soft_threshold_handoff_context_injected")
                self._token_handoff_snapshot = self._build_token_snapshot()
                contexts.append(
                    _cost_handoff_instruction(
                        self._issue_number,
                        self._attempt_id,
                        snapshot=self._token_handoff_snapshot,
                    )
                )
            else:
                # A subagent boundary (for example a tool already in flight
                # at the crossing) never receives the handoff instruction and
                # never marks it delivered.
                pass
        if self._operator_handoff is not None and not self._operator_context_delivered:
            # Only the main thread can perform the handoff, so a subagent
            # boundary neither receives the instruction nor marks it delivered:
            # the single fallback stays due until a main-thread boundary or
            # the follow-up query reaches the model.
            if _is_main_thread(hook_input):
                self._operator_context_delivered = True
                self._operator_delivery_via = "post_tool"
                self._capture_handoff_baseline()
                self._report_operator("delivered")
                self._log(
                    "operator_handoff_context_delivered",
                    f"request={self._operator_handoff.request_id}",
                )
                contexts.append(
                    _operator_handoff_instruction(self._issue_number, self._attempt_id)
                )
        if (
            self._handoff_reinject_pending
            and self._soft_threshold_crossed
            and not self._handoff_note_committed
            and _is_main_thread(hook_input)
        ):
            self._handoff_reinject_pending = False
            self._log("token_soft_threshold_handoff_context_reinjected")
            contexts.append(
                "Your context was compacted while the handoff was still pending,"
                " so the handoff instruction is repeated here. "
                + _cost_handoff_instruction(
                    self._issue_number,
                    self._attempt_id,
                    snapshot=self._token_followup_snapshot(),
                )
            )
        if (
            self._operator_reinject_pending
            and self._operator_handoff is not None
            and not self._operator_begun
            and not self._handoff_note_committed
            and _is_main_thread(hook_input)
        ):
            self._operator_reinject_pending = False
            self._log(
                "operator_handoff_context_reinjected",
                f"request={self._operator_handoff.request_id}",
            )
            contexts.append(
                "Your context was compacted while the operator handoff was still"
                " pending, so the handoff instruction is repeated here. "
                + _operator_handoff_instruction(self._issue_number, self._attempt_id)
            )
        rebase_context = self._maybe_rebase_paused_context()
        if rebase_context is not None:
            contexts.append(rebase_context)
        if contexts:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": "\n\n".join(contexts),
                }
            }
        return {}

    def _log_tool_use(
        self,
        event: str,
        hook_input: Any,
        *,
        response: Any = None,
        tool_use_id: str | None = None,
    ) -> None:
        tool_name = _hook_field(hook_input, "tool_name")
        if not isinstance(tool_name, str):
            return
        skill_name = _skill_name(hook_input) if tool_name == "Skill" else None
        label = f"skill:{skill_name}" if skill_name else tool_name
        thread = _thread_label(hook_input)
        agent_id = _hook_agent_id(hook_input)
        if event == "tool_result":
            event_name = "skill_result" if skill_name else event
            # Skill calls are already small; only offload plain tool payloads to disk.
            detail = (
                f"{label}{thread}: {response!r}"
                if skill_name
                else self._tool_result_detail(
                    label,
                    response,
                    thread=thread,
                    agent_id=agent_id,
                    tool_name=tool_name,
                    tool_use_id=tool_use_id,
                )
            )
        else:
            tool_input = _hook_field(hook_input, "tool_input", {})
            event_name = "skill_call" if skill_name else event
            detail = (
                f"{label}{thread}: {tool_input!r}"
                if skill_name
                else self._tool_call_detail(
                    label,
                    tool_input,
                    thread=thread,
                    agent_id=agent_id,
                    tool_name=tool_name,
                    tool_use_id=tool_use_id,
                )
            )
        self._log(event_name, _truncate(detail))

    @staticmethod
    def _invocation_thread(agent_id: str | None) -> tuple[str, str]:
        """The (origin, conversation) of one tool invocation (contract 1.2)."""

        if agent_id:
            return "subagent", f"subagent:{agent_id}"
        return "main", "main"

    def _tool_call_detail(
        self,
        label: str,
        tool_input: Any,
        *,
        thread: str = "",
        agent_id: str | None = None,
        tool_name: str | None = None,
        tool_use_id: str | None = None,
    ) -> str:
        origin, conversation = self._invocation_thread(agent_id)
        path = self._archive_evidence(
            "tool_call",
            _json_or_repr(_with_agent_id(tool_input, agent_id)),
            extension="json",
            metadata=self._evidence_metadata(
                self._clock,
                origin=origin,
                conversation=conversation,
                tool=tool_name,
                call_id=tool_use_id,
            ),
        )
        if path is None:
            return f"{label}{thread}: {tool_input!r}"
        return f"{label}{thread} -> {path}"

    def _tool_result_detail(
        self,
        label: str,
        response: Any,
        *,
        thread: str = "",
        agent_id: str | None = None,
        tool_name: str | None = None,
        tool_use_id: str | None = None,
    ) -> str:
        origin, conversation = self._invocation_thread(agent_id)
        path = self._archive_evidence(
            "tool_result",
            _json_or_repr(_with_agent_id(response, agent_id)),
            extension="json",
            metadata=self._evidence_metadata(
                self._clock,
                origin=origin,
                conversation=conversation,
                tool=tool_name,
                call_id=tool_use_id,
            ),
        )
        if path is None:
            return f"{label}{thread}: {response!r}"
        outcome = _outcome_hint(response)
        return f"{label}{thread} -> {path}" + (f" ({outcome})" if outcome else "")

    def _model_response_detail(self, text: str, *, origin: str = "main", conversation: str = "main") -> str:
        path = self._archive_evidence(
            "model_response",
            text,
            extension="txt",
            metadata=self._evidence_metadata(
                self._clock, origin=origin, conversation=conversation
            ),
        )
        if path is None:
            return _truncate(text)
        return f"-> {path} (chars={len(text)})"

    async def _record_skill_event(
        self, phase: str, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        if _hook_field(hook_input, "tool_name") != "Skill":
            return {}
        name = _skill_name(hook_input)
        if not isinstance(name, str):
            return {}
        if name == "handoff":
            # Only main-thread `handoff` calls that actually run count: a
            # denied call or one from a subagent never enters `skill_events`
            # and never marks the operator handoff begun. PreToolUse only
            # records allowed calls (every deny returns before recording),
            # and this guard covers direct PostToolUse boundaries for calls
            # that never ran.
            agent_id = _hook_field(hook_input, "agent_id")
            if agent_id is not None:
                return {}
            if self._token_hard_ceiling_reached:
                return {}
        self._skill_events.append(
            SkillEvent(
                phase=phase,
                name=name,
                agent_id=_hook_field(hook_input, "agent_id"),
                timestamp=_timestamp(self._clock()),
            )
        )
        if (
            name == "handoff"
            and _hook_field(hook_input, "agent_id") is None
            and self._operator_handoff is not None
            and not self._operator_begun
        ):
            self._operator_begun = True
            self._report_operator("begun")
            self._log(
                "operator_handoff_begun",
                f"request={self._operator_handoff.request_id}",
            )
        return {}


    def _record_last_assistant_text(self, content: object) -> None:
        """Remember the latest main-thread assistant text for the handoff note.

        Only the main thread counts: subagent prose describes delegated work,
        not what the model itself last intended. Empty messages leave the
        previous text in place.
        """

        blocks = content if isinstance(content, (list, tuple)) else [content]
        texts = [
            block.text
            for block in blocks
            if isinstance(block, TextBlock)
            and isinstance(block.text, str)
            and block.text.strip()
        ]
        if texts:
            self._last_assistant_text = "\n".join(texts)

    def _record_tool_call(self, hook_input: Any, tool_use_id: str | None) -> None:
        """Append one in-memory trail entry; its outcome lands in PostToolUse.

        Recorded in memory by the hooks, never parsed back from the archive:
        the archive holds full payloads while the trail keeps just the tool
        name, a short target, and the ok/error flag. Edit/Write paths also
        extend the edited-files list in first-seen order.
        """

        tool_name = _hook_field(hook_input, "tool_name")
        if not isinstance(tool_name, str) or not tool_name:
            return
        tool_input = _hook_field(hook_input, "tool_input", {})
        if not isinstance(tool_input, Mapping):
            tool_input = {}
        if tool_name == "Skill":
            target = _skill_name(hook_input) or ""
        else:
            target = _short_tool_target(tool_name, tool_input)
        command = ""
        if tool_name == "Bash":
            raw_command = tool_input.get("command")
            if isinstance(raw_command, str):
                command = raw_command
        if tool_name in ("Edit", "Write"):
            raw_path = tool_input.get("file_path")
            if (
                isinstance(raw_path, str)
                and raw_path
                and raw_path not in self._edited_files
            ):
                self._edited_files.append(raw_path)
        record: dict[str, Any] = {
            "tool": tool_name,
            "target": target,
            "outcome": "unknown",
            "command": command,
        }
        self._tool_trail.append(record)
        if len(self._tool_trail) > _MAX_TOOL_TRAIL:
            del self._tool_trail[: len(self._tool_trail) - _MAX_TOOL_TRAIL]
        if isinstance(tool_use_id, str) and tool_use_id:
            self._tool_pending[tool_use_id] = record
            self._prune_tool_pending()
        if tool_name == "Bash":
            bash_record: dict[str, Any] = {
                "tool": tool_name,
                "target": target,
                "outcome": "unknown",
                "command": command,
            }
            self._bash_history.append(bash_record)
            if len(self._bash_history) > _MAX_BASH_HISTORY:
                del self._bash_history[
                    : len(self._bash_history) - _MAX_BASH_HISTORY
                ]
            if isinstance(tool_use_id, str) and tool_use_id:
                self._bash_pending[tool_use_id] = bash_record
                self._prune_tool_pending()

    def _record_tool_result(self, hook_input: Any, tool_use_id: str | None) -> None:
        """Settle the pending trail entry's ok/error flag from the tool result."""

        if not isinstance(tool_use_id, str) or not tool_use_id:
            return
        outcome = _tool_result_outcome(_hook_field(hook_input, "tool_response"))
        record = self._tool_pending.pop(tool_use_id, None)
        if record is not None:
            record["outcome"] = outcome
        bash_record = self._bash_pending.pop(tool_use_id, None)
        if bash_record is not None:
            bash_record["outcome"] = outcome

    def _prune_tool_pending(self) -> None:
        """Drop the oldest unsettled entries so a missing PostToolUse cannot leak."""

        while len(self._tool_pending) > 4 * _MAX_TOOL_TRAIL:
            self._tool_pending.pop(next(iter(self._tool_pending)))
        while len(self._bash_pending) > 4 * _MAX_BASH_HISTORY:
            self._bash_pending.pop(next(iter(self._bash_pending)))


async def publication_guard(hook_input: Any, tool_use_id: str | None, context: Any) -> dict[str, Any]:
    """Deny model-side publication while allowing the driving process to publish."""

    if _hook_field(hook_input, "tool_name") != "Bash":
        return {}
    tool_input = _hook_field(hook_input, "tool_input", {})
    command = tool_input.get("command") if isinstance(tool_input, Mapping) else None
    if not isinstance(command, str) or not _is_publication_command(command):
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "Publication is owned by the driving process.",
        }
    }


def _round_ratio(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _short_categories(totals: Mapping[str, int]) -> dict[str, int]:
    """Map usage category names to the short ``token_budget`` keys."""

    return {
        "input": totals["input_tokens"],
        "cache_read": totals["cache_read_input_tokens"],
        "cache_creation": totals["cache_creation_input_tokens"],
        "output": totals["output_tokens"],
    }


def _sum_usage_by_category(model_usage: Mapping[str, Any]) -> dict[str, int]:
    """Sum ``model_usage`` across models, per category."""

    totals = {category: 0 for category in USAGE_CATEGORIES}
    for usage in model_usage.values():
        if isinstance(usage, Mapping):
            for category, value in usage_by_category(usage).items():
                totals[category] += value
    return totals


def _thread_label_from(parent_tool_use_id: object) -> str:
    return parent_tool_use_id if isinstance(parent_tool_use_id, str) and parent_tool_use_id else "main"


def _tool_result_ids(content: object) -> tuple[str, ...]:
    """Tool-use ids completed by a streamed tool-result message.

    A Task tool result carries the launched subagent's thread id as its
    ``tool_use_id``; settling that thread before the main-thread event is
    applied attributes the subagent's final response to its own thread.
    Both ``ToolResultBlock`` objects and plain mappings are read; anything
    else (plain user text, unknown blocks) completes no thread.
    """

    return tuple(tool_use_id for tool_use_id, _ in _tool_results(content))


def _tool_result_content(item: object) -> Any:
    """The raw payload of one tool-result block, if any."""

    if isinstance(item, Mapping):
        if "content" in item:
            return item.get("content")
        return None
    return getattr(item, "content", None)


def _tool_results(content: object) -> tuple[tuple[str, Any], ...]:
    """Tool-use ids with their raw payloads for one streamed message.

    Keeps each block's ``content`` so the caller can tell a background launch
    acknowledgement apart from a final subagent result. Both
    ``ToolResultBlock`` objects and plain mappings are read; anything else
    (plain user text, unknown blocks) completes no thread.
    """

    results: list[tuple[str, Any]] = []
    stack: list[object] = [content]
    while stack:
        item = stack.pop()
        if isinstance(item, Mapping):
            candidate = item.get("tool_use_id", item.get("toolUseId"))
            if isinstance(candidate, str) and candidate:
                results.append((candidate, _tool_result_content(item)))
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, str):
            continue
        else:
            candidate = getattr(item, "tool_use_id", None)
            if isinstance(candidate, str) and candidate:
                results.append((candidate, _tool_result_content(item)))
    return tuple(results)


def _parse_async_ack(raw_content: Any) -> tuple[bool, str | None]:
    """Whether a tool-result payload is a background launch acknowledgement.

    Returns ``(is_async, agent_id)``. A launch acknowledgement is a JSON
    object (or JSON string) with ``isAsync: true``; ``agent_id`` is the
    ``agentId`` string when present. Anything unparsable, or without
    ``isAsync: true``, reads as a final subagent result.
    """

    payloads: list[Any] = [raw_content]
    if isinstance(raw_content, list):
        payloads = list(raw_content)
    for payload in payloads:
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
            except (ValueError, TypeError):
                continue
            payload = parsed
        if isinstance(payload, Mapping):
            text = payload.get("text")
            if isinstance(text, str):
                try:
                    parsed = json.loads(text)
                except (ValueError, TypeError):
                    pass
                else:
                    if isinstance(parsed, Mapping):
                        payload = parsed
            is_async, agent_id = _async_ack_ids(payload)
            if is_async:
                return True, agent_id
    return False, None


def _async_ack_ids(payload: Mapping[Any, Any]) -> tuple[bool, str | None]:
    """Whether one decoded payload is a background launch acknowledgement."""

    if payload.get("isAsync", payload.get("is_async")) is not True:
        return False, None
    agent_id = payload.get("agentId", payload.get("agent_id"))
    if isinstance(agent_id, str) and agent_id:
        return True, agent_id
    return True, None


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _cost_deny(restriction: str, issue_number: int | None = None) -> dict[str, Any]:
    """Deny with the shared cost-guard wording for the given restriction."""

    path, _ = _handoff_note_commit_line(issue_number)
    return _deny(
        "Token soft threshold reached. "
        f"{restriction} "
        "You must invoke the `handoff` skill now to preserve your progress. "
        f"{_COST_ALLOWED_COMMANDS} "
        f"Create or edit the handoff note at `{path}` with the `Write` (or `Edit`)"
        " tool — Bash cannot create or modify files while the handoff is"
        " pending — then commit it with `git add` + `git commit` in Bash."
    )


def _handoff_note_commit_line(issue_number: int | None) -> tuple[str, str]:
    """The note path and commit command the handoff must end with."""

    label = str(issue_number) if issue_number is not None else "<issue-number>"
    path = f".agent/handoff/{label}.md"
    command = f'git add {path} && git commit -m "Handoff note: issue #{label}"'
    return path, command


def _note_delete_deny(issue_number: int | None) -> dict[str, Any]:
    """Deny deleting/moving the note while the token handoff is pending."""

    path, command = _handoff_note_commit_line(issue_number)
    return _deny(
        "Token soft threshold reached. Do not delete or move the handoff note at"
        f" `{path}` while the handoff is pending. Write the note, commit it with"
        f" `{command}`, then stop."
    )


def _operator_note_delete_deny(issue_number: int | None) -> dict[str, Any]:
    """Deny deleting/moving the note while the operator handoff is pending."""

    path, _ = _handoff_note_commit_line(issue_number)
    return _deny(
        "Operator handoff in progress. Do not delete or move the handoff note at"
        f" `{path}` while the handoff is pending. Write the note, commit it"
        " separately as the final commit, then stop."
    )


def _operator_deny(
    restriction: str, issue_number: int | None = None
) -> dict[str, Any]:
    """Deny with the shared operator-handoff wording for the given restriction."""

    path, _ = _handoff_note_commit_line(issue_number)
    return _deny(
        "Operator handoff in progress. "
        f"{restriction} "
        "Invoke the `handoff` skill now to preserve your progress. "
        f"Create or edit the handoff note at `{path}` with the `Write` (or `Edit`)"
        " tool — Bash cannot create or modify files while the handoff is"
        " pending — then commit it with `git add` + `git commit` in Bash."
    )


def _cost_committed_deny(
    restriction: str, issue_number: int | None = None
) -> dict[str, Any]:
    """Deny token-path work after the handoff note commit.

    The gate stays closed until the attempt ends: the note is already
    committed, so the model must end its turn now without further tool calls.
    """

    return _deny(
        "Handoff note committed. The attempt is over: "
        f"{restriction} "
        "End your turn now without further tool calls."
    )


def _operator_committed_deny(
    restriction: str, issue_number: int | None = None
) -> dict[str, Any]:
    """Deny operator-path work after the handoff note commit."""

    return _deny(
        "Operator handoff note committed. The attempt is over: "
        f"{restriction} "
        "End your turn now without further tool calls."
    )


def _note_delete_committed_deny(issue_number: int | None) -> dict[str, Any]:
    """Deny deleting/moving the note after the token handoff note commit."""

    path, _ = _handoff_note_commit_line(issue_number)
    return _deny(
        "Handoff note committed. The attempt is over: do not delete or move"
        f" the handoff note at `{path}`. End your turn now without further"
        " tool calls."
    )


def _operator_note_delete_committed_deny(issue_number: int | None) -> dict[str, Any]:
    """Deny deleting/moving the note after the operator handoff note commit."""

    path, _ = _handoff_note_commit_line(issue_number)
    return _deny(
        "Operator handoff note committed. The attempt is over: do not delete"
        f" or move the handoff note at `{path}`. End your turn now without"
        " further tool calls."
    )


def _subagent_deny() -> dict[str, Any]:
    """Deny a stopped subagent without pointing it at the handoff.

    The main thread performs the handoff, so the subagent is told to end
    with a brief report. The wording carries no handoff skill invocation,
    no note path, and no handoff command allowlist.
    """

    return _deny(
        "Subagent work is stopped. Do not start the handoff or write a"
        " handoff note; the main thread does that. End now with a brief"
        " final report of what you found."
    )


#: Path marker shared by every handoff note (``.agent/handoff/<n>.md``).
_HANDOFF_NOTE_MARKER = ".agent/handoff"


def _token_targets_handoff_note(token: str) -> bool:
    """Whether a shell token names the handoff note dir or a file under it.

    Substring matching alone would false-positive on siblings such as
    ``.agent/handoff_backup``: the marker must end the token or be followed
    by a path separator.
    """

    index = token.find(_HANDOFF_NOTE_MARKER)
    while index != -1:
        rest = token[index + len(_HANDOFF_NOTE_MARKER) :]
        if not rest or rest.startswith("/"):
            return True
        index = token.find(_HANDOFF_NOTE_MARKER, index + 1)
    return False


def _deletes_handoff_note(command: str) -> bool:
    """Whether ``command`` deletes or moves the handoff note.

    ``rm``/``unlink``/``rmdir``/``mv`` of anything under ``.agent/handoff``
    and ``git rm``/``git mv``/``git clean`` touching that path count, however
    the invocation is wrapped (``env``/``command`` prefixes, ``-C`` flags,
    ``sh -c`` nesting). Anything else (including the note's own
    ``git add``/``git commit``) does not. An unparseable command never counts
    as a deletion: the allowlist check denies it separately.
    """

    try:
        segments = _shell_segments(command)
    except ValueError:
        return False
    for segment in segments:
        if not segment:
            continue
        index = 0
        while index < len(segment) and "=" in segment[index] and not segment[index].startswith("-"):
            index += 1
        if index < len(segment) and segment[index] in {"command", "env"}:
            index += 1
        if index >= len(segment):
            continue
        executable = Path(segment[index]).name
        arguments = segment[index + 1 :]
        if executable in ("rm", "unlink", "rmdir", "mv"):
            if any(_token_targets_handoff_note(token) for token in arguments):
                return True
        elif executable == "git":
            subcommand = _git_subcommand(arguments)
            if subcommand in ("rm", "mv", "clean"):
                rest = _git_subcommand_arguments(arguments) or []
                if any(_token_targets_handoff_note(token) for token in rest):
                    return True
        elif executable in ("sh", "bash", "zsh") and "-c" in arguments:
            script_index = arguments.index("-c") + 1
            if script_index < len(arguments) and _deletes_handoff_note(
                arguments[script_index]
            ):
                return True
    return False


def _model_environment(
    config: RuntimeConfig, attempt_marker: str | None = None
) -> dict[str, str]:
    """Build the model-backend environment for the CLI from operator config.

    ``auth_token`` mode sends the credential as ``ANTHROPIC_AUTH_TOKEN``
    (Bearer, the Meta behaviour); ``api_key`` mode sends it as
    ``ANTHROPIC_API_KEY`` (x-api-key, the Anthropic API). The unused
    credential variable is set to an empty string so a value inherited from
    the parent environment cannot leak into the CLI. An empty base URL
    means ``ANTHROPIC_BASE_URL`` is left unset (direct Anthropic API).

    ``attempt_marker`` is this session's ``SCA_ATTEMPT_ID`` value, inherited
    by every child process so the post-session reap can find processes that
    outlived the CLI (reparented to PID 1 or in their own session).
    """

    api_key = (
        config.model_api_key
        if config.model_api_key.strip()
        # ``load_runtime_config`` always resolves ``model_api_key``; the
        # fallback covers directly-constructed configs that only set the
        # legacy ``meta_api_key`` field.
        else config.meta_api_key
    )
    model = config.model
    environment: dict[str, str] = {}
    if config.model_base_url:
        environment["ANTHROPIC_BASE_URL"] = config.model_base_url
    if config.model_auth_mode == "api_key":
        environment["ANTHROPIC_AUTH_TOKEN"] = ""
        environment["ANTHROPIC_API_KEY"] = api_key
    else:
        environment["ANTHROPIC_AUTH_TOKEN"] = api_key
        environment["ANTHROPIC_API_KEY"] = ""
    environment["ANTHROPIC_MODEL"] = model
    environment["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
    environment["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
    environment["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
    environment["CLAUDE_CODE_SUBAGENT_MODEL"] = model
    environment["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] = str(config.model_stream_idle_timeout_ms)
    context_window = getattr(config, "claude_code_max_context_tokens", None)
    if context_window is not None:
        environment[CONTEXT_WINDOW_OVERRIDE_ENV_VAR] = str(context_window)
    if attempt_marker is not None:
        environment[ATTEMPT_PROCESS_MARKER] = attempt_marker
    return environment


async def _cancel_stream_wait(pending: asyncio.Task | None) -> None:
    """Cancel a pending stream ``__anext__()`` left over by an abandoned wait.

    Used only when the stream itself is abandoned (operator fallback/expire
    switches to a fresh stream, or an outer timeout cancels collection), so
    closing the generator here is intended. Never used for an operator wait
    boundary on a live stream: that path keeps ``pending`` alive across loop
    iterations instead.
    """

    if pending is None:
        return
    pending.cancel()
    try:
        await pending
    except asyncio.CancelledError:
        pass
    except StopAsyncIteration:
        pass
    except Exception:
        pass


def _looks_like_result(message: object) -> bool:
    """Permit fake SDK streams without weakening production ResultMessage handling."""

    return all(hasattr(message, attribute) for attribute in ("is_error", "stop_reason", "model_usage"))


def _message_stream(client: SDKClient) -> Any:
    """The continuing message stream, past terminal-looking results.

    The pinned SDK's ``receive_response()`` stops after the first
    ``ResultMessage``; ``receive_messages()`` keeps yielding, so background
    task notifications (and the model's woken turn) are still observed.
    Clients without ``receive_messages`` (test fakes) already yield the whole
    session from ``receive_response()``.
    """

    receive_messages = getattr(client, "receive_messages", None)
    if callable(receive_messages):
        return receive_messages().__aiter__()
    return client.receive_response().__aiter__()


def _background_tasks_followup_prompt(
    finished: list[dict[str, str | None]],
) -> str:
    """Wake the model after its background agents finished without a new turn."""

    lines = []
    for entry in finished:
        task_id = entry.get("task_id") or "unknown"
        summary = entry.get("summary") or f"task {task_id}"
        output_file = entry.get("output_file")
        if output_file:
            lines.append(f"- {task_id}: {summary} (full output in {output_file})")
        else:
            lines.append(f"- {task_id}: {summary}")
    return (
        "Your background agents finished while the conversation was idle:\n"
        + "\n".join(lines)
        + "\nRead their output, incorporate the results into the implementation, "
        "and finish the work that depended on them instead of waiting."
    )


def _background_shells_followup_prompt(
    pending: dict[str, dict[str, str | None]],
) -> str:
    """Wake the model when it ends its turn with only background shells running."""

    lines = []
    for task_id in sorted(pending):
        detail = pending[task_id]
        description = detail.get("description") or detail.get("task_type") or "background task"
        lines.append(f"- {task_id}: {description}")
    return (
        "Your background shell task(s) are still running, and they will not "
        "report back or wake you up — no notification will arrive:\n"
        + "\n".join(lines)
        + "\nDo not end your turn waiting for them. Wait for them in the "
        "foreground (run the same command with an explicit Bash `timeout` "
        "large enough for it to finish) or read their output, then finish "
        "the workflow: commit your changes, invoke the `code-review` skill, "
        "and run the final gates."
    )


def _skill_name(hook_input: object) -> str | None:
    tool_input = _hook_field(hook_input, "tool_input", {})
    name = tool_input.get("skill") if isinstance(tool_input, Mapping) else None
    return name if isinstance(name, str) else None


def _content_chars(value: object) -> int:
    """Approximate character count of streamed content or a tool payload.

    Visible assistant output (text blocks, tool-use input) sizes the
    response estimate; tool results and user messages grow the thread
    context. Anything unrecognised falls back to its ``repr`` length.
    """

    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    if isinstance(value, Mapping):
        return sum(_content_chars(key) + _content_chars(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_content_chars(item) for item in value)
    text = getattr(value, "text", None)
    if isinstance(text, str):
        return len(text)
    total = 0
    for attribute in ("content", "input"):
        inner = getattr(value, attribute, None)
        if inner is not None:
            total += _content_chars(inner)
    if total:
        return total
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return len(name)
    return len(repr(value))


def _hook_field(hook_input: object, name: str, default: Any = None) -> Any:
    """Read both SDK TypedDict hooks and test doubles without losing provenance."""

    if isinstance(hook_input, Mapping):
        return hook_input.get(name, default)
    return getattr(hook_input, name, default)


def _hook_agent_id(hook_input: object) -> str | None:
    """The subagent id of a hook invocation, or None on the main thread."""

    agent_id = _hook_field(hook_input, "agent_id")
    return agent_id if isinstance(agent_id, str) and agent_id else None


def _is_main_thread(hook_input: object) -> bool:
    """Whether a hook invocation came from the main thread (no subagent id)."""

    return _hook_agent_id(hook_input) is None


def _thread_label(hook_input: object) -> str:
    """Short calling-thread suffix so tool logs show main vs subagent work."""

    agent_id = _hook_agent_id(hook_input)
    if agent_id is not None:
        return f" [subagent:{agent_id}]"
    return " [main]"


def _is_subagent_launch(hook_input: object) -> bool:
    """Whether a Task-shaped tool call spawns a subagent rather than polling one."""

    tool_input = _hook_field(hook_input, "tool_input", {})
    if not isinstance(tool_input, Mapping):
        return True
    return any(key in tool_input for key in ("prompt", "description", "subagent_type"))


def _with_agent_id(payload: Any, agent_id: str | None) -> Any:
    """Envelope an archived tool payload with its calling thread.

    ``agent_id`` is None on the main thread, so the evidence files show
    whether each tool call/result came from the main thread or a subagent.
    """

    if isinstance(payload, Mapping):
        return {"agent_id": agent_id, **payload}
    return {"agent_id": agent_id, "payload": payload}


def _is_publication_command(command: str) -> bool:
    try:
        segments = _shell_segments(command)
    except ValueError:
        return False
    for segment in segments:
        if _is_prohibited_invocation(segment):
            return True
    return False


def _shell_tokens(command: str) -> list[str]:
    """Split ``command`` the way the handoff guards do (may raise ``ValueError``)."""

    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    return list(lexer)


def _segments_from_tokens(tokens: list[str]) -> tuple[list[str], ...]:
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token and set(token) <= {";", "&", "|"}:
            if segments[-1]:
                segments.append([])
        else:
            segments[-1].append(token)
    return tuple(segment for segment in segments if segment)


def _shell_segments(command: str) -> tuple[list[str], ...]:
    return _segments_from_tokens(_shell_tokens(command))


def _is_prohibited_invocation(tokens: list[str]) -> bool:
    index = 0
    while index < len(tokens) and "=" in tokens[index] and not tokens[index].startswith("-"):
        index += 1
    if index < len(tokens) and tokens[index] in {"command", "env"}:
        index += 1
    if index >= len(tokens):
        return False
    executable = Path(tokens[index]).name
    arguments = tokens[index + 1 :]
    if executable == "git":
        command_name = _git_subcommand(arguments)
        return command_name == "push"
    if executable == "gh":
        command_name = _gh_subcommand(arguments)
        return command_name in {("pr", "merge"), ("issue", "close")}
    if executable in {"sh", "bash", "zsh"} and "-c" in arguments:
        script_index = arguments.index("-c") + 1
        return script_index < len(arguments) and _is_publication_command(arguments[script_index])
    return False


# Read-only stdin-to-stdout filters: safe to append to handoff git commands
# (e.g. `git log | tail -3`) because they cannot write files, run commands,
# or reach the network. Anything else in a pipeline (test runners, curl,
# file removal, …) still fails the handoff allowlist.
_READONLY_OUTPUT_FILTERS = frozenset(
    {"tail", "head", "wc", "grep", "sort", "uniq", "cut", "tr"}
)
# Shell stderr duplication (`2>&1`) is stripped before segmentation: shlex
# would otherwise split the bare `&` into its own pipeline segment and the
# leftover `1` would read as a non-allowlisted executable.
_COST_OUTPUT_REDIRECT = re.compile(r"\d*>&\d+")


def _is_allowed_redirect_target(target: str | None) -> bool:
    """Whether an output redirect target stays writable while a handoff is pending."""

    if not isinstance(target, str) or not target:
        return False
    if target == "/dev/null":
        return True
    return _token_targets_handoff_note(target)


def _read_redirect_target(text: str, index: int) -> tuple[str | None, int]:
    """Read one shell word at ``index`` as a redirect target, honouring quotes."""

    size = len(text)
    if index >= size or text[index] in ";|&<>()\n":
        return None, index
    parts: list[str] = []
    seen = False
    pos = index
    in_single = False
    in_double = False
    escaped = False
    while pos < size:
        char = text[pos]
        if escaped:
            parts.append(char)
            seen = True
            escaped = False
            pos += 1
            continue
        if in_single:
            if char == "'":
                in_single = False
            else:
                parts.append(char)
                seen = True
            pos += 1
            continue
        if in_double:
            if char == '"':
                in_double = False
            elif char == "\\":
                escaped = True
            else:
                parts.append(char)
                seen = True
            pos += 1
            continue
        if char == "\\":
            escaped = True
            pos += 1
            continue
        if char == "'":
            in_single = True
            pos += 1
            continue
        if char == '"':
            in_double = True
            pos += 1
            continue
        if char in " \t\n;&|<>()":
            break
        # A second `>` starts the next redirect (`>a>b` truncates both).
        if char == ">":
            break
        parts.append(char)
        seen = True
        pos += 1
    target = "".join(parts)
    return (target if seen and target else None), pos


def _has_disallowed_output_redirect(command: str) -> bool:
    """Whether ``command`` redirects output anywhere but the note dir or /dev/null.

    Scanned quote-aware on the raw command so attached forms (`>file`,
    `2>err.log`, `x>file`) are caught while quoted text (`echo "a > b"`)
    stays untouched. Input redirects (`<`, `<<`) are not output and are
    ignored; stderr duplication (`2>&1`) is stripped before this runs, so it
    stays allowed.
    """

    size = len(command)
    pos = 0
    in_single = False
    in_double = False
    escaped = False
    while pos < size:
        char = command[pos]
        if escaped:
            escaped = False
            pos += 1
            continue
        if in_single:
            if char == "'":
                in_single = False
            pos += 1
            continue
        if in_double:
            if char == '"':
                in_double = False
            elif char == "\\":
                escaped = True
            pos += 1
            continue
        if char == "\\":
            escaped = True
            pos += 1
            continue
        if char == "'":
            in_single = True
            pos += 1
            continue
        if char == '"':
            in_double = True
            pos += 1
            continue
        if char != ">":
            pos += 1
            continue
        end = pos + 1
        while end < size and command[end] in ">|":
            end += 1
        cursor = end
        while cursor < size and command[cursor] in " \t":
            cursor += 1
        target, cursor = _read_redirect_target(command, cursor)
        if not _is_allowed_redirect_target(target):
            return True
        pos = cursor
    return False


def _is_handoff_command(command: str) -> bool:
    stripped = _COST_OUTPUT_REDIRECT.sub("", command)
    if _has_disallowed_output_redirect(stripped):
        return False
    try:
        segments = _shell_segments(stripped)
    except ValueError:
        return False
    for segment in segments:
        if not segment:
            continue
        index = 0
        while index < len(segment) and "=" in segment[index] and not segment[index].startswith("-"):
            index += 1
        if index < len(segment) and segment[index] in {"command", "env"}:
            index += 1
        if index >= len(segment):
            continue
        executable = Path(segment[index]).name
        arguments = segment[index + 1 :]
        if executable == "git":
            subcommand = _git_subcommand(arguments)
            if subcommand in ("status", "diff", "add", "commit", "log", "rev-parse", "rev-list"):
                continue
            if subcommand == "rebase" and _git_subcommand_arguments(arguments) == ["--continue"]:
                # A paused rebase must be finishable after the soft threshold
                # so the model can complete it before committing the handoff
                # note (ADR 0011). Only the plain continue form stays
                # allowed: --skip/--abort/--quit/-i and bare rebase are still
                # denied below.
                continue
            if subcommand == "branch" and _git_subcommand_arguments(arguments) in (
                [],
                ["--show-current"],
            ):
                continue
            return False
        if executable in ("date", "mkdir", "echo", "cat", "pwd", "ls", "test", "true"):
            continue
        if executable in _READONLY_OUTPUT_FILTERS:
            continue
        return False
    return True


def _git_subcommand(arguments: list[str]) -> str | None:
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in ("-C", "-c") and index + 1 < len(arguments):
            index += 2
        elif argument.startswith("-"):
            index += 1
        else:
            return argument
    return None


def _git_subcommand_arguments(arguments: list[str]) -> list[str] | None:
    """Arguments after the git subcommand, skipping the global ``-C <dir>`` options."""

    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in ("-C", "-c") and index + 1 < len(arguments):
            index += 2
        elif argument.startswith("-"):
            index += 1
        else:
            return arguments[index + 1 :]
    return None


def _gh_subcommand(arguments: list[str]) -> tuple[str, str] | None:
    words = [argument for argument in arguments if not argument.startswith("-")]
    if len(words) < 2:
        return None
    return words[0], words[1]


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _freeze_trail(records: Iterable[dict[str, Any]]) -> tuple[ToolCallRecord, ...]:
    """Freeze mutable hook records into the evidence carried by ``ModelExecution``."""

    return tuple(
        ToolCallRecord(
            tool=str(record.get("tool", "")),
            target=str(record.get("target", "")),
            outcome=str(record.get("outcome", "unknown")),
            command=str(record.get("command", "")),
        )
        for record in records
    )


def _shorten(value: str, limit: int = _MAX_SHORT_TARGET) -> str:
    collapsed = " ".join(value.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit] + "..."


def _short_tool_target(tool_name: str, tool_input: Mapping[str, Any]) -> str:
    """One short human-readable target for the tool-call trail."""

    if tool_name in ("Edit", "Write", "Read"):
        candidate = tool_input.get("file_path")
        return _shorten(candidate) if isinstance(candidate, str) else ""
    if tool_name == "Bash":
        candidate = tool_input.get("command")
        return _shorten(candidate) if isinstance(candidate, str) else ""
    if tool_name in ("Agent", "Task"):
        for key in ("description", "subagent_type", "prompt"):
            candidate = tool_input.get(key)
            if isinstance(candidate, str) and candidate:
                return _shorten(candidate)
        return ""
    for key in ("path", "file", "command", "pattern", "skill"):
        candidate = tool_input.get(key)
        if isinstance(candidate, str) and candidate:
            return _shorten(candidate)
    return ""


def _tool_result_outcome(response: Any) -> str:
    """Map a PostToolUse response to the trail's ok/error flag.

    Only an explicit error reads as ``"error"``; a finished call without an
    error signal reads as ``"ok"``. Calls still in flight (no PostToolUse
    yet) keep ``"unknown"`` from the PreToolUse entry.
    """

    if isinstance(response, Mapping):
        if response.get("interrupted") is True:
            return "error"
        if response.get("is_error") is True:
            return "error"
        return "ok"
    return "ok"


def _truncate(text: str) -> str:
    if len(text) <= _MAX_LOG_DETAIL:
        return text
    return text[:_MAX_LOG_DETAIL] + "...[truncated]"


def _json_or_repr(value: Any) -> str:
    try:
        return json.dumps(value, indent=2, default=str, sort_keys=True)
    except TypeError:
        return repr(value)


def _outcome_hint(response: Any) -> str | None:
    """Best-effort success/error hint; most tool responses carry no such field."""

    if not isinstance(response, Mapping):
        return None
    if response.get("interrupted") is True:
        return "interrupted"
    is_error = response.get("is_error")
    if isinstance(is_error, bool):
        return "error" if is_error else "ok"
    return None
