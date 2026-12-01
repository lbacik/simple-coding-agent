"""Operator recovery for retained implementation attempts (issue #84).

A retained attempt is a checkpoint whose durable completion boundary was
never reached: its outcome was not published with a confirmed comment, the
issue was not released, local cleanup is not durable, or accounting never
committed. While such a checkpoint (or unexplained dirty work) exists,
intake stays blocked and ``resume`` is rejected.

This module owns retained-attempt inference: given a retained checkpoint
and workspace evidence, what happened and what may safely be redone.
Startup reconciliation and the operator recovery retry/release commands
both infer through this module; the lifecycle keeps only locking,
control-store bookkeeping, and side-effecting execution. The control
store owns the durable command record; the CLI and socket only transport
requests.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar
import re

from simple_coding_agent.attempt_state import AttemptPhase
from simple_coding_agent.completion import (
    AttemptOutcome,
    CompletionDecision,
    PublicationPath,
)


class RecoveryRejectedError(ValueError):
    """Raised when a recovery command is rejected without a control change.

    Unknown attempt IDs, mismatched identities, already-finalized attempts,
    concurrently changing attempts, and invalid ``--saved-at`` values leave
    intake and the command record unchanged.
    """


class RecoveryAttemptNotFoundError(RecoveryRejectedError):
    """The attempt ID matches neither the retained nor any recorded attempt.

    The operator contract answers ``not_found`` for it; the legacy path
    reports it like any other rejection. Nothing is stored.
    """


class RecoveryAlreadyFinalizedError(RecoveryRejectedError):
    """The attempt ID belongs to an attempt recorded as finalized.

    ``recovery release`` rejects it; ``recovery retry`` completes as a
    no-op, since no safe finalization step remains to retry.
    """


def parse_attempt_id(value: object) -> str:
    """Validate a recovery ``<attempt-id>``; raise without side effects."""

    if not isinstance(value, str) or not value.strip():
        raise RecoveryRejectedError(
            f"Invalid attempt ID {value!r}: must be the stable attempt identity"
            " (the checkpoint's started_at). No control change was accepted."
        )
    if len(value) > 256:
        raise RecoveryRejectedError(
            f"Invalid attempt ID {value!r}: must be at most 256 characters."
            " No control change was accepted."
        )
    return value.strip()


def parse_saved_at(value: object) -> str:
    """Validate a ``--saved-at <path-or-url>`` reference; raise without side effects."""

    if not isinstance(value, str) or not value.strip():
        raise RecoveryRejectedError(
            f"Invalid --saved-at value {value!r}: must be a non-empty path or URL"
            " where the retained work was secured. No control change was accepted."
        )
    if len(value) > 1024:
        raise RecoveryRejectedError(
            f"Invalid --saved-at value {value!r}: must be at most 1024 characters."
            " No control change was accepted."
        )
    return value.strip()


def attempt_marker(attempt_id: str) -> str:
    """The durable issue-comment marker identifying one attempt's result."""

    return f"<!-- agent-attempt: {attempt_id} -->"


#: The per-Worker identity recorded in every attempt-result comment when the
#: operator runs a shared-login pool with ``WORKER_ID`` set (issue #301).
#: The visible ``Worker: <id>`` line sits next to the existing outcome
#: details and the hidden marker sits next to the existing
#: ``<!-- agent-attempt: ... -->`` markers. Without ``WORKER_ID`` neither is
#: rendered, keeping the comment byte-for-byte identical to today. Existing
#: marker parsers match their own literal markers only, so this marker is
#: transparent to them by construction.
#: Prefix of the durable per-attempt marker. Every published attempt-result
#: comment carries it alone on its own line (see :func:`attempt_marker`).
AGENT_ATTEMPT_MARKER_PREFIX = "<!-- agent-attempt:"

AGENT_WORKER_MARKER_PREFIX = "<!-- agent-worker:"


def worker_marker(worker_id: str) -> str:
    """The durable issue-comment marker recording one attempt's Worker."""

    return f"<!-- agent-worker: {(worker_id or '').strip()} -->"


_WORKER_MARKER_RE = re.compile(re.escape(AGENT_WORKER_MARKER_PREFIX) + r"\s*(.*?)\s*-->")


def parse_agent_worker(body: str | None) -> str | None:
    """Return the ``<!-- agent-worker: ... -->`` identity in a comment, if any."""

    if not body:
        return None
    match = _WORKER_MARKER_RE.search(body)
    if match is None:
        return None
    value = match.group(1).strip()
    return value or None


def worker_line(worker_id: str) -> str:
    """The visible Worker line for an attempt-result comment, or empty."""

    cleaned = (worker_id or "").strip()
    if not cleaned:
        return ""
    return f"Worker: {cleaned}"


def worker_blocks(worker_id: str) -> tuple[str, str]:
    """The visible line block and hidden marker block for one Worker.

    Returns ``(line_block, marker_block)``, each either empty (no
    ``WORKER_ID``) or terminated with a newline so callers can splice them
    next to the existing outcome details and ``agent-attempt`` marker without
    changing any other byte.
    """

    cleaned = (worker_id or "").strip()
    if not cleaned:
        return ("", "")
    return (f"{worker_line(cleaned)}\n", f"{worker_marker(cleaned)}\n")


#: The claim-time reason an attempt was requeued, recorded as a hidden HTML
#: marker in every attempt-result comment. ``human`` means the issue carried
#: ``ready-for-agent`` when it was claimed; ``automatic`` means it carried
#: only ``round-finished`` (an automatic continuation without a human requeue);
#: ``conflict`` means it carried ``merge-conflict`` (a conflict requeue that
#: only brings an already-published branch up to date).
REQUEUE_SOURCE_HUMAN = "human"
REQUEUE_SOURCE_AUTOMATIC = "automatic"
REQUEUE_SOURCE_CONFLICT = "conflict"

REQUEUE_SOURCES = frozenset(
    {REQUEUE_SOURCE_HUMAN, REQUEUE_SOURCE_AUTOMATIC, REQUEUE_SOURCE_CONFLICT}
)


def requeue_source_marker(source: str) -> str:
    """The durable issue-comment marker recording one attempt's requeue source."""

    if source not in REQUEUE_SOURCES:
        raise ValueError(
            f"Invalid requeue source {source!r}: must be 'human', 'automatic', or 'conflict'"
        )
    return f"<!-- requeue-source: {source} -->"


def parse_requeue_source(body: str) -> str | None:
    """Return the requeue source recorded in a comment body, if any.

    Comments written before the marker existed carry no marker and read as
    ``None`` (a legacy result, counted as a human requeue).
    """

    if requeue_source_marker(REQUEUE_SOURCE_CONFLICT) in body:
        return REQUEUE_SOURCE_CONFLICT
    if requeue_source_marker(REQUEUE_SOURCE_AUTOMATIC) in body:
        return REQUEUE_SOURCE_AUTOMATIC
    if requeue_source_marker(REQUEUE_SOURCE_HUMAN) in body:
        return REQUEUE_SOURCE_HUMAN
    return None


def requeue_source_for_labels(labels: Container[str]) -> str:
    """Decide the requeue source from the claim snapshot's labels.

    ``ready-for-agent`` present means a human requeued the issue; otherwise
    the claim was an automatic continuation from ``round-finished``.
    """

    # The literal matches READY_FOR_AGENT in github_tracker without importing
    # it (this module must stay importable from the tracker and publication).
    return REQUEUE_SOURCE_HUMAN if "ready-for-agent" in labels else REQUEUE_SOURCE_AUTOMATIC


#: The single discoverable handoff record per implementation issue
#: (issue #282). The shared comment carries one short branch-following link
#: plus a hidden versioned marker; it never carries the per-attempt
#: ``agent-attempt`` or ``requeue-source`` markers, keeping it invisible to
#: the legacy attempt-result readers.
HANDOFF_RECORD_VERSION = 1
HANDOFF_RECORD_MARKER_PREFIX = "<!-- handoff-record:"


def find_block_marker(body: str, prefix: str) -> str | None:
    """Return the first hidden marker sitting alone on its own line, if any.

    A marker counts only when a line outside fenced code blocks starts with
    ``prefix`` with at most three leading spaces or tabs (mirroring the ATX
    heading rule, so indented code blocks never match) and closes on the same
    line, so prose, list items, blockquotes, and inline code spans that merely
    quote a marker never match, and neither does a marker quoted inside a
    fenced block. Returns the stripped marker line, or ``None``.
    """

    in_fence = False
    for line in (body or "").splitlines():
        stripped = line.strip()
        leading = line[: len(line) - len(line.lstrip())]
        if len(leading) > 3 or any(char not in " \t" for char in leading):
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith(prefix) and "-->" in stripped:
            return stripped
    return None


def is_handoff_record(body: str) -> bool:
    """Whether a comment body is the shared handoff record.

    Structural: the body must start (after up to three leading spaces) with
    the record heading (``## Handoff note``) or with the hidden
    ``handoff-record`` marker itself (bare-marker shorthand used in older
    tests), and a complete hidden marker must sit alone on its own line
    outside any fenced block. Human prose, lists, code spans, blockquotes,
    or fenced blocks that merely quote the marker elsewhere never match.
    """

    text = body or ""
    starts_heading = _HANDOFF_NOTE_HEADING_TOP_RE.search(text) is not None
    starts_marker = text.lstrip().startswith(HANDOFF_RECORD_MARKER_PREFIX)
    if not (starts_heading or starts_marker):
        return False
    return find_block_marker(text, HANDOFF_RECORD_MARKER_PREFIX) is not None


class AmbiguousContinuationError(ValueError):
    """The shared handoff metadata cannot be trusted for accounting.

    Raised when the trusted comment history carries more than one shared
    handoff record, or a shared body that is malformed or uses an
    unsupported version. Callers must retain the issue for operator repair
    instead of silently granting a fresh budget.
    """


_ATTEMPT_MARKER_RE = re.compile(r"<!--\s*agent-attempt:\s*(.*?)\s*-->")


def parse_comment_attempt_id(body: str) -> str | None:
    """Return the ``<!-- agent-attempt: ... -->`` identity in a comment, if any."""

    match = _ATTEMPT_MARKER_RE.search(body or "")
    if match is None:
        return None
    value = match.group(1).strip()
    return value or None


def _attempt_id_sort_key(value: str) -> tuple[int, object]:
    """Order attempt IDs chronologically; unparseable IDs sort as strings.

    Checkpoint IDs are UTC ``started_at`` stamps, so parsed datetimes order
    correctly even when microseconds are present (plain string comparison
    misorders ``...00Z`` past ``...00.000001Z``). Unparseable IDs fall back
    to string order and never match a well-formed shared record.
    """

    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00")
    except (ValueError, AttributeError):
        return (1, value)
    return (0, parsed)


def attempt_id_greater(first: str, second: str) -> bool:
    """Whether one attempt ID orders chronologically after another.

    Public so the shared-record publisher and the recovery hold share the
    same chronological ordering as the accounting resolver.
    """

    return _attempt_id_sort_key(first) > _attempt_id_sort_key(second)


def resolve_automatic_continuation_count(
    bodies_newest_first: tuple[str, ...] | list[str],
    *,
    issue_number: int | None = None,
    repository: str | None = None,
) -> int:
    """Resolve the automatic-continuation standing from the shared record.

    The single trusted shared handoff record (issue #283) is authoritative
    when present: its ``continuation_count`` already encodes the row up to
    its own attempt, and ordinary non-handoff results newer than that
    attempt (in attempt-ID order) are reconciled on top so a newer failure
    or human requeue cannot be hidden by older handoff metadata. An
    overlapping legacy result for the same attempt counts once (the shared
    record wins and the duplicate is ignored). Conflict-attempt results
    stay transparent: they neither consume nor reset the budget.

    With no shared metadata the count initialises from trusted historical
    result comments using the legacy semantics
    (:func:`count_automatic_continuations`), so older issues migrate
    without comment changes. Missing shared metadata alone is not
    ambiguous: it reads as the legacy count.

    More than one trusted shared body, or any trusted shared body that is
    malformed or uses an unsupported version, raises
    :class:`AmbiguousContinuationError`: the history cannot verify the
    standing, so callers must retain the issue instead of granting a fresh
    budget. A record naming a different issue or repository than the
    caller expects is likewise ambiguous.
    """

    shared_bodies = [body for body in bodies_newest_first if is_handoff_record(body)]
    if not shared_bodies:
        return count_automatic_continuations(bodies_newest_first)
    # Local import: handoff_record imports this module for its markers.
    from simple_coding_agent.handoff_record import parse_handoff_record

    records = []
    for body in shared_bodies:
        record = parse_handoff_record(body)
        if record is None:
            raise AmbiguousContinuationError(
                "the shared handoff record is malformed or uses an unsupported version;"
                " the standing cannot be verified"
            )
        records.append(record)
    if len(records) != 1 or len(shared_bodies) != 1:
        raise AmbiguousContinuationError(
            "more than one shared handoff comment is present;"
            " the standing cannot be verified"
        )
    record = records[0]
    if issue_number is not None and record.issue_number != issue_number:
        raise AmbiguousContinuationError(
            "the shared handoff record names a different issue;"
            " the standing cannot be verified"
        )
    if repository is not None and record.repository != repository:
        raise AmbiguousContinuationError(
            "the shared handoff record names a different repository;"
            " the standing cannot be verified"
        )
    shared_attempt = record.attempt_id
    newer_automatics = 0
    for body in bodies_newest_first:
        if is_handoff_record(body):
            continue
        if is_conflict_attempt(body):
            continue
        if is_pr_head_stale_notice(body):
            continue
        if not is_attempt_result_comment(body):
            # Not a structural ordinary result (human prose, quoted markers,
            # or legacy bodies without an attempt marker): ignore it so quoted
            # markers never count or reset the standing.
            continue
        attempt_id = parse_comment_attempt_id(body)
        if attempt_id is None:
            # Unmarked legacy results predate the shared-record era, which
            # the shared count already summarizes; ignore them.
            continue
        if attempt_id == shared_attempt:
            # Overlapping legacy and shared records for the same attempt
            # count once: the shared record already carries it.
            continue
        if not attempt_id_greater(attempt_id, shared_attempt):
            # Older than the shared record: already summarized by it.
            continue
        if parse_requeue_source(body) != REQUEUE_SOURCE_AUTOMATIC:
            # A newer human requeue (or legacy unmarked result with an ID,
            # or any newer ordinary result) resets the row: only automatics
            # after it count, and the older shared standing is hidden.
            return newer_automatics
        newer_automatics += 1
    return record.continuation_count + newer_automatics


def count_automatic_continuations(bodies_newest_first: tuple[str, ...] | list[str]) -> int:
    """Count automatic-requeue result comments in a row from the newest.

    Stops at the most recent human-requeue result; a legacy unmarked comment
    counts as a human requeue and also stops the count. Conflict-attempt
    result comments are transparent: they are skipped without counting and
    without stopping the row, so a conflict resolution neither consumes nor
    resets the automatic-continuation budget. The shared handoff record is
    likewise transparent: it is skipped without counting and without stopping
    the row, so it never reads as an extra legacy attempt-result comment.
    """

    count = 0
    for body in bodies_newest_first:
        if is_handoff_record(body):
            continue
        if is_conflict_attempt(body):
            continue
        if is_pr_head_stale_notice(body):
            continue
        if not is_attempt_result_comment(body):
            # Human prose or quoted markers are not results: stop the row
            # instead of counting a quoted automatic marker.
            break
        if parse_requeue_source(body) != REQUEUE_SOURCE_AUTOMATIC:
            break
        count += 1
    return count


#: Machine-readable outcomes carried by the conflict-attempt marker. Every
#: conflict attempt posts exactly one result comment stamped with one of
#: these; ``skipped`` names its entry-check reason separately.
CONFLICT_OUTCOME_SUCCESS = "success"
CONFLICT_OUTCOME_SKIPPED = "skipped"
CONFLICT_OUTCOME_REBASE_CONFLICT = "rebase_conflict"
CONFLICT_OUTCOME_SETUP_FAILED = "setup_failed"
CONFLICT_OUTCOME_CHECK_FAILED = "check_failed"
CONFLICT_OUTCOME_PUSH_FAILED = "push_failed"
CONFLICT_OUTCOME_ERROR = "error"
#: The single model resolution session reached its ordinary turn, time, or
#: token limit instead of resolving the conflict (issue #271). An ordinary
#: failure: nothing is pushed and no handoff note is written.
CONFLICT_OUTCOME_MODEL_LIMIT = "model_limit"
#: The model resolution changed the rebased commit count (a squash, drop, or
#: amend of the pull request's own commits) instead of adding fixes only on
#: top (issue #271). An ordinary failure: nothing is pushed.
CONFLICT_OUTCOME_RESOLUTION_FAILED = "resolution_failed"
#: A ``success``-path push that left the remote head unchanged: the rebase
#: applied cleanly and the check passed, but nothing new reached the pull
#: request. It counts as a failure toward the conflict-attempt budget.
CONFLICT_OUTCOME_NO_CHANGE = "no_change"

CONFLICT_OUTCOMES = frozenset(
    {
        CONFLICT_OUTCOME_SUCCESS,
        CONFLICT_OUTCOME_SKIPPED,
        CONFLICT_OUTCOME_REBASE_CONFLICT,
        CONFLICT_OUTCOME_SETUP_FAILED,
        CONFLICT_OUTCOME_CHECK_FAILED,
        CONFLICT_OUTCOME_PUSH_FAILED,
        CONFLICT_OUTCOME_ERROR,
        CONFLICT_OUTCOME_MODEL_LIMIT,
        CONFLICT_OUTCOME_RESOLUTION_FAILED,
        CONFLICT_OUTCOME_NO_CHANGE,
    }
)

#: Entry-check reasons for a ``skipped`` conflict attempt.
CONFLICT_REASON_NO_OPEN_PR = "no_open_pr"
CONFLICT_REASON_DRAFT = "draft"
CONFLICT_REASON_NOT_CONFLICTING = "not_conflicting"
CONFLICT_REASON_BASE_MISMATCH = "base_mismatch"
#: The pull request's recorded head differs from the published branch tip
#: observed at claim: GitHub stopped syncing the pull request with its
#: branch, so rebasing and pushing would change nothing on the pull request.
CONFLICT_REASON_STALE_HEAD = "stale_head"

#: Marker keys reserved for the model resolution follow-up (#271): the
#: conflicted files, the files the resolution changed outside them, and the
#: fix commits it publishes.
_CONFLICT_MARKER_PREFIX = "<!-- conflict-attempt:"


def conflict_attempt_marker(
    outcome: str,
    *,
    sha: str | None = None,
    reason: str | None = None,
    files: tuple[str, ...] | list[str] = (),
    fix_commits: tuple[str, ...] | list[str] = (),
    extra_files: tuple[str, ...] | list[str] = (),
) -> str:
    """The durable issue-comment marker recording one conflict attempt's outcome.

    ``outcome`` is one of :data:`CONFLICT_OUTCOMES`; ``sha`` is the pushed
    rebased revision (``None`` renders as ``none`` when nothing was pushed).
    ``reason`` names the entry-check reason for a ``skipped`` outcome.
    ``files`` names the conflicted files, ``extra_files`` the files the model
    resolution changed outside them, and ``fix_commits`` the fix commits the
    model resolution added on top; each is omitted when empty. Values are
    restricted to marker-safe characters so the comment stays greppable.
    """

    if outcome not in CONFLICT_OUTCOMES:
        raise ValueError(f"Invalid conflict outcome {outcome!r}")
    values = [outcome, sha or "none"]
    if reason:
        values.append(reason)
    values.extend(files)
    values.extend(fix_commits)
    values.extend(extra_files)
    for value in values:
        if not value or any(character.isspace() for character in value):
            raise ValueError(f"Invalid conflict marker value {value!r}")
    parts = [f"outcome={outcome}", f"sha={sha or 'none'}"]
    if reason:
        parts.append(f"reason={reason}")
    if files:
        parts.append(f"files={','.join(files)}")
    if fix_commits:
        parts.append(f"fix_commits={','.join(fix_commits)}")
    if extra_files:
        parts.append(f"extra_files={','.join(extra_files)}")
    return f"{_CONFLICT_MARKER_PREFIX} {' '.join(parts)} -->"


def parse_conflict_attempt(body: str) -> dict[str, str] | None:
    """Return the conflict-attempt marker fields in a comment body, if any.

    Unknown keys are preserved so newer writers stay readable to older
    readers; a body without the marker reads as ``None``.
    """

    start = body.find(_CONFLICT_MARKER_PREFIX)
    if start < 0:
        return None
    end = body.find("-->", start)
    if end < 0:
        return None
    fields: dict[str, str] = {}
    for token in body[start + len(_CONFLICT_MARKER_PREFIX) : end].split():
        key, separator, value = token.partition("=")
        if separator and key and value:
            fields[key] = value
    if "outcome" not in fields:
        return None
    return fields


def is_conflict_attempt(body: str) -> bool:
    """Whether a comment body is a structural conflict-attempt result.

    The body must start (after up to three leading spaces) with the
    conflict-attempt header and carry the conflict marker alone on its own
    line outside any fenced block, or be the bare marker itself (shorthand
    used in older tests). Human prose quoting the marker elsewhere never
    matches.
    """

    text = body or ""
    if find_block_marker(text, _CONFLICT_MARKER_PREFIX) is None:
        return False
    if text.lstrip().startswith(_CONFLICT_MARKER_PREFIX):
        return True
    return _CONFLICT_HEADER_TOP_RE.search(text) is not None


def is_attempt_result_comment(
    body: str, kinds: tuple[str, ...] | list[str] | None = None
) -> bool:
    """Whether a comment body is a structural ordinary attempt-result comment.

    The body must start (after up to three leading spaces) with the ordinary
    result header (``## Agent Attempt Result: <kind>``) and carry a
    well-formed ``agent-attempt`` marker with a non-empty id alone on its own
    line outside any fenced block. When ``kinds`` is given the header kind
    must be one of them (e.g. ``("handoff", "incomplete")`` for continuation
    detection). Human prose quoting the header or the marker elsewhere never
    matches.
    """

    text = body or ""
    match = _ORDINARY_HEADER_TOP_RE.search(text)
    if match is None:
        return False
    if kinds is not None and match.group(1) not in kinds:
        return False
    marker = find_block_marker(text, AGENT_ATTEMPT_MARKER_PREFIX)
    if marker is None:
        return False
    parsed = _ATTEMPT_MARKER_RE.search(marker)
    return parsed is not None and bool(parsed.group(1).strip())


#: Hidden marker identifying the conflict-attempt result that escalated its
#: issue to a human. The escalating attempt's own result comment carries it,
#: so the streak stops there: after a human removes ``ready-for-human`` the
#: next poll requeues with the full budget.
CONFLICT_ESCALATION_MARKER = "<!-- conflict-escalation -->"


def is_conflict_escalation(body: str) -> bool:
    """Whether a comment body is the escalation comment of its streak.

    Structural: the body must start with the conflict-attempt header and
    carry the escalation marker alone on its own line outside any fenced
    block. Human prose quoting the marker elsewhere never matches.
    """

    text = body or ""
    if find_block_marker(text, CONFLICT_ESCALATION_MARKER) is None:
        return False
    return _CONFLICT_HEADER_TOP_RE.search(text) is not None


#: Hidden marker identifying a pull-request-head-out-of-sync notice. The
#: detector posts one notice comment per stale state on the issue behind the
#: branch; the marker names the pull request, its recorded head, and the
#: branch tip, so a later poll can tell whether the state changed (a new
#: comment) or is already reported (no comment).
_PR_HEAD_STALE_MARKER_PREFIX = "<!-- pr-head-stale:"


def pr_head_stale_marker(pr_number: int, head_sha: str, branch_tip: str) -> str:
    """The durable marker recording which stale head state a notice reported."""

    for value in (head_sha, branch_tip):
        if not value or any(character.isspace() for character in value):
            raise ValueError(f"Invalid stale-head marker value {value!r}")
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError(f"Invalid stale-head pull request number {pr_number!r}")
    return (
        f"{_PR_HEAD_STALE_MARKER_PREFIX} pr={pr_number}"
        f" head={head_sha} tip={branch_tip} -->"
    )


def parse_pr_head_stale(body: str) -> dict[str, str] | None:
    """Return the stale-head marker fields in a comment body, if any.

    A body without the marker reads as ``None``.
    """

    start = body.find(_PR_HEAD_STALE_MARKER_PREFIX)
    if start < 0:
        return None
    end = body.find("-->", start)
    if end < 0:
        return None
    fields: dict[str, str] = {}
    for token in body[start + len(_PR_HEAD_STALE_MARKER_PREFIX) : end].split():
        key, separator, value = token.partition("=")
        if separator and key and value:
            fields[key] = value
    if not all(key in fields for key in ("pr", "head", "tip")):
        return None
    return fields


def is_pr_head_stale_notice(body: str) -> bool:
    """Whether a comment body is a pull-request-head-out-of-sync notice."""

    return parse_pr_head_stale(body) is not None


def pr_head_stale_notice_body(
    *,
    repository: str,
    branch: str,
    pr_number: int,
    head_sha: str,
    branch_tip: str,
) -> str:
    """Build the one-per-state detector notice for a stale pull request head.

    The body names both shas, links the pull request, and carries the
    recovery that worked: never close and reopen the pull request (GitHub
    refuses the reopen after a force-push), and open a replacement pull
    request from the same branch instead. The hidden marker identifies the
    exact stale state so later polls deduplicate.
    """

    pr_link = f"https://github.com/{repository}/pull/{pr_number}"
    return (
        "## Pull request head out of sync\n\n"
        f"The pull request [#{pr_number}]({pr_link}) behind `{branch}` reports"
        f" merge conflicts, but its recorded head `{head_sha}` differs from"
        f" the tip of the branch (`{branch_tip}`). The detector skipped the"
        " `merge-conflict` requeue, so no conflict attempt will run until a"
        " human resolves the desync.\n\n"
        "Do not close and reopen the pull request: GitHub refuses the reopen"
        " with `422 ... branch was force-pushed or recreated`. Open a"
        f" replacement pull request from the same `{branch}` branch"
        " instead.\n\n"
        f"{pr_head_stale_marker(pr_number, head_sha, branch_tip)}"
    )


def is_conflict_failure(body: str) -> bool:
    """Whether a comment body is a conflict-attempt failure counting toward the budget.

    Failures are an unresolved conflict, a red check, an infrastructure
    error (setup, push, or unexpected error), ``no_change`` (a push that
    left the remote head unchanged), and any unknown conflict outcome
    (including a model-limit or restart-recovery error published as a
    conflict result). A successful push of a new sha, a ``skipped``
    result, and an escalation comment are not failures: they stop the
    streak. A body without a conflict-attempt marker is not a conflict
    failure either (an ordinary attempt result stops the streak).
    """

    if is_conflict_escalation(body):
        return False
    if not is_conflict_attempt(body):
        return False
    parsed = parse_conflict_attempt(body)
    if parsed is None:
        return False
    outcome = parsed.get("outcome", "")
    if outcome == CONFLICT_OUTCOME_SKIPPED:
        return False
    if outcome == CONFLICT_OUTCOME_SUCCESS:
        # A pushed sha of ``none`` means nothing reached the remote branch,
        # so the attempt changed nothing despite its outcome.
        return parsed.get("sha", "none") in ("", "none")
    return True


def count_conflict_failures(bodies_newest_first: tuple[str, ...] | list[str]) -> int:
    """Count consecutive conflict-attempt failures from the newest comment.

    The streak stops at a successful conflict attempt (it pushed a new
    sha), an ordinary attempt result (an ``agent-attempt`` marker without
    the conflict marker), a ``skipped`` result, or the latest escalation
    comment. Any other comment without a conflict-attempt marker also
    stops the streak. The shared handoff record is transparent instead: it
    is skipped without counting and without stopping the streak, so it never
    reads as an extra legacy attempt-result comment. Only the failure rows
    themselves are counted; the boundary comment that stops the row never is.
    """

    count = 0
    for body in bodies_newest_first:
        if is_conflict_escalation(body):
            break
        if is_handoff_record(body):
            continue
        if is_pr_head_stale_notice(body):
            continue
        if not is_conflict_attempt(body):
            break
        if not is_conflict_failure(body):
            break
        count += 1
    return count


def release_comment_body(
    *,
    issue_number: int,
    attempt_id: str,
    actual_outcome: str,
    failure_reason: str,
    saved_at: str,
    branch: str,
    requeue_source: str = REQUEUE_SOURCE_HUMAN,
    worker_id: str = "",
    verdict_recorded: bool = False,
) -> str:
    """Build the abandonment comment for ``recovery release``.

    The comment states the actual attempt outcome and the failure, records
    where the operator secured the work, and never claims a successful
    handoff or an unpublished branch as a success. With
    ``verdict_recorded`` the outcome is the verdict publication recorded
    (ADR 0010), which the release keeps; only a recorded ``complete``, whose
    pull request already exists, drops the "not published as a success"
    note from the branch line. Without it the outcome was inferred and the
    comment is byte-for-byte the legacy body. With ``worker_id`` set the comment
    carries the visible ``Worker:`` line and the hidden ``agent-worker``
    marker.
    """

    marker = attempt_marker(attempt_id)
    source_marker = requeue_source_marker(requeue_source)
    worker_block, worker_marker_block = worker_blocks(worker_id)
    branch_note = "retained work secured by the operator; not published as a success"
    if verdict_recorded:
        if actual_outcome == "complete":
            branch_note = "retained work secured by the operator"
        outcome_text = (
            f"The attempt `{attempt_id}` for issue #{issue_number} recorded the"
            f" verdict `{actual_outcome}` when it was published, but did not"
            " complete finalization and was explicitly released by the"
            " operator. The release keeps the recorded verdict."
        )
    else:
        outcome_text = (
            f"The attempt `{attempt_id}` for issue #{issue_number} did not complete"
            " finalization and was explicitly released by the operator."
        )
    return (
        f"## Agent Attempt Result: {actual_outcome}\n\n"
        f"**Branch**: `{branch}` ({branch_note})\n"
        f"{worker_block}\n"
        "### Outcome\n"
        f"{outcome_text}\n\n"
        "### Failure\n"
        f"{failure_reason}\n\n"
        "### Saved work\n"
        f"Retained work was secured at: `{saved_at}`\n\n"
        "This release does not claim a successful handoff and does not"
        " requeue the issue.\n\n"
        f"{marker}\n"
        f"{worker_marker_block}"
        f"{source_marker}"
    )


def retry_next_action(attempt_id: str) -> str:
    """The operator action clearing a retryable hold."""

    return (
        f"Run `agentctl recovery retry {attempt_id}` to retry the unconfirmed"
        " publication, release, cleanup, and accounting steps; if the retained"
        " work is already secured elsewhere, run"
        f" `agentctl recovery release {attempt_id} --saved-at <path-or-url>` instead."
    )


def release_next_action() -> str:
    """The operator action after securing retained work."""

    return (
        "Secure the retained branch, worktree, and checkpoint first, then run"
        " `agentctl recovery release <attempt-id> --saved-at <path-or-url>`."
    )


def describe_hold(
    *,
    issue_number: int | None,
    attempt_id: str | None,
    phase: str | None,
    reason: str,
) -> str:
    """Render the hold reason naming the affected attempt, for status and resume."""

    if issue_number is not None and attempt_id:
        where = f"issue #{issue_number} (attempt {attempt_id})"
        if phase:
            where += f" (phase {phase})"
        return f"Retained attempt for {where}: {reason}"
    if attempt_id:
        return f"Retained attempt {attempt_id}: {reason}"
    return reason


#: Structural signal of a generated handoff attempt-result comment, modern or
#: legacy: the result header with the ``handoff`` outcome at the top of the
#: body (after up to three leading spaces, so indented code blocks never
#: match). Markers (``agent-attempt``,
#: ``requeue-source``) are not required, so comments posted before the markers
#: existed are still recognized. Human prose quoting the header anywhere else
#: (prose, lists, code spans, blockquotes, fenced blocks) is never matched:
#: the header is only ever rendered by publication at the top.
_ORDINARY_HEADER_TOP_RE = re.compile(
    r"\A[ \t]{0,3}#{1,6}\s*Agent Attempt Result:\s*([A-Za-z_]+)"
)

_CONFLICT_HEADER_TOP_RE = re.compile(
    r"\A[ \t]{0,3}#{1,6}\s*Conflict Attempt Result\b"
)

_HANDOFF_NOTE_HEADING_TOP_RE = re.compile(
    r"\A[ \t]{0,3}#{1,6}\s*Handoff note\b"
)

#: Machine bookkeeping lines publication renders onto its shared result
#: comment. They route humans and machines to the published work (branch, PR,
#: note commit, merge, conflict standing), name the Worker that wrote the
#: attempt, or carry the budget standing; none of them is guidance for the
#: next implementation.
_BOOKKEEPING_LINE_RES = (
    re.compile(r"^\*\*(Branch|PR|Handoff note commit|Merge|Conflict attempts)\*\*:"),
    re.compile(r"^Automatic continuation \d+/\d+ used;"),
    re.compile(r"^Worker:"),
)

#: Any hidden HTML marker, wherever it sits on the line.
_HIDDEN_MARKER_RE = re.compile(r"<!--.*?-->")


def is_generated_handoff_result(body: str) -> bool:
    """Whether a comment body is a generated handoff attempt-result.

    Structural, never identity-based: the handoff result header at the top
    identifies the comment no matter who authored it, so a human note that
    happens to share the agent's login is never mistaken for one (and vice
    versa). Legacy bodies starting with the header but predating markers
    still match, so old handoffs stay excluded from prompts.
    """

    text = body or ""
    match = _ORDINARY_HEADER_TOP_RE.search(text)
    return match is not None and match.group(1) == "handoff"


def is_generated_result_comment(body: str) -> bool:
    """Whether a comment body is any generated attempt-result comment.

    Structural: the ordinary or conflict header must start the body. Hidden
    markers alone never identify a result (including the transparent
    ``agent-worker`` marker), so human prose quoting a marker passes through
    verbatim and is never bookkeeping-stripped.
    """

    text = body or ""
    if _ORDINARY_HEADER_TOP_RE.search(text) is not None:
        return True
    return _CONFLICT_HEADER_TOP_RE.search(text) is not None


def strip_result_bookkeeping(body: str) -> str:
    """Remove machine bookkeeping from a generated result comment.

    Drops the hidden markers (including the transparent ``agent-worker``
    marker), the branch/PR/note-commit/merge/conflict standing lines, the
    Worker line, and the automatic-continuation standing line, keeping
    the human-readable evidence and details prose. Blank fallout is
    collapsed so the remainder stays readable in a prompt.
    """

    lines: list[str] = []
    for line in (body or "").splitlines():
        stripped = _HIDDEN_MARKER_RE.sub("", line)
        if not stripped.strip():
            continue
        if any(pattern.match(stripped.strip()) for pattern in _BOOKKEEPING_LINE_RES):
            continue
        lines.append(stripped.rstrip())
    return "\n".join(lines).strip()


#: Structural header of a foreign ``coding-agent`` claim comment: the literal
#: ``coding-agent claims <workflow>#<n>/<k>`` line at the very top of the
#: body (after up to three leading spaces, so indented code blocks never
#: match). Human prose quoting the line anywhere else never matches: the
#: runtime always renders it at the top.
_CODING_AGENT_CLAIM_HEADER_RE = re.compile(
    r"\A[ \t]{0,3}coding-agent claims [A-Za-z0-9_-]+#\d+/\d+\b"
)

#: Structural header of a foreign ``coding-agent`` terminal comment: the
#: literal ``coding-agent <workflow>#<n>/<k>: <outcome>`` line at the very
#: top of the body. Same top-only rule as the claim header above.
_CODING_AGENT_TERMINAL_HEADER_RE = re.compile(
    r"\A[ \t]{0,3}coding-agent [A-Za-z0-9_-]+#\d+/\d+:\s*\S"
)

#: The ``kind`` recorded in a foreign ``coding-agent`` trailing marker for a
#: claim or terminal comment.
_CODING_AGENT_CLAIM_KIND_RE = re.compile(r"kind\s*=\s*(?:claim|terminal)\b")

#: The ``kind`` recorded in a foreign trailing marker for a triage document.
_CODING_AGENT_POST_COMMENT_KIND_RE = re.compile(r"kind\s*=\s*post-comment\b")

#: The runtime-written footer closing a foreign ``coding-agent`` triage
#: document. Only the ``Attempt`` and ``Workflow`` lines are required: they
#: uniquely identify the document however the model words the ``Step`` and
#: ``Configuration`` lines around them.
_CODING_AGENT_TRIAGE_ATTEMPT_RE = re.compile(
    r"^Attempt:\s*triage#\d+/\d+\s*$", re.MULTILINE
)
_CODING_AGENT_TRIAGE_WORKFLOW_RE = re.compile(
    r"^Workflow:\s*triage\s*$", re.MULTILINE
)

#: How many trailing lines before the final marker may carry the triage
#: footer. The footer is runtime-written directly above the marker, so a
#: human discussion that merely mentions the footer lines mid-body never
#: matches.
_CODING_AGENT_TRIAGE_FOOTER_LINES = 15

#: Per-comment and total bounds for the comment part of the starting prompt
#: (issue #430). They mirror the foreign ``coding-agent`` presentation bound
#: (8,000 characters per comment, 64,000 in total): growth is human-paced,
#: but the prompt must stay bounded without relying on the model to ignore
#: superseded history.
PROMPT_COMMENT_PER_COMMENT_LIMIT = 8000
PROMPT_COMMENTS_TOTAL_LIMIT = 64000


def _trailing_hidden_marker(stripped: str) -> str | None:
    """Return the trailing hidden marker in a right-stripped body, if any.

    The marker must end exactly at the end of the body, so a human comment
    that merely quotes a marker mid-body never matches.
    """

    markers = list(_HIDDEN_MARKER_RE.finditer(stripped))
    if not markers:
        return None
    last = markers[-1]
    if last.end() != len(stripped):
        return None
    return last.group(0)


def is_coding_agent_claim_or_terminal(body: str) -> bool:
    """Whether a comment body is a foreign ``coding-agent`` claim or terminal.

    Structural, never identity-based: the ``coding-agent claims ...`` or
    ``coding-agent <workflow>#<n>/<k>: <outcome>`` header must start the
    body, and the matching ``<!-- coding-agent attempt=... kind=claim|terminal
    ... -->`` marker must close it. Either half alone -- a human quoting the
    header in prose or the marker in a code span -- passes through verbatim.
    """

    text = body or ""
    if _CODING_AGENT_CLAIM_HEADER_RE.search(text) is None and (
        _CODING_AGENT_TERMINAL_HEADER_RE.search(text) is None
    ):
        return False
    stripped = text.rstrip()
    if not stripped.endswith("-->"):
        return False
    marker = _trailing_hidden_marker(stripped)
    if marker is None:
        return False
    if "coding-agent" not in marker:
        return False
    if re.search(r"attempt\s*=", marker) is None:
        return False
    return _CODING_AGENT_CLAIM_KIND_RE.search(marker) is not None


def is_coding_agent_triage_document(body: str) -> bool:
    """Whether a comment body is a foreign ``coding-agent`` triage document.

    Structural: the body must close with the runtime-written footer (an
    ``Attempt: triage#<n>/<k>`` line and a ``Workflow: triage`` line in the
    lines directly above the end) followed by a trailing ``kind=post-comment``
    hidden marker. The model-written disclaimer line is deliberately not
    consulted: it is not always exact. A human comment that merely mentions
    the footer lines or quotes the marker elsewhere passes through verbatim.
    """

    text = body or ""
    stripped = text.rstrip()
    if not stripped.endswith("-->"):
        return False
    marker = _trailing_hidden_marker(stripped)
    if marker is None:
        return False
    if _CODING_AGENT_POST_COMMENT_KIND_RE.search(marker) is None:
        return False
    prefix = stripped[: stripped.rfind(marker)].strip()
    if not prefix:
        return False
    tail = "\n".join(prefix.splitlines()[-_CODING_AGENT_TRIAGE_FOOTER_LINES:])
    if _CODING_AGENT_TRIAGE_ATTEMPT_RE.search(tail) is None:
        return False
    return _CODING_AGENT_TRIAGE_WORKFLOW_RE.search(tail) is not None


def _truncate_prompt_comment(body: str) -> str:
    """Cap one prompt comment at the per-comment bound, marking truncation."""

    if len(body) <= PROMPT_COMMENT_PER_COMMENT_LIMIT:
        return body
    note = f"\n...[comment truncated to {PROMPT_COMMENT_PER_COMMENT_LIMIT} characters]"
    head = PROMPT_COMMENT_PER_COMMENT_LIMIT - len(note)
    return body[:head] + note


def _apply_prompt_comment_bound(comments: list[str]) -> tuple[str, ...]:
    """Drop the oldest whole comments past the total bound, noting how many."""

    total = sum(len(comment) for comment in comments)
    dropped = 0
    while comments and total > PROMPT_COMMENTS_TOTAL_LIMIT:
        total -= len(comments.pop(0))
        dropped += 1
    if dropped == 0:
        return tuple(comments)
    noun = "comment" if dropped == 1 else "comments"
    omission = (
        f"[... {dropped} older {noun} omitted from the prompt"
        " to stay within the size bound.]"
    )
    return (omission, *comments)


def filter_prompt_comments(bodies: Iterable[str]) -> tuple[str, ...]:
    """Filter trusted comments down to what a starting prompt may carry.

    Generated handoff results are superseded by the replacement Handoff
    note committed on the resumed branch, so they (including their note
    payloads) are dropped wholesale. Remaining generated results keep
    their human-readable prose with the machine bookkeeping stripped.
    Foreign ``coding-agent`` claim and terminal comments are pure noise for
    the model, so structural matches (header at the top plus the matching
    trailing marker) are dropped wholesale; a human quoting only the header
    or only the marker passes through verbatim. Of the foreign
    ``coding-agent`` triage documents at most one -- the newest -- is kept;
    older briefs are superseded by the re-triage, while human comments
    between them keep their order. The surviving comments are bounded in
    total: the oldest whole comments past the bound are dropped and one
    omission line says how many. Ordinary human guidance passes through
    verbatim in its existing order.

    Presentation-only: detection, budget counting, and publication
    recovery keep reading the unfiltered history.
    """

    staged: list[tuple[str, bool]] = []
    for body in bodies:
        if is_generated_handoff_result(body):
            continue
        if is_coding_agent_claim_or_terminal(body):
            continue
        if is_coding_agent_triage_document(body):
            staged.append((body, True))
            continue
        if is_generated_result_comment(body):
            stripped = strip_result_bookkeeping(body)
            if stripped:
                staged.append((stripped, False))
            continue
        staged.append((body, False))
    triage_positions = [index for index, (_, triage) in enumerate(staged) if triage]
    if len(triage_positions) > 1:
        keep = triage_positions[-1]
        staged = [
            (content, triage)
            for index, (content, triage) in enumerate(staged)
            if not triage or index == keep
        ]
    truncated = [_truncate_prompt_comment(content) for content, _ in staged]
    return _apply_prompt_comment_bound(truncated)


# ---------------------------------------------------------------------------
# Retained-attempt inference (issue #111)
# ---------------------------------------------------------------------------
#
# Single source of truth for "checkpoint phase + commits + archive markers
# -> what happened, what may safely be redone". Both startup reconciliation
# and ``recovery retry`` infer through :func:`infer_retry_decision`;
# ``recovery release`` infers through :func:`infer_release_outcome`.
# Conflict detection (:func:`infer_conflict_reason`) and the status hold
# snapshot builders below live here for the same reason: one set of
# recovery rules, testable without constructing a lifecycle.
#
# The functions are pure: workspace reads (commits, handoff-note commits,
# dirty state) and archive reads happen at the call site through the
# attempt-workspace seam and are passed in as plain evidence. The one
# lifecycle side effect the old inference performed inline -- advancing a
# ``MODEL_RUNNING`` checkpoint with preserved commits to ``PUSHING`` -- is
# reported as :attr:`RetryInference.advance_to_pushing` so the caller
# performs it alongside its event log.

#: Reason when the final check started but never finished.
RETRY_FINAL_CHECK_INTERRUPTED_REASON = (
    "Final check was interrupted before completing;"
    " committed work is preserved on the branch."
)

#: Reason when model execution left preserved commits behind.
RETRY_MODEL_INTERRUPTED_WITH_COMMITS_REASON = (
    "Model execution was interrupted; preserved committed work."
)

#: Reason when model execution left no commits behind.
RETRY_MODEL_INTERRUPTED_NO_COMMITS_REASON = (
    "Model execution was interrupted without commits."
)

#: Reason when the attempt never reached model execution.
RETRY_BEFORE_MODEL_REASON = "Attempt was interrupted before model execution."

#: Reason when pushing/publishing left completed local evidence behind.
RETRY_RECOVERED_EVIDENCE_REASON = (
    "Recovered previously completed local evidence for publication."
)

#: Reason when pushing/publishing left a valid handoff note behind.
RETRY_RECOVERED_HANDOFF_REASON = (
    "Recovered a previously committed handoff note for publication."
)


def _infrastructure_decision(reason: str) -> CompletionDecision:
    """An infrastructure-error decision that publishes nothing."""

    return CompletionDecision(
        AttemptOutcome.INFRASTRUCTURE_ERROR, False, PublicationPath.NONE, (reason,)
    )


@dataclass(frozen=True)
class HandoffNoteEvidence:
    """A committed handoff note found on the retained branch, as validated.

    ``details`` is the note text read for the result comment (only needed
    when the note is valid); ``reason`` is the validation reason (only
    needed when it is not).
    """

    revision: str
    valid: bool
    reason: str = ""
    details: str = ""


@dataclass(frozen=True)
class RetryEvidence:
    """Workspace evidence for one retained-attempt retry inference.

    ``note`` is ``None`` when no handoff note commit is on the branch (or
    the phase never looks for one); ``final_check_interrupted`` only
    matters in ``MODEL_RUNNING``.
    """

    phase: AttemptPhase
    has_commits: bool
    final_check_interrupted: bool = False
    note: HandoffNoteEvidence | None = None


@dataclass(frozen=True)
class RetryInference:
    """What a retained attempt means and what retry may safely redo."""

    decision: CompletionDecision
    details: str
    note_sha: str | None
    has_commits: bool
    advance_to_pushing: bool


def infer_retry_decision(evidence: RetryEvidence) -> RetryInference:
    """Infer the safe republication decision for a retained attempt.

    Pure: every workspace/archive read is already reflected in
    ``evidence``. ``advance_to_pushing`` is True exactly when the caller
    should advance a ``MODEL_RUNNING`` checkpoint with preserved commits
    (and no interrupted final check) to ``PUSHING`` before publishing.
    """

    def inferred(
        decision: CompletionDecision,
        *,
        details: str | None = None,
        note_sha: str | None = None,
        advance_to_pushing: bool = False,
    ) -> RetryInference:
        return RetryInference(
            decision=decision,
            details=decision.reasons[0] if details is None else details,
            note_sha=note_sha,
            has_commits=evidence.has_commits,
            advance_to_pushing=advance_to_pushing,
        )

    if evidence.phase is AttemptPhase.MODEL_RUNNING:
        if not evidence.has_commits:
            return inferred(
                _infrastructure_decision(RETRY_MODEL_INTERRUPTED_NO_COMMITS_REASON)
            )
        if evidence.final_check_interrupted:
            return inferred(
                CompletionDecision(
                    AttemptOutcome.INFRASTRUCTURE_ERROR,
                    False,
                    PublicationPath.PARTIAL,
                    (RETRY_FINAL_CHECK_INTERRUPTED_REASON,),
                )
            )
        return inferred(
            CompletionDecision(
                AttemptOutcome.INCOMPLETE,
                False,
                PublicationPath.PARTIAL,
                (RETRY_MODEL_INTERRUPTED_WITH_COMMITS_REASON,),
            ),
            advance_to_pushing=True,
        )
    if evidence.phase in (AttemptPhase.PUSHING, AttemptPhase.PUBLISHING):
        note = evidence.note
        if note is None:
            return inferred(
                CompletionDecision(
                    None,
                    True,
                    PublicationPath.COMPLETE,
                    (RETRY_RECOVERED_EVIDENCE_REASON,),
                )
            )
        if note.valid:
            return inferred(
                CompletionDecision(
                    AttemptOutcome.HANDOFF,
                    False,
                    PublicationPath.PARTIAL,
                    (RETRY_RECOVERED_HANDOFF_REASON,),
                ),
                details=note.details,
                note_sha=note.revision,
            )
        # An invalid recovered note is ordinary incomplete work, not an
        # infrastructure failure: the preserved commits still publish on
        # the partial path with the validation reason attached.
        return inferred(
            CompletionDecision(
                AttemptOutcome.INCOMPLETE,
                False,
                PublicationPath.PARTIAL,
                (note.reason,),
            )
        )
    return inferred(_infrastructure_decision(RETRY_BEFORE_MODEL_REASON))


def final_check_interrupted(record: Mapping[str, object] | None) -> bool:
    """Whether an archive record shows a final check that never finished.

    The runner records ``final_check_started`` immediately before running
    the check and ``final_check_finished`` right after it returns, so a
    marker without its finish means the process never survived the check.
    ``None`` (no archive) reads as not interrupted.
    """

    if record is None:
        return False
    return bool(record.get("final_check_started")) and not record.get(
        "final_check_finished"
    )


@dataclass(frozen=True)
class ReleaseEvidence:
    """Workspace evidence for one retained-attempt release inference."""

    phase: AttemptPhase
    has_commits: bool
    note_valid: bool = False


@dataclass(frozen=True)
class ReleaseInference:
    """The actual outcome a ``recovery release`` records."""

    outcome: AttemptOutcome
    reason: str


def infer_release_outcome(evidence: ReleaseEvidence) -> ReleaseInference:
    """Infer the actual outcome recorded by ``recovery release``.

    Pure: ``note_valid`` is whether a committed handoff note validated,
    ``has_commits`` is whether any work commit is on the branch.
    """

    phase_name = evidence.phase.value
    if evidence.note_valid:
        return ReleaseInference(
            AttemptOutcome.HANDOFF,
            "The handoff note was committed but finalization never"
            f" completed in phase {phase_name}; the handoff"
            " is recorded as not fulfilled (not a successful handoff),"
            " and the retained branch is not published as a success.",
        )
    if evidence.has_commits:
        return ReleaseInference(
            AttemptOutcome.INCOMPLETE,
            "Local work was preserved on the branch but finalization never"
            f" completed in phase {phase_name}; the operator"
            " secured the retained work and released the attempt.",
        )
    if evidence.phase in (AttemptPhase.CLAIMED, AttemptPhase.SETUP):
        return ReleaseInference(
            AttemptOutcome.INFRASTRUCTURE_ERROR,
            "The attempt was interrupted before model execution produced"
            f" commits (phase {phase_name}); the operator"
            " secured the retained state and released the attempt.",
        )
    return ReleaseInference(
        AttemptOutcome.INFRASTRUCTURE_ERROR,
        "Finalization was interrupted before its completion boundary"
        f" (phase {phase_name}); the operator secured the"
        " retained work and released the attempt.",
    )


@dataclass(frozen=True)
class ConflictEvidence:
    """Remote-claim evidence for the pre-retry conflict probe."""

    issue_number: int
    fetch_error: str | None = None
    missing: bool = False
    assignment_error: str | None = None
    self_assigned: bool | None = None
    holders: tuple[str, ...] = ()
    foreign_marker: str = ""


def infer_conflict_reason(evidence: ConflictEvidence) -> str | None:
    """Detect conflicting assignment before a retry.

    Returns a hold reason, or ``None`` when no conflict blocks the retry.
    A fetch failure or an unreadable assignment is ambiguous (the hold
    remains); a confidently observed assignment to someone else is
    conflicting (the retry must not overwrite it).
    """

    if evidence.fetch_error is not None:
        return (
            "remote issue state is ambiguous"
            f" ({evidence.fetch_error}); the retry must not replay"
            " a side effect it cannot verify."
        )
    if evidence.missing:
        return (
            f"issue #{evidence.issue_number} is unavailable on GitHub;"
            " the retry must not replay a side effect it cannot verify."
        )
    if evidence.assignment_error is not None:
        return (
            "remote assignment is ambiguous"
            f" ({evidence.assignment_error}); the retry must not replay"
            " a side effect it cannot verify."
        )
    if not evidence.self_assigned:
        if evidence.holders:
            holders = ", ".join(evidence.holders)
            return (
                f"issue #{evidence.issue_number} shows conflicting"
                " assignment changes (assigned to another assignee:"
                f" {holders}{evidence.foreign_marker}); the retry"
                " must not overwrite them and requires operator repair."
            )
        return (
            f"issue #{evidence.issue_number} shows conflicting"
            " assignment changes (it is assigned to another assignee,"
            f" no longer this agent{evidence.foreign_marker}); the"
            " retry must not overwrite them and requires operator repair."
        )
    return None


@dataclass(frozen=True)
class SharedRecordEvidence:
    """Shared-handoff-record evidence for the pre-retry shared-record probe."""

    issue_number: int
    attempt_id: str
    repository: str
    outcome: AttemptOutcome
    fetch_error: str | None = None
    record_missing: bool = False
    record_unreadable: bool = False
    record_issue_number: int | None = None
    record_repository: str | None = None
    record_attempt_id: str | None = None


def infer_shared_hold(evidence: SharedRecordEvidence) -> str | None:
    """Detect a shared handoff record that blocks a recovery retry.

    Pure: fetching and parsing the remote record happen at the call site
    through the publisher seam and are passed in as plain evidence.
    Returns a hold reason, or ``None`` when no shared record blocks the
    retry. An unreadable remote state, an unparseable record, a record
    naming a different issue or repository, or a record owned by a newer
    attempt all hold the retry: an older retained checkpoint never
    overwrites a newer shared record and is never treated as published
    merely because its own record was superseded. A record naming this
    attempt while the inferred outcome is not a handoff likewise holds: a
    confirmed handoff is never changed into another outcome. Anything else
    (no remote record, or an older record this retry may update) proceeds.
    """

    if evidence.fetch_error is not None:
        return (
            "shared handoff record is ambiguous"
            f" ({evidence.fetch_error}); the retry must not replay"
            " a side effect it cannot verify."
        )
    if evidence.record_missing:
        # No remote record: the migration path creates it on republication.
        return None
    if evidence.record_unreadable or evidence.record_attempt_id is None:
        return (
            "shared handoff record is unreadable; it is left untouched"
            " and the retry requires operator repair."
        )
    if (
        evidence.record_issue_number != evidence.issue_number
        or evidence.record_repository != evidence.repository
    ):
        return (
            "shared handoff record names a different issue or repository;"
            " the retry requires operator repair."
        )
    if attempt_id_greater(evidence.record_attempt_id, evidence.attempt_id):
        return (
            "a newer attempt already owns the shared handoff record;"
            " the older retained attempt must not overwrite it and is"
            " not treated as published."
        )
    if (
        evidence.record_attempt_id == evidence.attempt_id
        and evidence.outcome is not AttemptOutcome.HANDOFF
    ):
        return (
            "the shared handoff record already confirms a handoff for"
            " this attempt; the retry must not change it into another"
            " outcome and requires operator repair."
        )
    return None


T = TypeVar("T")


@dataclass(frozen=True)
class Evidence(Generic[T]):
    """One typed input to retained-attempt inference.

    ``kind`` is ``present`` (``value`` holds the read), ``absent`` (the
    read succeeded and found nothing), ``unreadable`` (the read failed;
    ``error`` names it), or ``not_requested`` (the caller intentionally
    skipped the read). Callers express their intended differences in the
    kind instead of threading flags through inference.
    """

    kind: str
    value: T | None = None
    error: str | None = None

    @classmethod
    def present(cls, value: T) -> Evidence[T]:
        return cls(kind="present", value=value)

    @classmethod
    def absent(cls) -> Evidence[T]:
        return cls(kind="absent")

    @classmethod
    def unreadable(cls, error: str) -> Evidence[T]:
        return cls(kind="unreadable", error=error)

    @classmethod
    def not_requested(cls) -> Evidence[T]:
        return cls(kind="not_requested")


@dataclass(frozen=True)
class RetainedEvidence:
    """One shared input to retained-attempt inference.

    Startup reconciliation, ``recovery retry``, and ``recovery release``
    all read the same evidence shape. Intentional caller differences are
    data: startup marks commits not-requested before model execution,
    retry and startup mark unprobed remote state not-requested, and a
    failed read is unreadable (retry holds; release stays best-effort).
    """

    phase: AttemptPhase
    commits: Evidence[bool]
    final_check: Evidence[bool]
    note: Evidence[HandoffNoteEvidence]
    recorded: Evidence[tuple[AttemptOutcome, str | None]]
    conflict: Evidence[ConflictEvidence]
    shared: Evidence[SharedRecordEvidence]
    is_conflict_attempt: bool = False


@dataclass(frozen=True)
class RecoveryDecision:
    """One shared decision for a retained attempt.

    ``retry`` is the republication to attempt (steered toward a recorded
    verdict when one exists); ``release`` is the outcome release records
    (the recorded verdict when one exists, else the workspace inference);
    ``hold`` is the safe-to-retry signal (``None`` when retry may proceed).
    """

    retry: RetryInference
    release: ReleaseInference
    hold: str | None


def _recovery_decided_outcome(decision: CompletionDecision) -> AttemptOutcome | None:
    """The outcome a publication decision aims at (``complete`` when eligible)."""

    if decision.outcome is not None:
        return decision.outcome
    if decision.publication_eligible:
        return AttemptOutcome.COMPLETE
    return None


def _recovery_steer_for_recorded_verdict(
    outcome: AttemptOutcome,
    reason: str | None,
    inferred: CompletionDecision,
    details: str,
    note_sha: str | None,
    has_commits: bool,
) -> tuple[CompletionDecision, str, str | None] | None:
    """Steer republication toward the recorded verdict, or ``None`` when unsafe."""

    if _recovery_decided_outcome(inferred) is outcome:
        return (inferred, details, note_sha)
    if outcome in (AttemptOutcome.HANDOFF, AttemptOutcome.COMPLETE):
        return None
    text = reason or (
        f"Republishing the verdict {outcome.value} recorded at publication."
    )
    path = (
        PublicationPath.PARTIAL
        if outcome is AttemptOutcome.INCOMPLETE and has_commits
        else PublicationPath.NONE
    )
    return (CompletionDecision(outcome, False, path, (text,)), text, None)


def _recorded_release_reason(
    outcome: AttemptOutcome, reason: str | None, phase: AttemptPhase
) -> str:
    """The release reason naming a recorded verdict (ADR 0010)."""

    return (
        f"Publication recorded the verdict {outcome.value}"
        + (f" ({reason})" if reason else "")
        + ", but finalization never reached its completion boundary"
        f" (phase {phase.value}); the operator secured the"
        " retained work and released the attempt with the recorded"
        " verdict."
    )


def infer_retained_attempt(evidence: RetainedEvidence) -> RecoveryDecision:
    """Infer the shared retained-attempt decision.

    Pure: every workspace/archive/remote read is already reflected in
    ``evidence``. Reason strings and outcome semantics match the
    retry/release tables byte-for-byte; recorded-verdict precedence,
    evidence-read holds, and the pre-retry guards are part of the table.
    """

    hold: str | None = None
    if evidence.commits.kind == "unreadable":
        detail = evidence.commits.error or "unknown error"
        hold = (
            "local evidence is missing or invalid"
            f" ({detail}); the retry must not replay"
            " a side effect it cannot verify."
        )
        has_commits = False
    elif evidence.commits.kind == "present":
        has_commits = bool(evidence.commits.value)
    else:
        has_commits = False
    if evidence.final_check.kind == "unreadable":
        if hold is None:
            detail = evidence.final_check.error or "unknown error"
            hold = (
                "local evidence is missing or invalid"
                f" ({detail}); the retry must not replay"
                " a side effect it cannot verify."
            )
        final_interrupted = False
    elif evidence.final_check.kind == "present":
        final_interrupted = bool(evidence.final_check.value)
    else:
        final_interrupted = False
    if evidence.note.kind == "unreadable":
        if hold is None:
            detail = evidence.note.error or "unknown error"
            hold = (
                "local evidence is missing or invalid"
                f" ({detail}); the retry must not replay"
                " a side effect it cannot verify."
            )
        note_value: HandoffNoteEvidence | None = None
    elif evidence.note.kind == "present":
        note_value = evidence.note.value
    else:
        note_value = None
    base_retry = infer_retry_decision(
        RetryEvidence(
            phase=evidence.phase,
            has_commits=has_commits,
            final_check_interrupted=final_interrupted,
            note=note_value,
        )
    )
    note_valid = bool(note_value is not None and note_value.valid)
    base_release = infer_release_outcome(
        ReleaseEvidence(
            phase=evidence.phase,
            has_commits=has_commits,
            note_valid=note_valid,
        )
    )
    effective_retry = base_retry
    effective_release = base_release
    recorded_value: tuple[AttemptOutcome, str | None] | None = None
    if evidence.recorded.kind == "present":
        recorded_value = evidence.recorded.value
    if recorded_value is not None:
        rec_outcome, rec_reason = recorded_value
        effective_release = ReleaseInference(
            outcome=rec_outcome,
            reason=_recorded_release_reason(rec_outcome, rec_reason, evidence.phase),
        )
        if (
            evidence.is_conflict_attempt
            and rec_outcome is not AttemptOutcome.INFRASTRUCTURE_ERROR
        ):
            if hold is None:
                hold = (
                    f"the recorded verdict {rec_outcome.value} cannot be safely"
                    " republished: a retained conflict attempt republishes"
                    " only as an infrastructure error"
                )
        else:
            steered = _recovery_steer_for_recorded_verdict(
                rec_outcome,
                rec_reason,
                base_retry.decision,
                base_retry.details,
                base_retry.note_sha,
                base_retry.has_commits,
            )
            if steered is None:
                if hold is None:
                    hold = (
                        f"the recorded verdict {rec_outcome.value} cannot be safely"
                        " republished from the retained workspace; the verdict"
                        " is never recomputed"
                    )
            else:
                effective_retry = RetryInference(
                    decision=steered[0],
                    details=steered[1],
                    note_sha=steered[2],
                    has_commits=base_retry.has_commits,
                    advance_to_pushing=base_retry.advance_to_pushing,
                )
    conflict_hold: str | None = None
    if evidence.conflict.kind == "present" and evidence.conflict.value is not None:
        conflict_hold = infer_conflict_reason(evidence.conflict.value)
    elif evidence.conflict.kind == "unreadable":
        detail = evidence.conflict.error or "unknown error"
        conflict_hold = (
            "remote issue state is ambiguous"
            f" ({detail}); the retry must not replay"
            " a side effect it cannot verify."
        )
    if hold is None and conflict_hold is not None:
        hold = conflict_hold
    shared_hold: str | None = None
    if evidence.shared.kind == "present" and evidence.shared.value is not None:
        shared_hold = infer_shared_hold(evidence.shared.value)
    elif evidence.shared.kind == "unreadable":
        detail = evidence.shared.error or "unknown error"
        shared_hold = (
            "shared handoff record is ambiguous"
            f" ({detail}); the retry must not replay"
            " a side effect it cannot verify."
        )
    if hold is None and shared_hold is not None:
        hold = shared_hold
    return RecoveryDecision(
        retry=effective_retry, release=effective_release, hold=hold
    )


def publication_progress(
    phase: str | None,
    *,
    comment_confirmed: bool | None,
    pull_request: dict | None,
) -> dict:
    """Best-effort confirmed publication progress for status (read-only)."""

    return {
        "phase": phase,
        "comment_confirmed": comment_confirmed,
        "pull_request": pull_request,
    }


def _no_checkpoint_snapshot(
    *,
    workspace: str,
    workspace_dirty: bool | None,
    reason: str,
    next_action: str,
) -> dict:
    """Status ``recovery`` section for a hold that names no attempt."""

    return {
        "attempt_id": None,
        "issue_number": None,
        "phase": None,
        "outcome": None,
        "branch": None,
        "workspace": workspace,
        "workspace_dirty": workspace_dirty,
        "checkpoint": False,
        "publication": publication_progress(
            None, comment_confirmed=None, pull_request=None
        ),
        "hold_reason": reason,
        "next_action": next_action,
    }


def startup_unreadable_snapshot(
    *,
    workspace: str,
    workspace_dirty: bool | None,
    reason: str,
) -> dict:
    """Status ``recovery`` section when no checkpoint is readable."""

    return _no_checkpoint_snapshot(
        workspace=workspace,
        workspace_dirty=workspace_dirty,
        reason=reason,
        next_action=(
            "Repair or remove the unreadable state file described"
            " in the hold reason; intake resumes automatically"
            " once it reads cleanly."
        ),
    )


def dirty_tree_snapshot(*, workspace: str, reason: str) -> dict:
    """Status ``recovery`` section for unexplained dirty work alone."""

    return _no_checkpoint_snapshot(
        workspace=workspace,
        workspace_dirty=True,
        reason=reason,
        next_action=(
            "Inspect the working tree and repair or remove the"
            " unexplained changes before intake can resume."
        ),
    )


def retained_snapshot(
    *,
    attempt_id: str,
    issue_number: int,
    phase: str,
    outcome: str | None,
    branch: str,
    workspace: str,
    workspace_dirty: bool | None,
    publication: dict,
    hold_reason: str,
    recovering: bool,
    finalized: bool,
) -> dict:
    """Status ``recovery`` section for one retained attempt.

    ``hold_reason`` is the raw hold (without the ``Retained attempt ...``
    prefix); ``finalized`` is whether the completion ledger already
    records the attempt. ``recovering`` selects the startup wait message.
    """

    if recovering:
        next_action = (
            "Wait for startup reconciliation to finish; do not run recovery"
            " commands while it is still running."
        )
    elif finalized:
        next_action = (
            "The attempt is finalized in the ledger; wait for the leftover"
            " checkpoint to be removed on the next intake cycle."
        )
    else:
        next_action = retry_next_action(attempt_id)
    return {
        "attempt_id": attempt_id,
        "issue_number": issue_number,
        "phase": phase,
        "outcome": outcome,
        "branch": branch,
        "workspace": workspace,
        "workspace_dirty": workspace_dirty,
        "checkpoint": True,
        "publication": publication,
        "hold_reason": describe_hold(
            issue_number=issue_number,
            attempt_id=attempt_id,
            phase=phase,
            reason=hold_reason,
        ),
        "next_action": (
            next_action
            if (recovering or finalized)
            else f"{next_action} {release_next_action()}"
        ),
    }
