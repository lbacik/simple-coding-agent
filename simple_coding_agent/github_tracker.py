"""GitHub boundary for selecting and claiming implementation issues."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
import json
import os
import random
import re
import time
from typing import Any, Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from simple_coding_agent.observability import Redactor
from simple_coding_agent.publication import HandoffRecordRef, PullRequest
from simple_coding_agent.recovery import (
    AmbiguousContinuationError,
    count_conflict_failures,
    filter_prompt_comments,
    is_conflict_attempt,
    is_handoff_record,
    parse_conflict_attempt,
    pr_head_stale_marker,
    pr_head_stale_notice_body,
    resolve_automatic_continuation_count,
)


READY_FOR_AGENT = "ready-for-agent"
ROUND_FINISHED = "round-finished"
READY_FOR_HUMAN = "ready-for-human"
MERGE_CONFLICT = "merge-conflict"
FIX_BASELINE = "fix-baseline"

#: Fixed colour for the auto-created ``merge-conflict`` repository label.
MERGE_CONFLICT_LABEL_COLOR = "d93f0b"
#: Fixed description for the auto-created ``merge-conflict`` repository label.
MERGE_CONFLICT_LABEL_DESCRIPTION = (
    "Agent PR has merge conflicts; queued for a Conflict attempt"
)

#: Settle delay between assigning an issue to this worker and re-reading it
#: to verify the claim. Two workers assigning at the same time both see the
#: other assignee after this window and yield, so the issue returns to the
#: runnable queue instead of being worked twice. Always on; no config knob.
CLAIM_SETTLE_DELAY_SECONDS = 2.5

#: Upper bound of the random back-off a worker sleeps after yielding a lost
#: claim, before its next assign attempt. Uniform within ``[0, bound]``;
#: racers that start together yield together and then retry out of phase, so
#: the next attempt wins instead of colliding again. Always on; no config
#: knob. Expressed in terms of the settle delay (twice it).
CLAIM_LOST_BACKOFF_MAX_SECONDS = 2 * CLAIM_SETTLE_DELAY_SECONDS

#: Prefix of the per-Worker claim marker label. With ``WORKER_ID`` set, a
#: claimant is a ``(login, worker id)`` pair: after assigning, the worker
#: also adds ``claimed-by:<worker-id>`` (``add_label`` creates it when
#: missing), so workers sharing one login can still tell each other apart.
#: The prefix is 11 characters, leaving room for a 32 character worker id
#: within the 50 character label limit.
CLAIM_MARKER_PREFIX = "claimed-by:"


def claim_marker_label(worker_id: str) -> str:
    """The claim marker label owned by ``worker_id``."""

    return f"{CLAIM_MARKER_PREFIX}{worker_id}"


def claim_marker_labels(labels: Iterable[str]) -> frozenset[str]:
    """The ``claimed-by:*`` marker labels within ``labels``."""

    return frozenset(label for label in labels if label.startswith(CLAIM_MARKER_PREFIX))


def has_claim_marker(labels: Iterable[str]) -> bool:
    """Whether ``labels`` carry any Worker's claim marker."""

    return any(label.startswith(CLAIM_MARKER_PREFIX) for label in labels)


class ClaimLostError(RuntimeError):
    """A post-assign verification found another claimant on the issue.

    Raised when the settle-window re-read shows an assignee other than this
    worker (or, with ``WORKER_ID`` set, another Worker's ``claimed-by:*``
    marker): the worker already yielded, so the caller must not remove
    labels, comment, or start a checkpoint. Carries the issue number and
    the other claimants seen at verification time (assignee logins, plus
    foreign marker labels when a Worker id is set).
    """

    def __init__(self, issue_number: int, other_assignees: tuple[str, ...]) -> None:
        holders = ", ".join(other_assignees) if other_assignees else "unknown"
        super().__init__(
            f"issue #{issue_number} claimed by another assignee ({holders})"
        )
        self.issue_number = issue_number
        self.other_assignees = other_assignees

#: Published attempt branches, and the issue number each one belongs to. The
#: detector takes the issue number from this branch name, never from
#: ``Closes #N`` in the pull request body, which links nothing off the
#: default branch.
_AGENT_BRANCH_RE = re.compile(r"^agent/issue-(\d+)$")


def conflict_branch_issue_number(head_ref: str) -> int | None:
    """The issue number behind a published attempt branch, if it is one."""

    match = _AGENT_BRANCH_RE.fullmatch(head_ref or "")
    return int(match.group(1)) if match else None


def _peer_login_set(peer_logins: Iterable[str] | None) -> frozenset[str]:
    """Normalize the pool-peer logins that count as the worker's own.

    An explicit constructor value wins; otherwise the ``PEER_LOGINS``
    environment setting (comma- or space-separated logins of the other
    workers sharing one queue with different logins) is read. Absent in
    both places means only the worker's own login counts. The worker's
    own login may appear in the setting and is ignored there, so one
    list serves every worker. Empty logins never count (they would match
    deleted accounts).
    """

    if peer_logins is not None:
        return frozenset(
            login.strip() for login in peer_logins if login and login.strip()
        )
    raw = os.environ.get("PEER_LOGINS", "")
    return frozenset(
        part for part in re.split(r"[,\s]+", raw) if part
    )


def _trusted_agent_logins(viewer_login: str, peer_logins: frozenset[str]) -> frozenset[str]:
    """The agent logins trusted as the worker's own: itself plus its peers.

    Empty logins never count (they would match deleted accounts); the
    worker's own login inside the peer set changes nothing.
    """

    return frozenset(
        login for login in ({viewer_login} | set(peer_logins)) if login
    )


def is_pr_head_stale(head_sha: str, branch_tip: str | None) -> bool:
    """Whether a pull request's recorded head differs from its branch tip.

    ``branch_tip`` is the actual tip of the head branch read in the same
    query as the pull request (``None`` when unknown, for example a deleted
    branch or a response without the field); an unknown tip never reads as
    stale. A stale head means GitHub stopped syncing the pull request with
    its branch, so the detector must not requeue on its ``CONFLICTING``
    state.
    """

    if not head_sha or not branch_tip:
        return False
    return branch_tip != head_sha


def is_conflict_detection_eligible(
    issue: TrackerIssue,
    *,
    draft: bool,
    mergeable: str,
    head_sha: str = "",
    branch_tip: str | None = None,
) -> bool:
    """Whether the detector may requeue ``issue`` for a conflicting pull request.

    The pull request must be open, non-draft, and report ``CONFLICTING``
    (``UNKNOWN`` only means GitHub is still computing mergeability, so this
    poll skips it); the issue must meet the base queue rules while carrying
    none of the queue labels (an already-queued issue is never relabelled).
    A pull request whose recorded head differs from its branch tip is never
    eligible: GitHub stopped syncing it with its branch, so its
    ``CONFLICTING`` state cannot be trusted. An unknown branch tip falls
    back to today's behaviour. The detector never counts any budget and
    never removes ``merge-conflict``.
    """

    if draft or mergeable != "CONFLICTING":
        return False
    if is_pr_head_stale(head_sha, branch_tip):
        return False
    if not issue.meets_base_queue_rules:
        return False
    return not (
        issue.labels & {READY_FOR_AGENT, ROUND_FINISHED, READY_FOR_HUMAN, MERGE_CONFLICT}
    )


def ineligibility_reason(
    issue: TrackerIssue | None,
    number: int,
    *,
    max_auto_continuations: int = 0,
    auto_continuation_count: int = 0,
    max_conflict_attempts: int = 0,
) -> str | None:
    """Explain why a ``next issue`` target cannot be accepted or claimed.

    Returns ``None`` when the issue is currently eligible under the ordinary
    queue rules (open, unassigned, labelled ``ready-for-agent``, with a
    non-empty body and no open blocker), as an automatic continuation (open,
    unassigned, labelled ``round-finished`` without ``ready-for-agent``, with
    a non-empty body and no open blocker, whose automatic-continuation count
    is below ``max_auto_continuations``), or as a conflict requeue (open,
    unassigned, labelled ``merge-conflict`` without ``ready-for-agent``,
    ``round-finished`` or ``ready-for-human``, with a non-empty body and no
    open blocker, while ``max_conflict_attempts`` is positive); otherwise
    returns a visible reason naming the observed state. An over-budget
    continuation names the limit as ``(k/N)``.
    """

    if issue is None:
        return f"issue #{number} was not found"
    if issue.state != "OPEN":
        return f"issue #{number} is not open (state {issue.state})"
    if READY_FOR_AGENT not in issue.labels:
        if max_auto_continuations > 0 and ROUND_FINISHED in issue.labels:
            if issue.meets_base_queue_rules:
                if auto_continuation_count < max_auto_continuations:
                    return None
                return (
                    f"issue #{number}: automatic continuation limit reached"
                    f" ({auto_continuation_count}/{max_auto_continuations})"
                )
            # A ``round-finished`` issue that fails the base queue rules is
            # reported through the same checks as an ordinary issue below.
        elif READY_FOR_HUMAN in issue.labels:
            return f"issue #{number} requires human implementation (labelled `{READY_FOR_HUMAN}`)"
        elif (
            max_conflict_attempts > 0
            and MERGE_CONFLICT in issue.labels
            and READY_FOR_HUMAN not in issue.labels
            and ROUND_FINISHED not in issue.labels
        ):
            if issue.meets_base_queue_rules:
                return None
            # A ``merge-conflict`` issue that fails the base queue rules is
            # reported through the same checks as an ordinary issue below.
        else:
            return f"issue #{number} is not labelled `{READY_FOR_AGENT}`"
    if issue.assignee_logins:
        holders = ", ".join(issue.assignee_logins)
        return f"issue #{number} is already assigned to {holders}"
    if has_claim_marker(issue.labels):
        return f"issue #{number} is claimed by another worker (labelled `claimed-by:*`)"
    if not issue.body.strip():
        return f"issue #{number} has an empty body"
    if issue.blocked_by != 0:
        noun = "blocker" if issue.blocked_by == 1 else "blockers"
        return f"issue #{number} has {issue.blocked_by} open {noun}"
    return None


class GitHubTrackerError(RuntimeError):
    """Raised when the GitHub tracker cannot complete an API operation."""


@dataclass(frozen=True)
class TrackerIssue:
    """The GitHub fields needed to determine issue eligibility."""

    id: str
    number: int
    title: str
    body: str
    created_at: datetime
    state: str
    labels: frozenset[str]
    assignee_logins: tuple[str, ...]
    blocked_by: int
    author_login: str

    @property
    def is_eligible(self) -> bool:
        """Whether this issue belongs in the runnable queue.

        Any ``claimed-by:*`` marker makes the issue ineligible, even with no
        assignee: the marker covers the window between the shared-login
        assignment going away and the last Worker's label going away, and a
        stale marker left for a human must never be claimed over.
        """

        return (
            self.state == "OPEN"
            and READY_FOR_AGENT in self.labels
            and not self.assignee_logins
            and not has_claim_marker(self.labels)
            and bool(self.body.strip())
            and self.blocked_by == 0
        )

    @property
    def meets_base_queue_rules(self) -> bool:
        """The runnable-queue rules shared by ordinary and continuation issues.

        Open, unassigned, with a non-empty body and no open native blockers;
        the queue label itself is checked separately. Any ``claimed-by:*``
        marker fails the rules, so no claim path (ordinary, continuation, or
        conflict) takes an issue another Worker still marks.
        """

        return (
            self.state == "OPEN"
            and not self.assignee_logins
            and not has_claim_marker(self.labels)
            and bool(self.body.strip())
            and self.blocked_by == 0
        )

    @property
    def is_continuation_signal(self) -> bool:
        """Whether the issue carries a handoff continuation signal only.

        ``round-finished`` without ``ready-for-agent``: a human requeue (which
        re-applies ``ready-for-agent``) stays an ordinary queue issue.
        """

        return ROUND_FINISHED in self.labels and READY_FOR_AGENT not in self.labels

    @property
    def is_conflict_signal(self) -> bool:
        """Whether the issue carries a conflict-requeue signal only.

        ``merge-conflict`` without ``ready-for-agent``, ``round-finished`` or
        ``ready-for-human``: an issue carrying one of those takes the
        ordinary (or continuation) path instead, and ``ready-for-human``
        always stays with a human.
        """

        return (
            MERGE_CONFLICT in self.labels
            and READY_FOR_AGENT not in self.labels
            and ROUND_FINISHED not in self.labels
            and READY_FOR_HUMAN not in self.labels
        )


@dataclass(frozen=True)
class IssuePage:
    """One cursor page of issues from the configured repository."""

    issues: tuple[TrackerIssue, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class GitHubIdentity:
    """The authenticated identity used to claim an issue."""

    id: str
    login: str


@dataclass(frozen=True)
class Assignment:
    """The successful GitHub assignment that constitutes a claim."""

    issue_id: str
    assignee_id: str


@dataclass(frozen=True)
class Claim:
    """The selected issue snapshot and its successful claim result."""

    issue: TrackerIssue
    assignment: Assignment


@dataclass(frozen=True)
class IssueComment:
    """One issue comment, kept minimal to the fields prompt filtering needs."""

    author_login: str
    body: str


@dataclass(frozen=True)
class OpenPullRequest:
    """The detector fields of one open repository pull request.

    Only the scalars the conflict detector reads: no per-PR connections are
    attached, because each one costs a rate-limit point. ``branch_tip`` is
    the actual tip of the head branch read in the same paged query (next to
    ``head_sha``, never an extra call per pull request); ``None`` means the
    tip is unknown (a deleted branch, or a response without the field) and
    the poll falls back to today's behaviour for that pull request.
    """

    number: int
    head_ref: str
    base_ref: str
    head_sha: str
    draft: bool
    mergeable: str
    branch_tip: str | None = None


@dataclass(frozen=True)
class PullRequestPage:
    """One cursor page of open pull requests from the configured repository."""

    pull_requests: tuple[OpenPullRequest, ...]
    next_cursor: str | None


class GitHubTransport(Protocol):
    """Transport seam; tests can provide a deterministic fake."""

    def list_issues(self, repository: str, cursor: str | None) -> IssuePage: ...

    def list_open_pull_requests(self, repository: str, cursor: str | None) -> PullRequestPage: ...

    def get_issue(self, repository: str, number: int) -> TrackerIssue | None: ...

    def viewer(self) -> GitHubIdentity: ...

    def assign_issue(self, issue_id: str, assignee_id: str) -> Assignment: ...

    def remove_assignee(self, issue_id: str, assignee_id: str) -> None: ...

    def remove_label(self, issue_id: str, label: str) -> None: ...

    def add_label(self, issue_id: str, label: str) -> None: ...

    def list_issue_comments(self, repository: str, issue_number: int) -> tuple[IssueComment, ...]: ...

    def add_comment(self, repository: str, issue_number: int, body: str) -> None: ...


class GitHubTracker:
    """Select and claim one eligible issue within exactly one repository."""

    def __init__(
        self,
        transport: GitHubTransport,
        target_repo: str,
        *,
        max_auto_continuations: int = 0,
        max_conflict_attempts: int = 0,
        peer_logins: Iterable[str] | None = None,
        worker_id: str = "",
        random_source: Callable[[], float] | None = None,
        claim_settle_delay: float | None = None,
        event_log: Callable[..., None] = (
            lambda event, detail="", level="INFO", issue_number=None: None
        ),
    ) -> None:
        if claim_settle_delay is not None and (
            isinstance(claim_settle_delay, bool)
            or not isinstance(claim_settle_delay, (int, float))
            or claim_settle_delay < 0
        ):
            raise GitHubTrackerError("The claim settle delay must be a non-negative number")
        if (
            isinstance(max_auto_continuations, bool)
            or not isinstance(max_auto_continuations, int)
            or max_auto_continuations < 0
        ):
            raise GitHubTrackerError("MAX_AUTO_CONTINUATIONS must be a non-negative integer")
        if (
            isinstance(max_conflict_attempts, bool)
            or not isinstance(max_conflict_attempts, int)
            or max_conflict_attempts < 0
        ):
            raise GitHubTrackerError("MAX_CONFLICT_ATTEMPTS must be a non-negative integer")
        if not isinstance(worker_id, str):
            raise GitHubTrackerError("WORKER_ID must be a string")
        if worker_id and (
            len(worker_id) > 32
            or worker_id != worker_id.strip()
            or not re.fullmatch(r"[a-z0-9-]+", worker_id)
        ):
            raise GitHubTrackerError("WORKER_ID must use [a-z0-9-], at most 32 characters")
        self._transport = transport
        self._target_repo = target_repo
        self._max_auto_continuations = max_auto_continuations
        self._max_conflict_attempts = max_conflict_attempts
        self._peer_logins = _peer_login_set(peer_logins)
        self._worker_id = worker_id
        self._random_source = (
            random_source if random_source is not None else random.random
        )
        self._event_log = event_log
        #: Seconds between assigning and re-reading a claim. Production
        #: never passes one and waits :data:`CLAIM_SETTLE_DELAY_SECONDS`;
        #: the conformance harness engine injects its configured delay.
        self._claim_settle_delay = (
            CLAIM_SETTLE_DELAY_SECONDS
            if claim_settle_delay is None
            else float(claim_settle_delay)
        )

    @property
    def peer_logins(self) -> frozenset[str]:
        """Peer worker logins trusted as the worker's own, from ``PEER_LOGINS``.

        The worker's own login always counts alongside these pool peers;
        the set drives trusted comments, continuation detection, the
        automatic-continuation count, and the conflict-attempt budget.
        Empty when the pool setting is absent.
        """

        return self._peer_logins

    @property
    def worker_id(self) -> str:
        """This Worker's id within a shared-login pool ("" when unset).

        With a shared GitHub login a claimant is a ``(login, worker id)``
        pair: the login assignment alone is idempotent and cannot tell pool
        Workers apart, so each Worker additionally marks its claim with
        ``claimed-by:<worker-id>``. Empty means claim by login alone.
        """

        return self._worker_id

    @property
    def _own_marker(self) -> str | None:
        """This Worker's claim marker label, or ``None`` when unset."""

        return claim_marker_label(self._worker_id) if self._worker_id else None

    def _other_markers(self, labels: frozenset[str]) -> tuple[str, ...]:
        """Another Worker's marker labels within ``labels``."""

        own = self._own_marker
        return tuple(
            sorted(label for label in claim_marker_labels(labels) if label != own)
        )

    @property
    def max_auto_continuations(self) -> int:
        """The operator's automatic-continuation budget (0 disables the path)."""

        return self._max_auto_continuations

    @property
    def max_conflict_attempts(self) -> int:
        """The operator's conflict-requeue budget (0 disables the path)."""

        return self._max_conflict_attempts

    def is_conflict_eligible(self, issue: TrackerIssue) -> bool:
        """Whether a ``merge-conflict`` issue may be claimed for a conflict attempt.

        The issue must carry only the conflict signal (never alongside
        ``ready-for-agent`` or ``round-finished``, which take the ordinary
        path, and never with ``ready-for-human``) and meet the base queue
        rules. With a zero budget this is always False and reads no comments.
        The consecutive-failure budget is enforced at escalation time, never
        at claim time: a running streak does not block the next claim.
        """

        if self._max_conflict_attempts <= 0:
            return False
        return bool(issue.is_conflict_signal and issue.meets_base_queue_rules)

    def is_auto_continuation_eligible(self, issue: TrackerIssue) -> bool:
        """Whether a ``round-finished`` issue may continue without a human requeue.

        The issue must carry only the continuation signal (never alongside
        ``ready-for-agent``, which stays ordinary), meet the base queue rules,
        and have an automatic-continuation count below the operator budget.
        With a zero budget this is always False and reads no comments.
        """

        if self._max_auto_continuations <= 0:
            return False
        if not issue.is_continuation_signal or not issue.meets_base_queue_rules:
            return False
        try:
            return self.automatic_continuation_count(issue) < self._max_auto_continuations
        except AmbiguousContinuationError:
            # Ambiguous shared metadata (duplicates, malformed/unsupported
            # records) never grants a fresh budget: the issue stays queued
            # out for operator repair. Transport failures still propagate.
            return False

    def detect_conflict_requeues(
        self, by_number: dict[int, TrackerIssue]
    ) -> list[tuple[int, int, str]]:
        """Label issues whose published pull request reports merge conflicts.

        With a positive conflict budget, read the repository's open pull
        requests in one paged query and add ``merge-conflict`` to the issue
        behind every open, non-draft ``agent/issue-N`` branch that reports
        ``CONFLICTING``, when issue N is in this poll's open-issue set, meets
        the base queue rules, and carries none of the queue labels. Each
        labelled snapshot is updated in place so the issue is eligible in the
        same poll. With a zero budget (or a transport without the pull-request
        seam) no pull-request query runs and nothing is labelled. Returns the
        ``(issue, pull request, head sha)`` triples that were labelled, in
        pull-request page order.
        """

        if self._max_conflict_attempts <= 0:
            return []
        list_pull_requests = getattr(self._transport, "list_open_pull_requests", None)
        if not callable(list_pull_requests):
            return []
        detected: list[tuple[int, int, str]] = []
        cursor: str | None = None
        # The trusted agent logins for the stale-head notice dedup, read
        # lazily: ``viewer`` is one extra call per poll at most, only when a
        # stale pull request actually needs it, never one per pull request.
        trusted: frozenset[str] | None = None
        trusted_failed = False
        while True:
            page = list_pull_requests(self._target_repo, cursor)
            for pull_request in page.pull_requests:
                number = conflict_branch_issue_number(pull_request.head_ref)
                if number is None:
                    continue
                issue = by_number.get(number)
                if issue is None:
                    continue
                if not is_conflict_detection_eligible(
                    issue,
                    draft=pull_request.draft,
                    mergeable=pull_request.mergeable,
                    head_sha=pull_request.head_sha,
                    branch_tip=pull_request.branch_tip,
                ):
                    if (
                        is_pr_head_stale(pull_request.head_sha, pull_request.branch_tip)
                        and is_conflict_detection_eligible(
                            issue,
                            draft=pull_request.draft,
                            mergeable=pull_request.mergeable,
                        )
                    ):
                        trusted, trusted_failed = self._skip_stale_pr_head(
                            issue, pull_request, trusted, trusted_failed
                        )
                    continue
                self._transport.add_label(issue.id, MERGE_CONFLICT)
                by_number[number] = replace(
                    issue, labels=issue.labels | {MERGE_CONFLICT}
                )
                detected.append((number, pull_request.number, pull_request.head_sha))
                self._event_log(
                    "conflict_requeue_detected",
                    f"issue #{number}; pull request #{pull_request.number}"
                    f" ({pull_request.head_sha}) reports merge conflicts",
                    level="INFO",
                    issue_number=number,
                )
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        return detected

    def _skip_stale_pr_head(
        self,
        issue: TrackerIssue,
        pull_request: OpenPullRequest,
        trusted: frozenset[str] | None,
        trusted_failed: bool,
    ) -> tuple[frozenset[str] | None, bool]:
        """Skip a pull request whose head is out of sync with its branch.

        Emits the ``conflict_requeue_skipped`` WARNING (with reason
        ``pr_head_stale`` and both shas) and posts the one-per-state notice
        comment on the issue, deduplicated by its hidden marker. The notice
        is best-effort: any failure is a WARNING and the skip still holds.
        Returns the (possibly newly read) trusted logins and failure flag.
        """

        branch_tip = pull_request.branch_tip or ""
        self._event_log(
            "conflict_requeue_skipped",
            f"issue #{issue.number}; pull request #{pull_request.number}"
            f" head {pull_request.head_sha} differs from branch tip"
            f" {branch_tip} (reason=pr_head_stale);"
            " merge-conflict not applied",
            level="WARNING",
            issue_number=issue.number,
        )
        try:
            if trusted is None and not trusted_failed:
                try:
                    viewer_login = self._transport.viewer().login
                except Exception as error:
                    self._event_log(
                        "stale_notice_check_failed",
                        f"the stale-head notice dedup could not read the viewer: {error};"
                        " skipping the notice this poll",
                        level="WARNING",
                        issue_number=issue.number,
                    )
                    return None, True
                trusted = _trusted_agent_logins(viewer_login, self._peer_logins)
            if trusted is not None:
                comments = self._transport.list_issue_comments(
                    self._target_repo, issue.number
                )
                marker = pr_head_stale_marker(
                    pull_request.number, pull_request.head_sha, branch_tip
                )
                if any(
                    marker in comment.body
                    for comment in comments
                    if comment.author_login and comment.author_login in trusted
                ):
                    return trusted, trusted_failed
                add_comment = getattr(self._transport, "add_comment", None)
                if callable(add_comment):
                    add_comment(
                        self._target_repo,
                        issue.number,
                        pr_head_stale_notice_body(
                            repository=self._target_repo,
                            branch=pull_request.head_ref,
                            pr_number=pull_request.number,
                            head_sha=pull_request.head_sha,
                            branch_tip=branch_tip,
                        ),
                    )
        except Exception as error:
            self._event_log(
                "stale_notice_failed",
                f"the stale-head notice could not be posted: {error}",
                level="WARNING",
                issue_number=issue.number,
            )
        return trusted, trusted_failed

    def runnable_queue(self) -> tuple[TrackerIssue, ...]:
        """Return all eligible issues, conflicts then continuations then ordinary.

        Conflict requeues (``merge-conflict``) are claimed before automatic
        continuations, which are claimed before ordinary ``ready-for-agent``
        issues, so a blocked published branch does not wait behind new work;
        within each group the order is FIFO by creation date. A
        ``ready-for-agent`` issue that is also a continuation (a human requeue
        after a handoff) stays in the ordinary group, as does any issue
        carrying ``ready-for-agent`` or ``round-finished`` alongside
        ``merge-conflict``.

        Building the queue also runs the conflict detector: with a positive
        conflict budget, issues whose published pull request reports merge
        conflicts are labelled ``merge-conflict`` first, so they are eligible
        in this same poll.
        """

        by_number: dict[int, TrackerIssue] = {}
        cursor: str | None = None
        while True:
            page = self._transport.list_issues(self._target_repo, cursor)
            for issue in page.issues:
                by_number[issue.number] = issue
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        self.detect_conflict_requeues(by_number)
        conflicts: list[TrackerIssue] = []
        continuations: list[TrackerIssue] = []
        ordinary: list[TrackerIssue] = []
        for issue in by_number.values():
            if issue.is_eligible:
                ordinary.append(issue)
            elif self.is_conflict_eligible(issue):
                conflicts.append(issue)
            elif self.is_auto_continuation_eligible(issue):
                continuations.append(issue)
        by_fifo = lambda issue: (issue.created_at, issue.number)
        return tuple(
            sorted(conflicts, key=by_fifo)
            + sorted(continuations, key=by_fifo)
            + sorted(ordinary, key=by_fifo)
        )

    def fetch_issue(self, number: int) -> TrackerIssue | None:
        """Re-read one issue's current state for ``next issue`` validation."""

        return self._transport.get_issue(self._target_repo, number)

    def is_self_assigned(self, issue: TrackerIssue) -> bool:
        """Whether the issue is currently assigned to this agent's identity.

        A priority target that revalidates as self-assigned is an ambiguous
        prior assignment (it was unassigned when the priority was accepted,
        and this worker's own assignment went through while its reply was
        lost), never ordinary ineligibility: the caller must hold it for
        reconciliation instead of marking the priority ``not fulfilled``.
        With distinct worker logins a concurrent claim shows as another
        assignee, not as self-assignment. With ``WORKER_ID`` set, self
        means the login is assigned *and* this Worker's own
        ``claimed-by:<worker-id>`` label is present: the shared login
        assigned with only another Worker's marker is claimed by another
        assignee, handled like any other assignee.
        """

        login = self._transport.viewer().login
        if login not in issue.assignee_logins:
            return False
        own = self._own_marker
        if own is None:
            return True
        return own in issue.labels

    def _verify_claim(self, issue: TrackerIssue, identity: GitHubIdentity) -> TrackerIssue:
        """Wait out the assign settle window, then yield if anyone else claimed it.

        Re-reads the issue after the settle delay (by default
        :data:`CLAIM_SETTLE_DELAY_SECONDS`) and
        yields when any assignee other than this worker is present (another
        worker or a human) or, with ``WORKER_ID`` set, when another Worker's
        ``claimed-by:*`` marker is present (the shared login assignment is
        idempotent and cannot tell pool Workers apart). Both Workers yielding
        is accepted: each loser removes only its own marker and leaves the
        shared assignment while the winner's marker exists, so the issue
        returns to the runnable queue for a later poll (liveness only).
        Yielding never changes queue labels, comments, or checkpoints (this
        runs before ``attempt_state.start``). Emits a ``claim_lost`` event
        carrying the issue number and the other claimants, sleeps a random
        back-off uniform within ``[0, CLAIM_LOST_BACKOFF_MAX_SECONDS]`` so
        simultaneous racers retry out of phase, then raises
        :class:`ClaimLostError`. The winner's snapshot is returned so stale
        labels can be removed after verification.
        """

        time.sleep(self._claim_settle_delay)
        fresh = self._transport.get_issue(self._target_repo, issue.number)
        if fresh is None:
            self._event_log(
                "claim_lost",
                f"issue #{issue.number} claimed by another assignee (issue"
                " unavailable on re-read); yielding",
                level="WARNING",
                issue_number=issue.number,
            )
            raise ClaimLostError(issue.number, ())
        others = tuple(
            login for login in fresh.assignee_logins if login != identity.login
        )
        foreign_markers = self._other_markers(fresh.labels) if self._worker_id else ()
        if others or foreign_markers:
            claimants = others + foreign_markers
            holders = ", ".join(claimants)
            self._event_log(
                "claim_lost",
                f"issue #{issue.number} claimed by another assignee"
                f" ({holders}); yielding",
                level="WARNING",
                issue_number=issue.number,
            )
            self._yield_losing_claim(fresh, identity)
            # Break the whole-Pool lockstep: every loser sleeps a different
            # random back-off before its next assign attempt (the next
            # candidate in ``claim_next``, or the FIFO fallback after a lost
            # priority target), so racers that yielded together retry out of
            # phase instead of colliding again.
            time.sleep(self._random_source() * CLAIM_LOST_BACKOFF_MAX_SECONDS)
            raise ClaimLostError(issue.number, claimants)
        return fresh

    def _yield_losing_claim(
        self, fresh: TrackerIssue, identity: GitHubIdentity
    ) -> None:
        """Release a lost claim without touching queue labels.

        Each step is idempotent and preceded by a re-read: first remove this
        Worker's own ``claimed-by:<worker-id>`` marker (a no-op without
        ``WORKER_ID``), then remove the login's assignment only when no
        ``claimed-by:*`` marker remains. A loser therefore never strands the
        winner's claim, and when both racers yield the last one out also
        removes the now-unmarked assignment, returning the issue to the
        queue.
        """

        own = self._own_marker
        if own is None:
            self._transport.remove_assignee(fresh.id, identity.id)
            return
        current = self._transport.get_issue(self._target_repo, fresh.number)
        if current is None:
            return
        if own in current.labels:
            self._transport.remove_label(current.id, own)
        current = self._transport.get_issue(self._target_repo, fresh.number)
        if current is None:
            return
        if (
            identity.login in current.assignee_logins
            and not has_claim_marker(current.labels)
        ):
            self._transport.remove_assignee(current.id, identity.id)

    def _remove_stale_claim_labels(self, verified: TrackerIssue) -> None:
        """Remove the stale queue labels the verified winner must clear.

        Runs only after the settle-window verification succeeded, so a
        yielding worker never changes labels. A stale ``round-finished`` is
        always cleared; a stale ``merge-conflict`` goes only when the
        ordinary or continuation path takes precedence over the conflict
        signal (a conflict-path claim keeps the label until the conflict
        attempt itself finishes).
        """

        if ROUND_FINISHED in verified.labels:
            self._transport.remove_label(verified.id, ROUND_FINISHED)
        if MERGE_CONFLICT in verified.labels and (
            READY_FOR_AGENT in verified.labels or ROUND_FINISHED in verified.labels
        ):
            self._transport.remove_label(verified.id, MERGE_CONFLICT)

    def claim_verified(self, issue: TrackerIssue) -> Claim:
        """Assign an already revalidated priority target.

        The caller re-fetched the issue and confirmed eligibility immediately
        before this call, so no second eligibility read happens here: the
        existing assignment-based claim check runs exactly once. After
        assigning (and, with ``WORKER_ID`` set, adding this Worker's
        ``claimed-by:<worker-id>`` marker), the claim is verified through
        the shared settle-window helper: when another assignee or another
        Worker's marker is seen, this worker yields as in
        :meth:`_yield_losing_claim`, emits ``claim_lost``, sleeps a random
        back-off, and raises
        :class:`ClaimLostError` without touching queue labels. Only the
        verified winner removes a stale ``round-finished`` label, as in
        :meth:`claim_next`. The returned claim carries the pre-removal
        snapshot, as before; only the settle delay is new.
        """

        identity = self._transport.viewer()
        assignment = self._transport.assign_issue(issue.id, identity.id)
        own = self._own_marker
        if own is not None:
            # The marker label is created in the repository when missing,
            # like every other worker-applied label.
            self._transport.add_label(issue.id, own)
        verified = self._verify_claim(issue, identity)
        self._remove_stale_claim_labels(verified)
        return Claim(issue=issue, assignment=assignment)

    def claim_next(self) -> Claim | None:
        """Claim the first issue that remains eligible at assignment time.

        Each candidate is assigned (and, with ``WORKER_ID`` set, marked with
        this Worker's ``claimed-by:<worker-id>`` label), then verified
        through the shared settle-window helper: when another assignee
        (another worker or a human) or another Worker's marker is seen, this
        worker yields as in :meth:`_yield_losing_claim`, emits
        ``claim_lost``, sleeps a random back-off so a simultaneous racer
        retries out of phase, and continues with the next candidate in the
        same cycle. Only the verified winner removes a stale
        ``round-finished``
        label, so two workers yielding never strands the issue without its
        queue signal; the issue simply returns to the runnable queue and a
        later poll wins. The returned claim carries the pre-removal
        candidate snapshot, as before; only the settle delay is new.
        """

        queue = self.runnable_queue()
        if not queue:
            return None
        identity = self._transport.viewer()
        for candidate in queue:
            current = self._transport.get_issue(self._target_repo, candidate.number)
            # Revalidated at claim time under the same rule as the queue
            # read: an issue whose budget ran out, or that a human
            # relabelled, between the two reads is skipped.
            if current is None or (
                not current.is_eligible
                and not self.is_conflict_eligible(current)
                and not self.is_auto_continuation_eligible(current)
            ):
                continue
            assignment = self._transport.assign_issue(current.id, identity.id)
            own = self._own_marker
            if own is not None:
                self._transport.add_label(current.id, own)
            try:
                verified = self._verify_claim(current, identity)
            except ClaimLostError:
                # Another assignee won this candidate (the helper already
                # removed only our assignment and emitted ``claim_lost``):
                # continue with the next candidate in the same cycle.
                continue
            self._remove_stale_claim_labels(verified)
            return Claim(issue=current, assignment=assignment)
        return None

    def recover_claim(self, issue_number: int) -> Claim | None:
        """Reconstruct this agent's claim for checkpoint-based cleanup only.

        Without ``WORKER_ID`` the claim is reconstructed whenever the issue
        still exists, as before. With ``WORKER_ID`` set, the login must be
        assigned and this Worker's own ``claimed-by:<worker-id>`` label must
        be present, unless no ``claimed-by:*`` marker remains at all (this
        Worker's own partial release removed its marker but crashed before
        the conditional assignment removal, so finishing the release is
        safe). A shared login carrying only another Worker's marker belongs
        to another claimant and reconstructs to ``None``, handled like
        another assignee. A lost ``/data`` directory or a changed
        ``WORKER_ID`` leaves the label and the assignment for a human; there
        is no startup sweep and no TTL.
        """

        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return None
        identity = self._transport.viewer()
        if self._worker_id:
            if identity.login not in current.assignee_logins:
                return None
            own = self._own_marker
            assert own is not None
            if own not in current.labels and has_claim_marker(current.labels):
                return None
        return Claim(current, Assignment(issue_id=current.id, assignee_id=identity.id))

    def classify_lost_claim(
        self, issue_number: int
    ) -> Literal["unassigned", "claimed_by_another"] | None:
        """Classify a lost claim without changing any remote state.

        Called only after :meth:`recover_claim` returned ``None``. Returns
        ``None`` when the issue is gone entirely (the fatal #219 case, which
        the caller keeps fatal). Otherwise the issue exists but this
        Worker's claim does not: the login is no longer assigned
        (``"unassigned"``) or only another Worker's marker holds the shared
        login (``"claimed_by_another"``). Purely read-only, so callers can
        inspect the attempt workspace before deciding whether the attempt
        may be dropped: a dirty tree must keep the attempt retained, and
        retaining requires the own marker to stay put.
        """

        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return None
        return self._classify_lost_claim(current)

    def _classify_lost_claim(
        self, current: TrackerIssue
    ) -> Literal["unassigned", "claimed_by_another"]:
        """Classify a re-read issue whose claim is no longer this Worker's."""

        if self._other_markers(current.labels):
            return "claimed_by_another"
        identity = self._transport.viewer()
        if identity.login not in current.assignee_logins:
            return "unassigned"
        return "claimed_by_another"

    def release_lost_claim(
        self, issue_number: int
    ) -> Literal["unassigned", "claimed_by_another"] | None:
        """Finish cleanup for a retained attempt whose claim is no longer ours.

        Called only after :meth:`recover_claim` returned ``None``. Returns
        ``None`` when the issue is gone entirely (the fatal #219 case, which
        the caller keeps fatal). Otherwise the issue exists but this
        Worker's claim does not: the login is no longer assigned
        (``"unassigned"``) or only another Worker's marker holds the shared
        login (``"claimed_by_another"``). The only mutation is removing this
        Worker's own ``claimed-by:<worker-id>`` label when present, after a
        fresh re-read; another Worker's marker, the assignment, and every
        queue label are never touched. Without ``WORKER_ID`` there is no
        lost-claim state, so the issue is reported as gone only when it is.
        Callers with a dirty attempt workspace must call
        :meth:`classify_lost_claim` first and never reach this mutation: a
        dirty tree keeps the attempt (and its marker) retained.
        """

        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return None
        own = self._own_marker
        if own is not None and own in current.labels:
            self._transport.remove_label(current.id, own)
        return self._classify_lost_claim(current)

    def release_attempt(self, issue_number: int, label: str, assignee_id: str) -> None:
        """Idempotently release only this agent's assignment and queue label.

        Each remote field is re-read immediately before its mutation, so a
        restart after a partial cleanup neither removes a human's work nor
        repeats an already-completed operation. With ``WORKER_ID`` set, the
        own ``claimed-by:<worker-id>`` marker is removed after the queue
        label, and the login's assignment is removed only when no
        ``claimed-by:*`` marker remains, so releasing while another Worker's
        marker is present leaves the shared assignment for the winner.
        """

        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return
        if label in current.labels:
            self._transport.remove_label(current.id, label)
        if not self._release_own_marker(issue_number):
            return
        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return
        identity = self._transport.viewer()
        if identity.login in current.assignee_logins and not (
            self._worker_id and has_claim_marker(current.labels)
        ):
            self._transport.remove_assignee(current.id, assignee_id)

    def release_handoff(self, issue_number: int, assignee_id: str) -> None:
        """Idempotently apply the handoff label/assignee sequence in its required order.

        Each remote field is re-read immediately before its mutation, exactly
        like ``release_attempt``, so a restart between steps resumes from the
        first unconfirmed one without repeating an already-completed write or
        prematurely releasing a human's requeue signal. With ``WORKER_ID``
        set, the own ``claimed-by:<worker-id>`` marker is removed after the
        queue labels, and the login's assignment is removed only when no
        ``claimed-by:*`` marker remains.
        """

        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return
        if READY_FOR_AGENT in current.labels:
            self._transport.remove_label(current.id, READY_FOR_AGENT)
        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return
        if ROUND_FINISHED not in current.labels:
            self._transport.add_label(current.id, ROUND_FINISHED)
        if not self._release_own_marker(issue_number):
            return
        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return
        identity = self._transport.viewer()
        if identity.login in current.assignee_logins and not (
            self._worker_id and has_claim_marker(current.labels)
        ):
            self._transport.remove_assignee(current.id, assignee_id)

    def _release_own_marker(self, issue_number: int) -> bool:
        """Remove this Worker's claim marker after a fresh re-read.

        Returns False when the issue is gone (the release is over), True
        otherwise. Without ``WORKER_ID`` this is a no-op returning True, so
        no ``claimed-by:*`` label is ever written or removed.
        """

        own = self._own_marker
        if own is None:
            return True
        current = self._transport.get_issue(self._target_repo, issue_number)
        if current is None:
            return False
        if own in current.labels:
            self._transport.remove_label(current.id, own)
        return True

    def trusted_comments(self, issue: TrackerIssue) -> tuple[str, ...]:
        """Chronologically ordered bodies of comments trusted for the model's prompt.

        Trusted means authored by the issue's own author or by an agent
        identity (this worker's own GitHub login plus its ``PEER_LOGINS``
        pool peers: their attempt-result and handoff comments count as
        the worker's own). Any other commenter is excluded, so the model
        never sees guidance it cannot attribute to someone with write
        access to the issue. The shared handoff record is never trusted:
        its hidden machine marker is bookkeeping, not model-facing context.
        """

        viewer = self._transport.viewer()
        allowed = _trusted_agent_logins(viewer.login, self._peer_logins)
        comments = self._transport.list_issue_comments(self._target_repo, issue.number)
        return tuple(
            comment.body
            for comment in comments
            # An empty login means a deleted account; never trust one by
            # incidentally matching another deleted account.
            if comment.author_login and (comment.author_login == issue.author_login or comment.author_login in allowed)
            and not is_handoff_record(comment.body)
        )

    def prompt_comments(self, issue: TrackerIssue) -> tuple[str, ...]:
        """Trusted comments filtered down to what a starting prompt may carry.

        Every historical generated handoff result is superseded by the
        replacement Handoff note committed on the resumed branch, so those
        comments (including their note payloads) never reach the prompt;
        machine bookkeeping is stripped from generated results that remain.
        Foreign ``coding-agent`` claim and terminal comments are dropped as
        noise, and of the foreign ``coding-agent`` triage documents only the
        newest is kept. The surviving comments are bounded in total with an
        omission line when the oldest are dropped. Ordinary human guidance
        passes through verbatim in order, no matter which login authored
        it: the filter is structural, so a shared operator/agent identity
        never excludes human guidance.

        Presentation-only: continuation detection, budget counting, and
        publication recovery keep reading the unfiltered history.
        """

        return filter_prompt_comments(self.trusted_comments(issue))

    def automatic_continuation_count(self, issue: TrackerIssue) -> int:
        """Count automatic continuations in a row since the last human requeue.

        Only comments written by an agent identity (this worker's own
        GitHub login plus its ``PEER_LOGINS`` pool peers) are examined;
        any other comment is ignored even if it contains the marker. A
        human-requeue result (or a legacy unmarked result from before the
        marker existed) resets the count to zero, whichever worker wrote
        it, so alternating workers cannot multiply the budget.

        The single trusted shared handoff record is authoritative when
        present: its standing is reconciled with newer ordinary results in
        attempt order, so a routine handoff needs no individual result
        comment. With no shared metadata the count initialises from the
        trusted historical result comments. Ambiguous shared metadata
        (duplicates, malformed or unsupported records, or a record for a
        different issue/repository) raises
        :class:`AmbiguousContinuationError` instead of granting a fresh
        budget; callers treat it as unverifiable and retain the issue.
        """

        viewer = self._transport.viewer()
        allowed = _trusted_agent_logins(viewer.login, self._peer_logins)
        comments = self._transport.list_issue_comments(self._target_repo, issue.number)
        own_bodies_newest_first = tuple(
            comment.body
            for comment in reversed(comments)
            # An empty login means a deleted account; never count one by
            # incidentally matching another deleted account.
            if comment.author_login and comment.author_login in allowed
        )
        return resolve_automatic_continuation_count(
            own_bodies_newest_first,
            issue_number=issue.number,
            repository=self._target_repo,
        )

    def conflict_failure_streak(self, issue: TrackerIssue) -> int:
        """Count consecutive failed conflict attempts on ``issue`` since the last stop.

        Only comments authored by this worker's own GitHub identity (plus
        any pool-peer login) are examined; any other comment is ignored
        even if it contains the marker. The streak stops at a successful
        conflict attempt (it pushed a new sha), an ordinary attempt result,
        a ``skipped`` result, or the latest escalation comment, so removing
        ``ready-for-human`` after an escalation requeues with the full
        budget. With a zero budget this still reads the comments: the
        budget is enforced at escalation time, never at claim time.
        """

        viewer = self._transport.viewer()
        allowed = _trusted_agent_logins(viewer.login, self._peer_logins)
        comments = self._transport.list_issue_comments(self._target_repo, issue.number)
        own_bodies_newest_first = tuple(
            comment.body
            for comment in reversed(comments)
            # An empty login means a deleted account; never count one by
            # incidentally matching another deleted account.
            if comment.author_login and comment.author_login in allowed
        )
        return count_conflict_failures(own_bodies_newest_first)

    def last_conflict_result_sha(self, issue: TrackerIssue) -> str | None:
        """The sha in the newest conflict-attempt result comment, if it pushed one.

        Only comments authored by this worker's own GitHub identity (plus
        any pool-peer login) are examined; any other comment is ignored
        even if it contains the marker. A newest result that pushed nothing
        (``sha=none``, or no conflict marker at all) reads as ``None``.
        """

        viewer = self._transport.viewer()
        allowed = _trusted_agent_logins(viewer.login, self._peer_logins)
        comments = self._transport.list_issue_comments(self._target_repo, issue.number)
        for comment in reversed(comments):
            if not comment.author_login or comment.author_login not in allowed:
                continue
            if not is_conflict_attempt(comment.body):
                continue
            parsed = parse_conflict_attempt(comment.body)
            if parsed is None:
                continue
            sha = parsed.get("sha", "")
            if sha and sha != "none":
                return sha
            return None
        return None

    def escalate_conflict_to_human(self, issue: TrackerIssue) -> None:
        """Hand a conflict-exhausted issue to a human with ``ready-for-human``.

        The escalating attempt's own result comment is the escalation
        comment; this only adds the gate label (created in the repository
        when missing, like the other worker-applied labels). The agent
        never removes ``ready-for-human``: a human hands the issue back by
        removing it, which requeues with the full budget.
        """

        self._transport.add_label(issue.id, READY_FOR_HUMAN)


class GitHubGraphQLTransport:
    """GitHub GraphQL transport used by the tracker in production."""

    _endpoint = "https://api.github.com/graphql"

    def __init__(
        self,
        token: str,
        *,
        max_retries: int = 3,
        peer_logins: Iterable[str] | None = None,
        redactions: Iterable[str] = (),
    ) -> None:
        self._token = token
        self._max_retries = max_retries
        # Final guard on every comment body the agent writes: whatever text
        # reached it, no configured credential leaves in an issue comment.
        self._comment_redactor = Redactor((*redactions, token))
        # Explicit peer logins win; when absent the ``PEER_LOGINS``
        # environment setting is read at lookup time, like the tracker.
        self._explicit_peer_logins = (
            None if peer_logins is None else _peer_login_set(peer_logins)
        )

    def list_issues(self, repository: str, cursor: str | None) -> IssuePage:
        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query Queue($owner: String!, $name: String!, $cursor: String) {
              repository(owner: $owner, name: $name) {
                issues(first: 100, after: $cursor, states: OPEN, orderBy: {field: CREATED_AT, direction: ASC}) {
                  nodes { ...IssueFields }
                  pageInfo { hasNextPage endCursor }
                }
              }
            }
            fragment IssueFields on Issue {
              id number title body createdAt state
              author { login }
              labels(first: 100) { nodes { name } }
              assignees(first: 100) { nodes { login } }
              issueDependenciesSummary { blockedBy }
            }
            """,
            {"owner": owner, "name": name, "cursor": cursor},
        )
        try:
            connection = data["repository"]["issues"]
            page_info = connection["pageInfo"]
            return IssuePage(
                issues=tuple(_issue_from_graphql(value) for value in connection["nodes"]),
                next_cursor=page_info["endCursor"] if page_info["hasNextPage"] else None,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise GitHubTrackerError("GitHub returned an invalid issue page") from error

    def get_issue(self, repository: str, number: int) -> TrackerIssue | None:
        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query Issue($owner: String!, $name: String!, $number: Int!) {
              repository(owner: $owner, name: $name) {
                issue(number: $number) { ...IssueFields }
              }
            }
            fragment IssueFields on Issue {
              id number title body createdAt state
              author { login }
              labels(first: 100) { nodes { name } }
              assignees(first: 100) { nodes { login } }
              issueDependenciesSummary { blockedBy }
            }
            """,
            {"owner": owner, "name": name, "number": number},
        )
        try:
            value = data["repository"]["issue"]
            return None if value is None else _issue_from_graphql(value)
        except (KeyError, TypeError, ValueError) as error:
            raise GitHubTrackerError("GitHub returned an invalid issue") from error

    def list_open_pull_requests(
        self, repository: str, cursor: str | None
    ) -> PullRequestPage:
        """Return one page of the repository's open pull requests for the detector.

        The detector owns the only pull-request listing: one paged query per
        poll reading exactly ``number headRefName baseRefName headRefOid
        isDraft mergeable`` plus the head branch tip (``headRef { target {
        oid } }``), with no ``baseRefName`` filter (the profile is not
        loaded in the loop) and no per-PR connections.
        """

        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query OpenPullRequests($owner: String!, $name: String!, $cursor: String) {
              repository(owner: $owner, name: $name) {
                pullRequests(first: 100, after: $cursor, states: OPEN, orderBy: {field: CREATED_AT, direction: ASC}) {
                  nodes { number headRefName baseRefName headRefOid isDraft mergeable headRef { target { oid } } }
                  pageInfo { hasNextPage endCursor }
                }
              }
            }
            """,
            {"owner": owner, "name": name, "cursor": cursor},
        )
        try:
            connection = data["repository"]["pullRequests"]
            page_info = connection["pageInfo"]
            return PullRequestPage(
                pull_requests=tuple(
                    _open_pull_request_from_graphql(value)
                    for value in connection["nodes"]
                ),
                next_cursor=page_info["endCursor"] if page_info["hasNextPage"] else None,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise GitHubTrackerError("GitHub returned an invalid pull request page") from error

    def viewer(self) -> GitHubIdentity:
        data = self._execute("query Viewer { viewer { id login } }", {})
        try:
            viewer = data["viewer"]
            return GitHubIdentity(id=viewer["id"], login=viewer["login"])
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid viewer") from error

    def assign_issue(self, issue_id: str, assignee_id: str) -> Assignment:
        self._execute(
            """
            mutation Assign($issueId: ID!, $assigneeId: ID!) {
              addAssigneesToAssignable(input: {assignableId: $issueId, assigneeIds: [$assigneeId]}) {
                clientMutationId
              }
            }
            """,
            {"issueId": issue_id, "assigneeId": assignee_id},
        )
        return Assignment(issue_id=issue_id, assignee_id=assignee_id)

    def remove_assignee(self, issue_id: str, assignee_id: str) -> None:
        """Remove one known assignee without affecting any other assignee."""

        self._execute(
            """
            mutation RemoveAssignee($issueId: ID!, $assigneeId: ID!) {
              removeAssigneesFromAssignable(input: {assignableId: $issueId, assigneeIds: [$assigneeId]}) {
                clientMutationId
              }
            }
            """,
            {"issueId": issue_id, "assigneeId": assignee_id},
        )

    def remove_label(self, issue_id: str, label: str) -> None:
        """Remove just the queue label after resolving its repository node id."""

        data = self._execute(
            """
            query LabelId($issueId: ID!) {
              node(id: $issueId) { ... on Issue { labels(first: 100) { nodes { id name } } } }
            }
            """,
            {"issueId": issue_id},
        )
        try:
            labels = data["node"]["labels"]["nodes"]
            label_id = next(item["id"] for item in labels if item["name"] == label)
        except (KeyError, StopIteration, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid issue label") from error
        self._execute(
            """
            mutation RemoveLabel($issueId: ID!, $labelId: ID!) {
              removeLabelsFromLabelable(input: {labelableId: $issueId, labelIds: [$labelId]}) {
                clientMutationId
              }
            }
            """,
            {"issueId": issue_id, "labelId": label_id},
        )

    def add_label(self, issue_id: str, label: str) -> None:
        """Add a repository label to the issue, resolving its node id first.

        If the label does not exist in the repository yet, it is created
        automatically so the tracker never crashes on uninitialized labels.
        When another process creates the same label concurrently, GitHub
        rejects the creation as already existing; the existing label is then
        re-read and applied as if this process had created it.
        """

        data = self._execute(
            """
            query RepositoryLabelId($issueId: ID!, $label: String!) {
              node(id: $issueId) {
                ... on Issue {
                  repository { id label(name: $label) { id } }
                }
              }
            }
            """,
            {"issueId": issue_id, "label": label},
        )
        try:
            repo_node = data["node"]["repository"]
            label_obj = repo_node.get("label")
            if label_obj and isinstance(label_obj, dict) and "id" in label_obj:
                label_id = label_obj["id"]
            else:
                repo_id = repo_node["id"]
                try:
                    label_id = self._create_label(repo_id, label)
                except GitHubTrackerError as error:
                    if not _is_label_already_exists_error(error):
                        raise
                    label_id = self._reread_label_id_after_conflict(issue_id, label, error)
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid repository label") from error
        self._execute(
            """
            mutation AddLabel($issueId: ID!, $labelId: ID!) {
              addLabelsToLabelable(input: {labelableId: $issueId, labelIds: [$labelId]}) {
                clientMutationId
              }
            }
            """,
            {"issueId": issue_id, "labelId": label_id},
        )

    def _create_label(self, repository_id: str, label: str) -> str:
        if label == ROUND_FINISHED:
            color = "fbca04"
            description = "Agent round finished; requires human evaluation to continue"
        elif label == MERGE_CONFLICT:
            color = MERGE_CONFLICT_LABEL_COLOR
            description = MERGE_CONFLICT_LABEL_DESCRIPTION
        else:
            color = "ededed"
            description = ""
        data = self._execute(
            """
            mutation CreateLabel($repositoryId: ID!, $name: String!, $color: String!, $description: String) {
              createLabel(input: {repositoryId: $repositoryId, name: $name, color: $color, description: $description}) {
                label { id }
              }
            }
            """,
            {
                "repositoryId": repository_id,
                "name": label,
                "color": color,
                "description": description,
            },
        )
        try:
            return data["createLabel"]["label"]["id"]
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError(f"GitHub returned an invalid repository label: {error}") from error

    def _reread_label_id_after_conflict(
        self, issue_id: str, label: str, error: GitHubTrackerError
    ) -> str:
        """Re-read the label id created concurrently by another process."""

        data = self._execute(
            """
            query RepositoryLabelId($issueId: ID!, $label: String!) {
              node(id: $issueId) {
                ... on Issue {
                  repository { id label(name: $label) { id } }
                }
              }
            }
            """,
            {"issueId": issue_id, "label": label},
        )
        try:
            label_obj = data["node"]["repository"].get("label")
            if label_obj and isinstance(label_obj, dict) and "id" in label_obj:
                return label_obj["id"]
        except (KeyError, TypeError, AttributeError):
            raise GitHubTrackerError(
                "GitHub returned an invalid repository label"
            ) from error
        raise GitHubTrackerError("GitHub returned an invalid repository label") from error

    def find_pull_request(self, repository: str, head: str) -> PullRequest | None:
        """Return an existing open PR for an attempt branch, if any.

        The entry-check fields (draft state, mergeable status, and base
        branch) ride along so a conflict attempt can decide without a second
        read; only open pull requests are returned, so a merged or closed PR
        reads as absent.
        """

        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query PullRequest($owner: String!, $name: String!, $head: String!) {
              repository(owner: $owner, name: $name) {
                pullRequests(first: 1, states: OPEN, headRefName: $head) {
                  nodes { id number url isDraft mergeable baseRefName headRefOid }
                }
              }
            }
            """,
            {"owner": owner, "name": name, "head": head},
        )
        try:
            nodes = data["repository"]["pullRequests"]["nodes"]
            return None if not nodes else _pull_request_from_graphql(nodes[0])
        except (KeyError, TypeError, ValueError) as error:
            raise GitHubTrackerError("GitHub returned an invalid pull request") from error

    def create_pull_request(
        self, repository: str, head: str, base: str, title: str, body: str
    ) -> PullRequest:
        """Create the single human-reviewable PR for a verified complete attempt."""

        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            mutation CreatePullRequest(
              $repositoryId: ID!, $head: String!, $base: String!, $title: String!, $body: String!
            ) {
              createPullRequest(input: {
                repositoryId: $repositoryId, headRefName: $head, baseRefName: $base, title: $title, body: $body
              }) { pullRequest { id number url } }
            }
            """,
            {
                "repositoryId": self._repository_id(owner, name),
                "head": head,
                "base": base,
                "title": title,
                "body": body,
            },
        )
        try:
            return _pull_request_from_graphql(data["createPullRequest"]["pullRequest"])
        except (KeyError, TypeError, ValueError) as error:
            raise GitHubTrackerError("GitHub returned an invalid created pull request") from error

    def enable_auto_merge(
        self, repository: str, pull_request: PullRequest, merge_method: str
    ) -> None:
        """Enable GitHub's native auto-merge so the PR merges once protection passes."""

        _repository_parts(repository)
        pull_request_id = pull_request.node_id
        if not pull_request_id:
            raise GitHubTrackerError("GitHub returned a pull request without an id")
        self._execute(
            """
            mutation EnableAutoMerge($pullRequestId: ID!, $mergeMethod: PullRequestMergeMethod!) {
              enablePullRequestAutoMerge(
                input: {pullRequestId: $pullRequestId, mergeMethod: $mergeMethod}
              ) { pullRequest { autoMergeRequest { mergeMethod } } }
            }
            """,
            {
                "pullRequestId": pull_request_id,
                "mergeMethod": _graphql_merge_method(merge_method),
            },
        )

    def merge_pull_request(
        self, repository: str, pull_request: PullRequest, merge_method: str
    ) -> None:
        """Merge an already-mergeable PR directly with the configured method."""

        _repository_parts(repository)
        pull_request_id = pull_request.node_id
        if not pull_request_id:
            raise GitHubTrackerError("GitHub returned a pull request without an id")
        self._execute(
            """
            mutation MergePullRequest($pullRequestId: ID!, $mergeMethod: PullRequestMergeMethod!) {
              mergePullRequest(
                input: {pullRequestId: $pullRequestId, mergeMethod: $mergeMethod}
              ) { pullRequest { merged } }
            }
            """,
            {
                "pullRequestId": pull_request_id,
                "mergeMethod": _graphql_merge_method(merge_method),
            },
        )

    def find_attempt_comment(self, repository: str, issue_number: int, marker: str) -> bool:
        """Find a result only when it carries this attempt's durable marker.

        Both ordinary attempt results and conflict-attempt results carry the
        attempt marker; the header must start the body, so prose quoting a
        header elsewhere never matches.
        """

        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query AttemptComments($owner: String!, $name: String!, $number: Int!) {
              repository(owner: $owner, name: $name) {
                issue(number: $number) { comments(last: 100) { nodes { body } } }
              }
            }
            """,
            {"owner": owner, "name": name, "number": issue_number},
        )
        try:
            from simple_coding_agent.recovery import is_generated_result_comment

            comments = data["repository"]["issue"]["comments"]["nodes"]
            return any(
                is_generated_result_comment(comment["body"])
                and marker in comment["body"]
                for comment in comments
            )
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned invalid issue comments") from error

    def list_issue_comments(self, repository: str, issue_number: int) -> tuple[IssueComment, ...]:
        """Return every comment on an issue, unfiltered; trust filtering is the tracker's job."""

        owner, name = _repository_parts(repository)
        data = self._execute(
            """
            query IssueComments($owner: String!, $name: String!, $number: Int!) {
              repository(owner: $owner, name: $name) {
                issue(number: $number) {
                  comments(first: 100) { nodes { body author { login } } }
                }
              }
            }
            """,
            {"owner": owner, "name": name, "number": issue_number},
        )
        try:
            nodes = data["repository"]["issue"]["comments"]["nodes"]
            return tuple(_comment_from_graphql(value) for value in nodes)
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned invalid issue comments") from error

    def add_comment(self, repository: str, issue_number: int, body: str) -> None:
        """Post a concise result comment without exposing local execution data."""

        owner, name = _repository_parts(repository)
        issue_id = self._issue_id(owner, name, issue_number)
        self._execute(
            """
            mutation AddComment($subjectId: ID!, $body: String!) {
              addComment(input: {subjectId: $subjectId, body: $body}) { commentEdge { node { id } } }
            }
            """,
            {"subjectId": issue_id, "body": self._redact_comment(body)},
        )

    def find_handoff_record(
        self, repository: str, issue_number: int
    ) -> HandoffRecordRef | None:
        """Return the trusted shared handoff comment, if exactly one exists.

        Only comments authored by an agent identity (this worker's own
        GitHub login plus its ``PEER_LOGINS`` pool peers) are considered,
        under the same trust rule as the prompt filter, so a worker
        continuing another worker's handoff updates the same shared
        record; the shared record is located through its explicit
        versioned machine marker, never by loose text match. More than
        one trusted record means ambiguous remote state, which the
        publisher retains for recovery instead of guessing.
        """

        owner, name = _repository_parts(repository)
        viewer_login = self.viewer().login
        peers = (
            self._explicit_peer_logins
            if self._explicit_peer_logins is not None
            else _peer_login_set(None)
        )
        allowed = _trusted_agent_logins(viewer_login, peers)
        data = self._execute(
            """
            query HandoffRecordComments($owner: String!, $name: String!, $number: Int!) {
              repository(owner: $owner, name: $name) {
                issue(number: $number) { comments(last: 100) { nodes { id body author { login } } } }
              }
            }
            """,
            {"owner": owner, "name": name, "number": issue_number},
        )
        try:
            nodes = data["repository"]["issue"]["comments"]["nodes"]
            matches = [
                HandoffRecordRef(comment_id=node["id"], body=node["body"])
                for node in nodes
                if isinstance(node, dict)
                and is_handoff_record(node.get("body", ""))
                and _comment_author(node) in allowed
            ]
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned invalid issue comments") from error
        if len(matches) > 1:
            raise GitHubTrackerError(
                "GitHub returned more than one shared handoff comment"
            )
        return matches[0] if matches else None

    def create_handoff_record(
        self, repository: str, issue_number: int, body: str
    ) -> str:
        """Create the shared handoff comment; return the new comment id."""

        owner, name = _repository_parts(repository)
        issue_id = self._issue_id(owner, name, issue_number)
        data = self._execute(
            """
            mutation CreateHandoffRecord($subjectId: ID!, $body: String!) {
              addComment(input: {subjectId: $subjectId, body: $body}) { commentEdge { node { id } } }
            }
            """,
            {"subjectId": issue_id, "body": self._redact_comment(body)},
        )
        try:
            return data["addComment"]["commentEdge"]["node"]["id"]
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid handoff comment") from error

    def update_handoff_record(
        self, repository: str, comment_id: str, body: str
    ) -> None:
        """Replace the body of the shared handoff comment in place."""

        _repository_parts(repository)
        if not comment_id:
            raise GitHubTrackerError("Handoff comment id must be a non-empty string")
        self._execute(
            """
            mutation UpdateHandoffRecord($commentId: ID!, $body: String!) {
              updateIssueComment(input: {id: $commentId, body: $body}) { issueComment { id } }
            }
            """,
            {"commentId": comment_id, "body": self._redact_comment(body)},
        )

    def _redact_comment(self, body: str) -> str:
        return str(self._comment_redactor.redact(body))

    def _repository_id(self, owner: str, name: str) -> str:
        data = self._execute(
            "query RepositoryId($owner: String!, $name: String!) { repository(owner: $owner, name: $name) { id } }",
            {"owner": owner, "name": name},
        )
        try:
            return data["repository"]["id"]
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid repository") from error

    def _issue_id(self, owner: str, name: str, number: int) -> str:
        data = self._execute(
            "query IssueId($owner: String!, $name: String!, $number: Int!) { repository(owner: $owner, name: $name) { issue(number: $number) { id } } }",
            {"owner": owner, "name": name, "number": number},
        )
        try:
            return data["repository"]["issue"]["id"]
        except (KeyError, TypeError) as error:
            raise GitHubTrackerError("GitHub returned an invalid issue") from error

    def _execute(self, query: str, variables: dict[str, object]) -> dict[str, Any]:
        request = Request(
            self._endpoint,
            data=json.dumps({"query": query, "variables": variables}).encode(),
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        response_data: object | None = None
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                with urlopen(request) as response:  # noqa: S310 -- fixed GitHub endpoint
                    response_data = json.load(response)
                break
            except HTTPError as error:
                if error.code != 429 and not 500 <= error.code < 600:
                    raise GitHubTrackerError("GitHub request was rejected") from error
                last_error = error
                if attempt + 1 == self._max_retries:
                    raise GitHubTrackerError("GitHub request failed") from error
                time.sleep(_retry_delay(error, attempt))
            except (URLError, TimeoutError) as error:
                last_error = error
                if attempt + 1 == self._max_retries:
                    raise GitHubTrackerError("GitHub request failed") from error
                time.sleep(_retry_delay(error, attempt))
            except (OSError, ValueError) as error:
                raise GitHubTrackerError("GitHub request failed") from error
        if response_data is None:
            raise GitHubTrackerError("GitHub request failed") from last_error
        if not isinstance(response_data, dict) or response_data.get("errors"):
            raise GitHubTrackerError(
                f"GitHub GraphQL request was rejected: {_graphql_error_summary(response_data)}"
            )
        data = response_data.get("data")
        if not isinstance(data, dict):
            raise GitHubTrackerError("GitHub response has no data")
        return data


def _graphql_error_summary(response_data: object) -> str:
    """Surface GitHub's own error messages instead of hiding them behind a generic label."""

    if not isinstance(response_data, dict):
        return "malformed response"
    errors = response_data.get("errors")
    if not isinstance(errors, list) or not errors:
        return "no error details provided"
    messages = [
        error["message"]
        for error in errors
        if isinstance(error, dict) and isinstance(error.get("message"), str)
    ]
    return "; ".join(messages) if messages else "no error details provided"


def _is_label_already_exists_error(error: GitHubTrackerError) -> bool:
    """Whether a label-creation failure means another process won the race."""

    return "already exists" in str(error).lower().replace("_", " ")


def _retry_delay(error: Exception, attempt: int) -> float:
    """Honor GitHub's bounded Retry-After signal before normal backoff."""

    if isinstance(error, HTTPError):
        retry_after = error.headers.get("Retry-After") if error.headers is not None else None
        try:
            return min(float(retry_after), 300) if retry_after is not None else min(2 * 2**attempt, 30)
        except ValueError:
            return min(2 * 2**attempt, 30)
    return min(2 * 2**attempt, 30)


def _graphql_merge_method(merge_method: str) -> str:
    """Map the operator merge method to GitHub's ``PullRequestMergeMethod`` enum."""

    try:
        return {"merge": "MERGE", "squash": "SQUASH", "rebase": "REBASE"}[merge_method.strip().lower()]
    except (AttributeError, KeyError) as error:
        raise GitHubTrackerError("PR_MERGE_METHOD must be merge, squash, or rebase") from error


def _repository_parts(repository: str) -> tuple[str, str]:
    try:
        owner, name = repository.split("/", 1)
    except ValueError as error:
        raise GitHubTrackerError("TARGET_REPO must use the owner/repo format") from error
    if not owner or not name or "/" in name:
        raise GitHubTrackerError("TARGET_REPO must use the owner/repo format")
    return owner, name


def _comment_author(node: dict[str, Any]) -> str:
    """Author login for a raw issue-comment node; empty when deleted."""

    author = node.get("author")
    if not isinstance(author, dict):
        return ""
    login = author.get("login")
    return login if isinstance(login, str) else ""


def _issue_from_graphql(value: dict[str, Any]) -> TrackerIssue:
    author = value["author"]
    return TrackerIssue(
        id=value["id"],
        number=value["number"],
        title=value["title"],
        body=value["body"],
        created_at=datetime.fromisoformat(value["createdAt"].replace("Z", "+00:00")),
        state=value["state"],
        labels=frozenset(label["name"] for label in value["labels"]["nodes"]),
        assignee_logins=tuple(assignee["login"] for assignee in value["assignees"]["nodes"]),
        blocked_by=value["issueDependenciesSummary"]["blockedBy"],
        author_login=author["login"] if author is not None else "",
    )


def _comment_from_graphql(value: dict[str, Any]) -> IssueComment:
    author = value["author"]
    return IssueComment(
        author_login=author["login"] if author is not None else "",
        body=value["body"],
    )


def _open_pull_request_from_graphql(value: dict[str, Any]) -> OpenPullRequest:
    number = value["number"]
    head_ref = value["headRefName"]
    base_ref = value["baseRefName"]
    head_sha = value["headRefOid"]
    draft = value["isDraft"]
    mergeable = value["mergeable"]
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError("invalid pull request")
    if not isinstance(head_ref, str) or not head_ref:
        raise ValueError("invalid pull request")
    if not isinstance(base_ref, str):
        raise ValueError("invalid pull request")
    if not isinstance(head_sha, str) or not head_sha:
        raise ValueError("invalid pull request")
    if not isinstance(draft, bool):
        raise ValueError("invalid pull request")
    if not isinstance(mergeable, str) or not mergeable:
        raise ValueError("invalid pull request")
    return OpenPullRequest(
        number,
        head_ref,
        base_ref,
        head_sha,
        draft,
        mergeable.upper(),
        _head_branch_tip_from_graphql(value.get("headRef")),
    )


def _head_branch_tip_from_graphql(head_ref: Any) -> str | None:
    """The head branch tip oid, or ``None`` when unknown.

    A deleted branch (or a response without the field) carries a null or
    missing ``headRef``; that never breaks the poll and the pull request is
    then handled as today.
    """

    if not isinstance(head_ref, dict):
        return None
    target = head_ref.get("target")
    if not isinstance(target, dict):
        return None
    oid = target.get("oid")
    if not isinstance(oid, str) or not oid:
        return None
    return oid


def _pull_request_from_graphql(value: dict[str, Any]) -> PullRequest:
    number = value["number"]
    url = value["url"]
    node_id = value.get("id", "")
    draft = value.get("isDraft", False)
    mergeable = value.get("mergeable", "UNKNOWN")
    base_ref = value.get("baseRefName", "")
    head_sha = value.get("headRefOid", "")
    if isinstance(number, bool) or not isinstance(number, int) or not isinstance(url, str) or not url:
        raise ValueError("invalid pull request")
    if not isinstance(node_id, str):
        raise ValueError("invalid pull request")
    if not isinstance(draft, bool):
        raise ValueError("invalid pull request")
    if not isinstance(mergeable, str) or not mergeable:
        raise ValueError("invalid pull request")
    if not isinstance(base_ref, str):
        raise ValueError("invalid pull request")
    if not isinstance(head_sha, str):
        raise ValueError("invalid pull request")
    return PullRequest(number, url, node_id, draft, mergeable.upper(), base_ref, head_sha)
