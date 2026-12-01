"""Durable acknowledgement for one operator command (issue #448).

``CommandAcknowledgement`` lived in :mod:`simple_coding_agent.control`,
which imports :mod:`simple_coding_agent.operator_handoff` for deadlines.
The handoff interpreter needs the same enum to type its snapshot, so the
enum lives here: both modules import it without a cycle. ``control``
re-exports it for backwards compatibility.
"""

from __future__ import annotations

from enum import StrEnum


class CommandAcknowledgement(StrEnum):
    """Durable lifecycle acknowledgement of one operator command."""

    ACCEPTED = "accepted"
    COMPLETED = "completed"
    SUPERSEDED = "superseded"
    NOT_FULFILLED = "not fulfilled"


__all__ = ["CommandAcknowledgement"]
