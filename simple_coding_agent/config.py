"""Validated configuration supplied by the operator."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import logging
import os
from pathlib import Path
import re
from typing import Mapping

import yaml


logger = logging.getLogger(__name__)


class ConfigurationError(ValueError):
    """Raised when operator configuration cannot be used safely."""


class ProfileError(ValueError):
    """Raised when a repository profile cannot support an implementation attempt."""

    outcome = "infrastructure_error"


_TARGET_REPOSITORY = re.compile(r"^[^/\s]+/[^/\s]+$")
_WORKER_ID = re.compile(r"^[a-z0-9-]+$")
_MAX_WORKER_ID_LENGTH = 32
_LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})
_DEFAULT_MODEL_NAME = "muse-spark-1.3-contributor"
_DEFAULT_MODEL_BASE_URL = "https://api.meta.ai"
_DEFAULT_MODEL_AUTH_MODE = "auth_token"
_MODEL_AUTH_MODES = frozenset({"auth_token", "api_key"})
_MERGE_METHODS = frozenset({"merge", "squash", "rebase"})
_HANDOFF_COMMENT_MODES = frozenset({"link", "verbose"})
_DEFAULT_HANDOFF_COMMENT_MODE = "link"
_DEFAULT_MODEL_STREAM_IDLE_TIMEOUT_MS = 60000
_DEFAULT_HANDOFF_RESERVE_TURNS = 6
_MAX_HANDOFF_RESERVE_TURNS = 20


#: Context window the pinned CLI assumes for an unknown model (tokens).
#: The fleet measured ``contextWindow=200000`` with ``autoCompactThreshold``
#: near 167000 when ``CLAUDE_CODE_MAX_CONTEXT_TOKENS`` is unset.
CLI_ASSUMED_CONTEXT_WINDOW_TOKENS = 200_000

#: Meta's documented context window for the pinned model (tokens). Live
#: checks accepted ~1,037,161 tokens and rejected ~1,052,279, consistent
#: with this window; overflow surfaces as a generic 400, not a
#: context-length error.
META_DOCUMENTED_CONTEXT_WINDOW_TOKENS = 1_048_576


def _pinned_claude_agent_sdk_version() -> str:
    """The ``claude-agent-sdk==`` pin this package was installed with.

    Read from the installed package metadata, which is generated from the
    pin in ``pyproject.toml``, so the pin stays the single place an SDK
    upgrade is made.
    """

    for requirement in metadata.requires("simple-coding-agent") or ():
        pin = re.fullmatch(r"claude-agent-sdk==([^\s;]+)", requirement)
        if pin:
            return pin.group(1)
    raise RuntimeError("simple-coding-agent is installed without a claude-agent-sdk pin")


#: The single approved agent-SDK release that provenance verification checks
#: the installed SDK against at startup. It comes from this package's own
#: metadata, never from the environment: the Claude Agent SDK exports
#: ``CLAUDE_AGENT_SDK_VERSION`` into every CLI process it starts, so an
#: inherited value must never become the expectation.
EXPECTED_CLAUDE_AGENT_SDK_VERSION = _pinned_claude_agent_sdk_version()


def effective_soft_threshold_tokens(
    max_budget_tokens: int,
    soft_threshold_percentage: float,
    handoff_reserve_turns: int,
    main_context_tokens: float,
) -> tuple[int, str, int]:
    """Effective soft threshold, the rule that set it, and the reserve size.

    The threshold is the earlier of two rules, computed from the main
    thread's latest context size (not its peak): a fixed share of the
    budget (``percentage`` rule) and a handoff reserve of
    ``handoff_reserve_turns`` turns after the crossing turn at the current
    context size (``reserve`` rule)::

        soft = min(max_budget_tokens * (1 - pct),
                   max_budget_tokens - (reserve_turns + 1) * main_context_tokens)

    When the reserve exceeds the remaining budget (a huge context) the
    reserve rule yields a threshold at or below zero, so the next limit
    check fires immediately. That is correct behaviour, not an error.
    """

    percentage_threshold = int(max_budget_tokens * (1 - soft_threshold_percentage))
    reserve_tokens = int((handoff_reserve_turns + 1) * main_context_tokens)
    reserve_threshold = max_budget_tokens - reserve_tokens
    if reserve_threshold <= percentage_threshold:
        return reserve_threshold, "reserve", reserve_tokens
    return percentage_threshold, "percentage", reserve_tokens


@dataclass(frozen=True)
class RuntimeConfig:
    """Operator-controlled settings for a single agent process."""

    github_token: str
    meta_api_key: str
    target_repo: str
    data_dir: Path
    clone_dir: Path
    poll_interval: int
    log_level: str
    model_timeout: int
    publish_timeout: int
    max_retries: int
    max_consecutive_errors: int
    agent_trust_project_settings: bool
    review_blocking_severities: frozenset[str]
    profile_extra_path: str = ""
    profile_path: str = ""
    model: str = _DEFAULT_MODEL_NAME
    max_turns: int = 60
    max_budget_usd: int = 20
    max_budget_tokens: int = 4_000_000
    soft_threshold_percentage: float = 0.2
    handoff_reserve_turns: int = _DEFAULT_HANDOFF_RESERVE_TURNS
    model_base_url: str = _DEFAULT_MODEL_BASE_URL
    model_api_key: str = ""
    model_auth_mode: str = _DEFAULT_MODEL_AUTH_MODE
    model_stream_idle_timeout_ms: int = _DEFAULT_MODEL_STREAM_IDLE_TIMEOUT_MS
    pr_auto_merge: str = "false"
    pr_merge_method: str = "merge"
    max_auto_continuations: int = 0
    max_conflict_attempts: int = 0
    handoff_comment_mode: str = _DEFAULT_HANDOFF_COMMENT_MODE
    worker_id: str = ""
    background_task_grace_seconds: int = 300
    claude_code_max_context_tokens: int | None = None

    @property
    def soft_threshold_tokens(self) -> int:
        """Percentage-rule token reading past which the attempt must hand off.

        This is the fixed-share rule only
        (``max_budget_tokens * (1 - soft_threshold_percentage)``). The
        effective threshold is the earlier of this rule and the handoff
        reserve; use :meth:`effective_soft_threshold` with the main thread's
        latest context size for that.
        """

        return int(self.max_budget_tokens * (1 - self.soft_threshold_percentage))

    def effective_soft_threshold(self, main_context_tokens: float) -> tuple[int, str, int]:
        """Effective threshold, rule, and reserve size for a context size."""

        return effective_soft_threshold_tokens(
            self.max_budget_tokens,
            self.soft_threshold_percentage,
            self.handoff_reserve_turns,
            main_context_tokens,
        )

    @property
    def credential_redactions(self) -> tuple[str, ...]:
        """Secrets that must never appear in logs or profile-command output."""

        return tuple(
            secret
            for secret in (self.github_token, self.meta_api_key, self.model_api_key)
            if secret
        )


@dataclass(frozen=True)
class RepositoryProfile:
    """Repository-controlled commands and their bounded execution settings."""

    setup: tuple[str, ...]
    check: tuple[str, ...]
    base_branch: str
    timeout: int
    setup_timeout: int
    env: dict[str, str]
    model_instructions: str = ""
    tolerate_red_baseline: bool = False


def load_runtime_config(environ: Mapping[str, str] | None = None) -> RuntimeConfig:
    """Load operator settings without reporting the values of credentials."""

    values = os.environ if environ is None else environ
    github_token = _required(values, "GITHUB_TOKEN")
    meta_api_key = values.get("META_API_KEY", "")
    model_api_key = values.get("MODEL_API_KEY", "")
    resolved_api_key = (
        model_api_key if model_api_key.strip() else (meta_api_key if meta_api_key.strip() else "")
    )
    if not resolved_api_key.strip():
        raise ConfigurationError("MODEL_API_KEY or META_API_KEY must be set")
    model_auth_mode = values.get("MODEL_AUTH_MODE", _DEFAULT_MODEL_AUTH_MODE).strip()
    if model_auth_mode not in _MODEL_AUTH_MODES:
        raise ConfigurationError("MODEL_AUTH_MODE must be auth_token or api_key")
    if "MODEL_BASE_URL" in values:
        raw_base_url = values["MODEL_BASE_URL"]
        model_base_url = "" if not raw_base_url.strip() else raw_base_url.strip()
    else:
        model_base_url = _DEFAULT_MODEL_BASE_URL
    target_repo = _required(values, "TARGET_REPO")
    if not _TARGET_REPOSITORY.fullmatch(target_repo):
        raise ConfigurationError("TARGET_REPO must use the owner/repo format")

    data_dir = _path(values.get("DATA_DIR", "~/.simple-coding-agent/"), "DATA_DIR")
    clone_dir = _path(values.get("CLONE_DIR", str(data_dir / "repo")), "CLONE_DIR")
    log_level = values.get("LOG_LEVEL", "INFO").upper()
    if log_level not in _LOG_LEVELS:
        raise ConfigurationError("LOG_LEVEL must be a standard Python logging level")

    config = RuntimeConfig(
        github_token=github_token,
        meta_api_key=meta_api_key,
        model_base_url=model_base_url,
        model_api_key=resolved_api_key,
        model_auth_mode=model_auth_mode,
        model_stream_idle_timeout_ms=_positive_integer(
            values, "MODEL_STREAM_IDLE_TIMEOUT_MS", _DEFAULT_MODEL_STREAM_IDLE_TIMEOUT_MS
        ),
        target_repo=target_repo,
        data_dir=data_dir,
        clone_dir=clone_dir,
        poll_interval=_positive_integer(values, "POLL_INTERVAL", 60),
        log_level=log_level,
        model_timeout=_positive_integer(values, "MODEL_TIMEOUT", 3600),
        background_task_grace_seconds=_positive_integer(
            values, "BACKGROUND_TASK_GRACE_SECONDS", 300
        ),
        publish_timeout=_positive_integer(values, "PUBLISH_TIMEOUT", 120),
        max_retries=_positive_integer(values, "MAX_RETRIES", 3),
        max_consecutive_errors=_positive_integer(values, "MAX_CONSECUTIVE_ERRORS", 3),
        agent_trust_project_settings=_boolean(values, "AGENT_TRUST_PROJECT_SETTINGS", False),
        review_blocking_severities=_review_severities(values),
        profile_extra_path=values.get("PROFILE_EXTRA_PATH", ""),
        profile_path=values.get("PROFILE_PATH", ""),
        model=_non_empty(values, "MODEL_NAME", _DEFAULT_MODEL_NAME),
        max_turns=_positive_integer(values, "MAX_TURNS", 60),
        max_budget_usd=_positive_integer(values, "MAX_BUDGET_USD", 20),
        max_budget_tokens=_positive_integer(values, "MAX_BUDGET_TOKENS", 4_000_000),
        soft_threshold_percentage=_fraction(values, "SOFT_THRESHOLD_PERCENTAGE", 0.2),
        handoff_reserve_turns=_reserve_turns(
            values, "HANDOFF_RESERVE_TURNS", _DEFAULT_HANDOFF_RESERVE_TURNS
        ),
        pr_auto_merge=_auto_merge_mode(values),
        pr_merge_method=_merge_method(values),
        max_auto_continuations=_non_negative_integer(values, "MAX_AUTO_CONTINUATIONS", 0),
        max_conflict_attempts=_non_negative_integer(values, "MAX_CONFLICT_ATTEMPTS", 0),
        handoff_comment_mode=_handoff_comment_mode(values),
        worker_id=_worker_id(values),
        claude_code_max_context_tokens=_optional_positive_integer(
            values, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"
        ),
    )
    _warn_when_claude_code_version_is_set(values)
    _warn_when_claude_agent_sdk_version_is_set(values)
    _warn_when_usd_backstop_is_tighter(config)
    _warn_when_context_window_exceeds_reserve(config)
    _warn_when_context_window_above_documented(config)
    return config


def load_repository_profile(repository_dir: Path, profile_path: str = "") -> RepositoryProfile:
    """Load the required repository profile for lifecycle configuration.

    When ``profile_path`` is set, the profile is read from that location instead of
    the default in-repo path, allowing it to live alongside the agent's own config.
    """

    path = (
        Path(profile_path)
        if profile_path
        else repository_dir / "docs" / "agents" / "simple-coding-agent-profile.yml"
    )

    try:
        raw_profile = yaml.safe_load(path.read_text())
    except OSError as error:
        raise ProfileError("Repository profile could not be read") from error
    except yaml.YAMLError as error:
        raise ProfileError("Repository profile is not valid YAML") from error

    if not isinstance(raw_profile, dict):
        raise ProfileError("Repository profile must be a mapping")

    allowed_keys = {
        "setup",
        "check",
        "base_branch",
        "timeout",
        "setup_timeout",
        "env",
        "model_instructions",
        "baseline",
    }
    unknown_keys = raw_profile.keys() - allowed_keys
    if unknown_keys:
        raise ProfileError("Repository profile contains unsupported settings")

    return RepositoryProfile(
        setup=_commands(raw_profile, "setup"),
        check=_commands(raw_profile, "check"),
        base_branch=_profile_string(raw_profile, "base_branch", "main"),
        timeout=_profile_duration(raw_profile, "timeout", 300),
        setup_timeout=_profile_duration(raw_profile, "setup_timeout", 120),
        env=_profile_environment(raw_profile),
        model_instructions=_profile_model_instructions(raw_profile),
        tolerate_red_baseline=_profile_baseline_tolerance(raw_profile),
    )


def _warn_when_claude_code_version_is_set(values: Mapping[str, str]) -> None:
    """Warn that CLAUDE_CODE_VERSION no longer has any effect.

    The CLI version follows the pinned ``CLAUDE_AGENT_SDK_VERSION`` release
    and its bundled CLI; a separately pinned CLI version is not checked.
    """

    if "CLAUDE_CODE_VERSION" in values:
        logger.warning(
            "CLAUDE_CODE_VERSION=%s no longer has any effect; the CLI version "
            "follows CLAUDE_AGENT_SDK_VERSION and its bundled CLI",
            values.get("CLAUDE_CODE_VERSION", ""),
        )


def _warn_when_claude_agent_sdk_version_is_set(values: Mapping[str, str]) -> None:
    """Warn that CLAUDE_AGENT_SDK_VERSION is ignored.

    The expected SDK version is defined by the release
    (``EXPECTED_CLAUDE_AGENT_SDK_VERSION``), never read from the environment:
    the Claude Agent SDK exports this variable into every CLI process it
    starts, so the value seen here may be inherited from an SDK-hosted shell
    rather than set by the operator. It never influences provenance
    verification and startup continues unchanged.
    """

    if "CLAUDE_AGENT_SDK_VERSION" in values:
        logger.warning(
            "CLAUDE_AGENT_SDK_VERSION=%s is ignored; the expected SDK version "
            "is defined by the release",
            values.get("CLAUDE_AGENT_SDK_VERSION", ""),
        )


def _warn_when_usd_backstop_is_tighter(config: RuntimeConfig) -> None:
    """Warn when the USD backstop is tighter than the token budget.

    The token budget priced at the CLI default uncached input rate
    ($5/MTok) must not exceed the USD backstop, or the backstop trips
    before the token budget is reached.
    """

    floor_usd = config.max_budget_tokens * 5 / 1_000_000
    if config.max_budget_usd < floor_usd:
        logger.warning(
            "MAX_BUDGET_USD=%d is below the $5/MTok cost of MAX_BUDGET_TOKENS=%d "
            "(about $%.0f); the USD backstop may trip before the token budget "
            "is reached",
            config.max_budget_usd,
            config.max_budget_tokens,
            floor_usd,
        )


def _warn_when_context_window_exceeds_reserve(config: RuntimeConfig) -> None:
    """Warn when the configured window leaves no handoff reserve.

    The effective soft threshold keeps ``HANDOFF_RESERVE_TURNS`` turns after
    the crossing turn at the main thread's latest context size. A configured
    window at or above ``MAX_BUDGET_TOKENS / (reserve_turns + 1)`` makes the
    reserve rule fire immediately once the context reaches the window, so a
    larger window also needs a larger token budget (or fewer reserve turns).
    """

    window = config.claude_code_max_context_tokens
    if window is None:
        return
    if (config.handoff_reserve_turns + 1) * window >= config.max_budget_tokens:
        logger.warning(
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d leaves no handoff reserve with "
            "MAX_BUDGET_TOKENS=%d and HANDOFF_RESERVE_TURNS=%d; the soft "
            "threshold will fire as soon as the context reaches the window",
            window,
            config.max_budget_tokens,
            config.handoff_reserve_turns,
        )


def _warn_when_context_window_above_documented(config: RuntimeConfig) -> None:
    """Warn when the configured window exceeds Meta's documented window.

    Live checks accepted ~1,037,161 tokens and rejected ~1,052,279 for the
    pinned model, consistent with 1,048,576; anything above that fails with
    a generic 400, not a context-length error.
    """

    window = config.claude_code_max_context_tokens
    if window is None:
        return
    if window > META_DOCUMENTED_CONTEXT_WINDOW_TOKENS:
        logger.warning(
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d is above Meta's documented "
            "window %d; requests past the documented window fail",
            window,
            META_DOCUMENTED_CONTEXT_WINDOW_TOKENS,
        )


def _required(values: Mapping[str, str], name: str) -> str:
    value = values.get(name, "")
    if not value.strip():
        raise ConfigurationError(f"{name} must be set")
    return value


def _non_empty(values: Mapping[str, str], name: str, default: str) -> str:
    value = values.get(name, default)
    if not value.strip():
        raise ConfigurationError(f"{name} must not be empty")
    return value


def _path(value: str, name: str) -> Path:
    if not value.strip():
        raise ConfigurationError(f"{name} must not be empty")
    return Path(value).expanduser()


def _positive_integer(values: Mapping[str, str], name: str, default: int) -> int:
    value = values.get(name, str(default))
    try:
        number = int(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a positive integer") from error
    if number <= 0:
        raise ConfigurationError(f"{name} must be a positive integer")
    return number


def _optional_positive_integer(values: Mapping[str, str], name: str) -> int | None:
    """An optional positive integer operator setting (``None`` when unset).

    Blank or missing means the CLI default applies; anything else must be a
    positive integer.
    """

    if name not in values:
        return None
    raw = values[name]
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        number = int(str(raw).strip())
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a positive integer") from error
    if number <= 0:
        raise ConfigurationError(f"{name} must be a positive integer")
    return number


def _non_negative_integer(values: Mapping[str, str], name: str, default: int) -> int:
    value = values.get(name, str(default))
    try:
        number = int(str(value).strip())
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a non-negative integer") from error
    if number < 0:
        raise ConfigurationError(f"{name} must be a non-negative integer")
    return number


def _fraction(values: Mapping[str, str], name: str, default: float) -> float:
    value = values.get(name, str(default))
    try:
        number = float(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number between 0 and 1") from error
    if not 0.0 <= number < 1.0:
        raise ConfigurationError(f"{name} must be a number between 0 and 1")
    return number


def _reserve_turns(values: Mapping[str, str], name: str, default: int) -> int:
    value = values.get(name, str(default))
    try:
        number = int(value)
    except ValueError as error:
        raise ConfigurationError(
            f"{name} must be an integer between 1 and {_MAX_HANDOFF_RESERVE_TURNS}"
        ) from error
    if not 1 <= number <= _MAX_HANDOFF_RESERVE_TURNS:
        raise ConfigurationError(
            f"{name} must be an integer between 1 and {_MAX_HANDOFF_RESERVE_TURNS}"
        )
    return number


def _boolean(values: Mapping[str, str], name: str, default: bool) -> bool:
    value = values.get(name, str(default).lower()).lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise ConfigurationError(f"{name} must be true or false")


def _auto_merge_mode(values: Mapping[str, str]) -> str:
    value = values.get("PR_AUTO_MERGE", "false").strip().lower()
    if value not in {"false", "true", "label"}:
        raise ConfigurationError("PR_AUTO_MERGE must be false, true, or label")
    return value


def _merge_method(values: Mapping[str, str]) -> str:
    value = values.get("PR_MERGE_METHOD", "merge").strip().lower()
    if value not in _MERGE_METHODS:
        raise ConfigurationError("PR_MERGE_METHOD must be merge, squash, or rebase")
    return value


def _worker_id(values: Mapping[str, str]) -> str:
    """The optional per-Worker id for a shared-login pool (``WORKER_ID``).

    Empty (unset or blank) means this worker claims by login alone, exactly
    as before. A set value must use ``[a-z0-9-]`` and fit in 32 characters
    so the ``claimed-by:<worker-id>`` marker label stays within the 50
    character label limit; anything else fails at startup.
    """

    raw = values.get("WORKER_ID", "")
    worker_id = raw.strip()
    if not worker_id:
        return ""
    if len(worker_id) > _MAX_WORKER_ID_LENGTH or not _WORKER_ID.fullmatch(worker_id):
        raise ConfigurationError(
            "WORKER_ID must use [a-z0-9-], at most 32 characters"
        )
    return worker_id


def _handoff_comment_mode(values: Mapping[str, str]) -> str:
    value = values.get("HANDOFF_COMMENT_MODE", _DEFAULT_HANDOFF_COMMENT_MODE).strip().lower()
    if value not in _HANDOFF_COMMENT_MODES:
        raise ConfigurationError("HANDOFF_COMMENT_MODE must be link or verbose")
    return value


def _review_severities(values: Mapping[str, str]) -> frozenset[str]:
    value = values.get("REVIEW_BLOCKING_SEVERITIES", "must-fix")
    if not value:
        return frozenset()
    severity_names = [part.strip() for part in value.split(",")]
    if not all(severity_names):
        raise ConfigurationError(
            "REVIEW_BLOCKING_SEVERITIES must be empty or a comma-separated severity list"
        )
    severities = frozenset(severity_names)
    invalid = severities - {"must-fix", "suggestion"}
    if invalid:
        raise ConfigurationError("REVIEW_BLOCKING_SEVERITIES contains an unknown severity")
    return severities


def _commands(profile: dict[object, object], name: str) -> tuple[str, ...]:
    value = profile.get(name)
    if isinstance(value, str) and value.strip():
        return (value,)
    if isinstance(value, list) and value and all(
        isinstance(command, str) and command.strip() for command in value
    ):
        return tuple(value)
    raise ProfileError(f"Repository profile {name} must be a command or non-empty command list")


def _profile_string(profile: dict[object, object], name: str, default: str) -> str:
    value = profile.get(name, default)
    if not isinstance(value, str) or not value.strip():
        raise ProfileError(f"Repository profile {name} must be a non-empty string")
    return value


def _profile_duration(profile: dict[object, object], name: str, default: int) -> int:
    value = profile.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ProfileError(f"Repository profile {name} must be a positive integer")
    return value


def _profile_environment(profile: dict[object, object]) -> dict[str, str]:
    value = profile.get("env", {})
    if not isinstance(value, dict) or not all(
        isinstance(name, str) and isinstance(item, str) for name, item in value.items()
    ):
        raise ProfileError("Repository profile env must map strings to strings")
    return dict(value)


def _profile_model_instructions(profile: dict[object, object]) -> str:
    """Read the optional free-form repository guidance for the model."""

    if "model_instructions" not in profile:
        return ""
    value = profile.get("model_instructions")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ProfileError("Repository profile model_instructions must be a string")
    return value


def _profile_baseline_tolerance(profile: dict[object, object]) -> bool:
    """Read the optional red-baseline tolerance for fix-the-baseline work.

    ``baseline: tolerate`` lets a fresh attempt start on a red baseline so
    an issue whose whole purpose is to turn ``base_branch`` green again can
    be automated. The default (absent ``baseline``) is ``require``: a red
    baseline stops a fresh attempt before model dispatch. Any other value
    is rejected.
    """

    if "baseline" not in profile:
        return False
    value = profile.get("baseline")
    if not isinstance(value, str):
        raise ProfileError("Repository profile baseline must be require or tolerate")
    normalized = value.strip().lower()
    if normalized == "require":
        return False
    if normalized == "tolerate":
        return True
    raise ProfileError("Repository profile baseline must be require or tolerate")
