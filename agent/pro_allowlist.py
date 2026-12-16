"""E2 Pro-tier allowlist (cost-routing phase 2, fused decision).

Pro-tier models are reserved for a short named allowlist of task classes
(``architecture-debugging``, ``business-legal``); the decision is made BEFORE
generation at the auxiliary-fork routing seam, not by a classifier — task
classes are recorded facts on the fork. Every allowed Pro call and every
downgrade logs one reason line.

Enforcement entry point for forks: :func:`maybe_apply_pro_allowlist` (fail-open).
The pure pair :func:`pro_class` / :func:`pro_allowed_for_task` and
:func:`enforce_pro_allowlist` are the decision core; the table below is the
single source of truth for both classification and the flash-tier replacement.

Main-session Pro stays a menu/user decision this round; ``routed`` runtimes
(a deliberate user model choice) always pass through unchanged.
"""
import logging

logger = logging.getLogger("agent.pro_allowlist")

# (provider_or_None, model_pattern_lower, replacement_provider, replacement_model).
# Patterns are CASE/SPACE-insensitive substrings of the model id. provider None/""
# means ANY provider for that pattern; a specific-provider entry wins over the
# provider-agnostic fallback when both match.
_PRO_TABLE: list[tuple[str | None, str, str, str]] = [
    ("opencode-go", "deepseek-v4-pro", "opencode-go", "deepseek-v4.1-flash"),
    ("deepinfra", "deepseek-v4-pro", "deepinfra", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    ("anthropic", "claude-opus", "anthropic", "claude-sonnet-5"),
    (None, "deepseek-v4-pro", "opencode-go", "deepseek-v4.1-flash"),
]

# The named task classes Pro is reserved for. Everything else (including
# background_review) downgrades to the flash-tier equivalent.
ALLOWLISTED_TASKS = frozenset({"architecture-debugging", "business-legal"})


def _find_replacement(provider: str | None, model: str | None) -> tuple[str, str] | None:
    """Match ``(provider, model)`` against _PRO_TABLE; the hit's replacement, or None.

    A specific-provider entry must equal the (normalized) provider; the first
    matching provider-agnostic entry is the fallback when no specific one does.
    """
    model_key = str(model or "").strip().casefold()
    if not model_key:
        return None
    provider_key = str(provider or "").strip().casefold()
    provider_agnostic: tuple[str, str] | None = None
    for entry_provider, pattern, replacement_provider, replacement_model in _PRO_TABLE:
        if pattern not in model_key:
            continue
        if not entry_provider:
            if provider_agnostic is None:
                provider_agnostic = (replacement_provider, replacement_model)
        elif entry_provider == provider_key:
            return replacement_provider, replacement_model
    return provider_agnostic


def pro_class(provider: str | None, model: str | None) -> bool:
    """True iff (provider, model) hits a Pro-tier pattern in _PRO_TABLE."""
    return _find_replacement(provider, model) is not None


def pro_allowed_for_task(task: str | None, provider: str | None, model: str | None) -> bool:
    """Whether this Pro call may proceed: non-Pro always passes; Pro only for the named classes."""
    if not pro_class(provider, model):
        return True
    task_key = str(task or "").strip().casefold()
    return task_key in ALLOWLISTED_TASKS


def enforce_pro_allowlist(
    runtime: dict, task: str | None,
) -> tuple[dict, bool, str | None]:
    """The fused decision for a fork runtime dict.

    Returns ``(runtime, downgraded, reason)``. Non-Pro and invalid input pass
    through untouched (reason None); a deliberately ``routed`` runtime is
    respected with the decision logged; an allowlisted task keeps Pro with the
    reason logged; anything else is downgraded to the flash-tier replacement,
    resetting credentials only when the replacement provider differs.
    """
    if not isinstance(runtime, dict) or not runtime or not runtime.get("model"):
        return runtime, False, None
    provider = runtime.get("provider")
    model = runtime.get("model")
    if not pro_class(provider, model):
        return runtime, False, None
    if runtime.get("routed"):
        reason = (
            f"pro_allowlist: routed fork keeps the deliberate user routing "
            f"(provider={provider} model={model}); not downgraded"
        )
        return runtime, False, reason
    task_key = str(task or "").strip().casefold()
    if task_key in ALLOWLISTED_TASKS:
        reason = f"pro_allowlist: task '{task_key}' is allowlisted; Pro kept"
        return runtime, False, reason
    replacement = _find_replacement(provider, model)
    if replacement is None:
        return runtime, False, None
    replacement_provider, replacement_model = replacement
    downgraded = dict(runtime)
    downgraded["model"] = replacement_model
    downgraded["provider"] = replacement_provider
    if str(replacement_provider or "").strip().casefold() != str(provider or "").strip().casefold():
        downgraded["api_key"] = ""
        downgraded["base_url"] = ""
    reason = (
        f"pro_allowlist: task '{task_key}' not allowlisted; downgraded "
        f"Pro model '{model}' -> '{replacement_model}'"
    )
    return downgraded, True, reason


def maybe_apply_pro_allowlist(runtime: dict, task: str | None, agent=None) -> dict:
    """Fail-open wrapper for fork call sites: never raises, never blocks a turn.

    ``agent`` is accepted for a future seam and ignored — the decision reads
    only the runtime dict and the task.
    """
    if not isinstance(runtime, dict) or not runtime:
        return runtime
    try:
        new_runtime, downgraded, reason = enforce_pro_allowlist(runtime, task)
        if downgraded or reason:
            log_pro_decision(task, runtime, downgraded, reason)
        return new_runtime
    except Exception:
        logger.debug("pro_allowlist: enforcement failed; passing runtime through", exc_info=True)
        return runtime


def log_pro_decision(task: str | None, runtime: dict, downgraded: bool, reason: str | None) -> None:
    """One INFO reason line per Pro decision; never raises."""
    try:
        model = runtime.get("model") if isinstance(runtime, dict) else None
        decision = "downgraded" if downgraded else "allowed"
        logger.info(
            "pro_allowlist: task=%s model=%s decision=%s reason=%s",
            task, model, decision, reason,
        )
    except Exception:
        logger.debug("pro_allowlist: failed to format the decision log line", exc_info=True)
