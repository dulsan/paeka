"""
backend/agent/tool_healing.py
==============================
Bounded, LLM-driven tool-call healing for the deep-agent graph.

Philosophy
----------
When a tool call fails, the failure is turned into a structured ToolMessage
(tool name, args, exception type/message, a traceback tail) and handed
straight back to the model on its *next* turn -- the model decides how to
recover (fix its arguments, pick a different tool, or give up), rather than
this middleware blindly re-invoking the same call.

This is a deliberate contrast with langchain.agents.middleware's built-in
ToolRetryMiddleware, which retries the *same* arguments several times with
backoff before ever showing the model anything -- the right shape for a
transient network blip, but the wrong shape for "the model passed a bad
argument": retrying identical bad arguments just fails identically. Here,
each model-issued tool call gets exactly one execution attempt; "attempts"
means "how many times the model itself has retried this tool in a row".

To keep a stuck model from looping on a broken tool forever, failures are
counted by scanning the trailing run of same-tool ToolMessages with
status="error" already sitting in the conversation history -- no separate
counter/state schema needed, since LangGraph already persists that message
list across turns via the checkpointer. Once that count reaches
max_attempts, further calls to that tool are short-circuited (not executed
again) with a terminal message telling the model to stop retrying it this
turn.

Wiring
------
LangChain's ToolCallRequest / wrap_tool_call middleware hook only sees a
tool call as "failed" when the tool callable *raises*. Several tools in
this codebase (backend/mcp/client.py::call_tool) intentionally swallow
their own exceptions into "[MCP ERROR] ..." return strings instead of
raising, precisely so a plain ReAct loop can surface the error as a normal
tool result. That convention now needs one adapter for this middleware to
be able to see the failure at all: pass every such string through
raise_on_mcp_error() before returning it from a tool callable (see
backend/agent/deep_orchestrator.py's _make_mcp_tools() for the pattern) --
it's a no-op on success and raises ToolExecutionError on the sentinel.

    from backend.agent.tool_healing import ToolHealingMiddleware, raise_on_mcp_error

    async def my_tool(query: str) -> str:
        result = await call_tool("my_tool", {"query": query}, ...)
        return raise_on_mcp_error("my_tool", {"query": query}, result)

    agent = create_deep_agent(
        ...,
        middleware=[ToolHealingMiddleware(max_attempts=3), ...],
    )
"""

from __future__ import annotations

import traceback
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from backend.shared.logging import get_logger

logger = get_logger(__name__)

# Truncation budgets for the traceback tail included in the note handed
# back to the model -- enough to show where/why it failed without
# flooding context with the full frame stack on deeply nested failures.
_TRACEBACK_TAIL_LINES = 12
_TRACEBACK_TAIL_CHARS = 1500


class ToolExecutionError(RuntimeError):
    """
    Raised by a tool callable to signal a healable failure.

    Carries the tool name and call arguments alongside the underlying
    cause so ToolHealingMiddleware can build a structured note for the
    model without having to re-derive context from a bare exception
    message.
    """

    def __init__(
        self,
        tool_name: str,
        call_args: dict[str, Any],
        message: str,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        # Named call_args, not args -- BaseException already owns `.args`
        # (the tuple of constructor positional arguments); shadowing it
        # with our own dict silently breaks anything relying on the
        # standard exception `.args` tuple (e.g. str(exc) formatting,
        # pickling, some traceback tooling).
        self.call_args = call_args
        self.cause = cause


def raise_on_error_prefix(tool_name: str, args: dict[str, Any], result: str, prefix: str) -> str:
    """
    Convert a "<PREFIX> ..." sentinel string into a raised
    ToolExecutionError. Generalized form of raise_on_mcp_error() -- some
    integrations (e.g. backend/mcp/obsidian_client.py) use their own
    distinct error prefix rather than call_tool()'s "[MCP ERROR]", so
    they can't share that exact string check but still want the same
    raise-instead-of-return-string adapter behaviour.
    """
    if isinstance(result, str) and result.startswith(prefix):
        raise ToolExecutionError(tool_name, args, result)
    return result


def raise_on_mcp_error(tool_name: str, args: dict[str, Any], result: str) -> str:
    """
    Convert backend.mcp.client.call_tool()'s "[MCP ERROR] ..." sentinel
    strings into a raised ToolExecutionError.

    call_tool() catches its own exceptions and returns an error string so
    a plain ReAct tool_node can surface it as a normal ToolMessage -- but
    that means no exception ever reaches ToolHealingMiddleware's
    wrap_tool_call, which only intercepts raises. Route every call_tool()
    result through this before returning it from a deep-agent tool
    callable. Returns the result unchanged on success (no-op).
    """
    return raise_on_error_prefix(tool_name, args, result, "[MCP ERROR]")


def _format_traceback_tail(exc: BaseException) -> str:
    """
    Last few lines of the traceback -- enough for the model to see the
    proximate cause without drowning its context in the full frame stack.
    """
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(lines[-_TRACEBACK_TAIL_LINES:])
    if len(tail) > _TRACEBACK_TAIL_CHARS:
        tail = "...\n" + tail[-_TRACEBACK_TAIL_CHARS:]
    return tail.rstrip()


def _consecutive_failures(messages: list[Any], tool_name: str) -> int:
    """
    Count the trailing run of status="error" ToolMessages for tool_name.

    Scans backward from the most recent message. A successful call to
    this tool resets the streak (stops the scan); messages belonging to
    *other* tools are simply not counted (not a reset) since they don't
    bear on whether this tool is stuck failing.
    """
    matching = [
        m for m in messages
        if isinstance(m, ToolMessage) and getattr(m, "name", None) == tool_name
    ]
    count = 0
    for m in reversed(matching):
        if getattr(m, "status", None) == "error":
            count += 1
        else:
            break
    return count


def _budget_exhausted_message(tool_name: str, max_attempts: int) -> str:
    return (
        f"Tool '{tool_name}' has now failed {max_attempts} time(s) in a row and its "
        "retry budget for this turn is exhausted. Do not call it again with the same "
        "or a similar approach -- either try something materially different, use a "
        "different tool, or explain the failure to the user."
    )


def _format_failure_note(
    tool_name: str,
    args: dict[str, Any],
    exc: BaseException,
    attempt: int,
    max_attempts: int,
) -> str:
    remaining = max_attempts - attempt
    tail = _format_traceback_tail(exc)
    header = (
        f"Tool '{tool_name}' failed on attempt {attempt}/{max_attempts} "
        f"with {type(exc).__name__}: {exc}"
    )
    if remaining > 0:
        guidance = (
            f"You have {remaining} attempt(s) left for this tool this turn -- "
            "inspect the traceback below, correct your arguments (or reconsider "
            "your approach entirely), and try again."
        )
    else:
        guidance = (
            "This was your final attempt for this tool this turn -- do not retry "
            "it again; use a different approach or inform the user of the failure."
        )
    return f"{header}\n\nArgs: {args}\n\nTraceback (most recent call last):\n{tail}\n\n{guidance}"


class ToolHealingMiddleware(AgentMiddleware):
    """
    Hands tool failures back to the model with a structured, traceback-
    bearing note instead of raising -- capped at ``max_attempts``
    consecutive failures per tool name before the model is told to stop
    retrying it.

    Unlike ``ToolRetryMiddleware``, this never re-invokes the tool itself:
    exactly one execution attempt per model-issued tool call. The cap
    applies across the model's own retries within a run (tracked via the
    message history), not within a single call.
    """

    def __init__(self, max_attempts: int = 3, tools: list[str] | None = None) -> None:
        super().__init__()
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self._tool_filter = set(tools) if tools is not None else None

    def _applies(self, tool_name: str) -> bool:
        return self._tool_filter is None or tool_name in self._tool_filter

    @staticmethod
    def _get_messages(state: Any) -> list[Any]:
        if isinstance(state, dict):
            return state.get("messages", []) or []
        return getattr(state, "messages", []) or []

    def _tool_name_of(self, request: ToolCallRequest) -> str:
        return request.tool.name if request.tool else request.tool_call["name"]

    # ------------------------------------------------------------------
    # Sync path
    # ------------------------------------------------------------------

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        tool_name = self._tool_name_of(request)
        if not self._applies(tool_name):
            return handler(request)

        tool_call_id = request.tool_call["id"]
        args = request.tool_call.get("args", {})
        prior_failures = self._consecutive_failures_for(request, tool_name)

        if prior_failures >= self.max_attempts:
            logger.warning(
                "tool_healing.budget_exhausted", tool=tool_name, attempts=prior_failures
            )
            return ToolMessage(
                content=_budget_exhausted_message(tool_name, self.max_attempts),
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        attempt = prior_failures + 1
        try:
            result = handler(request)
        except Exception as exc:  # noqa: BLE001 -- deliberately broad, see module docstring
            return self._handle_failure(tool_name, tool_call_id, args, exc, attempt)

        logger.debug("tool_healing.call_succeeded", tool=tool_name, attempt=attempt)
        return result

    # ------------------------------------------------------------------
    # Async path
    # ------------------------------------------------------------------

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        tool_name = self._tool_name_of(request)
        if not self._applies(tool_name):
            return await handler(request)

        tool_call_id = request.tool_call["id"]
        args = request.tool_call.get("args", {})
        prior_failures = self._consecutive_failures_for(request, tool_name)

        if prior_failures >= self.max_attempts:
            logger.warning(
                "tool_healing.budget_exhausted", tool=tool_name, attempts=prior_failures
            )
            return ToolMessage(
                content=_budget_exhausted_message(tool_name, self.max_attempts),
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        attempt = prior_failures + 1
        try:
            result = await handler(request)
        except Exception as exc:  # noqa: BLE001 -- deliberately broad, see module docstring
            return self._handle_failure(tool_name, tool_call_id, args, exc, attempt)

        logger.debug("tool_healing.call_succeeded", tool=tool_name, attempt=attempt)
        return result

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _consecutive_failures_for(self, request: ToolCallRequest, tool_name: str) -> int:
        return _consecutive_failures(self._get_messages(request.state), tool_name)

    def _handle_failure(
        self,
        tool_name: str,
        tool_call_id: str | None,
        args: dict[str, Any],
        exc: Exception,
        attempt: int,
    ) -> ToolMessage:
        note = _format_failure_note(tool_name, args, exc, attempt, self.max_attempts)
        logger.error(
            "tool_healing.call_failed",
            tool=tool_name,
            attempt=attempt,
            max_attempts=self.max_attempts,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return ToolMessage(content=note, tool_call_id=tool_call_id, name=tool_name, status="error")
