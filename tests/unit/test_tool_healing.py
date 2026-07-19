"""
tests/unit/test_tool_healing.py
================================
Unit tests for backend.agent.tool_healing: consecutive-failure counting
from message history, the raise_on_mcp_error() adapter, and
ToolHealingMiddleware's bounded hand-back-to-the-model behaviour (never
retries the same call itself; short-circuits once the model has retried
too many times).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from backend.agent.tool_healing import (
    ToolExecutionError,
    ToolHealingMiddleware,
    _consecutive_failures,
    raise_on_mcp_error,
)


# ---------------------------------------------------------------------------
# raise_on_mcp_error
# ---------------------------------------------------------------------------

def test_raise_on_mcp_error_passes_through_success():
    assert raise_on_mcp_error("web_search", {"query": "x"}, "some result") == "some result"


def test_raise_on_mcp_error_raises_on_sentinel():
    with pytest.raises(ToolExecutionError) as excinfo:
        raise_on_mcp_error("web_search", {"query": "x"}, "[MCP ERROR] web_search: boom")
    assert excinfo.value.tool_name == "web_search"
    assert excinfo.value.call_args == {"query": "x"}
    assert "boom" in str(excinfo.value)


def test_raise_on_mcp_error_ignores_non_string_results():
    # Defensive: a non-str result (shouldn't happen in practice) is not
    # mistaken for an error sentinel.
    assert raise_on_mcp_error("t", {}, 42) == 42  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _consecutive_failures
# ---------------------------------------------------------------------------

def _err(name: str, call_id: str = "c1") -> ToolMessage:
    return ToolMessage(content="boom", name=name, tool_call_id=call_id, status="error")


def _ok(name: str, call_id: str = "c1") -> ToolMessage:
    return ToolMessage(content="fine", name=name, tool_call_id=call_id, status="success")


def test_consecutive_failures_empty_history():
    assert _consecutive_failures([], "web_search") == 0


def test_consecutive_failures_counts_trailing_run():
    messages = [_err("web_search"), _err("web_search"), _err("web_search")]
    assert _consecutive_failures(messages, "web_search") == 3


def test_consecutive_failures_resets_on_success():
    messages = [_err("web_search"), _ok("web_search"), _err("web_search")]
    assert _consecutive_failures(messages, "web_search") == 1


def test_consecutive_failures_ignores_other_tools():
    messages = [_err("web_search"), _err("web_search"), _err("graph_search")]
    assert _consecutive_failures(messages, "web_search") == 2
    assert _consecutive_failures(messages, "graph_search") == 1


def test_consecutive_failures_ignores_non_tool_messages():
    messages = [_err("web_search"), AIMessage(content="thinking..."), _err("web_search")]
    assert _consecutive_failures(messages, "web_search") == 2


# ---------------------------------------------------------------------------
# ToolHealingMiddleware
# ---------------------------------------------------------------------------

@dataclass
class _FakeTool:
    name: str


@dataclass
class _FakeRequest:
    tool_call: dict
    state: dict
    tool: Any = None
    runtime: Any = None


async def _raising_handler(request):
    raise ValueError("simulated tool crash")


async def _ok_handler(request):
    return ToolMessage(content="ok", tool_call_id=request.tool_call["id"], name=request.tool_call["name"])


async def test_awrap_tool_call_success_passes_through():
    mw = ToolHealingMiddleware(max_attempts=3)
    request = _FakeRequest(tool_call={"name": "web_search", "args": {"query": "x"}, "id": "1"}, state={"messages": []})

    result = await mw.awrap_tool_call(request, _ok_handler)

    assert isinstance(result, ToolMessage)
    assert result.content == "ok"
    assert result.status == "success"


async def test_awrap_tool_call_failure_returns_structured_note_not_raise():
    mw = ToolHealingMiddleware(max_attempts=3)
    request = _FakeRequest(
        tool_call={"name": "web_search", "args": {"query": "x"}, "id": "1"},
        state={"messages": []},
    )

    result = await mw.awrap_tool_call(request, _raising_handler)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "attempt 1/3" in result.content
    assert "ValueError" in result.content
    assert "simulated tool crash" in result.content
    assert "2 attempt(s) left" in result.content


async def test_awrap_tool_call_never_retries_same_call_itself():
    """The handler is invoked exactly once per wrap -- healing hands the
    failure to the model rather than looping internally."""
    calls = 0

    async def _counting_handler(request):
        nonlocal calls
        calls += 1
        raise RuntimeError("nope")

    mw = ToolHealingMiddleware(max_attempts=3)
    request = _FakeRequest(tool_call={"name": "web_search", "args": {}, "id": "1"}, state={"messages": []})

    await mw.awrap_tool_call(request, _counting_handler)

    assert calls == 1


async def test_awrap_tool_call_short_circuits_after_budget_exhausted():
    mw = ToolHealingMiddleware(max_attempts=2)
    # Two prior consecutive failures already in history -- budget is spent.
    state = {"messages": [_err("web_search"), _err("web_search")]}
    request = _FakeRequest(tool_call={"name": "web_search", "args": {"query": "x"}, "id": "3"}, state=state)

    calls = 0

    async def _should_not_be_called(request):
        nonlocal calls
        calls += 1
        return ToolMessage(content="should not happen", tool_call_id="3", name="web_search")

    result = await mw.awrap_tool_call(request, _should_not_be_called)

    assert calls == 0, "handler must not execute once the retry budget is exhausted"
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "exhausted" in result.content
    assert "web_search" in result.content


async def test_awrap_tool_call_last_attempt_message_says_final():
    mw = ToolHealingMiddleware(max_attempts=2)
    state = {"messages": [_err("web_search")]}  # 1 prior failure, this is attempt 2/2
    request = _FakeRequest(tool_call={"name": "web_search", "args": {}, "id": "2"}, state=state)

    result = await mw.awrap_tool_call(request, _raising_handler)

    assert "final attempt" in result.content
    assert "2/2" in result.content


async def test_tool_filter_excludes_other_tools():
    mw = ToolHealingMiddleware(max_attempts=1, tools=["qdrant_ingest"])
    request = _FakeRequest(tool_call={"name": "web_search", "args": {}, "id": "1"}, state={"messages": []})

    # web_search is outside the filter -- exception must propagate untouched.
    with pytest.raises(ValueError, match="simulated tool crash"):
        await mw.awrap_tool_call(request, _raising_handler)


async def test_tool_filter_includes_listed_tool():
    mw = ToolHealingMiddleware(max_attempts=3, tools=["web_search"])
    request = _FakeRequest(tool_call={"name": "web_search", "args": {}, "id": "1"}, state={"messages": []})

    result = await mw.awrap_tool_call(request, _raising_handler)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        ToolHealingMiddleware(max_attempts=0)


def test_sync_wrap_tool_call_mirrors_async_behaviour():
    mw = ToolHealingMiddleware(max_attempts=2)
    request = _FakeRequest(tool_call={"name": "web_search", "args": {}, "id": "1"}, state={"messages": []})

    def _sync_raiser(request):
        raise ValueError("sync crash")

    result = mw.wrap_tool_call(request, _sync_raiser)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "sync crash" in result.content
