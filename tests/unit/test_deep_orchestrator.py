"""
tests/unit/test_deep_orchestrator.py
=====================================
Unit tests for backend.agent.deep_orchestrator:

- The three MCP tool wrappers (web_search/graph_search/qdrant_ingest)
  raise ToolExecutionError on an "[MCP ERROR]" result and return normally
  otherwise -- this is the adapter ToolHealingMiddleware depends on to see
  failures at all (see test_tool_healing.py for the middleware itself).
- _build_middleware()'s graceful degradation when langchain-quickjs isn't
  importable, and its no-op-on-empty-subagents shortcut.

These tests stub out backend.mcp.client.call_tool and
backend.tools.schemas.tools_in_groups rather than hitting a real MCP
server -- they're testing the wrapper/adapter logic, not the MCP
transport (that's covered by backend/mcp's own tests).
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import AsyncMock, patch

import pytest

from backend.agent.deep_orchestrator import _build_middleware, _make_mcp_tools, _make_wiki_tool
from backend.agent.tool_healing import ToolExecutionError, ToolHealingMiddleware


# ---------------------------------------------------------------------------
# _make_mcp_tools wrapper behaviour
# ---------------------------------------------------------------------------

def _build_tools(call_tool_result):
    """
    Build the three tool wrappers with both call_tool() and
    tools_in_groups() patched *before* construction.

    _make_mcp_tools() does `from backend.mcp.client import call_tool`
    inside its own function body (not at module level), so the returned
    closures bind whatever call_tool is at construction time. Patching
    backend.mcp.client.call_tool *after* the tools already exist has no
    effect on them -- the patch must be active while _make_mcp_tools()
    itself runs.
    """
    with (
        patch("backend.mcp.client.call_tool", new=AsyncMock(return_value=call_tool_result)),
        patch("backend.tools.schemas.tools_in_groups", return_value={"web_search", "graph_search", "qdrant_ingest"}),
    ):
        tools = _make_mcp_tools(mcp_url="http://localhost:9999")
    return {t.__name__: t for t in tools}


async def test_web_search_returns_result_on_success():
    tools = _build_tools("3 results found")
    result = await tools["web_search"](query="transformers", num_results=3)
    assert result == "3 results found"


async def test_web_search_raises_tool_execution_error_on_mcp_failure():
    tools = _build_tools("[MCP ERROR] web_search: timeout")
    with pytest.raises(ToolExecutionError) as excinfo:
        await tools["web_search"](query="transformers")
    assert excinfo.value.tool_name == "web_search"
    assert excinfo.value.call_args == {"query": "transformers", "num_results": 3}


async def test_graph_search_raises_tool_execution_error_on_mcp_failure():
    tools = _build_tools("[MCP ERROR] graph_search: not found")
    with pytest.raises(ToolExecutionError) as excinfo:
        await tools["graph_search"](entity="BERT", max_hops=2)
    assert excinfo.value.tool_name == "graph_search"


async def test_qdrant_ingest_raises_tool_execution_error_on_mcp_failure():
    tools = _build_tools("[MCP ERROR] qdrant_ingest: connection refused")
    with pytest.raises(ToolExecutionError) as excinfo:
        await tools["qdrant_ingest"](content="some text")
    assert excinfo.value.tool_name == "qdrant_ingest"


async def test_qdrant_ingest_returns_result_on_success():
    tools = _build_tools("ingested chunk abc123")
    result = await tools["qdrant_ingest"](content="some text", metadata='{"source": "chat"}')
    assert result == "ingested chunk abc123"


# ---------------------------------------------------------------------------
# _build_middleware
# ---------------------------------------------------------------------------

def _fake_llm_settings(**overrides):
    from types import SimpleNamespace
    defaults = dict(context_window=8192, max_tokens=4096)
    defaults.update(overrides)
    return SimpleNamespace(llm=SimpleNamespace(**defaults))


def test_build_middleware_always_includes_tool_healing():
    middleware = _build_middleware(subagents=[], settings=_fake_llm_settings(), model="ollama:test-model")
    assert any(isinstance(m, ToolHealingMiddleware) for m in middleware)


def test_build_middleware_always_includes_todo_list():
    from langchain.agents.middleware import TodoListMiddleware
    middleware = _build_middleware(subagents=[], settings=_fake_llm_settings(), model="ollama:test-model")
    assert any(isinstance(m, TodoListMiddleware) for m in middleware)


def test_build_middleware_always_includes_summarization():
    from deepagents.middleware.summarization import SummarizationMiddleware
    middleware = _build_middleware(subagents=[], settings=_fake_llm_settings(), model="ollama:test-model")
    assert any(isinstance(m, SummarizationMiddleware) for m in middleware)


def test_build_middleware_skips_code_interpreter_when_no_subagents():
    # No subagents registered -- dynamic dispatch has nothing to fan out
    # to, so the middleware list should be the three base entries
    # (tool-healing, todos, summarization) regardless of whether
    # langchain-quickjs is installed.
    middleware = _build_middleware(subagents=[], settings=_fake_llm_settings(), model="ollama:test-model")
    assert len(middleware) == 3
    assert isinstance(middleware[0], ToolHealingMiddleware)


def test_build_middleware_degrades_gracefully_without_quickjs():
    """If langchain_quickjs isn't importable, DeepOrchestrator must not
    crash -- it should log and fall back to the three base entries."""
    fake_subagents = [{"name": "rag_researcher", "description": "d", "graph": object()}]

    # Simulate the import failing regardless of whether the real package
    # happens to be installed in this environment.
    with patch.dict(sys.modules, {"langchain_quickjs": None}):
        middleware = _build_middleware(subagents=fake_subagents, settings=_fake_llm_settings(), model="ollama:test-model")

    assert len(middleware) == 3
    assert isinstance(middleware[0], ToolHealingMiddleware)


def test_build_middleware_adds_code_interpreter_when_quickjs_available():
    fake_subagents = [{"name": "rag_researcher", "description": "d", "graph": object()}]

    fake_module = ModuleType("langchain_quickjs")

    class _FakeCodeInterpreterMiddleware:
        def __init__(self, *args, **kwargs):
            pass

    fake_module.CodeInterpreterMiddleware = _FakeCodeInterpreterMiddleware

    with patch.dict(sys.modules, {"langchain_quickjs": fake_module}):
        middleware = _build_middleware(subagents=fake_subagents, settings=_fake_llm_settings(), model="ollama:test-model")

    assert len(middleware) == 4
    assert isinstance(middleware[0], ToolHealingMiddleware)
    assert isinstance(middleware[-1], _FakeCodeInterpreterMiddleware)


def test_summarization_trigger_tokens_derives_from_context_window():
    from backend.agent.deep_orchestrator import _summarization_trigger_tokens
    # 8192 - 4096 - 512 safety margin = 3584
    assert _summarization_trigger_tokens(context_window=8192, max_tokens=4096) == 3584


def test_summarization_trigger_tokens_floors_at_512():
    from backend.agent.deep_orchestrator import _summarization_trigger_tokens
    # A tiny context window shouldn't produce a negative or zero trigger.
    assert _summarization_trigger_tokens(context_window=1000, max_tokens=4096) == 512


def test_build_summarization_middleware_constructs_without_error():
    from backend.agent.deep_orchestrator import _build_summarization_middleware
    from deepagents.middleware.summarization import SummarizationMiddleware

    mw = _build_summarization_middleware(_fake_llm_settings(context_window=8192, max_tokens=4096), "ollama:test-model")
    assert isinstance(mw, SummarizationMiddleware)


# ---------------------------------------------------------------------------
# _make_wiki_tool
# ---------------------------------------------------------------------------

async def test_wiki_search_returns_message_when_wiki_not_built(tmp_path):
    tool = _make_wiki_tool(wiki_dir=str(tmp_path / "does_not_exist"))
    result = await tool(query="transformers")
    assert "hasn't been built yet" in result


async def test_wiki_search_returns_message_for_empty_wiki_dir(tmp_path):
    # Directory exists but has no .md pages -- same "not built" message.
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))
    result = await tool(query="transformers")
    assert "hasn't been built yet" in result


async def test_wiki_search_rejects_empty_query(tmp_path):
    (tmp_path / "index.md").write_text("- [a.md] A -- about a\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("content", encoding="utf-8")
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))
    result = await tool(query="   ")
    assert "Empty query" in result


async def test_wiki_search_matches_via_index(tmp_path):
    (tmp_path / "index.md").write_text(
        "- [transformers.md] Transformers -- attention-based architectures\n"
        "- [rl.md] Reinforcement Learning -- reward-driven agents\n",
        encoding="utf-8",
    )
    (tmp_path / "transformers.md").write_text(
        "---\ntitle: Transformers\n---\nTransformers use self-attention.",
        encoding="utf-8",
    )
    (tmp_path / "rl.md").write_text("---\ntitle: RL\n---\nRL is about rewards.", encoding="utf-8")

    tool = _make_wiki_tool(wiki_dir=str(tmp_path))
    result = await tool(query="attention")

    assert "transformers.md" in result
    assert "self-attention" in result
    assert "rl.md" not in result


async def test_wiki_search_falls_back_to_filename_scan_without_index(tmp_path):
    (tmp_path / "reinforcement-learning.md").write_text(
        "---\ntitle: RL\n---\nPolicy gradients and value functions.", encoding="utf-8"
    )
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))

    result = await tool(query="reinforcement")

    assert "reinforcement-learning.md" in result
    assert "Policy gradients" in result


async def test_wiki_search_no_match_returns_clear_message(tmp_path):
    (tmp_path / "index.md").write_text("- [a.md] A -- about a\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("content about a", encoding="utf-8")
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))

    result = await tool(query="quantum-chromodynamics")

    assert "No wiki pages matched" in result


async def test_wiki_search_truncates_long_pages(tmp_path):
    (tmp_path / "index.md").write_text("- [big.md] Big -- a very long page\n", encoding="utf-8")
    (tmp_path / "big.md").write_text("x" * 10_000, encoding="utf-8")
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))

    result = await tool(query="long")

    assert "truncated" in result
    assert len(result) < 10_000


async def test_wiki_search_raises_tool_execution_error_on_read_failure(tmp_path):
    (tmp_path / "index.md").write_text("- [gone.md] Gone -- vanishes before read\n", encoding="utf-8")
    page = tmp_path / "gone.md"
    page.write_text("content", encoding="utf-8")
    tool = _make_wiki_tool(wiki_dir=str(tmp_path))

    with patch("pathlib.Path.read_text", side_effect=OSError("simulated disk error")):
        with pytest.raises(ToolExecutionError) as excinfo:
            await tool(query="gone")
    assert excinfo.value.tool_name == "wiki_search"


async def test_wiki_search_registered_as_hitl_gated_tool():
    from backend.agent.deep_orchestrator import _INTERRUPT_ON
    assert _INTERRUPT_ON.get("wiki_search") is True


# ---------------------------------------------------------------------------
# _make_obsidian_tools
# ---------------------------------------------------------------------------

def _fake_obsidian_settings(**overrides):
    from types import SimpleNamespace
    defaults = dict(
        mcp_url="http://127.0.0.1:27123/mcp/",
        api_key="test-key",
        verify_tls=True,
        tool_names={
            "search": "search",
            "read_note": "get_file_contents",
            "list_vault": "list_files_in_vault",
            "list_dir": "list_files_in_dir",
            "append_note": "append_content",
        },
    )
    defaults.update(overrides)
    return SimpleNamespace(obsidian=SimpleNamespace(**defaults))


async def test_obsidian_search_returns_result_on_success():
    from backend.agent.deep_orchestrator import _make_obsidian_tools
    settings = _fake_obsidian_settings()
    with patch("backend.mcp.obsidian_client.call_obsidian_tool", new=AsyncMock(return_value="3 notes found")):
        tools = {t.__name__: t for t in _make_obsidian_tools(settings)}
        result = await tools["obsidian_search"](query="transformers")
    assert result == "3 notes found"


async def test_obsidian_search_uses_configured_tool_name():
    from backend.agent.deep_orchestrator import _make_obsidian_tools
    settings = _fake_obsidian_settings(tool_names={"search": "vault_search_v2"})
    mock_call = AsyncMock(return_value="ok")
    with patch("backend.mcp.obsidian_client.call_obsidian_tool", new=mock_call):
        tools = {t.__name__: t for t in _make_obsidian_tools(settings)}
        await tools["obsidian_search"](query="x")

    called_tool_name = mock_call.call_args.args[0]
    assert called_tool_name == "vault_search_v2"


async def test_obsidian_read_note_raises_on_error():
    from backend.agent.deep_orchestrator import _make_obsidian_tools
    settings = _fake_obsidian_settings()
    with patch(
        "backend.mcp.obsidian_client.call_obsidian_tool",
        new=AsyncMock(return_value="[OBSIDIAN ERROR] get_file_contents: not found"),
    ):
        tools = {t.__name__: t for t in _make_obsidian_tools(settings)}
        with pytest.raises(ToolExecutionError) as excinfo:
            await tools["obsidian_read_note"](path="Missing.md")
    assert excinfo.value.tool_name == "obsidian_read_note"


async def test_obsidian_append_note_raises_on_error():
    from backend.agent.deep_orchestrator import _make_obsidian_tools
    settings = _fake_obsidian_settings()
    with patch(
        "backend.mcp.obsidian_client.call_obsidian_tool",
        new=AsyncMock(return_value="[OBSIDIAN ERROR] append_content: permission denied"),
    ):
        tools = {t.__name__: t for t in _make_obsidian_tools(settings)}
        with pytest.raises(ToolExecutionError):
            await tools["obsidian_append_note"](path="Inbox/x.md", content="hello")


async def test_obsidian_list_vault_root_vs_directory():
    from backend.agent.deep_orchestrator import _make_obsidian_tools
    settings = _fake_obsidian_settings()
    mock_call = AsyncMock(return_value="ok")
    with patch("backend.mcp.obsidian_client.call_obsidian_tool", new=mock_call):
        tools = {t.__name__: t for t in _make_obsidian_tools(settings)}
        await tools["obsidian_list_vault"]()
        assert mock_call.call_args.args[0] == "list_files_in_vault"

        await tools["obsidian_list_vault"](directory="Projects")
        assert mock_call.call_args.args[0] == "list_files_in_dir"
        assert mock_call.call_args.args[1] == {"dirpath": "Projects"}


def test_obsidian_append_note_is_hitl_gated():
    from backend.agent.deep_orchestrator import _INTERRUPT_ON
    assert _INTERRUPT_ON.get("obsidian_append_note") is True


def test_obsidian_read_tools_are_not_hitl_gated():
    from backend.agent.deep_orchestrator import _INTERRUPT_ON
    for name in ("obsidian_search", "obsidian_read_note", "obsidian_list_vault"):
        assert _INTERRUPT_ON.get(name) is not True


# ---------------------------------------------------------------------------
# Trace serialization (_message_to_trace_event / _role_of)
# ---------------------------------------------------------------------------

def test_trace_event_for_human_message():
    from langchain_core.messages import HumanMessage
    from backend.agent.deep_orchestrator import _message_to_trace_event

    event = _message_to_trace_event(HumanMessage(content="hi"))
    assert event["role"] == "human"
    assert event["content"] == "hi"
    assert event["tool_calls"] == []


def test_trace_event_for_ai_message_with_tool_calls():
    from langchain_core.messages import AIMessage
    from backend.agent.deep_orchestrator import _message_to_trace_event

    msg = AIMessage(
        content="",
        tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "call_1"}],
    )
    event = _message_to_trace_event(msg)
    assert event["role"] == "ai"
    assert event["tool_calls"] == [{"name": "web_search", "args": {"query": "x"}, "id": "call_1"}]


def test_trace_event_for_tool_message_with_error_status():
    from langchain_core.messages import ToolMessage
    from backend.agent.deep_orchestrator import _message_to_trace_event

    msg = ToolMessage(content="boom", name="web_search", tool_call_id="call_1", status="error")
    event = _message_to_trace_event(msg)
    assert event["role"] == "tool"
    assert event["name"] == "web_search"
    assert event["status"] == "error"
    assert event["tool_call_id"] == "call_1"


def test_trace_event_for_system_message():
    from langchain_core.messages import SystemMessage
    from backend.agent.deep_orchestrator import _message_to_trace_event

    event = _message_to_trace_event(SystemMessage(content="you are..."))
    assert event["role"] == "system"


# ---------------------------------------------------------------------------
# DeepOrchestrator.get_trace()
# ---------------------------------------------------------------------------

async def test_get_trace_returns_empty_list_on_fetch_failure():
    from backend.agent.deep_orchestrator import DeepOrchestrator

    fake_agent = AsyncMock()
    fake_agent.aget_state.side_effect = RuntimeError("checkpointer unavailable")
    orch = DeepOrchestrator(agent=fake_agent, checkpointer=None, settings=None)

    trace = await orch.get_trace("some-thread")
    assert trace == []


async def test_get_trace_serialises_checkpointed_messages():
    from types import SimpleNamespace
    from langchain_core.messages import HumanMessage, AIMessage
    from backend.agent.deep_orchestrator import DeepOrchestrator

    fake_agent = AsyncMock()
    fake_agent.aget_state.return_value = SimpleNamespace(
        values={"messages": [HumanMessage(content="hi"), AIMessage(content="hello back")]}
    )
    orch = DeepOrchestrator(agent=fake_agent, checkpointer=None, settings=None)

    trace = await orch.get_trace("thread-1")

    assert len(trace) == 2
    assert trace[0]["role"] == "human"
    assert trace[1]["role"] == "ai"


async def test_get_trace_handles_missing_snapshot_values():
    from types import SimpleNamespace
    from backend.agent.deep_orchestrator import DeepOrchestrator

    fake_agent = AsyncMock()
    fake_agent.aget_state.return_value = SimpleNamespace(values=None)
    orch = DeepOrchestrator(agent=fake_agent, checkpointer=None, settings=None)

    trace = await orch.get_trace("thread-1")
    assert trace == []
