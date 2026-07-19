"""
tests/unit/test_obsidian_client.py
====================================
Unit tests for backend.mcp.obsidian_client -- mocks the MCP session
layer (_get_session) rather than hitting a real Obsidian instance, since
that requires the actual plugin running locally. See that module's
docstring for the manual setup this integration depends on.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from backend.mcp.obsidian_client import ERROR_PREFIX, call_obsidian_tool


def _fake_session(text_result: str):
    session = AsyncMock()

    async def _call_tool(name, arguments):
        content = SimpleNamespace(text=text_result)
        return SimpleNamespace(content=[content])

    session.call_tool = _call_tool
    return session


@asynccontextmanager
async def _session_cm(session):
    yield session


async def test_call_obsidian_tool_returns_text_on_success():
    session = _fake_session("note contents here")
    with patch("backend.mcp.obsidian_client._get_session", return_value=_session_cm(session)):
        result = await call_obsidian_tool(
            "get_file_contents", {"filepath": "a.md"}, mcp_url="http://x", api_key="k"
        )
    assert result == "note contents here"


async def test_call_obsidian_tool_returns_error_prefix_on_exception():
    with patch("backend.mcp.obsidian_client._get_session", side_effect=RuntimeError("connection refused")):
        result = await call_obsidian_tool(
            "get_file_contents", {"filepath": "a.md"}, mcp_url="http://x", api_key="k"
        )
    assert result.startswith(ERROR_PREFIX)
    assert "connection refused" in result


async def test_call_obsidian_tool_falls_back_to_str_when_content_is_empty():
    # Falsy content (e.g. []) skips straight to str(result) -- mirrors
    # backend.mcp.client._tool_result_to_text's identical fallback.
    session = AsyncMock()

    async def _call_tool(name, arguments):
        return SimpleNamespace(content=[])

    session.call_tool = _call_tool
    with patch("backend.mcp.obsidian_client._get_session", return_value=_session_cm(session)):
        result = await call_obsidian_tool("search", {"query": "x"}, mcp_url="http://x", api_key="k")
    assert "content=[]" in result


async def test_call_obsidian_tool_reports_no_output_when_blocks_lack_text():
    # Content blocks present, but none carry a usable .text attribute.
    session = AsyncMock()

    async def _call_tool(name, arguments):
        return SimpleNamespace(content=[SimpleNamespace(other_field="x")])

    session.call_tool = _call_tool
    with patch("backend.mcp.obsidian_client._get_session", return_value=_session_cm(session)):
        result = await call_obsidian_tool("search", {"query": "x"}, mcp_url="http://x", api_key="k")
    assert "no output" in result


def test_error_prefix_is_distinct_from_mcp_client_prefix():
    # Obsidian errors must not collide with backend.mcp.client's
    # "[MCP ERROR]" sentinel -- raise_on_error_prefix() needs the two
    # distinguishable so a caller can't accidentally catch the wrong kind.
    assert ERROR_PREFIX != "[MCP ERROR]"
