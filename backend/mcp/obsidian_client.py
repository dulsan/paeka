"""
backend/mcp/obsidian_client.py
================================
MCP client for Obsidian's "Local REST API" community plugin
(https://github.com/coddingtonbear/obsidian-local-rest-api), which as of
a mid-2026 update ships a built-in MCP server directly inside the plugin
-- no separate bridge process needed, unlike the various third-party
`obsidian-mcp` wrapper packages.

Why this is a separate module, not a generalisation of backend/mcp/client.py
------------------------------------------------------------------------
backend.mcp.client.call_tool() is coupled to PAEKA's own tool registry
(backend.tools.schemas.validate_tool_args validates every call's
arguments against PAEKA's fixed tool schemas) and has an in-process fast
path (_get_local_tool_manager()) that assumes the target server is
PAEKA's own FastMCP instance (backend.mcp.server) running in the same
process. Obsidian's MCP server is a genuinely separate, third-party
server: its tool schemas aren't in PAEKA's registry, and it requires
bearer-token auth that call_tool()'s session helper doesn't pass through
at all. Generalizing call_tool() to cover this would mean threading an
optional-auth, optional-registry-bypass path through code whose whole
job today is enforcing that registry -- a parallel, self-contained
client is the smaller and clearer change.

Setup required on your end (this integration is disabled by default --
see ObsidianSettings.enabled in backend/shared/config.py)
------------------------------------------------------------------------
1. Install & enable the "Local REST API" plugin in Obsidian.
2. Obsidian: Settings -> Local REST API -> note the API key.
3. Point ObsidianSettings.mcp_url at its MCP endpoint and paste the key
   into ObsidianSettings.api_key.

Default endpoint is plain HTTP (http://127.0.0.1:27123/mcp/), not the
plugin's default HTTPS port (27124) -- the HTTPS endpoint uses a
self-signed certificate that standard TLS verification will reject out
of the box. Set verify_tls=False in settings if you'd rather use HTTPS
with the self-signed cert as-is (both endpoints are localhost-only
either way, so the practical security difference is small).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from backend.shared.logging import get_logger

logger = get_logger(__name__)

ERROR_PREFIX = "[OBSIDIAN ERROR]"


def _insecure_httpx_factory():
    """
    Build an httpx client factory matching mcp's expected
    (headers, timeout, auth) -> httpx.AsyncClient shape, but with TLS
    verification disabled -- for use against the plugin's self-signed
    HTTPS certificate. Only used when ObsidianSettings.verify_tls=False.
    """
    import httpx

    def _factory(*, headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, verify=False)

    return _factory


@asynccontextmanager
async def _get_session(mcp_url: str, api_key: str, verify_tls: bool) -> AsyncIterator[Any]:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    kwargs: dict[str, Any] = {"headers": headers}
    if not verify_tls:
        kwargs["httpx_client_factory"] = _insecure_httpx_factory()

    async with streamablehttp_client(mcp_url, **kwargs) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call_obsidian_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    mcp_url: str,
    api_key: str,
    verify_tls: bool = True,
) -> str:
    """
    Call a named tool on Obsidian's MCP server and return its text
    output.

    Returns an "[OBSIDIAN ERROR] ..." string on failure rather than
    raising -- same convention as backend.mcp.client.call_tool(), so it
    can be routed through
    backend.agent.tool_healing.raise_on_error_prefix(..., prefix=ERROR_PREFIX)
    the same way call_tool()'s results are (see
    backend/agent/deep_orchestrator.py's _make_obsidian_tools()).
    """
    try:
        async with _get_session(mcp_url, api_key, verify_tls) as session:
            result = await session.call_tool(tool_name, arguments)
            content = getattr(result, "content", None)
            if not content:
                return str(result)
            texts = [b.text for b in content if hasattr(b, "text") and b.text]
            return "\n".join(texts) if texts else "(tool returned no output)"
    except Exception as exc:
        logger.error(
            "obsidian_mcp.call_failed",
            tool=tool_name,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return f"{ERROR_PREFIX} {tool_name}: {exc}"
