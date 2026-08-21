"""
tests/unit/test_mcp_pg_tools.py
==================================
End-to-end tests for the MCP tool wrappers in backend.mcp.server
(qdrant_search / qdrant_ingest / qdrant_snapshot) -- this is the actual
surface the agent calls through backend/mcp/client.py, so it's worth
testing the tool functions themselves rather than only the PgStore layer
underneath them.

Real PgStore + real pgembed Postgres (see tests/conftest.py), but a
lightweight fake Embedder (a fixed-vector stand-in) instead of loading
bge-m3 for real -- these tests are about the tool-wiring and
argument-validation layer, not embedding quality, and the real
sentence-transformers/torch stack is a multi-GB dependency this suite
has no reason to require.

Tool names are qdrant_* even though Qdrant itself is retired -- see the
module docstring in backend/mcp/server.py for why they were kept as-is
(backend/agent/deep_orchestrator.py hard-codes them as HITL-gating keys).
"""

from __future__ import annotations

import pytest

from backend.mcp import server as mcp_server
from backend.retrieval.pg_store import PgStore
from backend.shared.database import Database


class _FakeEmbedder:
    """Deterministic stand-in for backend.retrieval.embedder.Embedder --
    same query always maps to the same vector, so search results are
    reproducible without loading a real model."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def encode_one(self, text: str) -> list[float]:
        import hashlib
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255.0 for b in h[: self.dim]]


@pytest.fixture
async def db(pg_data_dir, unique_db_name):
    d = Database(pg_data_dir, database=unique_db_name)
    await d.connect()
    yield d
    await d.close()


@pytest.fixture
async def store(db):
    s = PgStore(db, vector_dim=8)
    await s.connect()
    return s


@pytest.fixture(autouse=True)
def configure_mcp(store):
    """Every test in this module gets the MCP server wired to a real
    PgStore + fake embedder, and cleanly un-wired afterward so tests in
    other modules don't inherit leftover global state (backend.mcp.server
    uses module-level globals for injected services, see configure())."""
    mcp_server.configure(store=store, embedder=_FakeEmbedder())
    yield
    mcp_server.configure()  # reset all globals to None


# ---------------------------------------------------------------------------
# qdrant_search
# ---------------------------------------------------------------------------

async def test_search_tool_returns_not_available_when_unconfigured():
    mcp_server.configure()  # explicitly unset for this one test
    result = await mcp_server.qdrant_search(query="anything")
    assert "not available" in result.lower()


async def test_search_tool_reports_no_results_on_empty_knowledge_base():
    result = await mcp_server.qdrant_search(query="nothing has been ingested yet")
    assert "no relevant documents" in result.lower()


async def test_search_tool_finds_previously_ingested_content(store):
    embedder = _FakeEmbedder()
    content = "PAEKA consolidates SQLite, Qdrant, and FalkorDB into one Postgres instance"
    vector = embedder.encode_one(content)
    await store.insert(content=content, vector=vector,
                        metadata={"filename": "migration-notes.md"})

    result = await mcp_server.qdrant_search(query=content)
    assert "migration-notes.md" in result
    assert "consolidates" in result


async def test_search_tool_validates_limit_bounds():
    result = await mcp_server.qdrant_search(query="test", limit=999)
    assert "invalid arguments" in result.lower()


async def test_search_tool_validates_empty_query():
    result = await mcp_server.qdrant_search(query="")
    assert "invalid arguments" in result.lower()


# ---------------------------------------------------------------------------
# qdrant_ingest
# ---------------------------------------------------------------------------

async def test_ingest_tool_stores_content_and_makes_it_searchable():
    result = await mcp_server.qdrant_ingest(
        content="the user's preferred code style is minimal comments",
        title="preferences.md",
        source="user",
    )
    assert "ingested successfully" in result.lower()

    search_result = await mcp_server.qdrant_search(query="preferred code style")
    assert "minimal comments" in search_result


async def test_ingest_tool_respects_collection_argument(store):
    await mcp_server.qdrant_ingest(content="memory item", collection="memory")

    # A search of the default 'chunks' collection should not find it.
    result = await mcp_server.qdrant_search(query="memory item", collection="chunks")
    assert "no relevant documents" in result.lower()

    result2 = await mcp_server.qdrant_search(query="memory item", collection="memory")
    assert "memory item" in result2


async def test_ingest_tool_validates_empty_content():
    result = await mcp_server.qdrant_ingest(content="")
    assert "invalid arguments" in result.lower()


async def test_ingest_tool_unavailable_when_unconfigured():
    mcp_server.configure()
    result = await mcp_server.qdrant_ingest(content="anything")
    assert "not available" in result.lower()


# ---------------------------------------------------------------------------
# qdrant_snapshot -- whole-database pg_dump backup, replacing the old
# per-collection Qdrant snapshot
# ---------------------------------------------------------------------------

async def test_snapshot_create_then_list(monkeypatch, tmp_path):
    # qdrant_snapshot hardcodes "database/backups" as its target directory
    # -- redirect PgStore.create_snapshot/list_snapshots to a temp dir
    # instead of touching the real project tree from the test suite.
    import backend.mcp.server as srv

    async def fake_create_snapshot(_dir):
        return await real_create(str(tmp_path))

    async def fake_list_snapshots(_dir):
        return await real_list(str(tmp_path))

    real_create = srv._store.create_snapshot
    real_list = srv._store.list_snapshots
    monkeypatch.setattr(srv._store, "create_snapshot", fake_create_snapshot)
    monkeypatch.setattr(srv._store, "list_snapshots", fake_list_snapshots)

    await mcp_server.qdrant_ingest(content="back this up")
    create_result = await mcp_server.qdrant_snapshot(action="create")
    assert "snapshot created" in create_result.lower()

    list_result = await mcp_server.qdrant_snapshot(action="list")
    assert "paeka_" in list_result


async def test_snapshot_rejects_invalid_action():
    result = await mcp_server.qdrant_snapshot(action="delete-everything")
    assert "invalid action" in result.lower()


async def test_snapshot_unavailable_when_unconfigured():
    mcp_server.configure()
    result = await mcp_server.qdrant_snapshot(action="create")
    assert "not available" in result.lower()
