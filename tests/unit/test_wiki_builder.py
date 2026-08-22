"""
tests/unit/test_wiki_builder.py
=================================
Unit tests for backend.knowledge.wiki_builder:

- The read-only tools (_build_tools) against a real Postgres-backed
  Database + KnowledgeGraphRepository -- these are the maintainer agent's
  only way to see the corpus, so their correctness matters more than most
  of the surrounding wiring.
- WikiBuilder.run()'s post-run bookkeeping (page discovery, missing-index
  warning) against a fake agent that just writes files, without needing a
  real LLM or FilesystemBackend.

[MIGRATION] Database is Postgres-backed now (pgembed) -- see
tests/conftest.py for the shared-cluster/per-test-database fixture pattern.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from backend.knowledge.graph import KnowledgeGraphRepository
from backend.knowledge.wiki_builder import WikiBuilder, _build_tools
from backend.shared.database import Database


@pytest.fixture()
async def db(pg_data_dir, unique_db_name):
    database = Database(pg_data_dir, database=unique_db_name)
    await database.connect()
    yield database
    await database.close()


@pytest.fixture()
async def kg(db):
    return KnowledgeGraphRepository(db)


# ---------------------------------------------------------------------------
# list_documents / read_document
# ---------------------------------------------------------------------------

async def test_list_documents_empty(db, kg):
    tools = {t.__name__: t for t in _build_tools(kg, db)}
    result = await tools["list_documents"]()
    assert "No ingested documents" in result


async def test_list_documents_shows_ready_docs_only(db, kg):
    await db.execute(
        "INSERT INTO documents (id, filename, filepath, status, chunk_count) VALUES (?,?,?,?,?)",
        ("doc1", "paper.pdf", "/x/paper.pdf", "ready", 3),
    )
    await db.execute(
        "INSERT INTO documents (id, filename, filepath, status, chunk_count) VALUES (?,?,?,?,?)",
        ("doc2", "pending.pdf", "/x/pending.pdf", "pending", 0),
    )
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["list_documents"]()

    assert "paper.pdf" in result
    assert "pending.pdf" not in result


async def test_read_document_concatenates_chunks_in_order(db, kg):
    await db.execute(
        "INSERT INTO documents (id, filename, filepath, status) VALUES (?,?,?,?)",
        ("doc1", "paper.pdf", "/x/paper.pdf", "ready"),
    )
    await db.execute(
        "INSERT INTO chunks (id, document_id, chunk_index, content, heading) VALUES (?,?,?,?,?)",
        ("c1", "doc1", 0, "Introduction text.", "Introduction"),
    )
    await db.execute(
        "INSERT INTO chunks (id, document_id, chunk_index, content, heading) VALUES (?,?,?,?,?)",
        ("c2", "doc1", 1, "Methods text.", "Methods"),
    )
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["read_document"](document_id="doc1")

    assert result.index("Introduction") < result.index("Methods")
    assert "Introduction text." in result
    assert "Methods text." in result


async def test_read_document_truncates_long_content(db, kg):
    await db.execute(
        "INSERT INTO documents (id, filename, filepath, status) VALUES (?,?,?,?)",
        ("doc1", "paper.pdf", "/x/paper.pdf", "ready"),
    )
    await db.execute(
        "INSERT INTO chunks (id, document_id, chunk_index, content) VALUES (?,?,?,?)",
        ("c1", "doc1", 0, "x" * 5000),
    )
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["read_document"](document_id="doc1", max_chars=100)

    assert "truncated" in result
    assert len(result) < 5000


async def test_read_document_missing_id(db, kg):
    tools = {t.__name__: t for t in _build_tools(kg, db)}
    result = await tools["read_document"](document_id="nope")
    assert "No chunks found" in result


# ---------------------------------------------------------------------------
# graph_stats / list_kg_nodes / graph_neighbours
# ---------------------------------------------------------------------------

async def test_graph_stats_empty(db, kg):
    tools = {t.__name__: t for t in _build_tools(kg, db)}
    result = await tools["graph_stats"]()
    assert "0 nodes, 0 edges" in result


async def test_graph_stats_reflects_seeded_graph(db, kg):
    await kg.upsert_node("Transformer", "Algorithm", description="Attention-based model")
    await kg.upsert_node("BERT", "Algorithm", description="Bidirectional transformer")
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["graph_stats"]()

    assert "2 nodes" in result
    assert "Algorithm=2" in result


async def test_list_kg_nodes_filters_by_type(db, kg):
    await kg.upsert_node("Transformer", "Algorithm", description="d1")
    await kg.upsert_node("Turing", "Person", description="d2")
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["list_kg_nodes"](entity_type="Person")

    assert "Turing" in result
    assert "Transformer" not in result


async def test_graph_neighbours_reports_both_directions(db, kg):
    a = await kg.upsert_node("Transformer", "Algorithm")
    b = await kg.upsert_node("BERT", "Algorithm")
    c = await kg.upsert_node("Attention", "Concept")
    await kg.upsert_edge(b.id, a.id, "EXTENDS")
    await kg.upsert_edge(a.id, c.id, "USES")
    tools = {t.__name__: t for t in _build_tools(kg, db)}

    result = await tools["graph_neighbours"](entity_label="Transformer")

    assert "EXTENDS" in result and "BERT" in result
    assert "USES" in result and "Attention" in result


async def test_graph_neighbours_unknown_entity(db, kg):
    tools = {t.__name__: t for t in _build_tools(kg, db)}
    result = await tools["graph_neighbours"](entity_label="Nonexistent")
    assert "No entity found" in result


# ---------------------------------------------------------------------------
# WikiBuilder.run() post-processing
# ---------------------------------------------------------------------------

def _make_builder(tmp_path, write_pages: bool = True, write_index: bool = True):
    fake_agent = AsyncMock()

    async def _ainvoke(*args, **kwargs):
        if write_pages:
            (tmp_path / "transformers.md").write_text("---\ntitle: T\n---\nbody", encoding="utf-8")
        if write_index:
            (tmp_path / "index.md").write_text("- [transformers.md] T -- desc\n", encoding="utf-8")
        return {"messages": []}

    fake_agent.ainvoke.side_effect = _ainvoke
    return WikiBuilder(agent=fake_agent, wiki_dir=tmp_path, max_steps=10)


async def test_run_reports_written_pages(tmp_path):
    builder = _make_builder(tmp_path)
    summary = await builder.run()
    assert summary["pages"] == ["transformers.md"]
    assert summary["has_index"] is True


async def test_run_warns_when_index_missing(tmp_path):
    builder = _make_builder(tmp_path, write_index=False)
    summary = await builder.run()
    assert summary["has_index"] is False


async def test_run_excludes_index_from_page_list(tmp_path):
    builder = _make_builder(tmp_path)
    summary = await builder.run()
    assert "index.md" not in summary["pages"]


async def test_run_propagates_agent_failure(tmp_path):
    fake_agent = AsyncMock()
    fake_agent.ainvoke.side_effect = RuntimeError("model unavailable")
    builder = WikiBuilder(agent=fake_agent, wiki_dir=tmp_path, max_steps=10)

    with pytest.raises(RuntimeError, match="model unavailable"):
        await builder.run()


async def test_run_passes_recursion_limit_from_max_steps(tmp_path):
    builder = _make_builder(tmp_path)
    builder._max_steps = 7

    await builder.run()

    _, kwargs = builder._agent.ainvoke.call_args
    assert kwargs["config"]["recursion_limit"] == 7
