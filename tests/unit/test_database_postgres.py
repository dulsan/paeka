"""
tests/unit/test_database_postgres.py
======================================
End-to-end tests for backend.shared.database.Database against a real
pgembed-managed Postgres instance (see tests/conftest.py for the shared
cluster / per-test unique-database fixture pattern).

Deliberately real, not mocked: the whole point of the SQLite -> Postgres
migration was consolidating three services into one Postgres instance,
and the riskiest parts of that migration (the `?` -> `%s` placeholder
translation every consumer file's SQL relies on unchanged, the
tsvector-based "hermes" chat-history recall, and the knowledge-graph
tables FalkorDB's untouched sync_from_sqlite() reads from) are only
actually verified by running real SQL against a real server, not by
asserting a mock was called with the right arguments.
"""

from __future__ import annotations

import uuid

import pytest

from backend.shared.database import Database


@pytest.fixture
async def db(pg_data_dir, unique_db_name):
    d = Database(pg_data_dir, database=unique_db_name)
    await d.connect()
    yield d
    await d.close()


# ---------------------------------------------------------------------------
# `?` -> `%s` placeholder translation
# ---------------------------------------------------------------------------
# Every consumer file (backend/knowledge/*, backend/memory/*,
# backend/ingestion/*, backend/api/routes/*) writes SQL using SQLite-style
# `?` placeholders unchanged from before the migration -- this is the one
# piece of Database that makes that possible without touching 11 files'
# worth of SQL strings, so it's worth testing directly and thoroughly
# rather than only incidentally through whichever query a higher-level
# test happens to exercise.

async def test_question_mark_placeholder_translation(db):
    await db.execute(
        "INSERT INTO conversations (id, title) VALUES (?, ?)",
        ("c1", "Placeholder test"),
    )
    row = await db.fetchone(
        "SELECT title FROM conversations WHERE id = ?", ("c1",)
    )
    assert row["title"] == "Placeholder test"


async def test_placeholder_translation_with_many_params(db):
    """Guards against an off-by-one in positional substitution when a
    statement has more than a couple of `?` marks -- exactly the shape of
    the real INSERT statements in backend/ingestion/repository.py and
    backend/memory/repository.py."""
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "T"))
    await db.execute(
        "INSERT INTO messages (id, conversation_id, role, content) VALUES (?,?,?,?)",
        ("m1", "c1", "user", "five six seven eight nine"),
    )
    row = await db.fetchone("SELECT * FROM messages WHERE id = ?", ("m1",))
    assert row["role"] == "user"
    assert row["content"].startswith("five six")


async def test_fetchall_returns_dict_like_rows(db):
    """Row access via row["col"] must work exactly like the old
    aiosqlite.Row -- backend/knowledge/graph.py and others depend on
    this bracket-style access, not attribute access."""
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "A"))
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c2", "B"))
    rows = await db.fetchall("SELECT id, title FROM conversations ORDER BY id")
    assert [r["id"] for r in rows] == ["c1", "c2"]


async def test_fetchone_returns_none_when_no_match(db):
    row = await db.fetchone("SELECT * FROM conversations WHERE id = ?", ("nope",))
    assert row is None


# ---------------------------------------------------------------------------
# Relational schema: conversations / messages / documents / chunks
# ---------------------------------------------------------------------------

async def test_conversation_message_cascade_delete(db):
    """ON DELETE CASCADE from conversations -> messages must survive the
    SQLite -> Postgres DDL rewrite unchanged."""
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "T"))
    await db.execute(
        "INSERT INTO messages (id, conversation_id, role, content) VALUES (?,?,?,?)",
        ("m1", "c1", "user", "hello"),
    )
    await db.execute("DELETE FROM conversations WHERE id = ?", ("c1",))
    row = await db.fetchone("SELECT * FROM messages WHERE id = ?", ("m1",))
    assert row is None


async def test_document_status_check_constraint(db):
    """CHECK(status IN (...)) must still reject invalid values under Postgres."""
    import psycopg

    with pytest.raises(psycopg.errors.CheckViolation):
        await db.execute(
            "INSERT INTO documents (id, filename, filepath, status) VALUES (?,?,?,?)",
            ("d1", "f.pdf", "/tmp/f.pdf", "not-a-real-status"),
        )


# ---------------------------------------------------------------------------
# "Hermes"-style long-term chat recall (native tsvector, replaces the
# original FTS5 ask -- see chat message full-text search)
# ---------------------------------------------------------------------------

async def test_chat_history_full_text_recall(db):
    """The whole point of content_tsv on messages: the agent should be
    able to recall something said many turns/conversations ago by
    keyword, not just by scrolling."""
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "T"))
    await db.execute(
        "INSERT INTO messages (id, conversation_id, role, content) VALUES (?,?,?,?)",
        ("m1", "c1", "user", "remember that my favorite database is postgres"),
    )
    await db.execute(
        "INSERT INTO messages (id, conversation_id, role, content) VALUES (?,?,?,?)",
        ("m2", "c1", "user", "totally unrelated message about gardening"),
    )

    hits = await db.fetchall(
        "SELECT id FROM messages WHERE content_tsv @@ plainto_tsquery('english', ?)",
        ("favorite database",),
    )
    assert [h["id"] for h in hits] == ["m1"]


async def test_chat_recall_across_conversations(db):
    """Recall must search across ALL conversations, not just the current
    one -- that's what makes it long-term memory rather than
    per-session context."""
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "First"))
    await db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c2", "Second"))
    await db.execute(
        "INSERT INTO messages (id, conversation_id, role, content) VALUES (?,?,?,?)",
        ("m1", "c1", "user", "the migration deadline is next friday"),
    )
    hits = await db.fetchall(
        "SELECT conversation_id FROM messages WHERE content_tsv @@ plainto_tsquery('english', ?)",
        ("migration deadline",),
    )
    assert hits and hits[0]["conversation_id"] == "c1"


# ---------------------------------------------------------------------------
# Knowledge graph tables (FalkorDB's sync_from_sqlite() reads these --
# left untouched by this migration, so their shape must stay stable)
# ---------------------------------------------------------------------------

async def test_kg_nodes_and_edges_round_trip(db):
    await db.execute(
        "INSERT INTO kg_nodes (id, label, entity_type) VALUES (?,?,?)",
        ("n1", "Postgres", "technology"),
    )
    await db.execute(
        "INSERT INTO kg_nodes (id, label, entity_type) VALUES (?,?,?)",
        ("n2", "pgvector", "technology"),
    )
    await db.execute(
        "INSERT INTO kg_edges (id, source_id, target_id, relation_type) VALUES (?,?,?,?)",
        ("e1", "n1", "n2", "extends"),
    )
    edge = await db.fetchone("SELECT * FROM kg_edges WHERE id = ?", ("e1",))
    assert edge["source_id"] == "n1" and edge["relation_type"] == "extends"


async def test_kg_edge_cascade_delete_with_node(db):
    await db.execute("INSERT INTO kg_nodes (id, label, entity_type) VALUES (?,?,?)", ("n1", "A", "t"))
    await db.execute("INSERT INTO kg_nodes (id, label, entity_type) VALUES (?,?,?)", ("n2", "B", "t"))
    await db.execute(
        "INSERT INTO kg_edges (id, source_id, target_id, relation_type) VALUES (?,?,?,?)",
        ("e1", "n1", "n2", "rel"),
    )
    await db.execute("DELETE FROM kg_nodes WHERE id = ?", ("n1",))
    edge = await db.fetchone("SELECT * FROM kg_edges WHERE id = ?", ("e1",))
    assert edge is None


# ---------------------------------------------------------------------------
# now() vs SQLite's datetime('now') -- regression guard for the two call
# sites (backend/knowledge/refinement.py, backend/ingestion/pipeline.py)
# that used the SQLite-only spelling before the migration
# ---------------------------------------------------------------------------

async def test_now_function_works_in_generated_sql(db):
    """Postgres has no datetime('now') -- confirms the fix in
    refinement.py/pipeline.py (now() instead) is the right spelling and
    that the pattern works against this schema."""
    await db.execute(
        "INSERT INTO kg_nodes (id, label, entity_type) VALUES (?,?,?)", ("n1", "A", "t")
    )
    await db.execute("UPDATE kg_nodes SET entity_type=?, updated_at=now() WHERE id=?", ("t2", "n1"))
    row = await db.fetchone("SELECT entity_type FROM kg_nodes WHERE id = ?", ("n1",))
    assert row["entity_type"] == "t2"


# ---------------------------------------------------------------------------
# Vector schema bootstrap (ensure_vector_schema)
# ---------------------------------------------------------------------------

async def test_ensure_vector_schema_is_idempotent(db):
    """Called every startup in app.py -- must not fail on repeat calls."""
    await db.ensure_vector_schema(dim=8)
    await db.ensure_vector_schema(dim=8)  # second call, same dim, must no-op cleanly

    row = await db.fetchone(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'vector_items' AND column_name = 'embedding'"
    )
    assert row is not None
