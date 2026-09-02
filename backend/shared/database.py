"""
backend/shared/database.py
==========================
Async Postgres gateway, backed by a local pgembed-managed instance.

[MIGRATION] Replaces the old aiosqlite wrapper. This is the single
consolidated data store for the whole app: relational tables (unchanged
from the SQLite schema below), vector columns via pgvector (replacing
Qdrant), and native tsvector/GIN full-text search (replacing the FTS5
idea -- see the `content_tsv` generated columns on `chunks` and
`messages`; the latter is what gives the agent full-text recall over
chat history, i.e. its long-term memory search).

Why pgembed over PGlite: PGlite is a WASM build of Postgres designed for
JS/browser/Node/Bun/Deno -- there is no mature native Python client for
it (ElectricSQL's own tracking issue for one, #226, is still open).
pgembed is a real `postgres` binary, pip-installed, started and stopped
by this process via pgembed.get_server(data_dir) -- no admin rights, no
separate service, ships cp314 wheels matching this project's Python
target.

Public interface (execute/fetchall/fetchone/connect/close/__aenter__/
__aexit__) is kept identical to the old aiosqlite-backed Database class
on purpose: every consumer (backend/knowledge/*, backend/memory/*,
backend/ingestion/*, backend/api/routes/*) writes SQL using SQLite-style
`?` positional placeholders, and none of that needed to change -- see
_to_pg_placeholders() below. The one dialect difference that *did* leak
into consumer code was `datetime('now')` (SQLite) vs `now()` (Postgres);
those two call sites (backend/knowledge/refinement.py,
backend/ingestion/pipeline.py) were fixed directly rather than papered
over here, since silently rewriting arbitrary SQL strings for every
possible dialect difference is not something to build a habit of.

Concurrency: aiosqlite.Connection serializes concurrent callers
internally via its own background-thread request queue. psycopg's
AsyncConnection does not do this -- a bare single connection would
corrupt interleaved queries under FastAPI's concurrent request handling.
Using AsyncConnectionPool instead, sized small since this is a personal,
single-user local instance, not a multi-tenant service.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)

_QUESTION_MARK = re.compile(r"\?")


def _to_pg_placeholders(sql: str) -> str:
    """
    Translate SQLite-style positional `?` placeholders to psycopg's `%s`.

    Safe as a blind substitution here specifically because every SQL
    string in this codebase uses `?` only as a bind-parameter marker --
    confirmed by grepping for literal `?` characters inside SQL string
    literals (LIKE patterns, comments, etc.) across every file that calls
    Database.execute/fetchall/fetchone before relying on this. If a
    future query needs a literal `?` (e.g. a LIKE wildcard -- Postgres
    doesn't use `?` for that anyway, unlike some other dialects), this
    function will break it; there were none at migration time.
    """
    return _QUESTION_MARK.sub("%s", sql)


# ── Base schema (Phases 1-4; identical semantics to the old SQLite DDL) ────
_DDL: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id         TEXT PRIMARY KEY,
        title      TEXT NOT NULL DEFAULT 'New Conversation',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id              TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role            TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
        content         TEXT NOT NULL,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        -- "Hermes"-style long-term recall: full-text search over every
        -- message ever sent, across every conversation. `english` is cast
        -- as a literal so Postgres accepts it in a generated column
        -- (regconfig resolved at parse time, not from search_path).
        content_tsv     tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS documents (
        id          TEXT PRIMARY KEY,
        filename    TEXT NOT NULL,
        filepath    TEXT NOT NULL,
        mime_type   TEXT NOT NULL DEFAULT 'application/octet-stream',
        status      TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending','processing','ready','failed')),
        chunk_count INTEGER NOT NULL DEFAULT 0,
        parser_used TEXT,
        version     INTEGER NOT NULL DEFAULT 1,
        content_hash TEXT,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id          TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        weaviate_id TEXT,  -- column name kept as-is; renaming risks cascading
                           -- changes across IngestionPipeline/RetrievalEngine
                           -- for no behavioral benefit. Now holds this row's
                           -- own `id` (see pg_store.py) rather than a
                           -- separate store's UUID.
        chunk_index INTEGER NOT NULL,
        content     TEXT NOT NULL,
        heading     TEXT,
        page        INTEGER,
        element_type TEXT NOT NULL DEFAULT 'text',
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        -- `embedding vector(N)` column added by ensure_vector_schema() once
        -- the embedder's dimension is known (pgvector needs a fixed width
        -- at column-creation time; N isn't known until the embed model
        -- loads at startup).
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS memory (
        id              TEXT PRIMARY KEY,
        conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
        scope           TEXT NOT NULL DEFAULT 'global'
                            CHECK(scope IN ('session','global')),
        content         TEXT NOT NULL,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,

    # ── document versioning ─────────────────────────────────────────────
    """
    CREATE TABLE IF NOT EXISTS document_versions (
        id           TEXT PRIMARY KEY,
        document_id  TEXT NOT NULL,
        version      INTEGER NOT NULL,
        filename     TEXT NOT NULL,
        content_hash TEXT,
        chunk_count  INTEGER NOT NULL DEFAULT 0,
        retired_at   TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,

    # ── knowledge graph (system of record; FalkorDB, if enabled, is a
    #    derived/rebuildable Cypher view synced from these two tables -- see
    #    backend/knowledge/falkor_store.py, left untouched by this migration) ──
    """
    CREATE TABLE IF NOT EXISTS kg_nodes (
        id          TEXT PRIMARY KEY,
        label       TEXT NOT NULL,
        entity_type TEXT NOT NULL,
        description TEXT,
        source_doc  TEXT,
        confidence  REAL NOT NULL DEFAULT 1.0,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS kg_edges (
        id            TEXT PRIMARY KEY,
        source_id     TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
        target_id     TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
        relation_type TEXT NOT NULL,
        description   TEXT,
        confidence    REAL NOT NULL DEFAULT 1.0,
        source_doc    TEXT,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,

    # ── generic named "collection" store -----------------------------------
    # Replaces Qdrant's schemaless named-collection API (used by the MCP
    # weaviate_insert/weaviate_search tools and ConversationMemory
    # archival, see pg_store.py). `embedding` column added by
    # ensure_vector_schema() alongside chunks.embedding.
    """
    CREATE TABLE IF NOT EXISTS vector_items (
        id          TEXT PRIMARY KEY,
        collection  TEXT NOT NULL,
        content     TEXT NOT NULL,
        metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
    )
    """,

    # ── Indexes ───────────────────────────────────────────────────────────
    "CREATE INDEX IF NOT EXISTS idx_messages_conv     ON messages(conversation_id)",
    "CREATE INDEX IF NOT EXISTS idx_messages_tsv       ON messages USING GIN(content_tsv)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc        ON chunks(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_tsv         ON chunks USING GIN(content_tsv)",
    "CREATE INDEX IF NOT EXISTS idx_memory_scope      ON memory(scope)",
    "CREATE INDEX IF NOT EXISTS idx_memory_conv       ON memory(conversation_id)",
    "CREATE INDEX IF NOT EXISTS idx_documents_status  ON documents(status)",
    "CREATE INDEX IF NOT EXISTS idx_documents_hash    ON documents(content_hash)",
    "CREATE INDEX IF NOT EXISTS idx_kg_nodes_label    ON kg_nodes(label)",
    "CREATE INDEX IF NOT EXISTS idx_kg_nodes_type     ON kg_nodes(entity_type)",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_source   ON kg_edges(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_target   ON kg_edges(target_id)",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_relation ON kg_edges(relation_type)",
    "CREATE INDEX IF NOT EXISTS idx_vector_items_coll ON vector_items(collection)",
    "CREATE INDEX IF NOT EXISTS idx_vector_items_tsv  ON vector_items USING GIN(content_tsv)",
]


class Database:
    """Async Postgres gateway (pgembed-managed instance, pooled psycopg3 client)."""

    def __init__(self, data_dir: str, database: str = "paeka") -> None:
        self._data_dir = Path(data_dir)
        self._database = database
        self._pool: AsyncConnectionPool | None = None
        self._vector_dim: int | None = None

    async def connect(self) -> None:
        import asyncio

        import pgembed
        import psycopg as _psycopg

        self._data_dir.mkdir(parents=True, exist_ok=True)

        # pgembed.get_server() is a blocking call (initdb + starts a real
        # `postgres` process, waits for it to accept connections) -- run
        # it off the event loop rather than stalling every other startup
        # task behind it.
        server = await asyncio.to_thread(pgembed.get_server, str(self._data_dir))

        # [FIX] server.psql() shells out to the bundled psql binary via
        # subprocess and segfaulted under direct testing in this sandbox
        # (unrelated to Postgres itself -- psycopg connecting to the same
        # server works fine, confirmed side-by-side). Avoiding the psql
        # subprocess entirely and doing both CREATE DATABASE and CREATE
        # EXTENSION through plain psycopg removes that whole failure
        # surface rather than working around one instance of it --
        # pgembed's own create_extension() also turned out to be a thin
        # wrapper over the same broken psql() path, so it doesn't help
        # here either.
        #
        # CREATE DATABASE has no IF NOT EXISTS in Postgres, so connect to
        # the default `postgres` database first, attempt it, and swallow
        # the duplicate-database error on every startup after the first.
        admin_uri = server.get_uri()  # default 'postgres' database
        async with await _psycopg.AsyncConnection.connect(admin_uri, autocommit=True) as admin_conn:
            try:
                await admin_conn.execute(f'CREATE DATABASE "{self._database}"')
            except _psycopg.errors.DuplicateDatabase:
                pass

        dsn = server.get_uri(self._database)

        async with await _psycopg.AsyncConnection.connect(dsn, autocommit=True) as ext_conn:
            await ext_conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        self._pool = AsyncConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=8,
            kwargs={"row_factory": dict_row, "autocommit": True},
            open=False,
        )
        await self._pool.open(wait=True)

        async with self._pool.connection() as conn:
            for stmt in _DDL:
                await conn.execute(stmt)

        logger.info("Postgres connected (pgembed): db=%s dir=%s", self._database, self._data_dir)

    async def ensure_vector_schema(self, dim: int) -> None:
        """
        Add the fixed-width pgvector `embedding` columns + HNSW indexes,
        once the embedder's actual output dimension is known (called from
        backend/api/app.py during retrieval pipeline startup). Idempotent
        and safe to call every startup -- ALTER TABLE ... ADD COLUMN IF
        NOT EXISTS and CREATE INDEX IF NOT EXISTS both no-op on repeat.

        HNSW (not IVFFlat) because it needs no training/ANALYZE step and
        works fine starting from an empty table -- IVFFlat's list count
        needs to be tuned against existing row counts, which is exactly
        the kind of ongoing-maintenance surface this migration is trying
        to remove, not add.
        """
        assert self._pool is not None, "Database.connect() has not been called."
        self._vector_dim = dim
        async with self._pool.connection() as conn:
            # Vectors live only in vector_items (collection='chunks' mirrors
            # the old Qdrant 'chunks' collection 1:1, see pg_store.py) --
            # not duplicated onto the relational `chunks` table too.
            await conn.execute(f"ALTER TABLE vector_items ADD COLUMN IF NOT EXISTS embedding vector({dim})")
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vector_items_embedding "
                "ON vector_items USING hnsw (embedding vector_cosine_ops)"
            )
        logger.info("pgvector schema ready (dim=%d)", dim)

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def __aenter__(self) -> "Database":
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _require_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError(
                "Database.connect() was not called. Await db.connect() during "
                "the FastAPI lifespan."
            )
        return self._pool

    # ------------------------------------------------------------------
    # Public interface -- kept identical to the old aiosqlite-backed
    # Database class. Every consumer's SQL uses `?` placeholders; those
    # are translated transparently, see _to_pg_placeholders() above.
    # ------------------------------------------------------------------

    async def execute(self, sql: str, params: tuple = ()) -> psycopg.AsyncCursor:
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(_to_pg_placeholders(sql), params)
            return cursor

    async def executemany(self, sql: str, params_seq: list[tuple]) -> None:
        """
        [PERF-BATCH] Execute one statement over many parameter tuples using
        a single pool acquisition and psycopg3's pipelined executemany.

        The previous pattern -- calling execute() in a Python for-loop --
        acquired and released a pooled connection per row and paid a full
        network round-trip per row. For a 200-chunk document that is 200
        acquisitions and 200 round-trips instead of one of each.

        No-ops on an empty sequence rather than opening a connection.
        Semantics are otherwise identical to execute() per row, including
        `?` placeholder translation.
        """
        if not params_seq:
            return
        pool = self._require_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(_to_pg_placeholders(sql), params_seq)

    async def fetchall(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(_to_pg_placeholders(sql), params)
            return await cursor.fetchall()

    async def fetchone(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(_to_pg_placeholders(sql), params)
            return await cursor.fetchone()

    @property
    def pool(self) -> AsyncConnectionPool:
        """Direct pool access for callers that need transactional control
        (multi-statement transactions) beyond the single-statement
        execute/fetchall/fetchone helpers above."""
        return self._require_pool()



