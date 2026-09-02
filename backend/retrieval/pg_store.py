"""
backend/retrieval/pg_store.py
==============================
Postgres-backed vector + full-text store (pgvector + native tsvector),
replacing backend/retrieval/qdrant_store.py.

[MIGRATION] Consolidates the old Qdrant vector store into the same
Postgres instance as everything else. Named "collections" (Qdrant's
schemaless multi-collection API, used by the MCP weaviate_insert/
weaviate_search tools and ConversationMemory archival) map onto a single
`vector_items` table with a `collection` column -- see
backend/shared/database.py's DDL.

Vector parameters: pgvector's `vector` column type isn't something
psycopg knows how to adapt a bare Python list into automatically. Tested
two approaches directly against a live instance before settling on this
one: registering pgvector's psycopg type adapter worked for INSERTs
(the target column gives psycopg a type to infer from) but *not* for
bare SELECT expressions like `embedding <=> %s` (no column context to
infer from, so the parameter arrives as an untyped array literal and
Postgres has no `<=>` operator for that). Formatting the vector as
pgvector's own text literal ('[0.1,0.2,...]') and casting explicitly
with `%s::vector` in SQL works identically in both cases and has no
adapter-registration timing to get wrong -- see _vec_literal() below.
"""

from __future__ import annotations

import asyncio as _asyncio
import logging
import uuid as _uuid
from dataclasses import dataclass, field

from backend.shared.database import Database

logger = logging.getLogger(__name__)

_COLLECTION = "chunks"

# RRF constant. 60 is the standard default from the original RRF paper
# (Cormack et al.) and from Elasticsearch/OpenSearch's own RRF
# implementations -- not tuned for this app specifically, but a
# well-established default that avoids over-weighting whichever list a
# document happens to rank #1 in.
_RRF_K = 60


def _vec_literal(vector: list[float]) -> str:
    """pgvector's own text input format: '[0.1,0.2,0.3]'. Passed as a
    plain string parameter and cast with `::vector` in SQL -- see the
    module docstring for why this is used instead of a type adapter."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


@dataclass
class SearchHit:
    """Search result. Field names kept compatible with the old QdrantStore/WeaviateStore."""
    weaviate_id: str      # this row's own id (uuid hex)
    content: str
    document_id: str
    filename: str
    heading: str
    page: int
    chunk_index: int
    score: float
    metadata: dict = field(default_factory=dict)


class PgStore:
    """
    Postgres-backed store: vector similarity (pgvector) + keyword search
    (native tsvector/ts_rank), combined via RRF for hybrid_search().

    Shares the app's single Database connection pool rather than opening
    its own -- there is only one Postgres instance now, not a separate
    vector service to connect to.
    """

    def __init__(self, db: Database, vector_dim: int = 1024) -> None:
        self._db = db
        self._vector_dim = vector_dim

    async def connect(self) -> None:
        """Ensure the pgvector column + HNSW index exist for this dimension."""
        await self._db.ensure_vector_schema(self._vector_dim)
        logger.info("PgStore ready (dim=%d)", self._vector_dim)

    async def close(self) -> None:
        # No-op: the Database owns the connection pool's lifecycle.
        pass

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    async def upsert_chunks(
        self,
        chunks: list[dict],
        vectors: list[list[float]],
    ) -> list[str]:
        """
        Batch-insert document chunks with their pre-computed embedding
        vectors into the 'chunks' collection.

        Parameters
        ----------
        chunks:
            List of property dicts. Required keys: content, document_id,
            filename, heading, page, chunk_index.
        vectors:
            Corresponding embedding vectors (must match len(chunks)).

        Returns
        -------
        list[str]
            Generated id strings for the inserted rows.
        """
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")

        # [PERF-BATCH] Was one `await cur.execute(...)` per chunk: a full
        # network round-trip each, 200 for a 200-chunk document. psycopg3
        # pipelines executemany() into a single round-trip.
        ids: list[str] = []
        params: list[tuple] = []
        for props, vec in zip(chunks, vectors, strict=True):
            row_id = _uuid.uuid4().hex
            ids.append(row_id)
            params.append((
                row_id, _COLLECTION, props.get("content", ""),
                _as_jsonb(props), _vec_literal(vec),
            ))
        if params:
            async with self._db.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.executemany(
                        """
                        INSERT INTO vector_items (id, collection, content, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        """,
                        params,
                    )
        logger.debug("Inserted %d chunks into vector_items", len(ids))
        return ids

    async def insert(
        self,
        content: str,
        vector: list[float],
        metadata: dict | None = None,
        collection_name: str = _COLLECTION,
    ) -> str:
        """
        Insert a single item into any named collection.

        Used by the MCP weaviate_ingest tool and ConversationMemory archival.
        """
        row_id = _uuid.uuid4().hex
        await self._db.execute(
            """
            INSERT INTO vector_items (id, collection, content, metadata, embedding)
            VALUES (?, ?, ?, ?, ?::vector)
            """,
            (row_id, collection_name, content, _as_jsonb(metadata or {}), _vec_literal(vector)),
        )
        return row_id

    async def delete_document_chunks(self, document_id: str) -> int:
        """Delete all chunks belonging to a document, matched by the
        document_id key inside metadata."""
        cursor = await self._db.execute(
            "DELETE FROM vector_items WHERE collection = ? AND metadata->>'document_id' = ?",
            (_COLLECTION, document_id),
        )
        deleted = cursor.rowcount
        logger.info("Deleted %d chunks for document_id=%s", deleted, document_id)
        return deleted

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def search(
        self,
        vector: list[float],
        limit: int = 5,
        collection_name: str = _COLLECTION,
        where_filter: dict | None = None,
    ) -> list[SearchHit]:
        """
        Vector similarity search over any named collection.

        Used by the MCP weaviate_search tool and ConversationMemory.search().

        where_filter mirrors the old Qdrant-facing shape: a dict with
        `path` (list[str], first element is the metadata key), and
        `valueText`/`valueString`.
        """
        clauses = ["collection = %s"]
        params: list = [collection_name]

        if where_filter:
            prop = (where_filter.get("path") or [""])[0]
            val = where_filter.get("valueText") or where_filter.get("valueString", "")
            if prop and val:
                clauses.append("metadata->>%s = %s")
                params.extend([prop, val])

        where_sql = " AND ".join(clauses)
        vec_param = _vec_literal(vector)
        rows = await _raw_fetchall(
            self._db,
            f"""
            SELECT id, content, metadata, 1 - (embedding <=> %s::vector) AS score
            FROM vector_items
            WHERE {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vec_param, *params, vec_param, limit),
        )
        return [_row_to_hit(r) for r in rows]

    async def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 20,
        alpha: float = 0.75,
    ) -> list[SearchHit]:
        """
        Real hybrid search: dense pgvector similarity + Postgres tsvector
        keyword rank, combined with Reciprocal Rank Fusion.

        `alpha` weights dense vs keyword contributions in the final RRF
        blend (alpha=1.0 -> dense only, alpha=0.0 -> keyword only).
        Retrieves top_k*2 candidates from each side before fusing, so the
        fused top_k has real candidates to draw from rather than starving
        one side if the two rankings barely overlap.
        """
        fetch_n = max(top_k * 2, top_k)
        vec_param = _vec_literal(query_vector)

        # [PERF-GATHER] The dense and keyword queries are independent and
        # each take its own pooled connection. They were awaited
        # sequentially, so latency was dense + keyword; now it is
        # max(dense, keyword). Requires >= 2 free pool connections, which
        # the default pool provides; if the pool is saturated psycopg
        # simply queues, same as before.
        dense_rows, keyword_rows = await _asyncio.gather(
            _raw_fetchall(
                self._db,
                """
                SELECT id, content, metadata, embedding <=> %s::vector AS distance
                FROM vector_items
                WHERE collection = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_param, _COLLECTION, vec_param, fetch_n),
            ),
            _raw_fetchall(
                self._db,
                """
                SELECT id, content, metadata, ts_rank(content_tsv, query) AS rank
                FROM vector_items, plainto_tsquery('english', %s) AS query
                WHERE collection = %s AND content_tsv @@ query
                ORDER BY rank DESC
                LIMIT %s
                """,
                (query_text, _COLLECTION, fetch_n),
            ),
        )

        fused = _rrf_fuse(dense_rows, keyword_rows, alpha=alpha, k=_RRF_K)
        top = fused[:top_k]
        return [_row_to_hit(r, score=score) for r, score in top]

    async def ensure_collection(
        self,
        name: str,
        description: str = "",
        properties: list[dict] | None = None,
    ) -> None:
        """
        Idempotent collection creation. Used by ConversationMemory
        bootstrap. No-op: `vector_items.collection` is just a column
        value, not a schema object -- any collection name is valid the
        moment a row is inserted with it.
        """
        return None

    # ------------------------------------------------------------------
    # Backup (replaces the Qdrant-specific create_snapshot/list_snapshots
    # MCP tool, see backend/mcp/server.py)
    # ------------------------------------------------------------------

    async def create_snapshot(self, snapshot_dir: str) -> str:
        """
        Whole-database pg_dump, timestamped. Semantically broader than
        Qdrant's old per-collection snapshot (this dumps the entire
        consolidated Postgres instance -- chat history, documents, the
        knowledge graph, and vectors together -- not just one collection),
        which is the more useful unit of backup now that everything lives
        in one database anyway.
        """
        import asyncio
        import subprocess
        from datetime import datetime, timezone
        from pathlib import Path

        from pgembed._commands import POSTGRES_BIN_PATH

        Path(snapshot_dir).mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = Path(snapshot_dir) / f"paeka_{stamp}.sql"

        # Not using pgembed's own pg_dump() wrapper: tested directly and
        # it unconditionally prepends a `-D <pgdata>` flag (meant for
        # initdb/pg_ctl, which do take -D) that pg_dump's actual CLI does
        # not accept at all -- it fails with "invalid option -- 'D'"
        # every time. Invoking the bundled binary directly instead.
        pg_dump = Path(POSTGRES_BIN_PATH) / "pg_dump"
        dsn = self._db.pool.conninfo

        def _run() -> None:
            with out_path.open("w") as fh:
                subprocess.run([str(pg_dump), dsn], stdout=fh, check=True)

        await asyncio.to_thread(_run)
        logger.info("Snapshot written: %s", out_path)
        return str(out_path)

    async def list_snapshots(self, snapshot_dir: str) -> list[str]:
        from pathlib import Path

        d = Path(snapshot_dir)
        if not d.exists():
            return []
        return sorted(p.name for p in d.glob("paeka_*.sql"))


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _as_jsonb(props: dict) -> "psycopg.types.json.Jsonb":
    import psycopg.types.json

    return psycopg.types.json.Jsonb(props)


async def _raw_fetchall(db: Database, sql: str, params: tuple) -> list[dict]:
    """Direct pool query using native %s placeholders -- bypasses
    Database.execute()'s `?`-translation, since these queries are
    Postgres-specific (pgvector <=> operator, ts_rank, etc.) and were
    never written for SQLite in the first place."""
    async with db.pool.connection() as conn:
        cursor = await conn.execute(sql, params)
        return await cursor.fetchall()


def _row_to_hit(row: dict, score: float | None = None) -> SearchHit:
    meta = row.get("metadata") or {}
    if score is None:
        score = float(row.get("score", 0.0))
    return SearchHit(
        weaviate_id=str(row["id"]),
        content=row.get("content", ""),
        document_id=meta.get("document_id", ""),
        filename=meta.get("filename", ""),
        heading=meta.get("heading", ""),
        page=int(meta.get("page") or 0),
        chunk_index=int(meta.get("chunk_index") or 0),
        score=score,
        metadata=meta,
    )


def _rrf_fuse(
    dense_rows: list[dict],
    keyword_rows: list[dict],
    alpha: float,
    k: int,
) -> list[tuple[dict, float]]:
    """
    Reciprocal Rank Fusion: score(doc) = sum over lists of weight / (k + rank).
    `alpha` weights the dense list; (1 - alpha) weights the keyword list.
    """
    scores: dict[str, float] = {}
    rows_by_id: dict[str, dict] = {}

    for rank, row in enumerate(dense_rows, start=1):
        rid = str(row["id"])
        rows_by_id[rid] = row
        scores[rid] = scores.get(rid, 0.0) + alpha * (1.0 / (k + rank))

    for rank, row in enumerate(keyword_rows, start=1):
        rid = str(row["id"])
        rows_by_id.setdefault(rid, row)
        scores[rid] = scores.get(rid, 0.0) + (1.0 - alpha) * (1.0 / (k + rank))

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(rows_by_id[rid], score) for rid, score in ranked]
