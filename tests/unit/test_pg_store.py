"""
tests/unit/test_pg_store.py
=============================
End-to-end tests for backend.retrieval.pg_store.PgStore against a real
pgembed-managed Postgres instance -- the piece of this migration users
will actually feel: document search, the RAG hybrid-search fusion,
document deletion on re-ingest, and the named-collection API the MCP
tools and ConversationMemory archival use.

Deliberately real vectors and real Postgres, not mocks: the entire
motivation for switching to Reciprocal Rank Fusion instead of trying to
rescue Qdrant's old alpha-weighting scheme was that dense cosine scores
and keyword ts_rank scores live on incomparable scales -- the only way to
actually verify the fused ranking makes sense is to run both queries for
real and check the combined order, not to assert two mocked lists got
concatenated correctly.
"""

from __future__ import annotations

import random

import pytest

from backend.shared.database import Database
from backend.retrieval.pg_store import PgStore

_DIM = 8


def _vec(seed: int, dim: int = _DIM) -> list[float]:
    rng = random.Random(seed)
    return [rng.random() for _ in range(dim)]


@pytest.fixture
async def db(pg_data_dir, unique_db_name):
    d = Database(pg_data_dir, database=unique_db_name)
    await d.connect()
    yield d
    await d.close()


@pytest.fixture
async def store(db):
    s = PgStore(db, vector_dim=_DIM)
    await s.connect()
    return s


# ---------------------------------------------------------------------------
# upsert_chunks / dense search -- the document ingestion + retrieval path
# ---------------------------------------------------------------------------

async def test_upsert_chunks_returns_one_id_per_chunk(store):
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H1", "page": 1,
         "chunk_index": 0, "content": "reinforcement learning basics"},
        {"document_id": "d1", "filename": "a.pdf", "heading": "H2", "page": 2,
         "chunk_index": 1, "content": "policy gradient methods"},
    ]
    ids = await store.upsert_chunks(chunks, [_vec(0), _vec(1)])
    assert len(ids) == 2
    assert len(set(ids)) == 2  # unique ids, not duplicated


async def test_upsert_chunks_rejects_mismatched_lengths(store):
    with pytest.raises(ValueError):
        await store.upsert_chunks([{"content": "a"}], [_vec(0), _vec(1)])


async def test_dense_search_finds_nearest_vector(store):
    """A query vector identical to a stored chunk's vector should rank
    that chunk first -- the most basic correctness check for pgvector
    cosine distance ordering."""
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "about cats and kittens"},
        {"document_id": "d2", "filename": "b.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "about postgres and pgvector"},
    ]
    vectors = [_vec(1), _vec(2)]
    await store.upsert_chunks(chunks, vectors)

    hits = await store.search(vector=vectors[1], limit=2)
    assert hits[0].document_id == "d2"
    assert hits[0].content.startswith("about postgres")


async def test_search_respects_limit(store):
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H", "page": i,
         "chunk_index": i, "content": f"chunk number {i}"}
        for i in range(5)
    ]
    vectors = [_vec(i) for i in range(5)]
    await store.upsert_chunks(chunks, vectors)

    hits = await store.search(vector=vectors[0], limit=2)
    assert len(hits) == 2


# ---------------------------------------------------------------------------
# hybrid_search -- dense (pgvector) + keyword (tsvector) fused with RRF.
# This directly replaces the old dead hybrid_search() stub that never
# actually combined anything.
# ---------------------------------------------------------------------------

async def test_hybrid_search_keyword_match_outranks_unrelated_vector_neighbor(store):
    """The core case hybrid search exists for: a chunk that's a strong
    keyword match but a weak vector match should still surface near the
    top, because dense-only search would miss it."""
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "the quarterly report covers pgvector adoption metrics"},
        {"document_id": "d2", "filename": "b.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "completely unrelated content about baking bread"},
    ]
    # Deliberately give the *keyword match* a vector far from the query,
    # and the *unrelated* chunk a vector close to the query -- if hybrid
    # search only used dense similarity, chunk d2 would win.
    query_vec = _vec(100)
    vectors = [_vec(999), query_vec]
    await store.upsert_chunks(chunks, vectors)

    hits = await store.hybrid_search(
        query_text="pgvector adoption metrics",
        query_vector=query_vec,
        top_k=2,
        alpha=0.5,
    )
    assert hits[0].document_id == "d1", (
        "keyword-relevant chunk should outrank a dense-only neighbor once "
        "RRF blends in the keyword signal"
    )


async def test_hybrid_search_alpha_zero_is_keyword_only(store):
    """alpha=0.0 should produce the same ranking as pure keyword search --
    a direct check that the RRF weighting actually responds to alpha."""
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "the target keyword phrase appears here"},
        {"document_id": "d2", "filename": "b.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "no relevant words at all"},
    ]
    query_vec = _vec(1)
    # d2's vector is deliberately closer to the query than d1's.
    vectors = [_vec(500), query_vec]
    await store.upsert_chunks(chunks, vectors)

    hits = await store.hybrid_search(
        query_text="target keyword phrase", query_vector=query_vec, top_k=2, alpha=0.0
    )
    assert hits[0].document_id == "d1"


async def test_hybrid_search_returns_empty_for_no_matches(store):
    hits = await store.hybrid_search(query_text="nonexistent", query_vector=_vec(0), top_k=5)
    assert hits == []


# ---------------------------------------------------------------------------
# delete_document_chunks -- the re-ingestion / document-deletion path
# ---------------------------------------------------------------------------

async def test_delete_document_chunks_only_removes_that_document(store):
    chunks = [
        {"document_id": "d1", "filename": "a.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "doc one content"},
        {"document_id": "d2", "filename": "b.pdf", "heading": "H", "page": 1,
         "chunk_index": 0, "content": "doc two content"},
    ]
    vectors = [_vec(1), _vec(2)]
    await store.upsert_chunks(chunks, vectors)

    deleted = await store.delete_document_chunks("d1")
    assert deleted == 1

    remaining = await store.search(vector=vectors[1], limit=10)
    assert all(h.document_id == "d2" for h in remaining)
    assert len(remaining) == 1


async def test_delete_document_chunks_is_idempotent(store):
    deleted = await store.delete_document_chunks("nonexistent-doc")
    assert deleted == 0


# ---------------------------------------------------------------------------
# Named collections (generic insert/search) -- the path the MCP
# qdrant_ingest/qdrant_search tools and ConversationMemory archival use
# ---------------------------------------------------------------------------

async def test_named_collection_insert_and_search(store):
    v = _vec(42)
    point_id = await store.insert(
        content="user prefers dark roast coffee",
        vector=v,
        metadata={"source": "agent"},
        collection_name="memory",
    )
    hits = await store.search(vector=v, limit=1, collection_name="memory")
    assert hits[0].weaviate_id == point_id
    assert hits[0].content == "user prefers dark roast coffee"


async def test_collections_are_isolated_from_each_other(store):
    v = _vec(1)
    await store.insert(content="in chunks collection", vector=v, collection_name="chunks")
    await store.insert(content="in memory collection", vector=v, collection_name="memory")

    memory_hits = await store.search(vector=v, limit=10, collection_name="memory")
    assert all(h.content == "in memory collection" for h in memory_hits)


async def test_search_with_metadata_filter(store):
    v = _vec(5)
    await store.insert(content="matches filter", vector=v,
                        metadata={"user_id": "u1"}, collection_name="memory")
    await store.insert(content="does not match", vector=v,
                        metadata={"user_id": "u2"}, collection_name="memory")

    hits = await store.search(
        vector=v, limit=10, collection_name="memory",
        where_filter={"path": ["user_id"], "valueText": "u1"},
    )
    assert len(hits) == 1
    assert hits[0].content == "matches filter"


# ---------------------------------------------------------------------------
# Snapshot / backup (replaces the Qdrant per-collection snapshot MCP tool)
# ---------------------------------------------------------------------------

async def test_snapshot_create_and_list(store, tmp_path):
    await store.insert(content="something to back up", vector=_vec(0))

    path = await store.create_snapshot(str(tmp_path))
    assert path.endswith(".sql")

    with open(path) as f:
        dump = f.read()
    assert "vector_items" in dump

    names = await store.list_snapshots(str(tmp_path))
    assert len(names) == 1


async def test_list_snapshots_empty_directory(store, tmp_path):
    names = await store.list_snapshots(str(tmp_path / "does-not-exist-yet"))
    assert names == []
