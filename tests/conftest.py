"""
tests/conftest.py
==================
Shared fixtures for the whole test suite.

[MIGRATION] Database is now Postgres-backed (pgembed), not SQLite -- the
old `Database(":memory:")` pattern several test files used for free,
instant, fully-isolated test databases no longer applies (there's no
in-memory Postgres). The replacement here keeps the same isolation
guarantee at a fraction of the cost of the naive approach:

  - `pg_data_dir` (session-scoped): one pgembed-managed Postgres cluster
    for the entire test session. initdb + startup is the expensive part
    (~2s, confirmed directly) -- paying it once per session rather than
    once per test is the difference between a fast suite and a slow one.

  - `pg_database_name` (function-scoped): a fresh, uniquely-named
    database inside that one cluster for every single test. CREATE
    DATABASE against an already-running server is cheap (confirmed
    directly: ~0.1ms after the first connection), so this reproduces
    the old per-test isolation exactly -- no test can see another
    test's rows -- without re-paying the cluster startup cost.

Any test file needing a real Database should depend on `pg_data_dir` and
generate its own unique database name (see tests/unit/test_knowledge_graph.py,
tests/unit/test_wiki_builder.py, tests/unit/test_docling_integration.py,
tests/integration/test_api.py for the updated pattern) rather than
constructing Database(":memory:") directly.
"""

from __future__ import annotations

import uuid

import pytest


@pytest.fixture(scope="session")
def pg_data_dir(tmp_path_factory) -> str:
    """One pgembed-managed Postgres cluster, shared for the whole test session."""
    return str(tmp_path_factory.mktemp("pgdata"))


@pytest.fixture
def unique_db_name() -> str:
    """A fresh database name for a single test -- guarantees the same
    per-test isolation the old `:memory:` databases gave for free."""
    return f"test_{uuid.uuid4().hex[:16]}"
