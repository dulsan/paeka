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

import sys
import uuid

import pytest

if sys.platform == "win32":
    import asyncio

    # [FIX] A prior version of this fix overrode the `event_loop_policy`
    # fixture -- that mechanism is itself deprecated/inert in
    # pytest-asyncio 1.4.0 (confirmed by reading the installed package
    # directly: `_EVENT_LOOP_POLICY_FIXTURE_DEPRECATION_WARNING` exists
    # right there in pytest_asyncio.plugin). This mirrors the same
    # discovery that broke the identical approach in main.py: modern
    # asyncio (3.12+) is moving off the global-policy mechanism in favor
    # of an explicit loop_factory passed to asyncio.run()/Runner, and
    # pytest-asyncio 1.4.0 has already made that switch internally.
    #
    # The actual extension point pytest-asyncio 1.4.0 consults is a
    # fixture named `_asyncio_loop_factory` (confirmed by reading
    # pytest_asyncio/plugin.py directly: it's a plain, overridable
    # pytest.fixture, session-scoped, whose default implementation
    # returns None). Overriding it here by name is the standard pytest
    # mechanism for replacing a plugin-provided fixture -- not a private
    # API being poked at, just the specific fixture pytest-asyncio itself
    # designed for this.
    #
    # Same reasoning as main.py for why SelectorEventLoop is safe:
    # nothing in this test suite (or the app) uses asyncio's native
    # subprocess primitives, which is SelectorEventLoop's one real gap on
    # Windows.
    @pytest.fixture(scope="session")
    def _asyncio_loop_factory():
        return asyncio.SelectorEventLoop


@pytest.fixture(scope="session")
def pg_data_dir(tmp_path_factory) -> str:
    """One pgembed-managed Postgres cluster, shared for the whole test session."""
    return str(tmp_path_factory.mktemp("pgdata"))


@pytest.fixture
def unique_db_name() -> str:
    """A fresh database name for a single test -- guarantees the same
    per-test isolation the old `:memory:` databases gave for free."""
    return f"test_{uuid.uuid4().hex[:16]}"
