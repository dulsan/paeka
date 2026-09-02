"""
backend/grounding/claim_store.py
=================================
Transactional, audited writes for GroundedClaims against the pgembed
instance. This is what makes "ACID-tracked subagent honesty-checking"
concrete rather than aspirational:

  - Every claim write happens inside an explicit transaction
    (conn.transaction() -- see backend/shared/database.py's `pool`
    property, added specifically for this kind of multi-statement,
    non-autocommit use).
  - A critic callback runs *inside* that transaction, before commit.
    If it rejects the claim, the transaction rolls back -- the claim
    never lands in the `claims` table at all.
  - Every attempt (accepted or rejected) is recorded in `claim_audit`,
    written in its own, separately-committed transaction, so the audit
    trail survives regardless of the outcome of the claims-table write.
    This is deliberate: if the audit row were inside the same rolled-back
    transaction, a rejected claim would leave no trace, and "catch
    mistakes and keep the model honest" would have nothing to check
    against.

Usage (see the module docstring's __main__ block for a runnable example):

    store = ClaimStore(db)
    await store.ensure_schema()
    result = await store.write_claim(note_id, claim, critic=my_critic_fn)
    # result.accepted is True/False; result.claim_id set only if accepted
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable

from backend.grounding.schemas import GroundedClaim, ValidationStatus

if TYPE_CHECKING:
    # Import-time dependency on the real repo's Database class is
    # intentionally deferred to type-checking only: this module is
    # tested standalone (see tests/) against a fake with the same
    # public surface (.pool, .execute, .fetchall), and only needs the
    # real backend.shared.database.Database to exist when actually
    # dropped into the paeka checkout.
    from backend.shared.database import Database

logger = logging.getLogger(__name__)

# Critic signature: given a claim already verified against source text,
# decide whether it's worth committing (e.g. reject UNVERIFIED claims
# outright, or apply additional domain checks). Returning (False, reason)
# rejects; (True, "") accepts.
CriticFn = Callable[[GroundedClaim], Awaitable[tuple[bool, str]]]

_DDL = [
    """
    CREATE TABLE IF NOT EXISTS claims (
        id              UUID PRIMARY KEY,
        note_id         TEXT NOT NULL,
        claim_text      TEXT NOT NULL,
        category        TEXT NOT NULL,
        status          TEXT NOT NULL,
        quotes          JSONB NOT NULL,
        committed_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS claim_audit (
        id              UUID PRIMARY KEY,
        note_id         TEXT NOT NULL,
        claim_text      TEXT NOT NULL,
        accepted        BOOLEAN NOT NULL,
        reason          TEXT NOT NULL DEFAULT '',
        verification    TEXT,
        attempted_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_claim_audit_note_id ON claim_audit(note_id)",
    "CREATE INDEX IF NOT EXISTS idx_claims_note_id ON claims(note_id)",
]


@dataclass
class WriteResult:
    accepted: bool
    reason: str
    claim_id: str | None = None


async def default_critic(claim: GroundedClaim) -> tuple[bool, str]:
    """Minimum-bar critic: refuse anything not already VERIFIED by
    verifier.py. Replace/wrap this with a richer critic (e.g. an LLM
    call that checks the claim against sibling claims for internal
    contradiction) -- the transactional guarantee doesn't care what the
    critic does internally, only that it returns before commit."""
    if claim.status != ValidationStatus.VERIFIED:
        return False, claim.verification_note or "Claim not verified against source text."
    return True, ""


class ClaimStore:
    def __init__(self, db: "Database") -> None:
        self._db = db

    async def ensure_schema(self) -> None:
        for stmt in _DDL:
            await self._db.execute(stmt)

    async def write_claim(
        self,
        note_id: str,
        claim: GroundedClaim,
        critic: CriticFn = default_critic,
    ) -> WriteResult:
        claim_id = str(uuid.uuid4())
        accepted = False
        reason = ""

        # --- Transactional attempt: rolls back entirely on rejection ---
        # _RejectedByCritic is caught here (not left to propagate) so the
        # durable audit write below always runs, whether the claim was
        # accepted or rolled back. psycopg's conn.transaction() performs
        # the rollback itself when the exception passes through it; this
        # try/except only stops it from also escaping write_claim.
        pool = self._db.pool
        try:
            async with pool.connection() as conn:
                async with conn.transaction():
                    accepted, reason = await critic(claim)
                    if accepted:
                        await conn.execute(
                            """
                            INSERT INTO claims (id, note_id, claim_text, category, status, quotes)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            """,
                            (
                                claim_id,
                                note_id,
                                claim.claim_text,
                                claim.category.value,
                                claim.status.value,
                                json.dumps([q.model_dump() for q in claim.quotes]),
                            ),
                        )
                    else:
                        # Raising here (rather than a plain early-return)
                        # is what makes conn.transaction() roll back. A
                        # plain return would still skip the INSERT above,
                        # but explicit rollback-via-exception is the
                        # pattern that stays correct once this critic
                        # grows side effects (e.g. scratch-row writes)
                        # that also need to be undone atomically.
                        raise _RejectedByCritic(reason)
        except _RejectedByCritic as exc:
            accepted = False
            reason = str(exc)

        # --- Durable audit row, independent transaction, always written ---
        await self._db.execute(
            """
            INSERT INTO claim_audit (id, note_id, claim_text, accepted, reason, verification)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                str(uuid.uuid4()),
                note_id,
                claim.claim_text,
                accepted,
                reason,
                claim.verification_note,
            ),
        )

        return WriteResult(accepted=accepted, reason=reason, claim_id=claim_id if accepted else None)

    async def audit_trail(self, note_id: str) -> list[dict]:
        """Everything ever attempted for a note, accepted or not --
        this is what a critic/reviewer subagent (or you) queries to see
        what the model tried to claim and why something was rejected."""
        return await self._db.fetchall(
            "SELECT * FROM claim_audit WHERE note_id = %s ORDER BY attempted_at",
            (note_id,),
        )


class _RejectedByCritic(Exception):
    """Internal control-flow exception: triggers conn.transaction()'s
    rollback. Caught nowhere on purpose within write_claim -- psycopg's
    transaction context manager itself catches it, rolls back, and
    re-raises, so write_claim's `async with` block below needs its own
    try/except to keep going and log the audit row."""
