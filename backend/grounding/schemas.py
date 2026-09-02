"""
backend/grounding/schemas.py
============================
Structured, verified-claim schema for PAEKA's research-note output.

This is the missing layer between "the LLM retrieved some chunks" (already
covered by backend/retrieval + synthesiser.py's document-level citations)
and "every specific claim in the note is anchored to an exact sentence in
the source." synthesiser.py's `_build_citations()` tells you *which file
and page* a passage came from; it does not check that any particular claim
the model asserts is actually present in that passage's text. This module
adds that check.

Categories mirror the note structure already in use in the vault (Phase 1
boundary/assumption mapping, Phase 2 core-content audit, Phase 3 relevance
mapping, Discrepancy Ledger, IEEE-style Validation Status) so output from
this pipeline slots into the same template without reformatting.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ClaimCategory(str, Enum):
    BOUNDARY_ASSUMPTION = "boundary_assumption"   # Phase 1
    CORE_CONTENT = "core_content"                 # Phase 2
    RELEVANCE = "relevance"                       # Phase 3
    DISCREPANCY = "discrepancy"                   # Discrepancy Ledger


class ValidationStatus(str, Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    CONTRADICTED = "contradicted"


class SourceQuote(BaseModel):
    """A single verbatim quote the claim is anchored to."""

    text: str = Field(..., min_length=3, description="Exact substring from the source document.")
    document_id: str
    page: int | None = None
    heading: str | None = None

    @field_validator("text")
    @classmethod
    def _no_ellipsis_stitching(cls, v: str) -> str:
        # A quote built by splicing two non-adjacent sentences with "..."
        # is not verbatim and will not substring-match the source anyway,
        # but fail fast with a clearer error than a verification miss.
        if "..." in v or "…" in v:
            raise ValueError(
                "Quote must be a single contiguous span from the source, "
                "not a spliced/ellipsis-joined composite."
            )
        return v


class GroundedClaim(BaseModel):
    """
    One claim, one or more supporting verbatim quotes, one category.

    A claim with zero verified quotes should never reach the note-writer --
    that gate lives in verifier.py, not here. This schema only enforces
    *shape*: every claim must declare at least one quote to check against.
    """

    claim_text: str = Field(..., min_length=5, description="The claim, in the model's own words.")
    category: ClaimCategory
    quotes: list[SourceQuote] = Field(..., min_length=1)
    status: ValidationStatus = ValidationStatus.UNVERIFIED

    # Populated by verifier.py after checking `quotes` against the actual
    # retrieved passage text. Never set this directly when constructing
    # a claim from LLM output -- it defaults to UNVERIFIED until checked.
    verification_note: str | None = None


class GroundedNote(BaseModel):
    """Full structured output for one source document, pre-render."""

    citekey: str
    title: str
    claims: list[GroundedClaim]

    def unverified_or_contradicted(self) -> list[GroundedClaim]:
        return [c for c in self.claims if c.status != ValidationStatus.VERIFIED]
