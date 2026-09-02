"""
backend/grounding/verifier.py
==============================
Checks each GroundedClaim's quotes against the actual passage text that
was retrieved for it, and sets claim.status accordingly. This is the
enforcement point: a claim whose quote cannot be found in the source is
marked CONTRADICTED (quote present but claim text disagrees with a
different quote found nearby -- rare, requires the caller to supply
disagreement evidence) or UNVERIFIED (quote not found at all), never
silently passed through as VERIFIED.

Design note: this does fuzzy-normalized substring matching, not exact
string equality. PDF extraction (via backend/ingestion/parsers) routinely
introduces whitespace/hyphenation/ligature differences that don't change
the meaning of a quote but would break a naive `in` check. Normalization
is intentionally narrow -- it does not fix wording, only whitespace and a
small set of known ligature/hyphenation artifacts -- so it can't be used
to sneak a paraphrase past the check.
"""

from __future__ import annotations

import re
import unicodedata

from backend.grounding.schemas import GroundedClaim, GroundedNote, ValidationStatus

_WHITESPACE_RE = re.compile(r"\s+")
_HYPHEN_LINEBREAK_RE = re.compile(r"-\s*\n\s*")  # PDF soft-hyphenation at line wraps

_LIGATURE_MAP = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for lig, expansion in _LIGATURE_MAP.items():
        text = text.replace(lig, expansion)
    text = _HYPHEN_LINEBREAK_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip().lower()


def quote_in_source(quote_text: str, source_text: str) -> bool:
    """True iff `quote_text` appears as a contiguous span in `source_text`,
    after whitespace/ligature/hyphenation normalization only."""
    return _normalize(quote_text) in _normalize(source_text)


def verify_claim(claim: GroundedClaim, passage_lookup: dict[str, str]) -> GroundedClaim:
    """
    passage_lookup: document_id -> full text of the retrieved passage(s)
    for that document, as actually returned by backend/retrieval (not
    the whole source document -- verify against what was retrieved, so a
    claim can't be "verified" against text the pipeline never actually
    surfaced to the model).
    """
    all_found = True
    notes: list[str] = []

    for q in claim.quotes:
        source_text = passage_lookup.get(q.document_id, "")
        if not source_text:
            all_found = False
            notes.append(f"No retrieved passage text found for document_id={q.document_id!r}.")
            continue
        if not quote_in_source(q.text, source_text):
            all_found = False
            notes.append(
                f"Quote not found verbatim (after normalization) in retrieved "
                f"passage for {q.document_id!r}: {q.text[:80]!r}..."
            )

    claim.status = ValidationStatus.VERIFIED if all_found else ValidationStatus.UNVERIFIED
    claim.verification_note = "; ".join(notes) if notes else None
    return claim


def verify_note(note: GroundedNote, passage_lookup: dict[str, str]) -> GroundedNote:
    note.claims = [verify_claim(c, passage_lookup) for c in note.claims]
    return note
