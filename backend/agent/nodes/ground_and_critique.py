"""
backend/agent/nodes/ground_and_critique.py
============================================
Extracts GroundedClaims from approved_passages using the same
raw-JSON-prompt + manual-parse convention as
backend/knowledge/extractor.py (this repo does not use LangChain's
with_structured_output anywhere -- matching that existing convention
rather than introducing a second one), then verifies every claim against
the actual retrieved text and writes it through ClaimStore's
transactional, audited path before the idea_critique skill ever sees it.

The extraction prompt is deliberately doctorate-committee-strict: it asks
for less, not more. A claim with no exact quote is dropped, not
loosely-quoted. Confidence language in the source (hedged, contested,
preliminary) must be preserved, not flattened into a confident assertion.
Self-declared caveats in the source ("the authors state this comparison
is not fair", "explicitly scoped to X", etc.) are extracted as their own
DISCREPANCY-category claims, not folded silently into the main claim --
losing that distinction is exactly the kind of quiet overclaiming this
node exists to prevent.
"""

from __future__ import annotations

import json
import logging

from backend.agent.state import GraphState
from backend.grounding.claim_store import ClaimStore, default_critic
from backend.grounding.schemas import (
    ClaimCategory,
    GroundedClaim,
    GroundedNote,
    SourceQuote,
    ValidationStatus,
)
from backend.grounding.verifier import verify_note
from backend.llm.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Extraction prompt
# ---------------------------------------------------------------------------
#
# Doctorate-level standard, stated explicitly rather than assumed: every
# claim answers the question "would a committee member accept this
# sentence as written, given only the excerpt below, with no benefit of
# the doubt?" If not, the claim is dropped or reworded to what the
# excerpt actually supports -- it is not softened with hedge-words while
# keeping the original overclaim.

_EXTRACTION_PROMPT = """\
You are extracting claims from a source document excerpt for a doctoral-
level research log. The standard is: every claim must be defensible to a
skeptical committee member who has ONLY the excerpt below, not the whole
paper and not your background knowledge of the field.

ALLOWED CATEGORIES (use exactly these strings):
- "boundary_assumption": scope limits, stated assumptions, what the
  source explicitly does NOT claim or cover.
- "core_content": a substantive finding, method, or result the source
  presents as its own contribution.
- "relevance": how this excerpt connects to work outside itself --
  ONLY extract this if the excerpt itself states the connection; do not
  infer relevance the excerpt does not state.
- "discrepancy": the source's OWN stated caveats, limitations, disputes
  with other work, self-corrections, or acknowledged unresolved
  questions -- e.g. "the authors state this comparison is not fair",
  "explicitly scoped to non-convex, twice-differentiable objectives only",
  "the survey disputes its own reviewed proof's core assumption".
  If the excerpt hedges, disputes itself, or admits a limitation, that
  belongs here as its own claim -- do not fold it into a core_content
  claim and lose the hedge.

HARD RULES
- Every claim needs at least one quote copied EXACTLY (character-for-
  character) from the excerpt below. If you cannot find an exact
  supporting span, do not include the claim -- do not paraphrase-and-
  call-it-a-quote, and do not stitch two non-adjacent sentences together
  with "...".
- Preserve the source's own hedging language. If the excerpt says
  "may", "appears to", "the authors suggest", "is contested", your
  claim_text must carry that qualifier -- do not upgrade it to an
  unqualified statement.
- Do not invent a relevance or implication the excerpt does not state
  itself, however plausible it seems from general knowledge.
- If the excerpt contradicts something earlier in the same document
  (visible in this excerpt), or states that a common assumption in the
  field does NOT hold for it, extract that explicitly as "discrepancy",
  not silently.
- Fewer, well-grounded claims are strictly preferred over more,
  loosely-grounded ones.

Respond ONLY with a valid JSON object in exactly this format (no markdown
fences, no preamble, no trailing commentary):
{{
  "claims": [
    {{
      "claim_text": "...",
      "category": "boundary_assumption" | "core_content" | "relevance" | "discrepancy",
      "quotes": [
        {{"text": "...", "document_id": "{document_id}", "page": null, "heading": null}}
      ]
    }}
  ]
}}

SOURCE EXCERPT (document_id={document_id}):
{text}
"""


async def ground_and_critique_node(state: GraphState) -> GraphState:
    """
    LangGraph node. Reads state["approved_passages"] (already filtered by
    the existing retrieval critic -- see backend/agent/graph.py), extracts
    GroundedClaims per source document, verifies them against the actual
    retrieved text, and writes each through the transactional ClaimStore.

    Expects state["llm"] (LLMProvider), state["claim_store"] (ClaimStore),
    and state["note_id"] (citekey or similar stable identifier for this
    note) to already be present -- inject these the same way other nodes
    receive their dependencies (see graph.py's node-construction closures).
    """
    passages = state.get("approved_passages", [])
    llm: LLMProvider = state["llm"]
    claim_store: ClaimStore = state["claim_store"]
    note_id: str = state["note_id"]

    by_doc: dict[str, list[str]] = {}
    for p in passages:
        by_doc.setdefault(p["source"], []).append(p["text"])

    all_claims: list[GroundedClaim] = []
    passage_lookup: dict[str, str] = {}

    for document_id, texts in by_doc.items():
        joined = "\n\n---\n\n".join(texts)
        passage_lookup[document_id] = joined

        prompt = _EXTRACTION_PROMPT.format(document_id=document_id, text=joined)
        raw = await llm.complete(
            [{"role": "user", "content": prompt}],
            max_tokens=2000,
            temperature=0.0,  # doctorate-strict extraction: no creative slack
        )

        claims = _parse_claims(raw, document_id)
        all_claims.extend(claims)

    note = GroundedNote(citekey=note_id, title=state.get("note_title", note_id), claims=all_claims)
    note = verify_note(note, passage_lookup)

    write_results = []
    for claim in note.claims:
        result = await claim_store.write_claim(note_id, claim, critic=default_critic)
        write_results.append(result)

    unresolved = note.unverified_or_contradicted()
    if unresolved:
        logger.warning(
            "%d of %d extracted claims for note '%s' failed verification "
            "and were rolled back (not written to the claims table); see "
            "claim_audit for details.",
            len(unresolved), len(note.claims), note_id,
        )

    return {
        **state,
        "grounded_note": note,
        "claim_write_results": write_results,
    }


def _parse_claims(raw: str, document_id: str) -> list[GroundedClaim]:
    """Mirrors backend/knowledge/extractor.py's _parse_response: strip
    markdown fences if the model added them anyway, parse JSON, validate
    via Pydantic. A malformed or empty response yields zero claims for
    this document rather than raising -- one bad extraction call should
    not abort the whole note, and zero claims for a document is a
    legitimate (if disappointing) outcome, not an error state."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.rsplit("```", 1)[0].strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Extraction response for document '%s' was not valid JSON; skipping.", document_id)
        return []

    claims: list[GroundedClaim] = []
    for raw_claim in data.get("claims", []):
        try:
            quotes = [
                SourceQuote(
                    text=q["text"],
                    document_id=q.get("document_id", document_id),
                    page=q.get("page"),
                    heading=q.get("heading"),
                )
                for q in raw_claim.get("quotes", [])
            ]
            claim = GroundedClaim(
                claim_text=raw_claim["claim_text"],
                category=ClaimCategory(raw_claim["category"]),
                quotes=quotes,
                status=ValidationStatus.UNVERIFIED,  # verify_note() sets the real status
            )
            claims.append(claim)
        except (KeyError, ValueError) as exc:
            logger.warning(
                "Dropping one malformed claim from document '%s': %s", document_id, exc
            )
            continue

    return claims
