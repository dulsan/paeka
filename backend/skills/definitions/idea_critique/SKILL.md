---
name = "idea_critique"
description = "Structured critique of candidate research ideas generated from ingested sources, gated on the ClaimStore's verified-claim audit trail."
tags = ["research", "critique", "prioritisation", "grounding"]
temperature = 0.0
---

## Idea Critique Mode

Use this after the agent has generated one or more candidate research
directions from retrieved/ingested material (typically right after the
Synthesiser node, before anything gets written to Obsidian).

### Pipeline position

```
Planner → Retriever → Critic (retrieval quality) → Synthesiser
                                                        │
                                                        ▼
                                          GroundedClaim extraction
                                          (backend/grounding/schemas.py)
                                                        │
                                                        ▼
                                          verify_note() against retrieved
                                          passage text
                                          (backend/grounding/verifier.py)
                                                        │
                                                        ▼
                                          ClaimStore.write_claim()
                                          -- transactional, audited
                                          (backend/grounding/claim_store.py)
                                                        │
                                                        ▼
                                          idea_critique skill (this file)
                                          -- reads the audit trail,
                                             cannot invoke Pursue on
                                             anything unverified
                                                        │
                                                        ▼
                                          obsidian_append_note
                                          (only if Pursue/Park, with the
                                           grounding table intact)
```

### Output template (one per candidate idea)

```markdown
### Idea: <one-line statement>

**Grounding**

| claim_id | claim | status |
|---|---|---|
| <uuid from claim_audit> | <claim text> | verified / unverified / contradicted |

**Novelty check:** <what's already been tried, with a note/section citation
if this vault already has one; "no existing note found" if genuinely new>

**Critique:**
- Failure modes: ...
- What would have to be true: ...
- Cost to find out: ...

**Falsification design:** <smallest experiment that would kill this idea
quickly, or "none identified -- not ready" if you can't name one>

**Verdict:** Pursue / Park (blocked on: ...) / Reject (reason: ...)
```

### Gate condition (enforced by the skill's system prompt, not just convention)

Verdict may only be **Pursue** if every row in the Grounding table shows
`status = verified`. If any row shows `unverified` or `contradicted`, the
maximum permitted verdict is **Park**, with the blocking claim named
explicitly -- e.g. "Park: claim <id> ('DE converges for this landscape
class') is unverified against retrieved text; re-check against the primary
source before treating this as a green light."

This is what turns "must support all its claims" from a style preference
into something a critic subagent can actually check: the verdict is
mechanically constrained by what's in `claim_audit`, not just by the
model's stated confidence.
