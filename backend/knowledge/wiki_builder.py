"""
backend/knowledge/wiki_builder.py
===================================
"Wiki memory" maintainer agent.

Precomputes a compact, structured markdown knowledge layer -- durable
domain knowledge synthesized from the ingested corpus + knowledge graph --
that the live orchestrator can consult (see backend/agent/deep_orchestrator.py's
wiki_search tool) instead of relying purely on chunk-level retrieval at
query time. Modelled on the "wiki memory" pattern LangChain describes:
https://www.langchain.com/blog/wiki-memory

Why a separate, offline agent instead of giving the live orchestrator
filesystem tools directly
----------------------------------------------------------------------
deepagents' FilesystemBackend (real disk read/write) explicitly documents
itself as inappropriate for agents reachable over an HTTP API -- exactly
what DeepOrchestrator is. Combined with a web_search tool, an agent with
raw disk access is an SSRF/secrets-exfiltration risk (read a `.env`,
"helpfully" include it in a web search). So the split is:

- WikiBuilder (this module): trusted, offline-only, run manually via
  scripts/build_wiki.py. Gets FilesystemBackend, scoped to the wiki
  directory via virtual_mode=True (blocks `..`/absolute-path escapes),
  and read-only tools over the corpus + knowledge graph. Never reachable
  from chat.
- DeepOrchestrator's wiki_search tool: a narrow, read-only, purpose-built
  function (same shape as its existing web_search/graph_search tools),
  not raw file access -- it can only search and return page content, not
  write or traverse arbitrary paths.

v1 scope
--------
Manually triggered only (no auto-rebuild-on-ingest hook yet). The
maintainer agent decides its own topic boundaries -- it explores the
corpus and knowledge graph and chooses however many pages make sense (up
to settings.wiki.max_pages), rather than being forced into one page per
document or one page per KG entity. Every run does a full rebuild of the
wiki directory's content (the agent is instructed to overwrite existing
pages using the current corpus as ground truth, rather than growing
without bound across runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.knowledge.graph import KnowledgeGraphRepository
from backend.shared.config import Settings
from backend.shared.database import Database
from backend.shared.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """\
You are the wiki maintainer for PAEKA, a personal knowledge assistant.

Your job: explore the ingested document corpus and knowledge graph using \
the read-only tools available to you, then write a small set of focused, \
well-organized markdown wiki pages to the filesystem (write_file/read_file/\
ls/edit_file are all scoped to the wiki directory -- you cannot write \
anywhere else).

Process:
1. Call list_documents() and graph_stats() first to get the lay of the land.
2. Decide the topic boundaries yourself -- group related material into \
coherent pages (e.g. by subject area, by algorithm/technique family, by \
project). Do not default to one page per document or one page per graph \
entity unless that's genuinely the right granularity for what you find.
3. Read source material with read_document() and explore relationships \
with graph_neighbours() / list_kg_nodes() as needed to write pages that \
synthesize and connect information, not just restate a single document.
4. Write each page as its own markdown file (slug.md, lowercase, hyphens, \
no spaces) with a frontmatter block at the top:
   ---
   title: <page title>
   sources: [<document ids and/or kg entity ids this page draws from>]
   ---
   followed by the markdown body.
5. Stay within a budget of at most {max_pages} pages -- consolidate rather \
than fragment if you're approaching that limit.
6. ALWAYS finish by writing index.md at the wiki root: a bullet list, one \
line per page, in the form `- [slug.md] Title -- one-line description`. \
This is the only file another tool will read to decide which pages to \
open, so keep descriptions specific and keyword-rich.

This is a full rebuild: treat the current corpus as ground truth and \
overwrite existing pages rather than accumulating stale ones across runs. \
When you believe the wiki accurately reflects the current corpus, stop.
"""


def _build_tools(kg: KnowledgeGraphRepository, db: Database) -> list:
    """
    Read-only tools over the corpus + knowledge graph for the maintainer
    agent to explore with. Deliberately narrow and read-only -- this
    agent's write access is scoped to the wiki directory via its
    FilesystemBackend, not through these tools.
    """

    async def list_documents() -> str:
        """List all successfully ingested documents (id, filename, chunk count)."""
        rows = await db.fetchall(
            "SELECT id, filename, chunk_count FROM documents WHERE status='ready' ORDER BY filename"
        )
        if not rows:
            return "No ingested documents found."
        return "\n".join(f"- {r['id']}: {r['filename']} ({r['chunk_count']} chunks)" for r in rows)

    async def read_document(document_id: str, max_chars: int = 8000) -> str:
        """
        Read a document's content by concatenating its chunks in order.
        Truncated to max_chars (default 8000) to keep context manageable
        -- call again with a smaller/larger budget if needed.
        """
        rows = await db.fetchall(
            "SELECT content, heading FROM chunks WHERE document_id=? ORDER BY chunk_index",
            (document_id,),
        )
        if not rows:
            return f"No chunks found for document_id={document_id}."
        parts = []
        for r in rows:
            if r["heading"]:
                parts.append(f"## {r['heading']}\n{r['content']}")
            else:
                parts.append(r["content"])
        text = "\n\n".join(parts)
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n[... truncated, {len(text) - max_chars} more chars]"
        return text

    async def graph_stats() -> str:
        """Summary of the knowledge graph: node/edge counts and entity-type breakdown."""
        s = await kg.stats()
        types = ", ".join(f"{k}={v}" for k, v in s["types"].items()) or "none"
        return f"{s['nodes']} nodes, {s['edges']} edges. Types: {types}"

    async def list_kg_nodes(entity_type: str = "", limit: int = 50) -> str:
        """
        List knowledge-graph entities, optionally filtered by entity_type
        (e.g. 'Algorithm', 'Concept', 'Person' -- see graph_stats() for
        the types actually present). Capped at `limit` results.
        """
        nodes = await kg.list_nodes(entity_type=entity_type or None)
        if not nodes:
            return f"No nodes found (entity_type={entity_type or 'any'})."
        shown = nodes[:limit]
        lines = [f"- {n.id}: {n.label} ({n.entity_type}) -- {n.description}" for n in shown]
        suffix = f"\n[... {len(nodes) - limit} more, narrow with entity_type]" if len(nodes) > limit else ""
        return "\n".join(lines) + suffix

    async def graph_neighbours(entity_label: str) -> str:
        """
        Find entities directly connected to the named entity (1 hop, both
        directions). Use to understand how a topic relates to others
        before deciding whether it deserves its own page or a section
        within a broader one.
        """
        node = await kg.find_node_by_label(entity_label)
        if node is None:
            return f"No entity found with label '{entity_label}'."
        outgoing, incoming = await kg.get_neighbours(node.id)
        lines = [f"{node.label} ({node.entity_type}): {node.description}"]
        for e in outgoing:
            target = await kg.get_node(e.target_id)
            lines.append(f"  --{e.relation_type}--> {target.label if target else e.target_id}")
        for e in incoming:
            source = await kg.get_node(e.source_id)
            lines.append(f"  <--{e.relation_type}-- {source.label if source else e.source_id}")
        return "\n".join(lines)

    return [list_documents, read_document, graph_stats, list_kg_nodes, graph_neighbours]


class WikiBuilder:
    """
    Builds/rebuilds the wiki-memory markdown layer. See module docstring
    for the trust-boundary rationale (offline-only, scoped filesystem
    access) and v1 scope (manual trigger, agent-chosen topic boundaries).
    """

    def __init__(self, agent: Any, wiki_dir: Path, max_steps: int) -> None:
        self._agent = agent
        self.wiki_dir = wiki_dir
        self._max_steps = max_steps

    @classmethod
    def create(cls, settings: Settings, db: Database) -> "WikiBuilder":
        from langchain_ollama import ChatOllama
        from deepagents import create_deep_agent
        from deepagents.backends import FilesystemBackend

        wiki_dir = Path(settings.wiki.wiki_dir)
        wiki_dir.mkdir(parents=True, exist_ok=True)

        # Mirrors backend/api/app.py's ChatOllama construction (native
        # /api/chat endpoint, not the OpenAI-compat /v1 layer) -- see that
        # file's comment for why the "/v1" suffix is stripped.
        base_url = settings.llm.base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[: -len("/v1")]
        model = ChatOllama(
            model=settings.llm.model,
            base_url=base_url,
            temperature=0.3,  # lower than the chat default -- synthesis/organization, not conversation
            num_predict=4096,
            client_kwargs={"timeout": 180.0},
        )

        kg = KnowledgeGraphRepository(db)
        tools = _build_tools(kg, db)

        # virtual_mode=True is what actually enforces the scoping -- it
        # blocks `..`/absolute-path traversal outside root_dir. Without
        # it, root_dir only affects relative-path resolution and provides
        # no containment at all (see FilesystemBackend's own docstring).
        backend = FilesystemBackend(root_dir=wiki_dir, virtual_mode=True)

        agent = create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=_SYSTEM_PROMPT.format(max_pages=settings.wiki.max_pages),
            backend=backend,
            # No subagents, no HITL interrupt_on -- this agent is trusted
            # and offline-only by construction (see module docstring).
        )

        logger.info(
            "wiki_builder.ready",
            wiki_dir=str(wiki_dir),
            max_pages=settings.wiki.max_pages,
            max_steps=settings.wiki.max_exploration_steps,
        )
        return cls(agent=agent, wiki_dir=wiki_dir, max_steps=settings.wiki.max_exploration_steps)

    async def run(self) -> dict:
        """
        Run one full wiki rebuild. Returns a summary dict: pages written
        (filenames under wiki_dir after the run) and whether index.md
        exists.
        """
        logger.info("wiki_builder.run_started", wiki_dir=str(self.wiki_dir))

        try:
            await self._agent.ainvoke(
                {"messages": [{"role": "user", "content": "Rebuild the wiki now."}]},
                config={"recursion_limit": self._max_steps},
            )
        except Exception as exc:
            logger.error("wiki_builder.run_failed", error_type=type(exc).__name__, error=str(exc))
            raise

        pages = sorted(p.name for p in self.wiki_dir.glob("*.md") if p.name != "index.md")
        has_index = (self.wiki_dir / "index.md").exists()

        logger.info(
            "wiki_builder.run_completed",
            page_count=len(pages),
            has_index=has_index,
            pages=pages,
        )
        if not has_index:
            logger.warning(
                "wiki_builder.missing_index",
                reason="agent finished without writing index.md -- wiki_search's lookup will fall "
                       "back to scanning page filenames, which is slower and less accurate",
            )

        return {"pages": pages, "has_index": has_index, "wiki_dir": str(self.wiki_dir)}
