"""
backend/agent/deep_orchestrator.py
====================================
deepagents-based orchestrator for PAEKA.

Architecture
------------
The orchestrator is the top-level agent created via ``create_deep_agent()``.
It has direct access to three externally-visible tools (web_search,
graph_search, qdrant_ingest) which are gated by HITL approval before
execution. Read-only local retrieval is delegated to a RAG sub-agent that
wraps the existing ``AgenticRAGPipeline`` (Planner → Retriever → Critic →
Synthesiser in backend/agent/graph.py) -- those tool calls happen inside
the sub-agent and are not surfaced to the orchestrator's HITL middleware,
which is intentional: local retrieval doesn't need human approval.

                ┌─────────────────────────────────────────┐
                │          DeepOrchestrator (HITL)         │
                │                                          │
                │  tools (gated):                          │
                │    web_search ───── interrupt_on ─► HOLD │
                │    graph_search ─── interrupt_on ─► HOLD │
                │    qdrant_ingest ── interrupt_on ─► HOLD │
                │    wiki_search ──── interrupt_on ─► HOLD │
                │                                          │
                │  subagents (ungated):                    │
                │    rag_researcher ──► AgenticRAGPipeline │
                │      (qdrant_search, falkor traverse      │
                │       all happen inside the sub-agent)   │
                └─────────────────────────────────────────┘

wiki_search reads a separately-maintained "wiki memory" layer -- curated
markdown pages synthesised from the corpus + knowledge graph by
backend/knowledge/wiki_builder.py (run manually via scripts/build_wiki.py,
not by this orchestrator). It is a narrow, read-only local file lookup,
not raw filesystem access -- see _make_wiki_tool()'s docstring for why
the maintainer agent and the live orchestrator are kept as separate
trust boundaries.

HITL resume protocol (API consumers)
-------------------------------------
1. POST /api/agent/deep  → may return {"interrupted": true,
                                       "thread_id": "...",
                                       "pending": [...]}
2. POST /api/agent/deep/resume  → body: {"thread_id": "...",
                                         "decisions": [{"type": "approve"}]}
   Resume types: "approve" | "reject" | "edit" (edit also needs "args" key).

Transition note
---------------
The existing ReActGraph (react_graph.py) and tool_graph.py are intentionally
kept as fallback paths during this transition -- they are the /api/agent/react
and /api/agent/tool routes respectively. The new orchestrator is exposed
at /api/agent/deep. Once the deep path has been verified in production,
react_graph.py and tool_graph.py will be removed (Step 6 plan, step 2).

Middleware stack (see _build_middleware())
-------------------------------------------
- ToolHealingMiddleware (always on): when web_search/graph_search/
  qdrant_ingest fail, the model gets a structured note (args, exception,
  a traceback tail) back on its next turn instead of the run just
  erroring out, capped at _TOOL_HEALING_MAX_ATTEMPTS consecutive failures
  per tool before the model is told to stop retrying it. See
  backend/agent/tool_healing.py for the full rationale.
- CodeInterpreterMiddleware (best-effort, from langchain-quickjs): lets
  the model write short JS orchestration scripts that call a task()
  global to fan out to `subagents` (currently just rag_researcher)
  instead of one task-tool call per dispatch -- "dynamic subagents".
  Only added when langchain-quickjs is importable and there's at least
  one subagent; degrades to a log line otherwise. `ptc` (programmatic
  tool calling) is deliberately left disabled so the three HITL-gated
  direct tools stay reachable only through the normal, approval-checked
  path -- see _build_middleware()'s docstring for why.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from backend.shared.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pydantic input/output schemas
# ---------------------------------------------------------------------------

class OrchestratorInput(BaseModel):
    """Input to DeepOrchestrator.run()."""

    query: str = Field(..., min_length=1, max_length=16_000)
    conversation_id: str = Field(default="")
    thread_id: str = Field(
        default="",
        description=(
            "LangGraph checkpoint thread ID.  Leave blank to start a new "
            "thread; supply the ID returned by a previous interrupted run "
            "when resuming."
        ),
    )


class OrchestratorOutput(BaseModel):
    """Output from DeepOrchestrator.run()."""

    answer: str
    thread_id: str
    interrupted: bool = False
    pending: list[dict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Sub-agent: RAG researcher (wraps existing AgenticRAGPipeline)
# ---------------------------------------------------------------------------


def _build_rag_state():
    """Construct the TypedDict state class for the RAG sub-agent's LangGraph."""
    # Annotated and add_messages must be resolvable in the class body's
    # global scope so LangGraph's get_type_hints() can evaluate them at
    # runtime. Importing inside the function and then using them as
    # annotations works only if the same names exist in the *enclosing
    # module* globals -- so we inject them into the module namespace.
    import sys as _sys
    import typing as _typing
    from typing_extensions import TypedDict
    _mod = _sys.modules[__name__]
    if not hasattr(_mod, "Annotated"):
        _mod.Annotated = _typing.Annotated          # type: ignore[attr-defined]
    if not hasattr(_mod, "_add_messages_marker"):
        _mod._add_messages_marker = add_messages    # type: ignore[attr-defined]

    class _RAGState(TypedDict):
        messages: "Annotated[list, _add_messages_marker]"

    # Patch __annotations__ to use the already-resolved runtime values
    # (bypasses the forward-ref string evaluation entirely).
    import typing
    _RAGState.__annotations__["messages"] = typing.Annotated[list, add_messages]
    return _RAGState


def build_rag_subagent(pipeline) -> dict:
    """
    Wrap an ``AgenticRAGPipeline`` instance as a ``CompiledSubAgent`` dict
    for ``create_deep_agent(subagents=[...])``.

    The sub-agent receives a ``HumanMessage`` (the delegated task text from
    the orchestrator) and returns an ``AIMessage`` with the RAG answer.
    Internal retrieval (qdrant_search, graph_search) is entirely opaque to
    the orchestrator -- it runs inside this sub-agent's LangGraph node and
    is NOT surfaced to the HITL middleware.

    Parameters
    ----------
    pipeline:
        An ``AgenticRAGPipeline`` instance (from backend/agent/graph.py).
    """
    State = _build_rag_state()

    async def _rag_node(state: State) -> dict:
        # Extract the last human message as the query for the RAG pipeline.
        last_human = next(
            (m for m in reversed(state["messages"])
             if isinstance(m, HumanMessage)),
            None,
        )
        if last_human is None:
            return {"messages": [AIMessage(content="No query provided to RAG sub-agent.")]}

        try:
            result = await pipeline.run(query=last_human.content)
            answer = result.get("answer", "No answer returned from RAG pipeline.")
        except Exception as exc:
            logger.error(
                "rag_subagent.pipeline_error",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            answer = f"Error running RAG pipeline: {exc}"

        return {"messages": [AIMessage(content=answer)]}

    builder = StateGraph(State)
    builder.add_node("rag", _rag_node)
    builder.set_entry_point("rag")
    builder.add_edge("rag", END)
    runnable = builder.compile()

    return {
        "name": "rag_researcher",
        "description": (
            "Answers questions using the local knowledge base (vector + graph RAG). "
            "Runs a multi-hop Planner → Retriever → Critic → Synthesiser pipeline "
            "over ingested documents. Use this sub-agent for any question about "
            "documents, papers, or technical content that has been ingested into PAEKA. "
            "Do NOT use for current events or real-time information -- use web_search instead."
        ),
        "runnable": runnable,
    }


# ---------------------------------------------------------------------------
# Orchestrator tools (thin MCP wrappers, gated by HITL)
# ---------------------------------------------------------------------------

def _make_mcp_tools(mcp_url: str, falkor=None) -> list:
    """
    Build the three HITL-gated tool callables the orchestrator is directly
    equipped with.  Each one is a thin async wrapper over mcp.client.call_tool
    with Pydantic-validated args, so the tool schema surfaced to the LLM and
    the enforcement boundary around call_tool are consistent (TOOL_ARG_SCHEMAS
    from tools/schemas.py owns both).

    These are plain async functions -- deepagents accepts them directly via
    its ``tools`` parameter, and langchain wraps them internally.

    Each wrapper routes call_tool()'s result through raise_on_mcp_error()
    before returning it. call_tool() itself never raises -- it catches its
    own failures into a "[MCP ERROR] ..." string precisely so a plain
    ReAct tool_node can surface it as an ordinary ToolMessage (see
    backend/mcp/client.py). But ToolHealingMiddleware (wired in below, in
    DeepOrchestrator.create()) only intercepts *raised* exceptions -- a
    returned error string just looks like a successful call to it. Passing
    the result through raise_on_mcp_error() converts that sentinel back
    into a ToolExecutionError so the healing middleware can see, count,
    and structure the failure for the model.
    """
    from backend.mcp.client import call_tool
    from backend.tools.schemas import tools_in_groups
    from backend.agent.tool_healing import raise_on_mcp_error

    web_allowed = tools_in_groups(["web"])
    retrieval_allowed = tools_in_groups(["retrieval"])

    async def web_search(query: str, num_results: int = 3) -> str:
        """
        Search the web (DuckDuckGo) for current information not available
        in the local knowledge base. Use for recent events, latest versions,
        or anything that post-dates the ingested documents.

        Args:
            query: Search query string.
            num_results: Number of results to return (1-10, default 3).
        """
        args = {"query": query, "num_results": num_results}
        result = await call_tool("web_search", args, mcp_url=mcp_url, allowed_tools=web_allowed)
        return raise_on_mcp_error("web_search", args, result)

    async def graph_search(entity: str, max_hops: int = 2) -> str:
        """
        Traverse the knowledge graph from a named entity to find related
        entities up to max_hops away. Use for "how is X related to Y" or
        "what connects to X" questions -- finds multi-hop relationships
        that a single text search would miss.

        Args:
            entity: Entity label to start from (e.g. 'Transformer', 'BERT').
            max_hops: Traversal depth (1-4, default 2).
        """
        args = {"entity": entity, "max_hops": max_hops}
        result = await call_tool("graph_search", args, mcp_url=mcp_url, allowed_tools=retrieval_allowed)
        return raise_on_mcp_error("graph_search", args, result)

    async def qdrant_ingest(content: str, metadata: str = "") -> str:
        """
        Add new content to the local knowledge base (vector store). Use
        when the user explicitly asks to save, remember, or store something
        for future retrieval. Requires human approval before executing.

        Args:
            content: Text content to ingest.
            metadata: Optional JSON metadata string (e.g. source URL or title).
        """
        args = {"content": content, "metadata": metadata}
        result = await call_tool("qdrant_ingest", args, mcp_url=mcp_url, allowed_tools=retrieval_allowed)
        return raise_on_mcp_error("qdrant_ingest", args, result)

    return [web_search, graph_search, qdrant_ingest]


def _make_wiki_tool(wiki_dir: str):
    """
    Build the wiki_search tool: a narrow, read-only lookup over the
    wiki-memory markdown layer (backend/knowledge/wiki_builder.py), not
    raw filesystem access. Deliberately shaped like the MCP tools above
    (plain async function, structured errors via ToolExecutionError) so
    it participates in the same HITL gating and tool-healing middleware.

    Lookup strategy: prefer index.md (written by the maintainer agent as
    a "- [slug.md] Title -- description" bullet list) and keyword-match
    against it first, since that's fast and the maintainer agent wrote
    those descriptions specifically to be matchable. Falls back to
    scanning page filenames + a content snippet if index.md is missing
    or matched nothing -- slower, but the wiki is still useful before a
    maintainer run has produced a clean index.
    """
    root = Path(wiki_dir)
    _INDEX_LINK_RE = re.compile(r"\[([\w\-./]+\.md)\]")
    from backend.agent.tool_healing import ToolExecutionError

    def _read(page: Path, query: str) -> str:
        try:
            return page.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ToolExecutionError(
                "wiki_search", {"query": query}, f"failed reading wiki page {page.name}: {exc}", cause=exc
            ) from exc

    async def wiki_search(query: str) -> str:
        """
        Search PAEKA's wiki-memory layer -- curated markdown pages
        synthesised from the ingested corpus and knowledge graph (see
        backend/knowledge/wiki_builder.py), organised by topic rather
        than raw chunks. Prefer this over web_search for anything about
        material that may already have been ingested.

        Args:
            query: Keywords describing the topic to look up.
        """
        if not root.exists() or not any(root.glob("*.md")):
            return "The wiki hasn't been built yet (run scripts/build_wiki.py first)."

        terms = [t.lower() for t in query.split() if t]
        if not terms:
            return "Empty query -- provide keywords to search for."

        candidates: list[Path] = []
        index_path = root / "index.md"
        if index_path.exists():
            for line in _read(index_path, query).splitlines():
                if any(t in line.lower() for t in terms):
                    match = _INDEX_LINK_RE.search(line)
                    if match:
                        page = root / match.group(1)
                        if page.exists():
                            candidates.append(page)

        if not candidates:
            for page in sorted(root.glob("*.md")):
                if page.name == "index.md":
                    continue
                head = _read(page, query)[:300].lower()
                if any(t in page.name.lower() or t in head for t in terms):
                    candidates.append(page)

        if not candidates:
            return f"No wiki pages matched '{query}'."

        results = []
        for page in candidates[:3]:
            text = _read(page, query)
            if len(text) > 4000:
                text = text[:4000] + f"\n\n[... truncated, {len(text) - 4000} more chars]"
            results.append(f"## {page.name}\n{text}")
        return "\n\n---\n\n".join(results)

    return wiki_search


def _make_obsidian_tools(settings) -> list:
    """
    Build tools bridging the deep orchestrator to an Obsidian vault via
    the "Local REST API" plugin's built-in MCP server -- see
    backend/mcp/obsidian_client.py's module docstring for the manual
    setup this requires in Obsidian, and backend/shared/config.py's
    ObsidianSettings for the tool_names mapping (adjustable without code
    changes if your installed server names its tools differently).

    Read operations (search/list/read a note) are ungated -- same trust
    level as PAEKA's own local retrieval tools, not requiring approval.
    append_note is HITL-gated (in _INTERRUPT_ON below): it writes into
    your actual personal vault, which is exactly the kind of side effect
    this codebase requires human sign-off for elsewhere (qdrant_ingest).

    v1 scope: read + append only. Heading/block-targeted patch editing
    (Obsidian's "patch_content"-style tools) is not wired up yet --
    append covers "add this to my vault" without the extra complexity of
    exposing arbitrary in-place edits of existing notes to the model.
    """
    from backend.agent.tool_healing import raise_on_error_prefix
    from backend.mcp.obsidian_client import ERROR_PREFIX, call_obsidian_tool

    cfg = settings.obsidian
    names = cfg.tool_names

    async def _call(logical_name: str, args: dict) -> str:
        mcp_tool_name = names.get(logical_name, logical_name)
        result = await call_obsidian_tool(
            mcp_tool_name, args, mcp_url=cfg.mcp_url, api_key=cfg.api_key, verify_tls=cfg.verify_tls
        )
        return raise_on_error_prefix(f"obsidian_{logical_name}", args, result, ERROR_PREFIX)

    async def obsidian_search(query: str) -> str:
        """
        Full-text search across your Obsidian vault. Use to find notes
        related to a topic before reading one in full.

        Args:
            query: Search text.
        """
        return await _call("search", {"query": query})

    async def obsidian_read_note(path: str) -> str:
        """
        Read the full content of a note in your Obsidian vault.

        Args:
            path: Vault-relative path to the note (e.g. 'Projects/Paeka.md').
        """
        return await _call("read_note", {"filepath": path})

    async def obsidian_list_vault(directory: str = "") -> str:
        """
        List files/folders in your Obsidian vault. Leave directory empty
        for the vault root, or give a vault-relative folder path to list
        its contents.

        Args:
            directory: Vault-relative folder path, or "" for the root.
        """
        if directory:
            return await _call("list_dir", {"dirpath": directory})
        return await _call("list_vault", {})

    async def obsidian_append_note(path: str, content: str) -> str:
        """
        Append content to a note in your Obsidian vault (creating it if
        it doesn't exist). Requires human approval before executing.

        Args:
            path: Vault-relative path to the note (e.g. 'Inbox/from-paeka.md').
            content: Markdown content to append.
        """
        return await _call("append_note", {"filepath": path, "content": content})

    return [obsidian_search, obsidian_read_note, obsidian_list_vault, obsidian_append_note]


# ---------------------------------------------------------------------------
# DeepOrchestrator
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are PAEKA, a precise, research-grade AI assistant. You have access to:

1. **rag_researcher sub-agent** — Use this for any question about ingested \
documents, papers, code, or technical content. It runs multi-hop retrieval \
over the local knowledge base.

2. **wiki_search** (requires approval) — Use for questions about broader topics \
or how concepts relate, before falling back to raw retrieval. It searches curated, \
topic-organised summary pages synthesised from the ingested corpus and knowledge \
graph, rather than raw chunks. If it hasn't been built yet or has no match, fall \
back to rag_researcher / graph_search.

3. **web_search** (requires approval) — Use for current events, recent \
releases, or anything post-dating the knowledge base. Human approval is \
required before this executes.

4. **graph_search** (requires approval) — Use to explore entity relationships \
in the knowledge graph ("how is X connected to Y"). Human approval is required \
before this executes.

5. **qdrant_ingest** (requires approval) — Use ONLY when the user explicitly \
asks to save or remember something. Human approval is required before this executes.

Guidelines:
- Prefer wiki_search or rag_researcher for knowledge-base questions before trying web_search.
- Be explicit about uncertainty. Cite sources when you can.
- If a tool call is rejected by the human, explain why you were going to use \
it and offer alternatives.

IMPORTANT -- you also have built-in file tools (ls, read_file, write_file, \
edit_file, and a todo list) that did not come from the list above. These \
operate on your own private, ephemeral scratchpad for planning within this \
conversation only -- they are NOT connected to the user's Obsidian vault, \
the wiki, or any real files on disk, and nothing written there persists or \
is visible to the user. If the user asks you to check, list, read, or \
search "your tools", "the filesystem", "the vault", or anything file-shaped, \
that almost always means the numbered tools above (especially obsidian_* if \
available, see below) -- not ls/read_file/write_file. Reach for those built-in \
file tools only for your own multi-step task planning, never as a stand-in \
for the user's actual files.
"""

_OBSIDIAN_PROMPT_ADDENDUM = """

6. **obsidian_search / obsidian_read_note / obsidian_list_vault** — Use to \
search or read the user's personal Obsidian vault (their own notes and \
research material, separate from the ingested knowledge base and the wiki). \
These do not require approval.

7. **obsidian_append_note** (requires approval) — Use ONLY when the user \
explicitly asks you to save or write something into their vault. Human \
approval is required before this executes. Never write to the vault \
unprompted -- these are the user's personal notes, not agent scratch space.

Reminder: your built-in ls/read_file/write_file/edit_file tools are your \
own private scratchpad, NOT the vault. "Check your Obsidian tools" or "list \
the vault" means obsidian_list_vault, not ls. If you're unsure which the \
user means, prefer the obsidian_* tools -- they're almost always what's \
actually being asked for.
"""

_INTERRUPT_ON: dict[str, bool] = {
    "web_search": True,
    "graph_search": True,
    "qdrant_ingest": True,
    "wiki_search": True,
    "obsidian_append_note": True,
}

# Default number of consecutive same-tool failures the model is allowed
# before ToolHealingMiddleware stops handing the call back and tells it
# to give up. Chosen to give the model a couple of real chances to
# correct its own arguments without letting a stuck loop burn unbounded
# rounds against a genuinely broken tool.
_TOOL_HEALING_MAX_ATTEMPTS = 3


def _summarization_trigger_tokens(context_window: int, max_tokens: int, safety_margin: int = 512) -> int:
    """
    Pure calculation, kept separate from _build_summarization_middleware()
    so it's testable without reaching into SummarizationMiddleware's
    internals (its `trigger` config is delegated to a private
    langchain-core helper, not a stable public attribute -- not something
    to assert against directly).
    """
    return max(512, context_window - max_tokens - safety_margin)


def _build_summarization_middleware(settings, model):
    """
    A SummarizationMiddleware instance tuned for this deployment's actual
    (approximate) context window, overriding create_deep_agent()'s
    default in place (matches by .name -- see _apply_custom_middleware in
    deepagents.graph, verified against the 0.7.0 source).

    Trigger is an absolute token count, not a fraction of the context
    window: fraction-based triggers rely on the middleware correctly
    knowing the model's real context size, which for a locally-served
    Ollama model isn't something this codebase can introspect reliably
    (see LLMSettings.context_window's docstring -- it's a configured
    approximation, not a measured value). An absolute count with an
    explicit safety margin degrades more predictably if that estimate is
    off in either direction.

    summary_prompt is deliberately left at deepagents' default rather
    than a custom research-specific one -- its docstring flags the
    `<messages>` marker as a load-bearing contract with upstream
    langchain, and hand-rolling a replacement without being certain of
    that contract risks silently breaking summarization rather than
    tuning it.
    """
    from deepagents.backends import StateBackend
    from deepagents.middleware.summarization import SummarizationMiddleware

    trigger_tokens = _summarization_trigger_tokens(settings.llm.context_window, settings.llm.max_tokens)
    logger.info(
        "deep_orchestrator.summarization_configured",
        context_window=settings.llm.context_window,
        max_tokens=settings.llm.max_tokens,
        trigger_tokens=trigger_tokens,
    )
    return SummarizationMiddleware(
        model=model,
        backend=StateBackend(),
        trigger=("tokens", trigger_tokens),
    )


def _build_middleware(subagents: list[dict], settings, model) -> list:
    """
    Assemble the orchestrator's middleware stack.

    Always includes:
    - ToolHealingMiddleware (bounded, LLM-driven tool-call recovery --
      see backend/agent/tool_healing.py).
    - TodoListMiddleware (deepagents 0.7 made this opt-in rather than
      default -- re-enabled explicitly here since Paeka matches
      LangChain's own stated criteria for keeping it: a UI-facing
      surface where a visible plan matters, doing multi-step RAG).
    - A SummarizationMiddleware tuned to this deployment's configured
      context window (overrides create_deep_agent()'s untuned default
      in place -- see _build_summarization_middleware()).

    Adds dynamic-subagent dispatch (a QuickJS code interpreter the model
    can write short orchestration scripts against, calling a built-in
    task() global to fan out to `subagents` without one task-tool call
    per dispatch) when both langchain-quickjs is installed AND there's at
    least one subagent to dispatch to -- dynamic dispatch is pointless
    with none.

    Degrades gracefully (logs and skips) if langchain-quickjs isn't
    installed, matching this codebase's existing pattern for optional
    dependencies (see backend/knowledge/falkor_store.py's Windows
    fallback). This is a real possibility here: langchain-quickjs's
    native quickjs-rs backend ships prebuilt wheels only for a subset of
    CPython versions/platforms as of writing -- if none matches the
    running interpreter, pip has nothing to install and this import
    fails. The orchestrator still works fine without it, just without
    dynamic (code-driven) subagent fan-out; single subagent calls via the
    normal `task` tool are unaffected either way.

    Deliberately NOT passed here: `ptc` (programmatic tool calling), which
    would expose tool callables directly inside the JS sandbox. This
    orchestrator's three direct tools (web_search, graph_search,
    qdrant_ingest) are HITL-gated via `interrupt_on` -- PTC calls execute
    through the interpreter's own bridge, bypassing that per-dispatch
    approval gate entirely (confirmed in langchain_quickjs's own
    CodeInterpreterMiddleware docstring). Leaving `ptc` unset keeps those
    three tools reachable only through the normal, HITL-checked path;
    only the already-ungated `rag_researcher` subagent gets code-driven
    dispatch.
    """
    from backend.agent.tool_healing import ToolHealingMiddleware
    from langchain.agents.middleware import TodoListMiddleware

    middleware: list = [
        ToolHealingMiddleware(max_attempts=_TOOL_HEALING_MAX_ATTEMPTS),
        TodoListMiddleware(),
        _build_summarization_middleware(settings, model),
    ]

    if not subagents:
        logger.info("deep_orchestrator.dynamic_subagents_skipped", reason="no subagents registered")
        return middleware

    try:
        from langchain_quickjs import CodeInterpreterMiddleware
    except ImportError as exc:
        logger.warning(
            "deep_orchestrator.dynamic_subagents_unavailable",
            reason="langchain-quickjs not installed (or no compatible wheel for this "
                   "Python/platform)",
            error=str(exc),
        )
        return middleware

    middleware.append(CodeInterpreterMiddleware())  # subagents=True is the default
    logger.info("deep_orchestrator.dynamic_subagents_enabled")
    return middleware


class DeepOrchestrator:
    """
    Top-level orchestrator wrapping ``create_deep_agent()``.

    Create via ``DeepOrchestrator.create(app_state, settings)`` in the
    FastAPI lifespan (app.py step 11) -- not by direct construction, since
    it depends on lifespan-managed services (RAG pipeline, MCP URL, Falkor).

    Thread-safety: LangGraph's MemorySaver is per-instance, so each
    ``DeepOrchestrator`` instance owns its own checkpoint store. Create once
    at app startup and share across requests via ``app.state.deep_orchestrator``.
    """

    def __init__(
        self,
        agent,                 # CompiledStateGraph from create_deep_agent()
        checkpointer,          # MemorySaver
        settings,              # Settings
    ) -> None:
        self._agent = agent
        self._checkpointer = checkpointer
        self._settings = settings

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        app_state,
        settings,
        mcp_url: str = "http://localhost:8000/mcp",
    ) -> "DeepOrchestrator":
        """
        Build and return a configured ``DeepOrchestrator``.

        Called once in app.py lifespan step 11 after all other services
        are initialised.  Degrades gracefully when optional services
        (RAG pipeline, Falkor) aren't available -- the orchestrator still
        works with just direct tools.
        """
        from deepagents import create_deep_agent

        chat_ollama = getattr(app_state, "chat_ollama", None)
        if chat_ollama is None:
            raise RuntimeError(
                "DeepOrchestrator.create() requires app.state.chat_ollama "
                "(ChatOllama instance built in app.py step 3)."
            )

        # Tools -- thin MCP wrappers, gated by HITL
        falkor = getattr(app_state, "kg_falkor", None)
        tools = _make_mcp_tools(mcp_url=mcp_url, falkor=falkor)
        tools.append(_make_wiki_tool(wiki_dir=settings.wiki.wiki_dir))
        if settings.obsidian.enabled:
            tools.extend(_make_obsidian_tools(settings))
            logger.info("deep_orchestrator.obsidian_tools_enabled", mcp_url=settings.obsidian.mcp_url)
        else:
            logger.info("deep_orchestrator.obsidian_tools_disabled", reason="settings.obsidian.enabled is False")

        # Sub-agents
        subagents = []
        rag_pipeline = getattr(app_state, "agent_pipeline", None)
        if rag_pipeline is not None:
            subagents.append(build_rag_subagent(rag_pipeline))
            logger.info("deep_orchestrator.rag_subagent_attached")
        else:
            logger.warning(
                "deep_orchestrator.rag_subagent_unavailable",
                reason="app.state.agent_pipeline not set -- orchestrator will rely on direct tools only",
            )

        checkpointer = MemorySaver()
        middleware = _build_middleware(subagents=subagents, settings=settings, model=chat_ollama)

        system_prompt = _SYSTEM_PROMPT
        if settings.obsidian.enabled:
            system_prompt += _OBSIDIAN_PROMPT_ADDENDUM

        agent = create_deep_agent(
            model=chat_ollama,
            tools=tools,
            system_prompt=system_prompt,
            middleware=middleware,
            subagents=subagents if subagents else None,
            interrupt_on=_INTERRUPT_ON,
            checkpointer=checkpointer,
        )

        logger.info(
            "deep_orchestrator.ready",
            tools=[t.__name__ for t in tools],
            subagents=[s["name"] for s in subagents],
            middleware=[type(m).__name__ for m in middleware],
        )
        return cls(agent=agent, checkpointer=checkpointer, settings=settings)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, inp: OrchestratorInput) -> OrchestratorOutput:
        """
        Execute one turn of the orchestrator.

        Returns immediately if the orchestrator is interrupted waiting for
        HITL approval -- ``output.interrupted`` will be True and
        ``output.pending`` will contain the tool calls requiring review.
        The caller should then call ``resume()`` with the thread_id and
        human decisions.
        """
        from backend.shared.logging import bind_context
        if inp.conversation_id:
            bind_context(conversation_id=inp.conversation_id)

        thread_id = inp.thread_id or _new_thread_id()
        config = {"configurable": {"thread_id": thread_id}}

        try:
            result = await self._agent.ainvoke(
                {"messages": [HumanMessage(content=inp.query)]},
                config=config,
            )
        except Exception as exc:
            logger.error(
                "deep_orchestrator.run_failed",
                thread_id=thread_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return OrchestratorOutput(
                answer=f"Orchestrator error: {exc}",
                thread_id=thread_id,
            )

        return _parse_result(result, thread_id)

    async def resume(
        self,
        thread_id: str,
        decisions: list[dict],
    ) -> OrchestratorOutput:
        """
        Resume an interrupted orchestrator run.

        Parameters
        ----------
        thread_id:
            Thread ID from the interrupted ``OrchestratorOutput``.
        decisions:
            List of decision dicts.  Each must have a ``"type"`` key with
            value ``"approve"`` | ``"reject"`` | ``"edit"``.  Edit decisions
            also need an ``"args"`` key with the corrected tool arguments.

        Example
        -------
        ::

            await orchestrator.resume(
                thread_id="abc123",
                decisions=[{"type": "approve"}],
            )
        """
        from langgraph.types import Command

        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = await self._agent.ainvoke(
                Command(resume={"decisions": decisions}),
                config=config,
            )
        except Exception as exc:
            logger.error(
                "deep_orchestrator.resume_failed",
                thread_id=thread_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return OrchestratorOutput(
                answer=f"Resume error: {exc}",
                thread_id=thread_id,
            )

        return _parse_result(result, thread_id)

    async def get_trace(self, thread_id: str) -> list[dict]:
        """
        Return the full message trace for a thread: every human/ai/tool
        message the checkpointer has recorded, as plain JSON-serialisable
        dicts. Used by GET /api/agent/deep/trace/{thread_id} (built for
        the Obsidian side panel, but generically useful for anything
        wanting visibility into what the orchestrator actually did, not
        just the final answer).

        ToolHealingMiddleware's healed-failure notes show up here like
        any other tool result (status="error") since healing works
        entirely through the ordinary message history rather than a
        separate log -- see backend/agent/tool_healing.py's module
        docstring. Subagent (rag_researcher) internals are not broken
        out separately here -- only the top-level orchestrator's own
        message history is visible; the subagent's own reasoning happens
        inside its `task` tool call and is not part of this thread's
        checkpointed state.

        Returns an empty list (not an error) for an unknown thread_id --
        nothing checkpointed yet under that id looks the same as an
        empty trace to a caller.
        """
        config = {"configurable": {"thread_id": thread_id}}
        try:
            snapshot = await self._agent.aget_state(config)
        except Exception as exc:
            logger.error(
                "deep_orchestrator.trace_fetch_failed",
                thread_id=thread_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return []

        values = getattr(snapshot, "values", None) or {}
        messages = values.get("messages", [])
        return [_message_to_trace_event(m) for m in messages]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_thread_id() -> str:
    import uuid
    return uuid.uuid4().hex[:16]


def _role_of(message: Any) -> str:
    if isinstance(message, HumanMessage):
        return "human"
    if isinstance(message, AIMessage):
        return "ai"
    if isinstance(message, ToolMessage):
        return "tool"
    if isinstance(message, SystemMessage):
        return "system"
    return type(message).__name__


def _message_to_trace_event(message: Any) -> dict:
    """
    Serialise one LangChain message into a plain, JSON-friendly dict for
    DeepOrchestrator.get_trace(). tool_calls is populated for AI messages
    that requested tool calls; name/tool_call_id/status are populated for
    ToolMessages (status is "success"/"error" -- see
    backend/agent/tool_healing.py for how "error" ToolMessages get here).
    """
    content = message.content if isinstance(message.content, str) else str(message.content)
    tool_calls = getattr(message, "tool_calls", None) or []
    return {
        "role": _role_of(message),
        "content": content,
        "name": getattr(message, "name", None),
        "tool_call_id": getattr(message, "tool_call_id", None),
        "status": getattr(message, "status", None),
        "tool_calls": [
            {"name": tc.get("name"), "args": tc.get("args", {}), "id": tc.get("id")}
            for tc in tool_calls
        ],
    }


def _parse_result(result: dict, thread_id: str) -> OrchestratorOutput:
    """
    Convert a raw LangGraph result dict into an ``OrchestratorOutput``,
    handling both the normal-completion and interrupted cases.
    """
    if "__interrupt__" in result:
        pending = []
        for interrupt in result["__interrupt__"]:
            val = interrupt.value if hasattr(interrupt, "value") else interrupt
            if isinstance(val, dict):
                for req in val.get("action_requests", []):
                    pending.append({
                        "tool": req.get("name", "unknown"),
                        "args": req.get("args", {}),
                        "description": req.get("description", ""),
                        "allowed_decisions": next(
                            (
                                cfg.get("allowed_decisions", ["approve", "reject"])
                                for cfg in val.get("review_configs", [])
                                if cfg.get("action_name") == req.get("name")
                            ),
                            ["approve", "reject"],
                        ),
                    })
        return OrchestratorOutput(
            answer="",
            thread_id=thread_id,
            interrupted=True,
            pending=pending,
        )

    messages = result.get("messages", [])
    last_ai = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
        None,
    )
    return OrchestratorOutput(
        answer=last_ai.content if last_ai else "No answer generated.",
        thread_id=thread_id,
    )
