"""
backend/api/routes/openai_compat.py
=====================================
OpenAI-compatible /v1/chat/completions and /v1/models endpoints.

Changes from v0.11.3:
  [FIX-A] Tool calling now works end-to-end with Terax.

          The previous implementation ignored the `tools` and `tool_choice`
          fields in the request, so the model would generate tool calls as
          raw text (e.g. {"path": "."}) instead of structured tool_calls.

          Now:
          1. `tools`, `tool_choice`, `parallel_tool_calls` are forwarded
             directly to llama.cpp which handles the function-calling grammar.
          2. Non-streaming responses parse `tool_calls` from the llama.cpp
             response and return them in proper OpenAI format.
          3. Streaming responses detect tool call deltas and forward them
             correctly so Terax can accumulate the tool call arguments.

          The tool EXECUTION still happens in Terax — PAEKA's role here is
          purely as a pass-through that formats the protocol correctly.

  [FIX-B] response_model=None on the route (FastAPI Union type fix, retained).
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(tags=["openai-compat"])


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class OAIFunction(BaseModel):
    name: str
    description: str | None = None
    parameters: dict | None = None
    strict: bool | None = None


class OAITool(BaseModel):
    type: str = "function"
    function: OAIFunction


class OAIToolChoice(BaseModel):
    type: str = "function"
    function: dict | None = None


class OAIMessage(BaseModel):
    role: str
    content: str | list | None = None
    name: str | None = None
    tool_calls: list | None = None
    tool_call_id: str | None = None


class OAIChatRequest(BaseModel):
    model: str = "paeka-model"
    messages: list[OAIMessage]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: list[str] | str | None = None
    n: int = 1
    user: str | None = None
    # Tool calling fields — forwarded directly to llama.cpp
    tools: list[OAITool] | None = None
    tool_choice: str | OAIToolChoice | None = None
    parallel_tool_calls: bool | None = None


class OAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OAIFunctionCall(BaseModel):
    name: str
    arguments: str


class OAIToolCall(BaseModel):
    id: str
    type: str = "function"
    function: OAIFunctionCall


class OAIChoice(BaseModel):
    index: int
    message: OAIMessage
    finish_reason: str = "stop"


class OAIStreamDelta(BaseModel):
    role: str | None = None
    content: str | None = None
    tool_calls: list | None = None


class OAIStreamChoice(BaseModel):
    index: int
    delta: OAIStreamDelta
    finish_reason: str | None = None


class OAIChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OAIChoice]
    usage: OAIUsage = Field(default_factory=OAIUsage)


class OAIStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OAIStreamChoice]


class OAIModelEntry(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "paeka"


class OAIModelList(BaseModel):
    object: str = "list"
    data: list[OAIModelEntry]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_image_part(part: Any) -> bool:
    """True for the various spellings clients use for an image content part."""
    return isinstance(part, dict) and part.get("type") in {
        "image_url", "input_image", "image",
    }


def _flatten_content(content: Any, vision_enabled: bool = False) -> Any:
    """
    Collapse an OpenAI "content parts" array into a plain string.

    Many OpenAI-compatible clients send even pure text as
    ``[{"type": "text", "text": "..."}]`` rather than a bare string. Left as
    a list, that content is invisible to two things that matter:

      * ``scanner.scan_input`` in chat_completions, which is guarded by
        ``isinstance(content, str)`` -- so a parts-list request bypasses
        prompt-injection scanning entirely.
      * ``_prune_messages_for_context``, whose truncation pass is guarded the
        same way -- so on a context overflow it would measure the overflow
        correctly, trim zero characters, and give up. The recovery path is
        silently dead for any client that sends parts-lists.

    Flattening at the boundary fixes both for every client, without the proxy
    needing to know which client is calling.

    Image parts become a text placeholder because the configured model is
    text-only. If a vision model is configured (``llm.vision_enabled``),
    multimodal turns are passed through untouched instead.
    """
    if not isinstance(content, list):
        return content

    if vision_enabled and any(_is_image_part(p) for p in content):
        return content

    parts: list[str] = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif _is_image_part(p):
            parts.append("[image omitted: the configured model is text-only]")
        elif isinstance(p, dict):
            txt = p.get("text")
            if isinstance(txt, str) and txt:
                parts.append(txt)
    return "\n".join(parts)


def _to_provider_messages(messages: list[OAIMessage],
                          vision_enabled: bool = False) -> list[dict]:
    """Convert OAI message objects to plain dicts for llama.cpp."""
    out = []
    for m in messages:
        msg: dict = {"role": m.role}
        if m.content is not None:
            msg["content"] = _flatten_content(m.content, vision_enabled)
        if m.tool_calls:
            msg["tool_calls"] = m.tool_calls
        if m.tool_call_id:
            msg["tool_call_id"] = m.tool_call_id
        if m.name:
            msg["name"] = m.name
        out.append(msg)
    return out


def _build_payload(body: OAIChatRequest, messages: list[dict],
                   stream: bool, settings) -> dict:
    """Build the JSON payload for llama.cpp /v1/chat/completions."""
    payload: dict[str, Any] = {
        "model":    body.model or settings.llm.model or "paeka-model",
        "messages": messages,
        "stream":   stream,
    }
    if body.temperature is not None:
        payload["temperature"] = body.temperature
    if body.top_p is not None:
        payload["top_p"] = body.top_p
    if body.max_tokens is not None:
        payload["max_tokens"] = body.max_tokens
    if body.stop is not None:
        payload["stop"] = body.stop
    # FIX-A: forward tool calling fields
    if body.tools:
        payload["tools"] = [t.model_dump(exclude_none=True) for t in body.tools]
    if body.tool_choice is not None:
        payload["tool_choice"] = (
            body.tool_choice if isinstance(body.tool_choice, str)
            else body.tool_choice.model_dump(exclude_none=True)
        )
    if body.parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = body.parallel_tool_calls
    return payload


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/models", response_model=OAIModelList)
async def list_models(request: Request) -> OAIModelList:
    from backend.shared.config import get_settings
    settings = get_settings()
    llm = request.app.state.llm
    try:
        backend_models = await llm.list_models()
    except Exception:  # noqa: BLE001
        backend_models = []
    if not backend_models:
        backend_models = [settings.llm.model or "paeka-model"]
    return OAIModelList(data=[OAIModelEntry(id=m) for m in backend_models])


def _is_model_not_found_error(status_code: int, body_text: str) -> bool:
    """
    [FIX] Detect Ollama's specific "model not found" error shape so the
    request can be retried once against this server's own configured
    model instead of failing outright.

    Real-world motivation: a client (e.g. Terax's generic "Custom
    endpoint" connector type) can end up sending a stale or wrong model
    identifier in the request body -- confirmed happening repeatedly in
    practice with a string like "Qwen3.5-9B-Q4_K_M" (a filesystem-derived
    display name from PAEKA's own model registry) instead of the actual
    Ollama tag "paeka-qwen". That's a client-side selection issue, not a
    PAEKA bug -- but PAEKA is in a position to be more resilient to it
    regardless of which client sends a wrong model name, by falling back
    to the model this server was actually configured to serve.

    Confirmed against a real captured Ollama response for this exact
    scenario: {"error":{"message":"model 'X' not found",
    "type":"not_found_error","param":null,"code":null}}
    """
    if status_code != 404:
        return False
    try:
        err = json.loads(body_text).get("error", {})
    except (json.JSONDecodeError, AttributeError):
        return False
    message = (err.get("message") or "").lower()
    return err.get("type") == "not_found_error" and "model" in message and "not found" in message


def _extract_ctx_overflow(status_code: int, body_text: str) -> tuple[int | None, int | None] | None:
    """
    [FIX] Detect llama.cpp/Ollama's "prompt exceeds context size" error so the
    request can be pruned and retried instead of hard-failing.

    This is the error that silently kills multi-hop agent runs: as an external
    agent client (e.g. Terax) accumulates tool results -- especially full PDF
    text -- the forwarded conversation grows past the model's num_ctx and the
    backend rejects the whole request with HTTP 400. The agent loop then stops
    after a single hop.

    Confirmed real response shape (Ollama wrapping a llama.cpp error), where
    the structured error is JSON-stringified inside the outer .message:
        {"error":{"message":"{\\"error\\":{...\\"type\\":\\"exceed_context_size_error\\",
        \\"n_prompt_tokens\\":48579,\\"n_ctx\\":32768}}","type":"invalid_request_error"}}

    Returns (n_prompt_tokens, n_ctx) when this is a context-overflow error
    (either value may be None if the backend omitted it), else None.
    """
    if status_code != 400:
        return None
    try:
        outer = json.loads(body_text)
    except (json.JSONDecodeError, TypeError):
        return None
    err = outer.get("error", outer) if isinstance(outer, dict) else {}
    inner = err
    inner_msg = err.get("message") if isinstance(err, dict) else None
    # llama.cpp's structured error is often JSON-stringified inside .message
    if isinstance(inner_msg, str):
        try:
            nested = json.loads(inner_msg)
            if isinstance(nested, dict):
                inner = nested.get("error", nested)
        except json.JSONDecodeError:
            pass
    etype = str((inner.get("type") if isinstance(inner, dict) else "") or "").lower()
    text  = str((inner.get("message") if isinstance(inner, dict) else "") or inner_msg or "").lower()
    is_overflow = ("exceed_context_size" in etype
                   or "exceeds the available context size" in text)
    if not is_overflow:
        return None
    n_prompt = inner.get("n_prompt_tokens") if isinstance(inner, dict) else None
    n_ctx    = inner.get("n_ctx") if isinstance(inner, dict) else None
    return (n_prompt, n_ctx)


def _prune_messages_for_context(
    messages: list[dict], n_prompt_tokens: int | None,
    n_ctx: int | None, gen_reserve: int,
) -> tuple[list[dict], int]:
    """
    [FIX] Shrink an over-long conversation to fit num_ctx WITHOUT breaking
    OpenAI tool-call structure.

    Rather than DROPPING messages (which would orphan `tool` messages from
    their `assistant` tool_calls and trigger a different 400), this truncates
    the CONTENT of the oldest, bulkiest tool/assistant messages -- the
    accumulated PDF/tool dumps -- to a short stub, leaving roles, ids and
    tool_call pairing intact. The most recent turns (including the live user
    request) are never touched.

    The token budget self-calibrates from the backend's own report: the failing
    request was `n_prompt_tokens` for `total_chars` characters, so a target
    token budget is converted back to a char budget at the observed ratio.

    Returns (new_messages, chars_removed). chars_removed == 0 means nothing
    could be safely trimmed and the caller should surface the original error.
    """
    if not messages or not n_ctx or n_ctx <= 0:
        return messages, 0

    def clen(m: dict) -> int:
        c = m.get("content")
        if isinstance(c, str):
            n = len(c)
        elif isinstance(c, list):
            n = len(json.dumps(c))
        else:
            n = 0
        if m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"]))
        return n

    total_chars = sum(clen(m) for m in messages) or 1
    cpt = (total_chars / n_prompt_tokens) if n_prompt_tokens else 3.5
    target_tokens = max(int(n_ctx * 0.5), n_ctx - gen_reserve)
    target_chars = int(target_tokens * cpt)
    if total_chars <= target_chars:
        return messages, 0
    need_cut = total_chars - target_chars

    STUB = ("\n\n[... earlier output truncated by PAEKA to fit the "
            "model context window ...]")
    KEEP_HEAD = 300
    out = [dict(m) for m in messages]
    # Never truncate the last few messages (recent reasoning + live request).
    protected_from = max(0, len(out) - 6)
    cut = 0

    def _truncate_pass(role_filter) -> None:
        nonlocal cut
        for idx in range(protected_from):
            if cut >= need_cut:
                return
            m = out[idx]
            if not role_filter(m):
                continue
            c = m.get("content")
            if isinstance(c, str) and len(c) > KEEP_HEAD + len(STUB):
                new = c[:KEEP_HEAD] + STUB
                cut += len(c) - len(new)
                m["content"] = new

    # 1) oldest tool results first (the big PDF / tool dumps)
    _truncate_pass(lambda m: m.get("role") == "tool")
    # 2) then oldest assistant prose (skip tool-call carriers to keep pairing)
    if cut < need_cut:
        _truncate_pass(lambda m: m.get("role") == "assistant" and not m.get("tool_calls"))

    return out, cut


# ---------------------------------------------------------------------------
# Obsidian syntax awareness
# ---------------------------------------------------------------------------
#
# PAEKA is a client-agnostic OpenAI-compatible endpoint: an Obsidian plugin
# (Vault Operator), Terax, and any openai-library script all land on this same
# route. So we deliberately do NOT branch on which client is calling -- no
# User-Agent sniffing, no per-client config. We branch on what the
# CONVERSATION CONTAINS. If the messages carry Obsidian-specific syntax, the
# model gets a syntax primer; if they don't, nothing changes and a plain
# coding client never pays the token cost.
#
# Why this has to live here: the skills framework (backend/skills/manager.py)
# is only wired into /chat and /agent. This route had no system-prompt
# mechanism at all, and a client that sends its own system message overrides
# even the Modelfile SYSTEM block -- so there was previously no way to teach
# the model anything on the path real clients actually use.

_OBSIDIAN_SKILL_NAME = "obsidian_vault"

# Emitted with the primer so we never double-inject if a client echoes the
# system prompt back to us on a later hop.
_OBSIDIAN_MARKER = "<!-- paeka:obsidian-primer -->"

# Code is stripped before detection: `[[foo]]` inside a fence is a literal,
# not a wikilink, and matching it would prime every conversation that happens
# to discuss Obsidian syntax in a code sample.
_CODE_FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# High-confidence signals only. Deliberately excluded:
#   ^---$   frontmatter fence -- indistinguishable from a horizontal rule
#           without tracking position, and false-positives on ordinary prose.
#   #tag    collides with Markdown headings and with '#' comments in code.
_OBSIDIAN_SIGNAL_RE = re.compile(
    # The negative lookahead rejects numeric index expressions such as
    # a[[0]] or m[[1, 2]] in unfenced code. Note names are NOT required to
    # contain Latin letters, so non-English vaults still match.
    r"!?\[\[(?![\d\s,:.\-]*\]\])[^\]\n]+\]\]"    # [[link]] / ![[embed]] / [[a|b]]
    r"|^[ \t]*>[ \t]*\[![a-zA-Z]+\][-+]?"    # > [!note] callout
    r"|%%.+?%%",                                 # %%obsidian comment%%
    re.MULTILINE | re.DOTALL,
)

# How many trailing messages to inspect. The primer is about what the model is
# looking at now, and re-scanning a 40k-token history on every hop is waste.
_OBSIDIAN_SCAN_TAIL = 8


def _strip_code(text: str) -> str:
    return _INLINE_CODE_RE.sub(" ", _CODE_FENCE_RE.sub(" ", text))


def _detect_obsidian(messages: list[dict]) -> bool:
    """True if the conversation contains Obsidian-specific syntax."""
    # System messages are always scanned regardless of age: an Obsidian client
    # declares itself there on hop 1, before any note has been read.
    candidates = [m for m in messages if m.get("role") == "system"]
    candidates += messages[-_OBSIDIAN_SCAN_TAIL:]
    for m in candidates:
        c = m.get("content")
        if isinstance(c, str) and c and _OBSIDIAN_SIGNAL_RE.search(_strip_code(c)):
            return True
    return False


def _maybe_inject_obsidian_primer(messages: list[dict], skills_mgr) -> bool:
    """
    Append the ``obsidian_vault`` skill body to the system prompt when the
    conversation contains Obsidian syntax. Mutates *messages* in place and
    returns whether it injected.

    Merges, never replaces: Vault Operator ships a substantial system prompt
    of its own and it must survive intact, so the primer is appended after it.
    A missing or malformed skill is logged and skipped -- it must never turn a
    working chat request into a 500.
    """
    if skills_mgr is None or not messages:
        return False
    if not _detect_obsidian(messages):
        return False

    try:
        skill = skills_mgr.get_skill(_OBSIDIAN_SKILL_NAME)
    except Exception:  # noqa: BLE001 -- never fail a request over a skill
        logger.warning("Obsidian primer: skill lookup failed", exc_info=True)
        return False
    if skill is None or not (skill.system_prompt or "").strip():
        logger.warning(
            "Obsidian primer: skill %r not found or empty; skipping injection.",
            _OBSIDIAN_SKILL_NAME,
        )
        return False

    primer = f"{_OBSIDIAN_MARKER}\n{skill.system_prompt.strip()}"

    for m in messages:
        if m.get("role") != "system":
            continue
        existing = m.get("content")
        if not isinstance(existing, str):
            continue
        if _OBSIDIAN_MARKER in existing:
            return False
        m["content"] = f"{existing.rstrip()}\n\n{primer}"
        logger.info(
            "Obsidian primer: appended to client system prompt (+%d chars).",
            len(primer),
        )
        return True

    messages.insert(0, {"role": "system", "content": primer})
    logger.info(
        "Obsidian primer: inserted new system message (%d chars).", len(primer)
    )
    return True


@router.post("/chat/completions", response_model=None)
async def chat_completions(body: OAIChatRequest, request: Request) -> Response:
    """
    OpenAI-compatible chat completions with full tool calling support.

    Forwards requests directly to llama.cpp which handles:
    - Function calling grammar / constrained generation
    - tool_calls in the response
    - parallel tool calls

    Terax (or any openai-library client) connects here and the tool
    EXECUTION happens in Terax. PAEKA just formats the protocol.
    """
    from backend.shared.config import get_settings
    settings = get_settings()

    scanner = request.app.state.scanner
    messages = _to_provider_messages(
        body.messages, vision_enabled=getattr(settings.llm, "vision_enabled", False)
    )

    if not messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    # Scan last user message
    user_text = next(
        (m.get("content", "") for m in reversed(messages)
         if m.get("role") == "user" and isinstance(m.get("content"), str)),
        ""
    )
    if user_text:
        scan = scanner.scan_input(user_text, source="user")
        if scan.is_blocked:
            raise HTTPException(
                status_code=400,
                detail=f"Message blocked: {scan.findings[0]}",
            )

    # Client-agnostic Obsidian support: if the conversation contains Obsidian
    # syntax, append the obsidian_vault skill's primer to the system prompt.
    # Content-triggered, not client-triggered -- see the section above.
    if getattr(settings.obsidian, "inject_syntax_primer", False):
        _maybe_inject_obsidian_primer(
            messages, getattr(request.app.state, "skills", None)
        )

    model_id      = body.model or settings.llm.model or "paeka-model"
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created_ts    = int(time.time())

    # Build URL directly to llama.cpp — bypass our LLMProvider wrapper since
    # we need the raw response to extract tool_calls
    llama_url = settings.llm.base_url.rstrip("/") + "/chat/completions"

    # [FIX] Previously always sent Authorization: Bearer {settings.llm.api_key},
    # which becomes the literal string "Bearer None" when no key is configured
    # (the common case for a local Ollama setup -- Ollama doesn't require one).
    # Harmless against Ollama in practice (it ignores Authorization entirely),
    # but a real bug waiting to surface against any backend that actually
    # checks the header. Only send it if a real key is configured.
    headers = {"Content-Type": "application/json"}
    if settings.llm.api_key:
        headers["Authorization"] = f"Bearer {settings.llm.api_key}"

    # ── Streaming ─────────────────────────────────────────────────────────
    if body.stream:
        payload = _build_payload(body, messages, stream=True, settings=settings)

        async def _stream():
            attempt_payload = payload
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(
                    connect=10.0, read=float(settings.llm.request_timeout),
                    write=30.0, pool=5.0
                )) as client:
                    swapped_model = False
                    pruned_ctx = False
                    for attempt in range(3):
                        async with client.stream("POST", llama_url,
                                                 json=attempt_payload, headers=headers) as resp:
                            if resp.is_error:
                                error_body = await resp.aread()
                                body_text  = error_body.decode(errors="replace")
                                # [FIX] "model not found" -> swap to this server's
                                # configured model and retry once. See
                                # _is_model_not_found_error()'s docstring for the
                                # real-world Terax scenario this covers.
                                if (not swapped_model
                                        and _is_model_not_found_error(resp.status_code, body_text)
                                        and attempt_payload.get("model") != settings.llm.model):
                                    swapped_model = True
                                    logger.warning(
                                        "Model '%s' not found on backend -- retrying with this "
                                        "server's configured model '%s'. If this persists, check "
                                        "the client's model selection.",
                                        attempt_payload.get("model"), settings.llm.model,
                                    )
                                    attempt_payload = {**attempt_payload, "model": settings.llm.model}
                                    continue
                                # [FIX] Context overflow -> prune the oldest bulky
                                # tool/assistant contents and retry once, so a
                                # single over-long agent hop degrades gracefully
                                # instead of killing the whole multi-hop run.
                                limits = _extract_ctx_overflow(resp.status_code, body_text)
                                if not pruned_ctx and limits is not None:
                                    pruned_ctx = True
                                    n_prompt, n_ctx = limits
                                    gen_reserve = (body.max_tokens or 1024) + 2048
                                    new_msgs, cut = _prune_messages_for_context(
                                        attempt_payload["messages"], n_prompt, n_ctx, gen_reserve,
                                    )
                                    if cut > 0:
                                        logger.warning(
                                            "openai_compat: context overflow (%s tokens > %s ctx) -- "
                                            "truncated ~%d chars of oldest tool/assistant output and "
                                            "retrying. Consider raising num_ctx in the Modelfile.",
                                            n_prompt, n_ctx, cut,
                                        )
                                        attempt_payload = {**attempt_payload, "messages": new_msgs}
                                        continue
                                logger.error(
                                    "openai_compat stream error: backend returned %d for %s -- body: %s",
                                    resp.status_code, llama_url, body_text[:1000],
                                )
                                resp.raise_for_status()
                            async for line in resp.aiter_lines():
                                if line.startswith("data: "):
                                    data_str = line[6:].strip()
                                    if data_str == "[DONE]":
                                        yield "data: [DONE]\n\n"
                                        break
                                    # Pass chunks through unchanged — llama.cpp
                                    # already formats them as OpenAI stream chunks
                                    # including tool_call deltas
                                    yield f"data: {data_str}\n\n"
                            break
            except httpx.HTTPStatusError as exc:
                # Body and status already logged with full detail above,
                # right before raise_for_status() raised this. Don't log
                # the same failure twice with less detail the second time.
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
            except Exception as exc:  # noqa: BLE001
                logger.error("openai_compat stream error: %s", exc)
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control":    "no-cache",
                "X-Accel-Buffering":"no",
                "Connection":       "keep-alive",
            },
        )

    # ── Non-streaming ─────────────────────────────────────────────────────
    payload = _build_payload(body, messages, stream=False, settings=settings)

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(
            connect=10.0, read=float(settings.llm.request_timeout),
            write=30.0, pool=5.0
        )) as client:
            resp = await client.post(llama_url, json=payload, headers=headers)
            # [FIX] Same model-not-found retry as the streaming path above --
            # see _is_model_not_found_error()'s docstring for the real-world
            # scenario this covers.
            if (resp.is_error
                    and _is_model_not_found_error(resp.status_code, resp.text)
                    and payload.get("model") != settings.llm.model):
                logger.warning(
                    "Model '%s' not found on backend -- retrying with this "
                    "server's configured model '%s'. If this persists, check "
                    "the client's model selection.",
                    payload.get("model"), settings.llm.model,
                )
                payload = {**payload, "model": settings.llm.model}
                resp = await client.post(llama_url, json=payload, headers=headers)
            # [FIX] Context overflow -> prune the oldest bulky tool/assistant
            # contents and retry once. Same rationale as the streaming path:
            # keep a multi-hop agent run alive instead of failing the whole
            # request when one hop's accumulated history is too long.
            if resp.is_error:
                _limits = _extract_ctx_overflow(resp.status_code, resp.text)
                if _limits is not None:
                    _n_prompt, _n_ctx = _limits
                    _gen_reserve = (body.max_tokens or 1024) + 2048
                    _new_msgs, _cut = _prune_messages_for_context(
                        payload["messages"], _n_prompt, _n_ctx, _gen_reserve,
                    )
                    if _cut > 0:
                        logger.warning(
                            "openai_compat: context overflow (%s tokens > %s ctx) -- truncated "
                            "~%d chars of oldest tool/assistant output and retrying. Consider "
                            "raising num_ctx in the Modelfile.",
                            _n_prompt, _n_ctx, _cut,
                        )
                        payload = {**payload, "messages": _new_msgs}
                        resp = await client.post(llama_url, json=payload, headers=headers)
            # [FIX] Same reasoning as the streaming path above -- capture the
            # actual response body before raise_for_status() raises, since
            # the exception's default string form discards it entirely.
            if resp.is_error:
                logger.error(
                    "openai_compat HTTP error: backend returned %d for %s -- body: %s",
                    resp.status_code, llama_url, resp.text[:1000],
                )
            resp.raise_for_status()
            llama_resp = resp.json()
    except httpx.HTTPStatusError as exc:
        logger.error("openai_compat HTTP error: %s", exc)
        # Surface the backend's actual error body to the caller (Terax) too,
        # not just the bare status line -- this is the detail that actually
        # explains *why* the request was rejected.
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=detail) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("openai_compat error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # FIX-A: Pass the llama.cpp response through with tool_calls intact.
    # Override id/created for consistency but keep all other fields.
    llama_resp["id"]      = completion_id
    llama_resp["created"] = created_ts

    # Scan text content of the response (not tool call arguments)
    for choice in llama_resp.get("choices", []):
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        if content:
            out_scan = scanner.scan_output(content)
            msg["content"] = out_scan.sanitised_text

    return JSONResponse(content=llama_resp)
