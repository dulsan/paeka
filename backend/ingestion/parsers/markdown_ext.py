"""
backend/ingestion/parsers/markdown_ext.py
==========================================
Markdown extensions PAEKA needs but CommonMark does not define: YAML
frontmatter, and the Obsidian-flavoured syntax that shows up in vault notes
and in PAEKA's own wiki-memory layer.

Deliberately dependency-light. PyYAML is used when importable (it usually is,
transitively via docling/omegaconf) and a conservative subset parser is used
otherwise, so this module never turns a missing optional dependency into a
failed ingestion.

Nothing here mutates its input. Every function is pure, which keeps it usable
both from the ingestion parsers and from prompt-side code.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# YAML frontmatter
# ---------------------------------------------------------------------------

# Frontmatter is only frontmatter on line 1. A `---` anywhere else is a
# horizontal rule, and treating it as a delimiter is a common parser bug.
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

# Subset-parser patterns (fallback only).
_YAML_KV_RE = re.compile(r"^(?P<key>[A-Za-z_][\w\-. ]*):[ \t]*(?P<val>.*)$")
_YAML_LIST_ITEM_RE = re.compile(r"^[ \t]*-[ \t]+(?P<val>.+)$")


def _coerce_scalar(raw: str) -> Any:
    """Best-effort YAML scalar coercion for the fallback parser."""
    v = raw.strip()
    if not v:
        return ""
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    low = v.lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "~"}:
        return None
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d*\.\d+", v):
        return float(v)
    return v


def _parse_yaml_subset(text: str) -> dict[str, Any]:
    """
    Parse the subset of YAML that real frontmatter actually uses: top-level
    ``key: scalar``, inline flow lists ``key: [a, b]``, and block lists.

    Used only when PyYAML is unavailable. Unparseable lines are skipped rather
    than raising, because losing one property must not fail a whole document.
    """
    out: dict[str, Any] = {}
    pending_key: str | None = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        item = _YAML_LIST_ITEM_RE.match(line)
        if item and pending_key is not None:
            # The key was seen with an empty value and is now revealed to be a
            # block list, so replace that "" placeholder with a real list.
            if not isinstance(out.get(pending_key), list):
                out[pending_key] = []
            out[pending_key].append(_coerce_scalar(item.group("val")))
            continue

        kv = _YAML_KV_RE.match(line)
        if not kv:
            continue
        key, raw = kv.group("key").strip(), kv.group("val").strip()
        if not raw:
            # Either an empty value or the header of a block list.
            pending_key = key
            out[key] = ""
            continue
        pending_key = None
        if raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            out[key] = [_coerce_scalar(p) for p in inner.split(",") if p.strip()] if inner else []
        else:
            out[key] = _coerce_scalar(raw)
    return out


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """
    Split *text* into (frontmatter_dict, body).

    Returns ``({}, text)`` unchanged when there is no frontmatter, so callers
    can use this unconditionally. A malformed block is logged and treated as
    absent rather than raising.
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text

    raw, body = m.group(1), text[m.end():]
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return _parse_yaml_subset(raw), body

    try:
        data = yaml.safe_load(raw)
    except Exception as exc:  # noqa: BLE001 -- malformed YAML must not fail ingestion
        logger.warning("Frontmatter is not valid YAML (%s); using subset parser.", exc)
        return _parse_yaml_subset(raw), body

    if data is None:
        return {}, body
    if not isinstance(data, dict):
        logger.warning("Frontmatter parsed to %s, not a mapping; ignoring.", type(data).__name__)
        return {}, body
    return data, body


# ---------------------------------------------------------------------------
# Obsidian-flavoured syntax
# ---------------------------------------------------------------------------

# Code must be masked before any of the patterns below are applied: `[[x]]`
# inside a fence is a literal, and #comments in a shell block are not tags.
# (?P=fence) rather than \1: the group must match only the fence characters,
# so the closing fence is found regardless of its indentation.
_CODE_FENCE_RE = re.compile(
    r"^[ \t]*(?P<fence>```|~~~).*?(?:^[ \t]*(?P=fence)[ \t]*$|\Z)",
    re.DOTALL | re.MULTILINE,
)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

_WIKILINK_RE = re.compile(
    r"(?P<embed>!)?\[\["
    r"(?P<target>[^\[\]|#\n]*)"
    r"(?:#(?P<anchor>[^\[\]|\n]*))?"
    r"(?:\|(?P<alias>[^\[\]\n]*))?"
    r"\]\]"
)
_MD_LINK_RE = re.compile(r"(?<!!)\[(?P<text>[^\]\n]*)\]\((?P<url>[^)\s]+)[^)]*\)")
# A tag needs a non-digit somewhere: '#2026' is not a tag in Obsidian.
_TAG_RE = re.compile(r"(?<![\w&#])#(?P<tag>[A-Za-z\u00c0-\uffff_][\w\u00c0-\uffff/\-]*)")
_CALLOUT_RE = re.compile(
    r"^(?P<quote>[ \t]*>[ \t>]*)\[!(?P<kind>[A-Za-z]+)\](?P<fold>[-+]?)[ \t]*(?P<title>.*)$",
    re.MULTILINE,
)
_COMMENT_RE = re.compile(r"%%.*?%%", re.DOTALL)
_BLOCK_ANCHOR_RE = re.compile(r"[ \t]*\^(?P<id>[A-Za-z0-9][A-Za-z0-9-]*)[ \t]*$", re.MULTILINE)
_HIGHLIGHT_RE = re.compile(r"==(?P<text>[^=\n]+)==")


@dataclass
class WikiLink:
    """One `[[target#anchor|alias]]` or `![[...]]` reference."""

    target: str                  # note name or attachment filename; "" = same note
    anchor: str = ""             # heading, or "^block-id"
    alias: str = ""              # display text, if any
    is_embed: bool = False       # written as ![[...]]

    @property
    def is_block_ref(self) -> bool:
        return self.anchor.startswith("^")

    @property
    def display(self) -> str:
        return self.alias or self.target or self.anchor


@dataclass
class MarkdownFacts:
    """Everything structural we can learn about a note without resolving it."""

    frontmatter: dict[str, Any] = field(default_factory=dict)
    links: list[WikiLink] = field(default_factory=list)
    embeds: list[WikiLink] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    external_urls: list[str] = field(default_factory=list)
    block_anchors: list[str] = field(default_factory=list)
    callouts: list[str] = field(default_factory=list)

    @property
    def linked_notes(self) -> list[str]:
        """Distinct note names referenced by link or embed, order preserved."""
        seen: dict[str, None] = {}
        for lk in (*self.links, *self.embeds):
            if lk.target:
                seen.setdefault(lk.target, None)
        return list(seen)


def mask_code(text: str) -> str:
    """
    Replace fenced and inline code with equal-length blanks.

    Length is preserved so offsets stay valid for any caller that wants to map
    a match back onto the original text.
    """
    def blank(m: re.Match) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))

    return _INLINE_CODE_RE.sub(blank, _CODE_FENCE_RE.sub(blank, text))


def extract_facts(text: str) -> MarkdownFacts:
    """
    Extract frontmatter, links, tags, anchors and callouts from a note.

    Code is masked first, and Obsidian comments (``%%...%%``) are stripped,
    so neither contributes phantom links or tags.
    """
    fm, body = split_frontmatter(text)
    scan = _COMMENT_RE.sub(" ", mask_code(body))

    links: list[WikiLink] = []
    embeds: list[WikiLink] = []
    for m in _WIKILINK_RE.finditer(scan):
        lk = WikiLink(
            target=(m.group("target") or "").strip(),
            anchor=(m.group("anchor") or "").strip(),
            alias=(m.group("alias") or "").strip(),
            is_embed=bool(m.group("embed")),
        )
        (embeds if lk.is_embed else links).append(lk)

    tags = [m.group("tag") for m in _TAG_RE.finditer(scan)]
    # Frontmatter tags are written without '#' and may be a scalar or a list.
    raw_fm_tags = fm.get("tags") or fm.get("tag") or []
    if isinstance(raw_fm_tags, str):
        raw_fm_tags = [t for t in re.split(r"[,\s]+", raw_fm_tags) if t]
    if isinstance(raw_fm_tags, list):
        tags += [str(t).lstrip("#") for t in raw_fm_tags if str(t).strip()]

    seen: dict[str, None] = {}
    for t in tags:
        seen.setdefault(t, None)

    return MarkdownFacts(
        frontmatter=fm,
        links=links,
        embeds=embeds,
        tags=list(seen),
        external_urls=[m.group("url") for m in _MD_LINK_RE.finditer(scan)],
        block_anchors=[m.group("id") for m in _BLOCK_ANCHOR_RE.finditer(scan)],
        callouts=[m.group("kind").lower() for m in _CALLOUT_RE.finditer(scan)],
    )


def normalise_for_embedding(text: str) -> str:
    """
    Rewrite Obsidian syntax into plain prose for embedding and reranking.

    Syntax markers carry no semantic content but do consume tokens and skew
    similarity, so `[[Note|shown]]` becomes `shown`, callout markers become a
    readable label, comments are dropped, and block anchors are removed. The
    original text is what gets stored and shown; this is only for the vector.
    """
    out = _COMMENT_RE.sub("", text)

    def _link(m: re.Match) -> str:
        alias, target, anchor = m.group("alias"), m.group("target"), m.group("anchor")
        if alias:
            return alias
        if target and anchor and not anchor.startswith("^"):
            return f"{target} ({anchor})"
        if target:
            return target
        return (anchor or "").lstrip("^")

    out = _WIKILINK_RE.sub(_link, out)
    out = _CALLOUT_RE.sub(
        lambda m: f"{m.group('quote')}{(m.group('title').strip() or m.group('kind').capitalize())}:",
        out,
    )
    out = _BLOCK_ANCHOR_RE.sub("", out)
    out = _HIGHLIGHT_RE.sub(lambda m: m.group("text"), out)
    return out
