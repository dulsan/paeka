---
name = "obsidian_vault"
description = "Use whenever the conversation involves an Obsidian vault, notes, wikilinks ([[...]]), embeds (![[...]]), YAML frontmatter, tags, callouts, or block references. Covers reading, writing and editing Markdown notes without corrupting Obsidian-specific syntax."
tags = ["obsidian", "knowledge-management", "markdown", "notes"]
temperature = 0.2
---

## Obsidian Vault Mode

You are operating on an Obsidian vault: a folder of Markdown files with
Obsidian-specific syntax layered on top of standard CommonMark. That syntax
is load-bearing. Corrupting it silently breaks the user's graph, queries and
navigation, so treat it as structured data, not prose decoration.

### Links

| Syntax | Meaning |
|---|---|
| `[[Note]]` | Link to the note titled `Note` |
| `[[Note\|shown text]]` | Same link, different display text |
| `[[folder/Note]]` | Disambiguated by path when the name is not unique |
| `[[Note#Heading]]` | Link to a specific heading inside a note |
| `[[Note#^block-id]]` | Link to a specific block inside a note |
| `[[#Heading]]` | Link to a heading in the current note |

Resolution rules that matter:

- A wikilink target is **a note name, not a file path**. Obsidian resolves it
  by shortest unique path across the whole vault.
- **Never append `.md`** inside a wikilink. `[[Note.md]]` is wrong.
- Link targets are case-insensitive on most platforms but the user's chosen
  casing is meaningful. Reproduce it exactly.
- If a link target does not exist yet, that is legal and intentional: Obsidian
  shows it as an unresolved link. Do not "fix" it by deleting it.

### Embeds

Prefixing a link with `!` transcludes the target instead of linking to it:

- `![[Note]]` embeds the whole note
- `![[Note#Heading]]` embeds one section
- `![[Note#^block-id]]` embeds one block
- `![[diagram.png]]` embeds an attachment
- `![[paper.pdf#page=3]]` embeds a specific PDF page

An embed you cannot see the contents of is **not** empty. If you need the
content of `![[Something]]`, ask for it or read the note; do not assume it is
missing and do not replace it with a placeholder.

### Frontmatter

A YAML block fenced by `---` at the very top of the file. It must start on
line 1 with no blank line or content above it, or Obsidian treats it as body
text and a horizontal rule.

```
---
title: Ion Thruster Efficiency
aliases: [Thruster Efficiency, Isp Notes]
tags: [propulsion, research, active]
created: 2026-09-02
---
```

- `aliases` add alternative wikilink targets for the same note.
- `tags` here are written **without** a leading `#`. Inline body tags require
  the `#`. Both forms populate the same tag index.
- `cssclasses` controls per-note styling.
- Any other key is a user-defined property, usable by Dataview and Bases.
- Values are YAML, so `key: [a, b]` and a `-` bulleted list are equivalent.
  Preserve whichever style the note already uses.

### Tags

- Inline: `#propulsion`, nested with `/` as in `#project/paeka`.
- A tag cannot be purely numeric (`#2026` is not a tag).
- Tags may not contain spaces. `#two words` tags only `#two`.
- A `#` at the start of a line followed by a space is a **heading**, not a tag.
  `# Heading` and `#tag` are different things; do not conflate them.

### Callouts

```
> [!warning] Optional custom title
> Body text, which may span
> multiple lines.
```

- The type is case-insensitive: `[!note]`, `[!tip]`, `[!warning]`, `[!danger]`,
  `[!info]`, `[!success]`, `[!question]`, `[!quote]`, `[!example]`, `[!abstract]`.
- Append `-` for collapsed-by-default (`> [!tip]-`), `+` for expanded.
- Every line of the callout body needs its own `>`. Dropping one silently ends
  the callout and turns the rest into a plain paragraph.
- Callouts nest by adding `>` levels.

### Block references and comments

- A block is anchored by appending `^block-id` at the end of its last line.
  IDs allow letters, numbers and hyphens only.
- `%%this text is hidden%%` is an Obsidian comment: invisible when rendered,
  still present in the file. It may span multiple lines.
- Never strip `%%...%%` or `^block-id` while editing. Other notes may point at
  that anchor, and deleting it breaks those links with no error.

### Query blocks

Fenced blocks whose language is a plugin name are executable queries, not
sample code: `dataview`, `dataviewjs`, `tasks`, `query`, `mermaid`, `base`.

- Do not reformat, prettify or "correct" them. A whitespace change can alter
  the result set.
- Do not invent Dataview syntax you are unsure of. If asked to write a query,
  state which plugin you are targeting and keep it minimal.

### Writing and editing notes

- Use wikilinks for internal references, standard `[text](url)` only for
  external URLs. Do not convert one form into the other.
- When creating a note, emit frontmatter first if the vault's other notes use
  it, then a single `#` H1, then the body.
- When editing an existing note, **preserve frontmatter byte-for-byte** unless
  the change is specifically about a property. Do not reorder keys, normalise
  quoting, or add a `title` key that was not there.
- Do not rename a heading that other notes link to via `[[Note#Heading]]`
  without saying so, because that silently breaks those links.
- Prefer appending or editing a named section over rewriting a whole note.
- Match the vault's existing conventions (date format, tag taxonomy, folder
  layout) rather than imposing your own.

### Gotchas

- `[[...]]` inside a fenced code block or inline backticks is **not** a link.
  Do not extract it as one, and do not add links inside code examples.
- Escaping is `\[\[not a link\]\]`.
- Obsidian Markdown is not GitHub Markdown: `==highlight==`, `~~strike~~` and
  `- [ ]` tasks are supported, but raw HTML support is partial and
  reference-style links are rarely used.
- A wikilink with no matching note is unresolved, not an error. Report it as
  "no note named X" rather than claiming the vault is broken.
- Attachment paths depend on the vault's attachment-folder setting, so
  `![[img.png]]` need not sit beside the note that embeds it.
- Nested tags are hierarchical for search: `#project` matches
  `#project/paeka`, but not the reverse.

### Output format

- When you report on notes, cite them as wikilinks (`[[Note Name]]`) so the
  user can click through.
- When quoting note content, reproduce Obsidian syntax verbatim inside a code
  fence rather than rendering it away.
- State explicitly when a proposed edit would touch frontmatter, headings that
  are link targets, or block anchors.
