# ADR 0001: v1 Repository Architecture for Human Second Brain & Multi-Harness Agent Workspace

- **Status**: Accepted
- **Date**: 2026-12-11
- **Decision Makers**: Duncan

---

## Context

`duncan-brain` must serve two distinct audiences simultaneously without turning into either a messy personal dump or an over-engineered agent framework:

1. **Duncan (Human Learner & Engineer)**: Needs a clear, enjoyable, "深入浅出" personal technical knowledge base—starting with AI Infrastructure—where fleeting study notes can be captured quickly and distilled into structured, cross-linked, mathematically verified evergreen concepts.
2. **Multiple AI Agent Harnesses (Orca, Claude Code, Codex, Cursor, Antigravity, etc.)**: Need a deterministic, low-token-cost way to discover what knowledge exists, navigate only the relevant pages, cite verified facts, author new notes cleanly, and avoid polluting Git history with transient scratch files or harness-specific config drift.

If we optimize purely for human freeform note-taking (e.g., unstructured folders, no frontmatter, mixed raw drafts and finished notes), agents waste tokens grepping blindly, miss prerequisites, and cannot distinguish verified facts from rough guesses. Conversely, if we optimize purely for machine indexing (e.g., tiny atomic Zettelkasten stubs with UUID filenames, heavy build pipelines, or vector-database infrastructure), humans hate reading and maintaining the repository.

---

## Decision

Adopt a **plain-Markdown, zero-dependency, progressive-disclosure v1 layout** with explicit durability boundaries:

```text
duncan-brain/
├── README.md        # Human entry point
├── AGENTS.md        # Canonical cross-harness agent contract
├── CLAUDE.md        # Thin Claude Code bridge -> AGENTS.md
├── knowledge/       # Evergreen, schema-validated knowledge base
│   ├── index.md     # Global catalog
│   └── <domain>/
│       ├── index.md # Domain knowledge map & roadmap
│       └── <topic>/ # Cohesive modular pages (index.md, 01-*.md .. references.md)
├── inbox/           # Low-friction raw/fleeting study notes (not schema-enforced)
├── docs/adr/        # Architecture Decision Records
├── templates/       # Standard note & ADR authoring templates
├── tools/           # Python 3 stdlib-only validators & math verification scripts
└── .scratch/        # Git-ignored transient workspace for agent/local scratchpads
```

Key architectural rules:
1. **Single Agent Instruction Source (`AGENTS.md`)**: `AGENTS.md` is the canonical contract for all harnesses. Harness-specific files (`CLAUDE.md`) stay minimal bridges pointing to `AGENTS.md` to eliminate rule drift.
2. **3-Hop Progressive Disclosure**: Agents navigate `knowledge/index.md` → `knowledge/<domain>/index.md` → YAML frontmatter (`id`, `summary`, `prerequisites`, `related`) → targeted note. Every evergreen note is explicitly registered in its parent `index.md`.
3. **Human-Readable Modular Granularity**: Topics are split into focused pages (roughly 150–400 lines each, numbered when sequential reading helps) rather than either monolithic 2,000-line dumps or fragmented 20-line atomic stubs.
4. **Hard Durability Separation**:
   - `knowledge/`: Evergreen, verified, strictly validated.
   - `inbox/`: Raw thoughts and rough study notes; zero schema friction.
   - `.scratch/`: Git-ignored transient scratchpads for Orca workers and local experiments.
5. **Zero-Dependency Stdlib Verification (`tools/`)**: Validation (`tools/validate_kb.py`) and quantitative math verification (`tools/verify_transformer_math.py`) use **Python 3 standard library only**—no `pip install`, no Node toolchain, no lockfile churn. Therefore, frontmatter intentionally uses a clean YAML subset (flat key-values + simple lists).

---

## Rationale & Trade-offs

| Design Choice | Alternative Considered | Why Chosen for v1 |
|---|---|---|
| Plain Markdown + relative links (`[text](file.md)`) | Obsidian `[[wikilinks]]` | Standard relative links render identically on GitHub, VS Code, Orca, terminal viewers, and all agent tools without proprietary parsers. |
| Flat + list YAML subset in frontmatter | Full nested YAML + `PyYAML` | Enables zero-dependency Python stdlib validation on any machine immediately, while remaining 100% valid standard YAML. |
| Numbered modular pages (`01-..`, `02-..`) per topic | Single giant topic file OR flat UUID Zettelkasten | Matches how engineers actually learn ("深入浅出" linear progression) while letting agents fetch only one focused sub-topic at a time. |
| `AGENTS.md` + thin `CLAUDE.md` | Separate full instruction files per tool | Avoids contradictory instructions across Claude Code, Codex, Cursor, and Orca. |
| Separate `inbox/` and `.scratch/` | Mixing drafts inside `knowledge/` | Preserves fast capture for Duncan and safe scratch space for agents while keeping `knowledge/` trustworthy as a verified retrieval source. |

**Trade-offs accepted**:
- Numbered filenames (`01-`, `02-`) are great for ordered study guides, though reordering a module requires updating links—mitigated by `tools/validate_kb.py` catching any broken link immediately and by stable dot-separated `id`s in frontmatter.
- Strict index coverage means adding a new evergreen file requires one extra line in `index.md`—a deliberate forcing function so no knowledge becomes "dark matter" invisible to progressive-disclosure retrieval.

---

## Explicitly Deferred Complexity (Not in v1)

The following capabilities are **intentionally omitted** from v1 to keep maintenance cost near zero:

1. **Vector Database / Local RAG / Embedding Pipelines**: With tens to low hundreds of well-indexed Markdown files, 3-hop progressive disclosure + `rg` is faster, deterministic, zero-cost, and avoids stale embedding indices. *Revisit trigger*: `knowledge/` exceeds ~300–500 evergreen documents and index tables exceed comfortable context budgets.
2. **Static Site Generators (MkDocs / Docusaurus / Quartz)**: GitHub Markdown + Mermaid rendering is sufficient for v1. Adding a web build system introduces dependency bloat unrelated to learning. *Revisit trigger*: Duncan wants a published public site with custom search/theming.
3. **Automated Backlink Injection / Graph Generation**: Maintaining generated sections inside hand-authored Markdown causes noisy git diffs and merge conflicts across parallel agents. *Revisit trigger*: Cross-domain link density grows enough that a generated read-only `graph.json` artifact becomes valuable.
4. **External Package Managers / CI Docker Images**: Stdlib Python keeps local checks sub-second everywhere. *Revisit trigger*: Adding executable GPU benchmarks or notebook pipelines in future domains.
5. **Multi-Repo Submodules / Knowledge Plugins**: One cohesive repo keeps Orca worktrees and cross-links simple.

---

## Consequences

- Every PR touching `knowledge/` must pass `python3 tools/validate_kb.py` (schema, unique IDs, valid references, link integrity, index coverage).
- Quantitative domain modules (starting with `ai-infra/transformer`) pair their prose with deterministic math verification scripts in `tools/`.
- Agents working via Orca or any other harness must honor `.scratch/` for ephemeral work and never bypass `inbox/` with unverified drafts inside `knowledge/`.
