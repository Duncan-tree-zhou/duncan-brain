# AGENTS.md — Multi-Harness Agent Protocol for `duncan-brain`

This repository is Duncan's **Personal Second Brain** and **primary agent workspace** across Orca, Claude Code, Codex, Cursor, Antigravity, and other harnesses. Every agent operating here MUST follow this protocol so knowledge stays accurate, navigable, and clean.

---

## 1. Progressive-Disclosure Retrieval Protocol

Do **not** dump or blindly scan the entire `knowledge/` tree. Navigate top-down in 3 hops:

1. **Hop 1 — Global Catalog**: Read `knowledge/index.md` to locate the target domain.
2. **Hop 2 — Domain / Topic Index**: Read `knowledge/<domain>/index.md` (and `knowledge/<domain>/<topic>/index.md` if present) to inspect the dependency map, reading paths, and note list.
3. **Hop 3 — Frontmatter → Targeted Read**: Inspect YAML frontmatter (`id`, `summary`, `prerequisites`, `related`, `tags`) of candidate files, then read only the targeted note(s) and their cited references.

Only fall back to full-text search (`rg` / grep) when looking for a specific formula, symbol, or cross-domain term not obvious from the index tables.

---

## 2. Directory & Workspace Hygiene Boundaries

Respect strict separation of durability zones:

| Path | Role | Schema / Validation | Git Tracking |
|---|---|---|---|
| `knowledge/` | Evergreen, curated technical notes | Strict (`tools/validate_kb.py`) | Tracked |
| `inbox/` | Raw/fleeting study notes, paper clippings, unpolished drafts | Relaxed (no strict frontmatter required) | Tracked (optional) |
| `docs/adr/` | Repository & workflow Architecture Decision Records | ADR template | Tracked |
| `templates/` | Reusable Markdown templates | Template reference | Tracked |
| `tools/` | Zero-dependency stdlib validation & verification scripts | Must pass cleanly | Tracked |
| `.scratch/` | Transient agent scratchpads, temp scripts, experiment logs | None | **Untracked** (`.gitignore`) |

### Multi-Harness / Orca Hygiene Rules
- **Never write transient outputs, debug logs, or scratch scripts into `knowledge/` or the repo root.** Put temporary artifacts in `.scratch/` (ignored by Git) or the harness's own artifact directory.
- **Never commit harness-specific local settings** (`.cursor/`, `.claude/settings.local.json`, `.codex/`, IDE caches).
- **Keep repo-level instructions centralized here (`AGENTS.md`).** Tool-specific entry files (e.g., `CLAUDE.md`) must remain thin pointers to `AGENTS.md` to prevent rule drift.
- **Never leave half-distilled notes in `knowledge/`.** If an idea is still raw or unverified, stage it in `inbox/` first.

---

## 3. Evergreen Note Schema (`knowledge/**/*.md`)

Every Markdown file under `knowledge/` MUST begin with a YAML frontmatter block using the flat + simple-list YAML subset supported by `tools/validate_kb.py`:

```yaml
---
id: ai-infra.transformer.example-topic
title: 中文标题（English Term）
type: concept          # index | map | concept | ledger | review | reference
domain: ai-infra       # top-level domain folder name, or "root" for knowledge/index.md
topic: transformer     # topic folder name, or "overview" for domain/root indexes
status: evergreen      # draft | active | evergreen | planned
difficulty: foundational # foundational | intermediate | advanced
summary: 一句话概括本页解决的核心问题与关键结论，供人和 Agent 快速判断是否需要深入阅读。
prerequisites:
  - ai-infra.transformer.overview
related:
  - ai-infra.transformer.parameter-memory-ledger
tags:
  - transformer
  - ai-infra
updated: 2026-12-11
---
```

### Schema Rules
- `id`: Globally unique dot-separated lowercase identifier (`[a-z0-9.-]+`). Never rename an existing `id` without updating every `prerequisites` and `related` reference.
- `prerequisites` / `related`: Must reference existing note `id`s (or be an empty list `[]`).
- `updated`: ISO date `YYYY-MM-DD`.
- **Index Coverage**: Every non-index file under `knowledge/<domain>/<topic>/` MUST be linked from its topic `index.md` (and every topic `index.md` MUST be linked from its domain `index.md`, which in turn MUST be linked from `knowledge/index.md`).

---

## 4. Naming & Authoring Standards

### File Naming
- Use lowercase `kebab-case.md`.
- For ordered pedagogical modules inside a topic directory, use zero-padded two-digit prefixes (`01-overview-and-dataflow.md`, `02-...`) alongside `index.md` and `references.md`.
- Keep each page focused on **one cohesive mental model** (~150–400 lines ideal): avoid both 1,500-line monoliths and thin 20-line stubs.

### Pedagogical Standard ("深入浅出" + Engineering Rigor)
For technical concept notes (see `templates/concept-note.md`), follow this 5-section arc:
1. **直觉与动机 (Intuition & Why)** — Start with the problem and a concrete mental model before equations.
2. **结构与数据流 (Visuals & Tensor Shapes)** — Include clean Mermaid or ASCII diagrams with explicit tensor shapes (e.g., `[B, T, d_model]`).
3. **核心数学与具体算例 (Math + Worked Numbers)** — Minimal, accurate math anchored with real model numbers.
4. **工程 / AI Infra 视角 (Systems & Performance Impact)** — Connect theory to hardware/systems realities (FLOPs, memory footprint, bandwidth vs compute, modern design shifts).
5. **关键小结与自检问题 (Key Takeaways & Self-Check)** — Concise bullets + 2–4 concrete verification questions.

### Language & Terminology
- Primary prose: crisp, natural **Chinese** (中文).
- Keep standard English technical terms alongside Chinese on first use (e.g., 键值缓存（KV Cache）、算术强度（Arithmetic Intensity）) and use standard English symbols in formulas and tensor shapes.

### Citation & Numerical Verification Discipline
- **Never invent paper titles, arXiv IDs, model configs, or benchmark numbers.**
- Link primary sources (original papers, official model configs, canonical technical blogs/videos) in the topic's `references.md`, and cite them inline cleanly (e.g., `[Vaswani et al., 2017](references.md#vaswani-2017)`).
- **Verify all non-trivial math programmatically.** Any parameter count, memory ledger, KV Cache sizing, or FLOP/bandwidth calculation introduced into `knowledge/` should be checked by a deterministic Python script in `tools/`.
- Distinguish clearly between **exact model specs** (e.g., Llama-3 8B official `config.json`), **pedagogical simplifications** (e.g., 3Blue1Brown omitting bias/LayerNorm in the 175.18B GPT-3 table), and **order-of-magnitude rules of thumb** (e.g., $12 L d^2$, $2N$ FLOPs/token).

---

## 5. Mandatory Verification Before Commit / PR

Before committing changes or reporting task completion, run:

```bash
python3 tools/validate_kb.py
python3 tools/verify_transformer_math.py
```

Both commands MUST exit with status `0` and report zero errors.
