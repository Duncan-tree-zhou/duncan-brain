# duncan-brain

`duncan-brain` serves two roles in one clean repository:

1. **Personal Second Brain (Technical Knowledge Base)** — Deep yet accessible ("深入浅出") technical notes built from first principles, starting with **AI Infrastructure**.
2. **Shared Multi-Harness Agent Workspace** — A predictable, low-friction repository layout designed for **Orca** and any coding/research agent harness (Claude Code, Codex, Cursor, Antigravity) to navigate, retrieve, cite, and extend knowledge cleanly.

---

## Repository Map

```text
duncan-brain/
├── README.md                    # Human entry point (this file)
├── AGENTS.md                    # Universal agent harness protocol & authoring rules
├── CLAUDE.md                    # Thin Claude Code entry bridge -> AGENTS.md
├── knowledge/                   # Evergreen, validated technical knowledge base
│   ├── index.md                 # Global knowledge catalog
│   └── ai-infra/                # AI Infrastructure domain
│       ├── index.md             # AI Infra Knowledge Map (7-pillar roadmap)
│       └── transformer/         # Domain 1: Transformer Knowledge Base (v1)
├── inbox/                       # Fleeting / raw study notes before distillation
│   └── README.md
├── docs/
│   └── adr/                     # Architecture Decision Records (repo design rationale)
│       └── 0001-v1-repository-architecture.md
├── templates/                   # Reusable authoring templates (notes & ADRs)
│   ├── concept-note.md
│   └── adr.md
└── tools/                       # Zero-dependency Python 3 stdlib verification scripts
    ├── validate_kb.py           # Frontmatter, IDs, links, and index coverage checker
    └── verify_transformer_math.py # Programmatic verification of Transformer math & ledgers
```

---

## Quick Reading Paths

- **Start at the top of the Knowledge Base**: [knowledge/index.md](knowledge/index.md)
- **Explore the AI Infra Roadmap**: [knowledge/ai-infra/index.md](knowledge/ai-infra/index.md)
- **Read Domain 1 — Transformer (深入浅出 + AI Infra 视角)**: [knowledge/ai-infra/transformer/index.md](knowledge/ai-infra/transformer/index.md)
  - 第一次系统读：按 `01` → `07` 顺序阅读。
  - 从原始学习笔记复盘排坑：直接看 [08-study-notes-review-week-1207.md](knowledge/ai-infra/transformer/08-study-notes-review-week-1207.md)。
  - 速查参数量 / 显存 / KV Cache 计算：直接看 [06-parameter-and-memory-ledger.md](knowledge/ai-infra/transformer/06-parameter-and-memory-ledger.md) 和 [07-infra-bridge-prefill-decode-kv-cache.md](knowledge/ai-infra/transformer/07-infra-bridge-prefill-decode-kv-cache.md)。
- **Understand why v1 is structured this way**: [docs/adr/0001-v1-repository-architecture.md](docs/adr/0001-v1-repository-architecture.md)

---

## Working Workflow

### Capturing & Distilling Knowledge
1. **Capture raw thoughts fast** in `inbox/` (no strict schema required; never block learning on formatting).
2. **Distill into evergreen notes** under `knowledge/<domain>/<topic>/` using [templates/concept-note.md](templates/concept-note.md).
3. **Register new pages** in their module `index.md` (and update domain maps when adding a new topic).
4. **Verify before committing**:
   ```bash
   python3 tools/validate_kb.py
   python3 tools/verify_transformer_math.py
   ```

### For AI Agents & Harnesses
Read [AGENTS.md](AGENTS.md) before reading or modifying anything in this repository. It defines the progressive-disclosure retrieval protocol (`index` → `frontmatter` → targeted file), YAML frontmatter schema, citation rules, and workspace hygiene boundaries.
