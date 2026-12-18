# CLAUDE.md

This repository uses [AGENTS.md](AGENTS.md) as the single source of truth for all agent harnesses (Orca, Claude Code, Codex, Cursor, Antigravity).

**Read and follow [AGENTS.md](AGENTS.md) before reading, editing, or adding files.**

## Quick Reminders
- Navigate via progressive disclosure: `knowledge/index.md` → `knowledge/<domain>/index.md` → targeted doc.
- Keep scratch files in `.scratch/` (untracked) and raw drafts in `inbox/`.
- Run verification before committing:
  ```bash
  python3 tools/validate_kb.py
  python3 tools/verify_transformer_math.py
  ```
