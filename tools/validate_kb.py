#!/usr/bin/env python3
"""Zero-dependency Knowledge Base validator for duncan-brain.

Checks:
1. YAML frontmatter schema completeness & allowed values on all knowledge/**/*.md files.
2. Globally unique `id` values and valid `prerequisites` / `related` ID references.
3. Zero broken relative Markdown links (and explicit HTML `<a id="...">` anchors)
   across repo Markdown docs.
4. Progressive-disclosure index coverage (every knowledge note is linked from its
   module index, every topic index from its domain index, every domain index from
   knowledge/index.md).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = REPO_ROOT / "knowledge"

REQUIRED_FIELDS = {
    "id",
    "title",
    "type",
    "domain",
    "topic",
    "status",
    "difficulty",
    "summary",
    "prerequisites",
    "related",
    "tags",
    "updated",
}

ALLOWED_TYPES = {"index", "map", "concept", "ledger", "review", "reference"}
ALLOWED_STATUSES = {"draft", "active", "evergreen", "planned"}
ALLOWED_DIFFICULTIES = {"foundational", "intermediate", "advanced"}

ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)]+)\)")
HTML_ANCHOR_RE = re.compile(r'<a\s+id=["\']([^"\']+)["\']', re.IGNORECASE)


def parse_simple_yaml(text: str, rel_path: str, errors: list[str]) -> dict[str, Any]:
    """Parse the flat + simple-list YAML subset used in frontmatter."""
    data: dict[str, Any] = {}
    current_list_key: str | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=2):
        line = raw_line.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue

        if re.match(r"^\s*-\s+", line):
            if current_list_key is None:
                errors.append(f"{rel_path}:{lineno}: unexpected list item without key")
                continue
            item = re.sub(r"^\s*-\s+", "", line).strip().strip("'\"")
            data[current_list_key].append(item)
            continue

        if ":" not in line:
            errors.append(f"{rel_path}:{lineno}: malformed frontmatter line: {line!r}")
            continue

        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()

        if val == "":
            data[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                data[key] = []
            else:
                data[key] = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
            current_list_key = None
        else:
            data[key] = val.strip("'\"")
            current_list_key = None

    return data


def extract_frontmatter(content: str, rel_path: str, errors: list[str]) -> tuple[dict[str, Any] | None, str]:
    """Split YAML frontmatter from Markdown body."""
    if not content.startswith("---\n"):
        errors.append(f"{rel_path}: missing YAML frontmatter block starting with '---'")
        return None, content

    end_idx = content.find("\n---\n", 4)
    if end_idx == -1:
        errors.append(f"{rel_path}: unterminated YAML frontmatter block")
        return None, content

    fm_text = content[4:end_idx]
    body = content[end_idx + 5 :]
    return parse_simple_yaml(fm_text, rel_path, errors), body


def strip_code_spans(md_body: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning links."""
    out_lines: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in md_body.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue
        # Strip inline backtick code spans
        cleaned = re.sub(r"`[^`]*`", "", line)
        out_lines.append(cleaned)

    return "\n".join(out_lines)


def extract_relative_links(md_body: str) -> list[str]:
    """Return all relative Markdown link targets (excluding external URLs)."""
    cleaned = strip_code_spans(md_body)
    targets: list[str] = []
    for match in LINK_RE.finditer(cleaned):
        raw = match.group(1).strip()
        if not raw:
            continue
        # Strip optional title part: path "title"
        target = raw.split()[0]
        if target.startswith(("http://", "https://", "mailto:", "tel:")):
            continue
        targets.append(target)
    return targets


def collect_explicit_anchors(md_text: str) -> set[str]:
    """Collect explicit <a id="..."> anchors and simple heading slugs."""
    anchors = set(HTML_ANCHOR_RE.findall(md_text))
    for line in strip_code_spans(md_text).splitlines():
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            heading = m.group(1).strip().lower()
            slug = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", heading)
            slug = re.sub(r"\s+", "-", slug).strip("-")
            if slug:
                anchors.add(slug)
    return anchors


def main() -> int:
    errors: list[str] = []
    kb_files = sorted(KNOWLEDGE_DIR.rglob("*.md"))

    if not kb_files:
        print("ERROR: No Markdown files found under knowledge/")
        return 1

    docs_by_id: dict[str, Path] = {}
    meta_by_path: dict[Path, dict[str, Any]] = {}
    links_by_path: dict[Path, set[Path]] = {}
    anchors_cache: dict[Path, set[str]] = {}

    # 1. Validate frontmatter on all knowledge/**/*.md
    for path in kb_files:
        rel = str(path.relative_to(REPO_ROOT))
        content = path.read_text(encoding="utf-8")
        meta, _ = extract_frontmatter(content, rel, errors)
        if meta is None:
            continue

        meta_by_path[path] = meta
        missing = sorted(REQUIRED_FIELDS - set(meta.keys()))
        if missing:
            errors.append(f"{rel}: missing required frontmatter fields: {', '.join(missing)}")

        doc_id = meta.get("id")
        if not isinstance(doc_id, str) or not ID_RE.match(doc_id):
            errors.append(f"{rel}: invalid 'id': {doc_id!r}")
        elif doc_id in docs_by_id:
            other = docs_by_id[doc_id].relative_to(REPO_ROOT)
            errors.append(f"{rel}: duplicate id {doc_id!r} (already used in {other})")
        else:
            docs_by_id[doc_id] = path

        for field, allowed in [
            ("type", ALLOWED_TYPES),
            ("status", ALLOWED_STATUSES),
            ("difficulty", ALLOWED_DIFFICULTIES),
        ]:
            val = meta.get(field)
            if val not in allowed:
                errors.append(f"{rel}: invalid {field}={val!r} (allowed: {sorted(allowed)})")

        for scalar_field in ("title", "domain", "topic", "summary"):
            val = meta.get(scalar_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{rel}: '{scalar_field}' must be a non-empty string")

        updated = meta.get("updated")
        if not isinstance(updated, str) or not DATE_RE.match(updated):
            errors.append(f"{rel}: 'updated' must match YYYY-MM-DD, got {updated!r}")

        for list_field in ("prerequisites", "related", "tags"):
            if not isinstance(meta.get(list_field), list):
                errors.append(f"{rel}: '{list_field}' must be a list")

        if isinstance(meta.get("tags"), list) and len(meta["tags"]) == 0:
            errors.append(f"{rel}: 'tags' must contain at least one tag")

    # 2. Validate prerequisite & related ID references
    for path, meta in meta_by_path.items():
        rel = str(path.relative_to(REPO_ROOT))
        doc_id = meta.get("id")
        for ref_field in ("prerequisites", "related"):
            refs = meta.get(ref_field, [])
            if not isinstance(refs, list):
                continue
            for target_id in refs:
                if target_id == doc_id:
                    errors.append(f"{rel}: '{ref_field}' must not self-reference {doc_id!r}")
                elif target_id not in docs_by_id:
                    errors.append(f"{rel}: '{ref_field}' references unknown id {target_id!r}")

    # 3. Validate all relative Markdown links across tracked repo docs
    repo_md_files = sorted(
        p
        for p in REPO_ROOT.rglob("*.md")
        if not any(part.startswith(".") for part in p.relative_to(REPO_ROOT).parts)
        and "templates" not in p.relative_to(REPO_ROOT).parts
    )

    total_links_checked = 0
    for md_path in repo_md_files:
        rel = str(md_path.relative_to(REPO_ROOT))
        content = md_path.read_text(encoding="utf-8")
        anchors_cache[md_path.resolve()] = collect_explicit_anchors(content)
        resolved_targets: set[Path] = set()

        for target in extract_relative_links(content):
            total_links_checked += 1
            if "#" in target:
                file_part, anchor_part = target.split("#", 1)
            else:
                file_part, anchor_part = target, ""

            if file_part == "":
                target_path = md_path.resolve()
            else:
                target_path = (md_path.parent / file_part).resolve()

            if not target_path.exists():
                errors.append(f"{rel}: broken relative link -> {target!r}")
                continue

            resolved_targets.add(target_path)

            if anchor_part and target_path.is_file() and target_path.suffix == ".md":
                if target_path not in anchors_cache:
                    anchors_cache[target_path] = collect_explicit_anchors(
                        target_path.read_text(encoding="utf-8")
                    )
                if anchor_part not in anchors_cache[target_path]:
                    errors.append(f"{rel}: broken anchor link -> {target!r} (anchor #{anchor_part} not found)")

        links_by_path[md_path.resolve()] = resolved_targets

    # 4. Validate progressive-disclosure index coverage inside knowledge/
    root_index = (KNOWLEDGE_DIR / "index.md").resolve()
    if not root_index.exists():
        errors.append("knowledge/index.md is missing")
    else:
        for kb_path in kb_files:
            resolved = kb_path.resolve()
            if resolved == root_index:
                continue

            rel_parts = kb_path.relative_to(KNOWLEDGE_DIR).parts
            if len(rel_parts) == 2 and rel_parts[1] == "index.md":
                # Domain index must be linked from knowledge/index.md
                if resolved not in links_by_path.get(root_index, set()):
                    errors.append(
                        f"Index coverage: {kb_path.relative_to(REPO_ROOT)} is not linked from knowledge/index.md"
                    )
            elif kb_path.name == "index.md":
                # Topic index must be linked from parent directory's index.md
                parent_index = (kb_path.parent.parent / "index.md").resolve()
                if not parent_index.exists():
                    errors.append(
                        f"Index coverage: missing parent index {parent_index.relative_to(REPO_ROOT)} for {kb_path.relative_to(REPO_ROOT)}"
                    )
                elif resolved not in links_by_path.get(parent_index, set()):
                    errors.append(
                        f"Index coverage: {kb_path.relative_to(REPO_ROOT)} is not linked from {parent_index.relative_to(REPO_ROOT)}"
                    )
            else:
                # Regular note must be linked from its own directory's index.md
                sibling_index = (kb_path.parent / "index.md").resolve()
                if not sibling_index.exists():
                    errors.append(
                        f"Index coverage: missing directory index {sibling_index.relative_to(REPO_ROOT)} for {kb_path.relative_to(REPO_ROOT)}"
                    )
                elif resolved not in links_by_path.get(sibling_index, set()):
                    errors.append(
                        f"Index coverage: {kb_path.relative_to(REPO_ROOT)} is not linked from {sibling_index.relative_to(REPO_ROOT)}"
                    )

    if errors:
        print(f"VALIDATION FAILED with {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("KB VALIDATION PASSED")
    print(f"  - Knowledge files validated : {len(kb_files)}")
    print(f"  - Unique document IDs       : {len(docs_by_id)}")
    print(f"  - Repo Markdown docs scanned: {len(repo_md_files)}")
    print(f"  - Internal links verified   : {total_links_checked}")
    print("  - Errors                    : 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
