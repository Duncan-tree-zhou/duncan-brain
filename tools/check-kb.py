#!/usr/bin/env python3
"""知识库体检：front-matter / id / prereq / 链接 / 索引覆盖。

用法：python3 tools/check-kb.py        # 有问题时退出码 1
"""
import os
import re
import sys
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = ["id", "title", "domain", "difficulty", "prereq", "updated"]
SKIP = {"README.md", "99-references.md"}


def pages():
    out = []
    for p in glob.glob(os.path.join(ROOT, "knowledge", "**", "*.md"), recursive=True):
        if os.path.basename(p) in SKIP:
            continue
        out.append(p)
    return sorted(out)


def front_matter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}
    fm = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fm[k.strip()] = v.strip()
    return fm


def main():
    problems = []
    ids = {}

    for p in pages():
        rel = os.path.relpath(p, ROOT)
        text = open(p, encoding="utf-8").read()
        fm = front_matter(text)
        for k in REQUIRED:
            if k not in fm:
                problems.append(f"{rel}: front-matter 缺 {k}")
        if not fm:
            continue

        expect = "kb/" + rel[len("knowledge/"):-3]
        if fm.get("id") != expect:
            problems.append(f"{rel}: id 应为 {expect}，实际 {fm.get('id')}")
        else:
            ids[expect] = rel

        chapter = os.path.dirname(rel)
        if fm.get("domain") != os.path.basename(chapter):
            problems.append(f"{rel}: domain 应为 {os.path.basename(chapter)}")

    # prereq 必须指向真实存在的 id
    for p in pages():
        rel = os.path.relpath(p, ROOT)
        fm = front_matter(open(p, encoding="utf-8").read())
        raw = fm.get("prereq", "[]").strip("[]")
        for dep in [x.strip() for x in raw.split(",") if x.strip()]:
            if dep not in ids:
                problems.append(f"{rel}: prereq 指向不存在的 id: {dep}")

    # 相对链接必须能解析
    for p in glob.glob(os.path.join(ROOT, "**", "*.md"), recursive=True):
        rel = os.path.relpath(p, ROOT)
        text = open(p, encoding="utf-8").read()
        for m in re.finditer(r"\]\(([^)\s]+)\)", text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = os.path.normpath(os.path.join(os.path.dirname(p), target.split("#")[0]))
            if not os.path.exists(path):
                problems.append(f"{rel}: 断链 {target}")

    # 每章 README 必须索引本章所有页面
    for readme in glob.glob(os.path.join(ROOT, "knowledge", "*", "README.md")):
        chapter = os.path.dirname(readme)
        index = open(readme, encoding="utf-8").read()
        for p in glob.glob(os.path.join(chapter, "*.md")):
            name = os.path.basename(p)
            if name == "README.md":
                continue
            if name not in index:
                problems.append(f"{os.path.relpath(readme, ROOT)}: 未索引 {name}")

    for msg in problems:
        print("✗", msg)
    print(f"\n检查 {len(pages())} 页，{len(problems)} 个问题")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
