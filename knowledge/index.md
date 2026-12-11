---
id: kb.root
title: Knowledge Base Catalog（知识库总目录）
type: index
domain: root
topic: overview
status: active
difficulty: foundational
summary: duncan-brain 常青知识库总入口，按领域列出所有知识地图、当前成熟度与推荐切入路径。
prerequisites: []
related:
  - ai-infra.map
  - ai-infra.transformer.index
tags:
  - catalog
  - index
updated: 2026-12-11
---

# Knowledge Base Catalog（知识库总目录）

> **Agent 导航提示**：这是 3-Hop 检索协议的第 1 跳。先在此定位目标领域，再进入对应领域的 `index.md` 查看知识地图与前置依赖，最后按 frontmatter 精确读取目标页面。

## 领域总览（Domains）

| 领域（Domain） | 入口 | 当前状态 | 说明 |
|---|---|---|---|
| **AI Infrastructure** | [ai-infra/index.md](ai-infra/index.md) | `active` (v1) | 端到端 AI 基础设施知识体系：模型架构、硬件计算物理、推理服务、分布式训练、算子与编译器、模型压缩、集群与可观测性。当前 **Domain 1: Transformer** 已完整构建。 |

---

## 当前已建成的核心专题

- **[AI Infra 知识地图与路线图](ai-infra/index.md)** — 从第一性原理拆解 AI Infra 七大支柱及依赖关系。
- **[Transformer 专题知识库（v1）](ai-infra/transformer/index.md)** — 深入浅出 + AI Infra 工程视角，涵盖 GPT-3 175B 与 LLaMA-3 8B 精算账本、Prefill/Decode 与 KV Cache 桥梁、`week_1207` 笔记复盘及权威参考索引。

---

## 知识沉淀规则（简版）

- 所有常青知识都存放在 `knowledge/` 下，并通过 `python3 tools/validate_kb.py` 校验。
- 尚未整理完的原始笔记先放入 [inbox/](../inbox/README.md)。
- 仓库架构与演进原则见 [ADR 0001](../docs/adr/0001-v1-repository-architecture.md)，Agent 协作规范见 [AGENTS.md](../AGENTS.md)。
