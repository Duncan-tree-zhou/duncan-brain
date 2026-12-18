---
id: domain.topic.slug
title: 中文标题（English Term）
type: concept
domain: ai-infra
topic: transformer
status: draft
difficulty: foundational
summary: 一句话总结本页解决的核心问题、关键机制和工程意义。
prerequisites: []
related: []
tags:
  - example
updated: YYYY-MM-DD
---

# 中文标题（English Term）

> **一句话导读**：用 1–2 句话告诉读者“读完这一页能建立什么心智模型”。

## 1. 直觉与动机（Intuition & Why）

先讲清楚“如果没有这个机制会遇到什么问题”，用生活/工程类比建立第一性原理直觉，再引入形式化定义。

## 2. 结构与数据流（Visuals & Tensor Shapes）

用 Mermaid 或 ASCII 图展示数据流与精确张量维度（例如 `[B, T, d_model]`），明确每一步的输入输出形状。

```mermaid
flowchart LR
    X["输入 X: [B, T, d_model]"] --> Op["核心变换"]
    Op --> Y["输出 Y: [B, T, d_model]"]
```

## 3. 核心数学与具体算例（Math + Worked Numbers）

给出最小必要公式，并用真实模型参数（如 GPT-3 175B 与 LLaMA-3 8B）代入计算，说明每个数字的物理含义。

## 4. AI Infra 视角（Systems & Performance Impact）

将概念直接映射到系统指标：
- 参数量 / 权重显存占用
- FLOPs 与访存量（Roofline：Compute-bound vs Memory-bound）
- 激活值 / KV Cache 开销
- 现代系统演进方向（为什么 2023+ 的主流模型不再沿用早期默认设计）

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- 要点 1
- 要点 2
- 要点 3

### 自检问题
1. 问题 1（面向直觉/原理）
2. 问题 2（面向数量级估算/系统瓶颈）

---

**参考资料**：见 [references.md](references.md)（按需链接具体条目）。
