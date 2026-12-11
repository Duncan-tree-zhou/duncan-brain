---
id: ai-infra.transformer.index
title: Transformer 知识库（深入浅出 + AI Infra 视角）
type: index
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: Transformer 模块总入口：包含阅读路线、GPT-3 175B 与 LLaMA-3 8B 规格速查、全部 8 篇核心笔记与参考资料索引。
prerequisites:
  - ai-infra.map
related:
  - ai-infra.transformer.overview
  - ai-infra.transformer.tokenization-embedding-position
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.mlp-residual-norm
  - ai-infra.transformer.logits-softmax-decoding
  - ai-infra.transformer.parameter-memory-ledger
  - ai-infra.transformer.infra-bridge
  - ai-infra.transformer.study-review-week-1207
  - ai-infra.transformer.references
tags:
  - transformer
  - llm
  - index
  - ai-infra
updated: 2026-12-11
---

# Transformer 知识库（深入浅出 + AI Infra 视角）

> **模块定位**：AI Infra 知识地图 **Pillar 1（Model Architecture & Mechanics）** 的首个完整专题。本专题以 Decoder-Only 大语言模型为核心主线，用 **GPT-3 175B**（经典教科书基准，承接原始笔记 `week_1207.md`）与 **LLaMA-3 8B**（现代主流工业架构）作为双锚点，打通“直觉 → 张量形状 → 精确算术 → 显存与推理瓶颈”的完整链路。

---

## 1. 模块导览（Pages & Reading Order）

| 序号 | 页面 | 类型 | 核心内容 |
|---|---|---|---|
| **01** | [01-overview-and-dataflow.md](01-overview-and-dataflow.md) | `concept` | 端到端 Decoder-Only 架构、残差流直觉、完整前向传播顺序与张量形状追踪 |
| **02** | [02-tokenization-embedding-and-position.md](02-tokenization-embedding-and-position.md) | `concept` | BPE 分词、词嵌入矩阵、绝对位置编码（GPT-3）vs 旋转位置编码 RoPE（LLaMA-3） |
| **03** | [03-self-attention-and-mha.md](03-self-attention-and-mha.md) | `concept` | 自注意力与多头注意力、缩放因子 $1/\sqrt{d_k}$、3B1B `value down/up` 分解与双计陷阱、因果掩码、MHA → MQA/GQA/MLA |
| **04** | [04-mlp-residual-and-norm.md](04-mlp-residual-and-norm.md) | `concept` | MLP/FFN（为什么占约 2/3 参数）、SwiGLU 门控、残差连接、Post-Norm vs Pre-Norm、LayerNorm vs RMSNorm |
| **05** | [05-logits-softmax-and-decoding.md](05-logits-softmax-and-decoding.md) | `concept` | Unembedding、Logits、数值稳定 Softmax（Log-Sum-Exp）、Temperature、Top-k/Top-p 采样与 Masking |
| **06** | [06-parameter-and-memory-ledger.md](06-parameter-and-memory-ledger.md) | `ledger` | GPT-3 175B（`12Ld²` 与 27,938 矩阵拆解）与 LLaMA-3 8B 的逐项参数量、权重/训练/KV Cache 显存精算账本 |
| **07** | [07-infra-bridge-prefill-decode-kv-cache.md](07-infra-bridge-prefill-decode-kv-cache.md) | `concept` | Transformer 到 AI Infra 的桥梁：Prefill vs Decode、Roofline 算术强度、KV Cache 瓶颈与现代系统优化 |
| **08** | [08-study-notes-review-week-1207.md](08-study-notes-review-week-1207.md) | `review` | 原始笔记 `week_1207.md` 逐条复盘、笔误/概念偏差/双计陷阱纠偏与排坑清单 |
| **Ref** | [references.md](references.md) | `reference` | 权威论文、经典教学视频与官方配置参考索引 |

---

## 2. 推荐阅读路径

- **完整精读（推荐首次阅读）**：`01` → `02` → `03` → `04` → `05` → `06` → `07` → `08`
- **从 `week_1207.md` 快速复盘查漏**：先读 `08` 定位误区，再按需跳转 `03`（Value Down/Up）、`04`（MLP 参数占比）与 `06`（完整账本）。
- **AI Infra / 推理系统速查**：直接读 `06`（参数与显存账本）+ `07`（Prefill/Decode、Roofline、KV Cache）。

---

## 3. 双锚点模型速查卡（GPT-3 175B vs LLaMA-3 8B）

> 以下全部数值均由 [tools/verify_transformer_math.py](../../../tools/verify_transformer_math.py) 程序化校验。

| 架构属性 | GPT-3 175B（2020 经典基准） | LLaMA-3 8B（2024 现代代表） | 演进意义 |
|---|---|---|---|
| **架构范式** | Decoder-Only | Decoder-Only | 统一自回归范式 |
| **层数 $L$ (`n_layers`)** | `96` | `32` | — |
| **隐藏维度 $d_{\text{model}}$** | `12,288` | `4,096` | — |
| **Query 头数 $H_q$ / KV 头数 $H_{kv}$** | `96` / `96`（MHA） | `32` / `8`（GQA 4:1） | KV Cache 缩小 **4x** |
| **单头维度 $d_{\text{head}}$** | `128` | `128` | 硬件对齐（Tensor Core 友好） |
| **词表大小 $V$ (`vocab_size`)** | `50,257`（GPT-2 BPE） | `128,256`（tiktoken BPE） | 更高压缩率，减少生成步数 |
| **上下文长度 $T_{\max}$** | `2,048` | `8,192`（Llama-3.1 扩至 `131,072`） | 长上下文推理成为核心挑战 |
| **位置编码** | 可学习绝对位置编码 | **RoPE**（$\theta = 500{,}000$） | 相对位置感知 + 易外推 |
| **归一化** | Pre-LayerNorm（带 $\gamma, \beta$） | **Pre-RMSNorm**（仅 $\gamma$） | 去均值/偏置，访存更少 |
| **MLP / FFN** | 2 矩阵 + GELU（$d_{ff}=49{,}152 = 4d$） | 3 矩阵 **SwiGLU**（$d_{ff}=14{,}336 = 3.5d$） | 更强表达力，无线性层 Bias |
| **输入/输出词嵌入绑定** | 论文默认权重共享（3B1B 教学按独立展示） | 独立不共享（`tie_word_embeddings=false`） | 提升大词表表达能力 |
| **总参数量** | `175.18B`（3B1B 8 类矩阵口径）<br/>`174.60B`（共享嵌入含 Bias/LN/Pos） | **`8,030,261,248`**（`8.03B` 精确值） | 详见 [06-parameter-and-memory-ledger.md](06-parameter-and-memory-ledger.md) |
| **单 Token KV Cache（BF16/FP16）** | `4.50 MiB / token` | `128 KiB / token` | 决定高并发推理显存上限 |
