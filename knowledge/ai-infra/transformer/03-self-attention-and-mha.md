---
id: ai-infra.transformer.self-attention
title: 自注意力与多头注意力（Self-Attention & MHA → GQA/MLA）
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 从可微信息检索直觉出发，拆解 Q/K/V/O 投影、1/sqrt(d_k) 缩放原理、3Blue1Brown Value Down/Up 分解与双计陷阱、因果掩码，以及现代 LLM 从 MHA 向 MQA/GQA/MLA 演进的底层动因。
prerequisites:
  - ai-infra.transformer.tokenization-embedding-position
related:
  - ai-infra.transformer.parameter-memory-ledger
  - ai-infra.transformer.infra-bridge
  - ai-infra.transformer.study-review-week-1207
tags:
  - transformer
  - self-attention
  - mha
  - gqa
  - mla
updated: 2026-12-11
---

# 自注意力与多头注意力（Self-Attention & MHA → GQA/MLA）

> **一句话导读**：自注意力机制让序列中的每个 Token 根据当前语境，动态决定“该从哪些历史 Token 那里汲取多少信息”并写回自己的向量。它本质上是一个**可微分的软键值检索（Soft Key-Value Lookup）**，而多头（Multi-Head）让模型在同一层并行关注多种不同类型的语义与语法关系。

---

## 1. 直觉与动机（Intuition & Why）

看一个经典消歧例子：
- 句子 A：`The animal didn't cross the street because it was too tired.`（`it` 指代 `animal`）
- 句子 B：`The animal didn't cross the street because it was too wide.`（`it` 指代 `street`）

词嵌入刚查出来时，`it` 的向量在两句话里一模一样。要让 `it` 真正理解自己在当前语境下的含义，它必须和前文中的 `animal`、`street`、`tired` / `wide` 发生信息交换。

注意力机制把这种信息交换抽象为三个角色（类似图书馆检索）：
- **Query（$Q$，查询向量）**：“我是当前 Token，我现在缺什么信息？”（例如 `it` 问：“我指代的前面哪个名词？”）
- **Key（$K$，键向量）**：“我是历史 Token，我能提供什么类型的标签？”（例如 `animal`、`street` 亮出各自的语义标签）
- **Value（$V$，值向量）**：“如果我和你匹配上了，我该把什么具体语义更新量传递给你？”

再用一个形象类比理解 **多头注意力（Multi-Head Attention, MHA）**：
如果只有一个注意力头，每个 Token 在这一层只能按一种相关性去聚合上下文；把 $d_{\text{model}}$ 拆成 $H$ 个独立子空间（头），就可以让 Head 1 追踪指代关系、Head 2 追踪动宾语法、Head 3 追踪代码括号匹配……最后把各头的结果汇总写回残差流。

---

## 2. 结构与数据流（Visuals & Tensor Shapes）

以通用的 **GQA / MHA** 表示（当 $H_{kv} = H_q$ 时即为标准 MHA；令 $d_k = d_v = d_{\text{head}}$）：

```mermaid
flowchart TD
    X["输入 X (经 Pre-Norm)<br/>[B, T, d_model]"]
    X --> WQ["W_Q: [d_model, H_q * d_k]<br/>Q: [B, H_q, T, d_k]"]
    X --> WK["W_K: [d_model, H_kv * d_k]<br/>K: [B, H_kv, T, d_k]"]
    X --> WV["W_V (value down): [d_model, H_kv * d_v]<br/>V: [B, H_kv, T, d_v]"]

    WQ --> Dot["缩放点积 Q K^T / sqrt(d_k)<br/>Scores: [B, H_q, T, T]"]
    WK -. "若 GQA: 按组广播 H_kv → H_q" .-> Dot
    Dot --> Mask["+ Causal Mask (上三角置 -inf)<br/>[B, H_q, T, T]"]
    Mask --> SM["Row-wise Softmax<br/>Attn Weights P: [B, H_q, T, T]"]
    SM --> PV["加权求和 P V<br/>[B, H_q, T, d_v]"]
    WV -. "若 GQA: 按组广播 H_kv → H_q" .-> PV
    PV --> Concat["Transpose & Concat Heads<br/>[B, T, H_q * d_v]"]
    Concat --> WO["W_O (value up / Output 投影): [H_q * d_v, d_model]<br/>输出 Δ_attn: [B, T, d_model]"]
```

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

### 3.1 缩放点积注意力（Scaled Dot-Product Attention）

$$
\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V
$$

**为什么一定要除以 $\sqrt{d_k}$？**
假设 $q, k \in \mathbb{R}^{d_k}$ 的每个分量独立且均值为 $0$、方差为 $1$，则它们的点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 满足：
$$
\mathbb{E}[q \cdot k] = 0, \qquad \text{Var}(q \cdot k) = d_k
$$
以 $d_k = 128$ 为例，点积的标准差高达 $\sqrt{128} \approx 11.3$。如果不除以 $\sqrt{128}$，点积数值会出现极大正负值，送入 Softmax 后概率瞬间坍缩成接近 One-Hot（`[0.99999, 0.00001, ...]`），导致 Softmax 处于梯度几乎为 0 的饱和区，训练极难收敛。除以 $\sqrt{d_k}$ 将方差稳定拉回 $1$。

### 3.2 因果掩码（Causal Mask）
在 Decoder-Only 模型中，位置 $i$ 只能看见 $j \le i$ 的历史 Token，严禁偷看未来（$j > i$）。实现方式是在 Softmax **之前**加上掩码矩阵 $M_{\text{causal}}$：
$$
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
$$
经过 $\exp(-\infty) = 0$ 后，未来位置的注意力权重严格归零，且合法历史位置的权重之和保持为 $1$。

### 3.3 深度解析：3Blue1Brown 的 `value down` + `value up` 与双计陷阱

> **本节直接澄清 `week_1207.md` 中最容易踩坑的一个权重计数问题！**

在 [3Blue1Brown Chapter 6](references.md#3b1b-attention) 中，Grant Sanderson 用了一种极富启发性的视角解释 Value 变换：
1. 理想中，每个注意力头把一个 $d_{\text{model}}$ 维的源词向量变成对目标词的 $d_{\text{model}}$ 维语义增量，本应需要一个巨大的方阵 $W_{VO}^{(h)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$。
   - 在 GPT-3 中，单这一个方阵就有 $12{,}288 \times 12{,}288 \approx 1.51 \times 10^8$ 参数；乘以 96 个头 × 96 层 = **$1.39 \times 10^{12}$（1.39 万亿参数）**，完全不可承受！
2. **低秩分解（Low-Rank Factorization）**：工程上把 $W_{VO}^{(h)}$ 拆成两块经过 $d_k = 128$ 瓶颈的小矩阵：
   $$
   W_{VO}^{(h)} = \underbrace{W_V^{(h)}}_{\text{value down: } d_{\text{model}} \times d_k} \cdot \underbrace{W_O^{(h)}}_{\text{value up: } d_k \times d_{\text{model}}}
   $$
   - **`value down`（即标准记号 $W_V$）**：先从 $12{,}288$ 维压缩到 $128$ 维，并在 $128$ 维空间里完成注意力加权求和；
   - **`value up`（即标准记号 $W_O$ 的分块）**：再把每个头的 $128$ 维结果升维回 $12{,}288$ 维并相加写回残差流。
3. **与标准拼接写法的数学等价性**：把 $H$ 个头的 $128$ 维向量拼接成 $H \cdot d_k = 12{,}288$ 维，再乘以一整块输出矩阵 $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$，在矩阵分块乘法下**严格等价于**对每个头分别乘以 `value up` 矩阵 $W_O^{(h)}$ 后再求和：
   $$
   \text{Concat}(z^{(1)}, \dots, z^{(H)}) \, W_O = \sum_{h=1}^{H} z^{(h)} W_O^{(h)}
   $$

**关键纠偏（为什么不能把 `output` 再算一遍）**：
`week_1207.md` 在 `value` 条目下同时算了 `value down`（$14.5\text{B}$）和 `value up`（$14.5\text{B}$），紧接着又单独列了一项 `- output(value up)`。因为 **`value up` 就是 `output` 投影矩阵 $W_O$ 本身**，如果把两者都计入总和，就会把 $W_O$ 重复计算两次（凭空多出 $14{,}495{,}514{,}624$ 参数）！

### 3.4 精确参数算例：GPT-3 175B vs LLaMA-3 8B

| 矩阵 | 标准 MHA 单层参数 | GPT-3 175B 全网（$L=96, d=12{,}288$） | LLaMA-3 8B 全网（$L=32, d=4{,}096, H_q=32, H_{kv}=8$） |
|---|---|---|---|
| **$W_Q$** | $d^2$ | `14,495,514,624` | `536,870,912` ($32 \times 4096 \times 4096$) |
| **$W_K$** | $d^2$（GQA: $\frac{H_{kv}}{H_q}d^2$） | `14,495,514,624` | `134,217,728` ($32 \times 4096 \times 1024$) |
| **$W_V$ (`value down`)** | $d^2$（GQA: $\frac{H_{kv}}{H_q}d^2$） | `14,495,514,624` | `134,217,728` ($32 \times 4096 \times 1024$) |
| **$W_O$ (`value up`)** | $d^2$ | `14,495,514,624` | `536,870,912` ($32 \times 4096 \times 4096$) |
| **Attention 总计** | **$4 d^2$**（GQA: $2.5 d^2$） | **`57,982,058,496`（占 33.10%）** | **`1,342,177,280`（仅占 16.71%）** |

---

## 4. AI Infra 视角（Systems & Performance Impact）

自注意力虽然在参数量上只占标准 Transformer 的 1/3（在 GQA 模型中甚至不到 1/5），但它却是**长上下文训练和推理阶段最核心的系统瓶颈**：

1. **Prefill / 训练期的 $O(T^2)$ 复杂度**：注意力分数矩阵 $Q K^\top$ 形状为 $[B, H_q, T, T]$。序列长度 $T$ 翻 10 倍，朴素实现的分数矩阵显存占用和算力翻 **100 倍**。**FlashAttention（[Dao et al., 2022](references.md#dao-2022)）** 通过片上 SRAM 分块（Tiling）+ 在线 Softmax，彻底避免把 $T \times T$ 矩阵写回 HBM，把显存降为 $O(T)$。
2. **Decode 期的 KV Cache 显存与带宽墙**：推理生成阶段每来一个新 Token，都必须读取前面全部历史 Token 的 $K, V$ 缓存。KV Cache 体积正比于 **$H_{kv} \times d_{\text{head}}$**。
3. **注意力架构的系统驱动演进（MHA → MQA → GQA → MLA）**：

| 机制 | 代表模型 | KV 头数设计 | KV Cache 缩减比 | 工程权衡 |
|---|---|---|---|---|
| **MHA** | GPT-3、LLaMA-1 | $H_{kv} = H_q$ | 1x（基线） | 表达力强，但长序列与大 Batch 下 KV Cache 极其昂贵 |
| **MQA**（[Shazeer, 2019](references.md#shazeer-2019)） | PaLM、Falcon | $H_{kv} = 1$（所有 Q 共享 1 组 KV） | $H_q\times$（极致压缩） | 极致省显存，但超大模型可能出现质量微降与训练不稳定 |
| **GQA**（[Ainslie et al., 2023](references.md#ainslie-2023)） | **LLaMA-3**、Qwen2.5、Mistral | $1 < H_{kv} < H_q$（如 32Q 共享 8KV） | **4x**（LLaMA-3 8B）~ **8x**（70B） | 工业界当前甜点：几乎无损 MHA 精度，大幅缓解 KV 带宽墙 |
| **MLA**（[DeepSeek-V2, 2024](references.md#deepseek-v2-2024)） | DeepSeek-V2 / V3 / R1 | 将 K/V 联合低秩压缩为极小潜向量 $c_{KV}$ 缓存 | **10x–20x+** | 进一步打破 KV 显存墙，并通过矩阵吸收技巧在推理时保持高效率 |

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- Self-Attention 通过 $Q, K$ 算相关性权重、经 $1/\sqrt{d_k}$ 缩放与因果掩码后，对 $V$ 加权聚合，实现任意距离 Token 间的直接通信。
- 3Blue1Brown 的 `value down` 与 `value up` 分别对应标准公式中的 $W_V$ 与 $W_O$；标准 MHA 每层总参数固定为 $4 d_{\text{model}}^2$，切勿把 `output` 与 `value up` 重复计数。
- GQA（如 LLaMA-3 8B 的 32Q / 8KV）是典型的“AI Infra 反向塑造模型架构”范例：以极微小的表达代价换取 **4 倍** KV Cache 显存与访存带宽节省。

### 自检问题
1. 如果把 $d_k = 128$ 处的缩放因子 $1/\sqrt{d_k}$ 去掉，训练初期在 Softmax 处会发生什么具体现象？
2. 为什么 GQA 在减少 `W_K` 和 `W_V` 参数的同时，对大模型总参数量影响不算很大，却对长上下文高并发推理吞吐提升巨大？
3. 解释为什么 $\text{Concat}(z^{(1)}, \dots, z^{(H)}) W_O$ 与把每个头分别乘以 `value up` 矩阵再求和完全等价。

---

**延伸阅读**：[Vaswani et al., 2017](references.md#vaswani-2017) · [3Blue1Brown Chapter 6](references.md#3b1b-attention) · [Ainslie et al., 2023 (GQA)](references.md#ainslie-2023) · [Dao et al., 2022 (FlashAttention)](references.md#dao-2022) · [DeepSeek-V2 (MLA)](references.md#deepseek-v2-2024)
