---
id: ai-infra.transformer.logits-softmax-decoding
title: Unembedding、Softmax、采样解码与掩码（Output Head, Softmax & Masking）
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 解析 Transformer 输出端如何经 Unembedding 产出 Logits、通过数值稳定 Softmax（Log-Sum-Exp）转为概率、利用 Temperature/Top-k/Top-p 控制采样，以及 Causal Mask 与 Padding Mask 的精确机制。
prerequisites:
  - ai-infra.transformer.mlp-residual-norm
related:
  - ai-infra.transformer.tokenization-embedding-position
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.infra-bridge
tags:
  - unembedding
  - logits
  - softmax
  - temperature
  - sampling
  - masking
updated: 2026-12-11
---

# Unembedding、Softmax、采样解码与掩码（Output Head, Softmax & Masking）

> **一句话导读**：经过 $L$ 层提炼的隐藏向量还在抽象的 $d_{\text{model}}$ 维语义空间里。**Unembedding（LM Head）** 把它翻译成词表上每个词的原始打分（Logits），**Softmax** 把打分压成合法概率分布，**Temperature / Top-k / Top-p** 决定如何在“确定性”和“创造性”之间采样下一个 Token；而在整个前向传播中，**Masking** 保证信息绝不泄漏到非法位置。

---

## 1. 直觉与动机（Intuition & Why）

1. **为什么输出端先得到 Logits 而不是直接输出概率？**
   线性层输出的是实数域 $(-\infty, +\infty)$ 上无约束的“原始偏好得分（Logits）”，数值可正可负、总和不为 1。直接对无约束实数做线性投影和反向传播梯度最干净，然后再统一通过 Softmax 转成非负且和为 1 的概率分布。
2. **为什么需要 Temperature 与 Top-k / Top-p？**
   每次都死板地选概率最高的词（Greedy Decoding），生成的文本往往枯燥、容易陷入死循环复读；而完全按原始概率随机抽样，又可能不小心抽到长尾里概率 `0.0001` 的胡言乱语词。**Temperature** 用来调节分布的“陡峭程度”，**Top-k / Top-p** 用来把荒谬的长尾候选词直接砍掉。
3. **为什么需要两种 Mask？**
   - **Causal Mask（因果掩码）**：防止语言模型“偷看答案”（未来词），保证自回归合法性。
   - **Padding Mask（填充掩码）**：批量处理长短不一的句子时，把补齐用的 `<pad>` 占位符从注意力计算和损失函数中彻底剔除。

---

## 2. 结构与数据流（Visuals & Tensor Shapes）

```mermaid
flowchart LR
    H["Final Norm 输出<br/>训练: [B, T, d]<br/>推理 Decode: [B, 1, d]"] --> WU["Unembedding / LM Head<br/>W_U: [d, V]"]
    WU --> Logits["Logits z<br/>[B, 1, V] (float)"]
    Logits --> Temp["除以温度 τ<br/>z' = z / τ"]
    Temp --> SafeSM["Safe Softmax<br/>(先减 max 防溢出)<br/>Probs p: [B, 1, V]"]
    SafeSM --> Filter["Top-k / Top-p 截断<br/>并重新归一化"]
    Filter --> Sample["多项式采样<br/>Next Token ID: [B, 1]"]
```

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

### 3.1 Unembedding（LM Head）与权重共享（Weight Tying）

$$
z = h_{\text{final}} W_U \in \mathbb{R}^{V}, \qquad W_U \in \mathbb{R}^{d_{\text{model}} \times V}
$$

- **Weight Tying（权重共享）**：GPT-2 与 GPT-3 论文中令 $W_U = W_E^\top$，输入词嵌入和输出投影共用同一份参数（省下 `617.6M` 参数）。3Blue1Brown 教学视频中为了直观解释“嵌入/解嵌入”的对称性，将两者画成两个独立矩阵。
- **Untied（不共享）**：现代大模型（如 **LLaMA-3 8B**，`tie_word_embeddings = false`）倾向让 $W_E$ 与 $W_U$ 独立学习——因为“理解输入词义”和“预测下一个词”的几何角色略有差异，大词表（`128,256`）下解绑往往带来更好的困惑度（Perplexity）。代价是 `lm_head` 单独占用 `128,256 × 4,096 = 525,336,576` 参数（占 8.03B 的 **6.54%**）。

### 3.2 Softmax 与数值稳定性（Safe Softmax / Log-Sum-Exp 技巧）

标准 Softmax 定义：
$$
p_i = \text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

**工程陷阱（指数爆炸溢出）**：
- 在 FP16 中最大正数是 `65,504`，只要 $z_i > 11.1$，$e^{z_i}$ 就会直接溢出成 `Inf`，导致 `Inf / Inf = NaN`！
- 即使在 FP32 中，只要 $z_i > 88.7$ 同样会溢出。

**Safe Softmax（分子分母同除 $e^m$，其中 $m = \max_j z_j$）**：
$$
p_i = \frac{e^{z_i - m}}{\sum_{j=1}^{V} e^{z_j - m}}, \qquad \text{因为 } z_i - m \le 0 \implies e^{z_i - m} \in (0, 1]
$$
由于最大值对应的指数恒为 $e^0 = 1$，分子绝不溢出、分母至少为 $1$（绝不除零）！这同时也是交叉熵损失中 **Log-Sum-Exp 技巧** 以及 **FlashAttention 在线 Softmax（Online Softmax）** 的核心数学基石。

### 3.3 Temperature（温度 $\tau$）的具体数值算例

$$
p_i(\tau) = \text{Softmax}\!\left(\frac{z}{\tau}\right)_i
$$

假设词表只有 3 个候选词，模型输出的原始 Logits 为 $z = [4.0,\; 2.0,\; 1.0]$，对比不同温度 $\tau$ 下的概率分布（数值经 `tools/verify_transformer_math.py` 校验）：

| 温度 $\tau$ | 缩放后 $z / \tau$ | 概率分布 $p = [p_1, p_2, p_3]$ | 行为特征 |
|---|---|---|---|
| $\tau \to 0^+$ | $[+\infty, \dots]$ | `[1.0000, 0.0000, 0.0000]` | **Greedy（贪婪解码）**：永远选最大 Logit，完全确定 |
| **$\tau = 0.5$（低温）** | `[8.0, 4.0, 2.0]` | `[0.9796, 0.0180, 0.0024]` | **更尖锐/保守**：强者恒强，适合代码、数学、事实问答 |
| **$\tau = 1.0$（标准）** | `[4.0, 2.0, 1.0]` | `[0.8438, 0.1142, 0.0420]` | **原分布**：忠实反映模型训练学到的概率校准 |
| **$\tau = 2.0$（高温）** | `[2.0, 1.0, 0.5]` | `[0.6285, 0.2312, 0.1402]` | **更平滑/发散**：提升低概率词被抽中的机会，更具创意也更易胡说 |
| $\tau \to +\infty$ | `[0, 0, 0]` | `[0.3333, 0.3333, 0.3333]` | **均匀分布**：完全随机乱抽 |

### 3.4 Top-k 与 Top-p（Nucleus Sampling）
- **Top-k**：只保留概率最高的 $k$ 个词（如 $k=50$），其余概率置 0 后重新归一化。缺点是 $k$ 固定——当模型非常确定（第 1 个词占 99%）时仍保留 49 个噪音词；当模型很发散（有 200 个合理续写）时又砍得太狠。
- **Top-p（核采样）**：将词按概率从高到低排序，取**累计概率首次超过阈值 $p$**（如 $p=0.9$）的最小候选集合。分布尖锐时自动只留 1–2 个词，分布平坦时自动放宽候选数，自适应能力显著优于固定 Top-k。

### 3.5 Masking：Causal Mask vs Padding Mask

以长度 $T=4$ 的句子为例，**Causal Mask** 在 Softmax 前加到注意力分数矩阵 $S = QK^\top / \sqrt{d_k}$ 上：

```text
Attention Scores + Causal Mask (行=Query 位置, 列=Key 位置):
         Key 0    Key 1    Key 2    Key 3
Query 0 [ s_00     -∞       -∞       -∞  ]  --> Softmax 后只能看 [0]
Query 1 [ s_10     s_11     -∞       -∞  ]  --> Softmax 后只能看 [0, 1]
Query 2 [ s_20     s_21     s_22     -∞  ]  --> Softmax 后只能看 [0, 1, 2]
Query 3 [ s_30     s_31     s_32     s_33]  --> Softmax 后能看   [0, 1, 2, 3]
```

**常见误区**：为什么必须加 $-\infty$ 而不是把分数置 `0`？因为 $e^0 = 1 \ne 0$！如果置 `0`，未来 Token 依然会分走可观的注意力权重；只有置为 $-\infty$（实现中通常用该精度下的极小负数），才满足 $e^{-\infty} = 0$。

**Padding Mask**：当同一 Batch 中请求 A 长 12 词、请求 B 长 4 词时，朴素实现需要把 B 右侧补 8 个 `<pad>`，并在注意力分数对应列上加 $-\infty$、同时在计算 Loss 时屏蔽 `<pad>`。

---

## 4. AI Infra 视角（Systems & Performance Impact）

1. **推理时只对最后一个 Token 算 `lm_head`**：Prefill 阶段处理长度为 $T = 4096$ 的 Prompt 时，只有最后一个位置 `h[:, -1:, :]` 需要乘以 `W_U [d, V]` 来预测第一个生成词；不要白白把整个 `[B, T, d]` 都乘以 128K 词表！
2. **训练期大词表 Logits 显存爆炸与 Chunked Cross-Entropy**：训练时所有 $T$ 个位置都要算交叉熵损失。若 $B=4, T=8192, V=128{,}256$，仅 BF16 的 Logits 张量就高达 $4 \times 8192 \times 128{,}256 \times 2\text{ B} = \mathbf{8.4\text{ GB}}$（FP32 下达 **16.8 GB**）！现代训练框架（如 Liger Kernel / Cut Cross-Entropy）通过按 Token 分块（Chunking）在线融合 `lm_head + LogSumExp + Loss`，避免物化完整 Logits 张量。
3. **现代推理引擎彻底消灭 Padding Waste**：在 vLLM / SGLang / FlashAttention-2 中，不再把不等长请求补零成矩形 `[B, T_max]`，而是使用 **Ragged / Packed Tensors（`varlen` 接口）** 把所有请求的真实 Token 紧凑拼接成一维长序列 `[total_tokens, d]`，配合 `cu_seqlens` 偏移数组隔离不同请求，零 Padding 浪费。
4. **Online Softmax 是 FlashAttention 的心脏**：Safe Softmax 需要先扫一遍求最大值 $m$、再扫一遍求分母和。FlashAttention 巧妙地在分块遍历 $K, V$ 时动态维护局部最大值 $m_{\text{new}}$ 并重缩放历史累加和，从而实现单次 HBM 扫描完成精确 Softmax。

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- Logits 是未归一化的线性打分，经 **Safe Softmax**（减去最大值防指数溢出）转为概率分布。
- 温度 $\tau < 1$ 使分布更尖锐确定，$\tau > 1$ 使分布更平滑发散；Top-p 能根据分布熵自适应截断长尾。
- Causal Mask 必须在 Softmax **之前**将未来位置设为 $-\infty$（绝非 `0`）；现代推理引擎则通过 Ragged/Packed 序列替代低效的 Padding Mask。

### 自检问题
1. 为什么 FP16 下如果直接计算 `exp(z)` 而不减去 `max(z)`，哪怕 Logit 只有 `12.0` 也会直接产生 `NaN`？
2. 在 Prefill 阶段，输入了 `4,096` 个 Prompt Token，如果忘记切片而把 `[1, 4096, 4096]` 全部乘以 LLaMA-3 的 `W_U [4096, 128256]`，会多浪费多少倍 `lm_head` 计算量与 Logits 显存？
3. 为什么把温度 $\tau$ 设为 `0` 时不能真的做除法 `z / 0`，而是在工程中直接分支到 `argmax(z)`？

---

**延伸阅读**：[Vaswani et al., 2017](references.md#vaswani-2017) · [3Blue1Brown Chapter 5](references.md#3b1b-gpt) · [Dao et al., 2022 (FlashAttention / Online Softmax)](references.md#dao-2022)
