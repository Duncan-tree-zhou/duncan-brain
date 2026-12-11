---
id: ai-infra.transformer.parameter-memory-ledger
title: 参数量与显存账本：GPT-3 175B vs LLaMA-3 8B
type: ledger
domain: ai-infra
topic: transformer
status: evergreen
difficulty: intermediate
summary: 逐项精确核算 GPT-3 175B（含 12Ld² 经验法则与 27,938 矩阵拆解）与 LLaMA-3 8B 的参数构成、不同精度权重显存、训练期状态显存与 KV Cache 显存账本，所有数值由脚本校验。
prerequisites:
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.mlp-residual-norm
  - ai-infra.transformer.logits-softmax-decoding
related:
  - ai-infra.transformer.infra-bridge
  - ai-infra.transformer.study-review-week-1207
tags:
  - parameters
  - memory
  - ledger
  - gpt-3
  - llama-3
  - kv-cache
updated: 2026-12-11
---

# 参数量与显存账本：GPT-3 175B vs LLaMA-3 8B

> **一句话导读**：AI Infra 工程师拿到一个新模型配置（`config.json`），30 秒内就应该能心算出它的**总参数量、权重显存、训练显存底线、以及每个 Token 的 KV Cache 大小**。本页给出精确的通用公式，并用 **GPT-3 175B** 和 **LLaMA-3 8B** 逐项拉平账本。

> **数值可复现声明**：本页所有参数量、矩阵个数、占比、显存 GiB/GB 与 KV Cache 数值均由 [tools/verify_transformer_math.py](../../../tools/verify_transformer_math.py) 自动校验（零误差）。注：本文严格区分二进制 **`GiB = 2³⁰ B`**（`MiB = 2²⁰ B`、`KiB = 2¹⁰ B`）与十进制 **`GB = 10⁹ B`**。

---

## 1. 通用估算公式：经典 $12 L d^2$ 法则与现代修正公式

### 1.1 经典 MHA + 标准 MLP（$d_{ff} = 4d$）的 $12 L d^2$ 经验法则
在经典 Transformer（如 GPT-3）中，每个 Block 的主要矩阵参数为：
$$
N_{\text{block, classic}} = \underbrace{4 d^2}_{\text{MHA }(W_Q, W_K, W_V, W_O)} + \underbrace{8 d^2}_{\text{MLP }(W_{\text{up}}, W_{\text{down}})} = 12 d^2
$$
乘以层数 $L$ 再加上首尾词嵌入（若不共享为 $2 V d$，共享为 $V d$）：
$$
N_{\text{classic}} \approx 12 L d^2 + (1 \text{ 或 } 2) V d
$$
当 $d$ 很大时（如 GPT-3 的 $d=12{,}288$），$12 L d^2 = 173.95\text{B}$ 直接占据 **99.3%** 的参数，因此 **$12 L d^2$** 极其精准。

### 1.2 现代 GQA + SwiGLU 模型的精确公式（LLaMA-3 / Qwen / Mistral）
当模型引入 **GQA（$H_{kv} < H_q$）** 与 **SwiGLU（3 矩阵，$d_{ff} \ne 4d$）** 时，单层精确公式变为：
$$
N_{\text{block, modern}} = \underbrace{\left(2 + 2\frac{H_{kv}}{H_q}\right) d^2}_{\text{GQA Attention}} + \underbrace{3 d \cdot d_{ff}}_{\text{SwiGLU MLP}} + \underbrace{2 d}_{\text{2×RMSNorm}}
$$
全网总参数（假设无线性层 Bias、使用 RoPE 且输入/输出嵌入不共享）：
$$
N_{\text{modern}} = L \cdot N_{\text{block, modern}} + 2 V d + d
$$

---

## 2. GPT-3 175B 完整参数账本（含 27,938 矩阵拆解）

**模型规格**：$V = 50{,}257,\; T_{\max} = 2{,}048,\; L = 96,\; d = 12{,}288,\; H_q = H_{kv} = 96,\; d_{\text{head}} = 128,\; d_{ff} = 49{,}152$。

### 2.1 3Blue1Brown 8 类权重矩阵口径（直接对应 `week_1207.md`）

| 类别 | 矩阵个数（3B1B 拆分口径） | 单矩阵/计算表达式 | 精确参数量 | 占比 |
|---|---:|---|---:|---:|
| 1. **Semantic Embedding ($W_E$)** | `1` | $50{,}257 \times 12{,}288$ | `617,558,016` | `0.35%` |
| 2. **Query ($W_Q$)** | `9,216` ($96 \times 96$) | $96 \times 96 \times 128 \times 12{,}288$ | `14,495,514,624` | `8.27%` |
| 3. **Key ($W_K$)** | `9,216` ($96 \times 96$) | $96 \times 96 \times 128 \times 12{,}288$ | `14,495,514,624` | `8.27%` |
| 4. **Value / Value Down ($W_V$)** | `9,216` ($96 \times 96$) | $96 \times 96 \times 128 \times 12{,}288$ | `14,495,514,624` | `8.27%` |
| 5. **Output / Value Up ($W_O$)** | `96`（每层合并为 1 块） | $96 \times 12{,}288 \times 12{,}288$ | `14,495,514,624` | `8.27%` |
| 6. **MLP Up-projection ($W_{\text{up}}$)** | `96` | $96 \times 12{,}288 \times 49{,}152$ | `57,982,058,496` | `33.10%` |
| 7. **MLP Down-projection ($W_{\text{down}}$)** | `96` | $96 \times 49{,}152 \times 12{,}288$ | `57,982,058,496` | `33.10%` |
| 8. **Unembedding ($W_U$)** | `1` | $12{,}288 \times 50{,}257$ | `617,558,016` | `0.35%` |
| **合计（3B1B 8 类矩阵）** | **`27,938`** | **$12 L d^2 + 2 V d$** | **`175,181,291,520`** | **`100.00%`** |

> **关键核对**：
> - `1 + 9,216 + 9,216 + 9,216 + 96 + 96 + 96 + 1 = 27,938` —— 这就是 `week_1207.md` 里 `metrics: ~28,000` 背后的精确数字（27,938 个权重矩阵）！
> - Attention 四项（Q/K/V/O）合计 `57,982,058,496`（**33.10%**）；MLP 两项合计 `115,964,116,992`（**66.20%**）；首尾词嵌入合计 `1,235,116,032`（**0.71%**）。

### 2.2 工程完整口径核对（补全 Positional Embedding、LayerNorm 与 Bias）
上述 3B1B 教学表省略了占比极小的三项辅助参数，完整工程口径如下：
- **Positional Embedding ($W_{\text{pos}}$)**：$2{,}048 \times 12{,}288 = \text{25,165,824}$
- **LayerNorm ($\gamma, \beta$)**：$(2 \times 96 + 1) \times 2 \times 12{,}288 = \text{4,743,168}$
- **线性层 Bias**（每层 QKV $3d$ + O $d$ + MLP Up $4d$ + MLP Down $d$ = $9d$）：$96 \times 9 \times 12{,}288 = \text{10,616,832}$
- **三项合计**：仅 `40,525,824`（仅占 **0.023%**，可见做数量级估算时完全可忽略）。

因此 GPT-3 的两种完整口径为：
- **输入/输出不共享（Untied）**：`175,221,817,344`（`175.22B`）
- **输入/输出共享（Tied $W_E = W_U$，OpenAI GPT-2/3 默认）**：`174,604,259,328`（`174.60B`，论文简称 175B）

---

## 3. LLaMA-3 8B 完整参数账本（官方 `config.json` 精确匹配）

**模型规格**：$V = 128{,}256,\; L = 32,\; d = 4{,}096,\; H_q = 32,\; H_{kv} = 8,\; d_{\text{head}} = 128,\; d_{ff} = 14{,}336$，SwiGLU、RoPE（0 参数）、RMSNorm、无 Bias、`tie_word_embeddings = false`。

| 组件 | 形状与公式 | 精确参数量 | 占比 |
|---|---|---:|---:|
| **Token Embedding ($W_E$)** | $128{,}256 \times 4{,}096$ | `525,336,576` | `6.54%` |
| **Attention — $W_Q$** | $32 \times (4{,}096 \times 4{,}096)$ | `536,870,912` | `6.69%` |
| **Attention — $W_K$ (GQA 8 heads)** | $32 \times (4{,}096 \times 1{,}024)$ | `134,217,728` | `1.67%` |
| **Attention — $W_V$ (GQA 8 heads)** | $32 \times (4{,}096 \times 1{,}024)$ | `134,217,728` | `1.67%` |
| **Attention — $W_O$** | $32 \times (4{,}096 \times 4{,}096)$ | `536,870,912` | `6.69%` |
| ↳ *Attention 小计* | *$L \times 2.5 d^2$* | *`1,342,177,280`* | ***`16.71%`*** |
| **MLP — $W_{\text{gate}}$ (SwiGLU)** | $32 \times (4{,}096 \times 14{,}336)$ | `1,879,048,192` | `23.40%` |
| **MLP — $W_{\text{up}}$ (SwiGLU)** | $32 \times (4{,}096 \times 14{,}336)$ | `1,879,048,192` | `23.40%` |
| **MLP — $W_{\text{down}}$ (SwiGLU)** | $32 \times (14{,}336 \times 4{,}096)$ | `1,879,048,192` | `23.40%` |
| ↳ *MLP 小计* | *$L \times 3 d d_{ff}$* | *`5,637,144,576`* | ***`70.20%`*** |
| **RMSNorm（65 个 $\gamma$ 向量）** | $(2 \times 32 + 1) \times 4{,}096$ | `266,240` | `0.0033%` |
| **LM Head ($W_U$，不共享)** | $4{,}096 \times 128{,}256$ | `525,336,576` | `6.54%` |
| **LLaMA-3 8B 精确总计** | — | **`8,030,261,248`** | **`100.00%`** |

### 结构对比洞察：从 GPT-3 到 LLaMA-3 参数重心如何转移？
1. **Attention 占比腰斩（`33.10%` → `16.71%`）**：GQA 把 $W_K, W_V$ 缩减为 1/4，大幅削减了推理期 KV Cache 开销。
2. **MLP 占比进一步统治（`66.20%` → `70.20%`）**：释放的预算给了更宽的 SwiGLU（$d_{ff}=3.5d$），换取更强知识容量与推理能力。
3. **词表两端占比暴增（`0.71%` → `13.08%`）**：在中小参数模型（7B–8B）上使用 128K 大词表 + 不共享权重，Embedding + LM Head 已是不可忽略的显存大户！

---

## 4. 显存账本：权重、训练状态与 KV Cache

### 4.1 推理静态权重显存（按数值精度）

| 数值精度 | 每参数字节 | GPT-3 175B（按 `175.18B`） | LLaMA-3 8B（按 `8.030B`） | 单卡部署直觉（以 80 GiB H100 为例） |
|---|---:|---:|---:|---|
| **FP32** | `4 B` | `700.73 GB` (`652.60 GiB`) | `32.12 GB` (`29.91 GiB`) | 训练主权重精度，推理极少使用 |
| **BF16 / FP16** | `2 B` | `350.36 GB` (`326.30 GiB`) | **`16.06 GB` (`14.96 GiB`)** | LLaMA-3 8B 单卡轻松放下；GPT-3 需 ≥5~8 张 80G 卡 |
| **FP8 / INT8** | `1 B` | `175.18 GB` (`163.15 GiB`) | `8.03 GB` (`7.48 GiB`) | H100/B200 原生 FP8 推理主力档 |
| **INT4 (AWQ/GPTQ)** | `0.5 B` | `87.59 GB` (`81.58 GiB`) | `4.02 GB` (`3.74 GiB`) | LLaMA-3 8B 可跑在消费级 8GB 显卡或笔记本上 |

### 4.2 混合精度训练期静态显存（AdamW 经典 `16 Bytes / param` 法则）

不含激活值（Activations）时，标准混合精度（BF16/FP16 + FP32 AdamW）每个参数需要：
- **模型权重（BF16/FP16）**：`2 B`
- **梯度（BF16/FP16）**：`2 B`
- **优化器主权重副本（FP32 Master Weights）**：`4 B`
- **Adam 一阶矩 $m$ + 二阶矩 $v$（FP32）**：`4 B + 4 B = 8 B`
- **合计**：**`16 Bytes / param`**（如果梯度用 FP32 累加则为 `18 B / param`）

代入两个模型（仅静态状态，尚未算激活值！）：
- **LLaMA-3 8B**：$8.03\text{B} \times 16\text{ B} = \mathbf{128.48\text{ GB}}$（`119.66 GiB`）→ 单张 80 GiB GPU 根本装不下全参数训练，这就是为什么哪怕 8B 全量微调也要用到 **ZeRO / FSDP** 或 **LoRA**。
- **GPT-3 175B**：$175.18\text{B} \times 16\text{ B} = \mathbf{2.80\text{ TB}}$（`2,610.4 GiB`）→ 仅静态状态就至少需要 33 张以上 80 GiB GPU 切分存储。

### 4.3 KV Cache 显存账本（BF16 / FP16，2 Bytes/elem）

单 Token KV Cache 精确公式：
$$
\text{KV Bytes / Token} = 2\text{ (K 和 V)} \times L \times H_{kv} \times d_{\text{head}} \times \text{bytes\_per\_elem}
$$

| 模型 | 单 Token KV（BF16） | 对比无 GQA（MHA） | $B=1, T=2{,}048$ | $B=1, T=8{,}192$ | $B=1, T=131{,}072$ (128K) | $B=64, T=2{,}048$ |
|---|---:|---:|---:|---:|---:|---:|
| **GPT-3 175B** ($L=96, H_{kv}=96$) | **`4.50 MiB`** (`4,718,592 B`) | — | **`9.00 GiB`** | `36.00 GiB` | `576.00 GiB` | **`576.00 GiB`** |
| **LLaMA-3 8B** ($L=32, H_{kv}=8$) | **`128 KiB`** (`131,072 B`) | `512 KiB`（**省 4x**） | `256 MiB` (`0.25 GiB`) | **`1.00 GiB`** | **`16.00 GiB`** | **`16.00 GiB`** |

> **震撼直觉**：在 LLaMA-3.1 8B 跑 **128K 长上下文**时，哪怕 Batch Size 只有 **1**，KV Cache 就要吃掉 **`16.00 GiB`**——已经**超过了整个 8B 模型 BF16 权重本身（`14.96 GiB`）**！

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- 经典 Transformer 用 $12 L d^2$ 速算极其准确；现代 GQA + SwiGLU 模型需使用 $L[(2 + 2\frac{H_{kv}}{H_q})d^2 + 3 d d_{ff}] + 2Vd$。
- GPT-3 175B 的 3B1B 账本精确对应 `27,938` 个矩阵与 `175,181,291,520` 个权重；LLaMA-3 8B 精确为 `8,030,261,248`（`8.03B`），其中 MLP 占 70.20%、Attention 占 16.71%、Embedding+LM Head 占 13.08%。
- 推理部署看两块显存：**权重（`2N` 字节 @ BF16）+ KV Cache（`2 L H_kv d_head · 2 · B · T`）**；全量训练静态显存底线看 **`16N` 字节**。

### 自检问题
1. 如果把 LLaMA-3 8B 的 KV Cache 从 BF16 量化到 **FP8（1 Byte/elem）**，在 `B=1, T=131,072` 下 KV Cache 显存会降到多少 GiB？
2. 为什么 GPT-3 175B 的 Positional Embedding、LayerNorm 和全部 Bias 加在一起只占 `0.023%`，而在小模型（如 100M 参数级）上首尾 Embedding 的占比却可能高达 30% 以上？
3. 在一台单卡 80 GiB H100 上部署 BF16 的 LLaMA-3 8B，假设预留 10 GiB 给框架与激活开销，剩余显存理论上最多能同时容纳多少条长度 `T = 8,192` 的并发请求？（提示：用总可用显存减去 `14.96 GiB` 权重，再除以每条 `1.00 GiB` 的 KV Cache。）

---

**程序校验**：运行 `python3 tools/verify_transformer_math.py` 复现并验证本页全部数字。
**延伸阅读**：[Brown et al., 2020 (GPT-3)](references.md#brown-2020) · [Llama 3 Herd of Models](references.md#dubey-2024) · [HuggingFace Llama-3-8B Config](references.md#llama3-config)
