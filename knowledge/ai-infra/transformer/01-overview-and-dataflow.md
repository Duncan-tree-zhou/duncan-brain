---
id: ai-infra.transformer.overview
title: Transformer 端到端架构与前向传播全流程
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 建立 Decoder-Only Transformer 的宏观心智模型（残差流 + 交替执行的 Attention 与 MLP），给出正确的前向传播步骤、精确张量维度流转，以及 GPT-3 175B 与 LLaMA-3 8B 的全局对照。
prerequisites:
  - ai-infra.map
related:
  - ai-infra.transformer.tokenization-embedding-position
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.mlp-residual-norm
  - ai-infra.transformer.logits-softmax-decoding
  - ai-infra.transformer.study-review-week-1207
tags:
  - transformer
  - architecture
  - forward-pass
  - residual-stream
updated: 2026-12-11
---

# Transformer 端到端架构与前向传播全流程

> **一句话导读**：现代大语言模型（Decoder-Only Transformer）的核心机制非常统一——把一串文本 Token 变成高维向量后，沿着一条“**残差流（Residual Stream）**”连续经过 $L$ 个相同结构的 Block；每个 Block 只做两件事：**Attention 负责在 Token 之间传递信息，MLP 负责在每个 Token 内部加工知识**；最后把最后一个位置的向量映射回词表，预测下一个 Token 的概率分布。

---

## 1. 直觉与动机（Intuition & Why）

在 Transformer（[Vaswani et al., 2017](references.md#vaswani-2017)）之前，序列建模主要依赖 RNN/LSTM：必须按时间步一个词接一个词地顺序计算，导致两个致命瓶颈：
1. **无法并行训练**：第 1000 个词必须等前 999 个词算完，现代 GPU 上万个并行计算核心无用武之地。
2. **长程依赖衰减**：所有历史信息被强行压缩进一个固定长度的隐藏状态向量，距离一远就“遗忘”。

Transformer 的突破在于**彻底抛弃循环结构，用自注意力（Self-Attention）让序列中任意两个位置只需一步（$O(1)$ 路径长度）就能直接交互**。

在理解现代 LLM（GPT-3、LLaMA-3 等 Decoder-Only 架构）时，最有用的心智模型是 **“残差流（Residual Stream）”**：
- 把每个 Token 的 $d_{\text{model}}$ 维向量想象成一条贯穿全网的**主干信息总线**。
- 每一层都不是“覆盖重写”这个向量，而是往总线上**累加一个增量（Delta）**：
  - **Attention 子层**：让每个 Token 抬头看前面的所有 Token，收集上下文线索，算出一个修正量 $\Delta_{\text{attn}}$ 加回主干。
  - **MLP 子层**：让每个 Token 闭门消化刚收集到的信息，调取模型权重中存储的模式与事实知识，算出另一个修正量 $\Delta_{\text{mlp}}$ 加回主干。
- 如此重复 $L$ 轮（GPT-3 重复 **96 轮**，LLaMA-3 8B 重复 **32 轮**），最后一个 Token 的向量已经融合了整段上下文的全部语义，只需做一次线性投影（Unembedding）+ Softmax，就能输出词表中每个候选词作为“下一个词”的概率。

---

## 2. 结构与数据流（Visuals & Tensor Shapes）

下图展示现代主流 **Pre-Norm Decoder-Only Transformer** 的精确前向传播顺序与张量维度（$B$: Batch Size，$T$: Sequence Length，$d$: $d_{\text{model}}$，$V$: Vocab Size）：

```mermaid
flowchart TD
    In["1. 输入 Token IDs<br/>[B, T] (int64)"] --> Emb["2. Token Embedding 查表 W_E<br/>[B, T, d_model]"]
    Emb --> Pos["2b. 位置信息注入<br/>GPT-3: + W_pos (此处相加)<br/>LLaMA-3: RoPE (在 Attention 内旋转 Q/K)"]
    Pos --> LoopStart["进入 Transformer Block（重复 L 次）"]

    subgraph Block ["Transformer Block × L (GPT-3: L=96, LLaMA-3 8B: L=32)"]
        direction TB
        LoopStart --> N1["3a. Pre-Norm (LayerNorm / RMSNorm)<br/>[B, T, d_model]"]
        N1 --> Attn["3b. Causal Multi-Head / Grouped-Query Attention<br/>Q,K,V(=value down) → Scores+Mask+Softmax → Output(=value up)<br/>[B, T, d_model]"]
        LoopStart --> Add1(("+ 残差连接 Residual<br/>[B, T, d_model]"))
        Attn --> Add1
        Add1 --> N2["3c. Pre-Norm (LayerNorm / RMSNorm)<br/>[B, T, d_model]"]
        N2 --> MLP["3d. MLP / FFN (Up → Act → Down / SwiGLU)<br/>[B, T, d_model]"]
        Add1 --> Add2(("+ 残差连接 Residual<br/>[B, T, d_model]"))
        MLP --> Add2
    end

    Add2 --> FinalNorm["4. Final Norm (LayerNorm / RMSNorm)<br/>[B, T, d_model]"]
    FinalNorm --> Unemb["5. Unembedding / LM Head (W_U)<br/>Logits: [B, T, V]"]
    Unemb --> Decode["6. Temperature + Softmax + Top-k/Top-p 采样<br/>Next Token Probabilities: [B, V]"]
```

### 精确顺序核对（纠正初学者常见误区）

对比原始学习笔记 `week_1207.md` 中的步骤草稿，真实的前向传播必须明确 4 个关键结构事实（详细逐条纠偏见 [08-study-notes-review-week-1207.md](08-study-notes-review-week-1207.md)）：
1. **Embedding 只在最开始做一次**，不在每一层内部重复执行（每一层接收的是上一层更新后的隐藏状态 $X^{(\ell)} \in \mathbb{R}^{B \times T \times d}$）。
2. **Attention 与 MLP 是在同一个 Block 内交替执行、共同循环 $L$ 次**，而不是把所有 Attention 堆完最后只做一次 MLP。
3. **Attention 内部先做 `value down`（$W_V$ 降维），聚合后再做 `value up`（$W_O$ 升维回残差流）**，两者合起来构成输出映射，不能反序也不能额外重复算一次 `output`。
4. **残差连接（`+`）与归一化（LayerNorm / RMSNorm）是每层的必备骨架**，缺一不可。

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

用 5 行紧凑方程即可写出整个 Pre-Norm Decoder-Only Transformer 的前向传播：

$$
\begin{aligned}
X^{(0)} &= E[x_{1:T}] \quad (+ P_{1:T} \text{ 若为 GPT-3 绝对位置编码}) \\
\tilde{X}^{(\ell)} &= X^{(\ell-1)} + \text{CausalAttn}^{(\ell)}\!\left(\text{Norm}_1^{(\ell)}(X^{(\ell-1)})\right), \quad \ell = 1, \dots, L \\
X^{(\ell)} &= \tilde{X}^{(\ell)} + \text{MLP}^{(\ell)}\!\left(\text{Norm}_2^{(\ell)}(\tilde{X}^{(\ell)})\right) \\
Z &= \text{Norm}_{\text{final}}\!\left(X^{(L)}\right) W_U \in \mathbb{R}^{B \times T \times V} \\
P(x_{t+1} \mid x_{\le t}) &= \text{Softmax}\!\left(\frac{Z_{:, t, :}}{\tau}\right)
\end{aligned}
$$

### 以 GPT-3 175B 与 LLaMA-3 8B 为例看核心维度规模

| 关键概念 | GPT-3 175B | LLaMA-3 8B | 物理含义 |
|---|---|---|---|
| **上下文窗口** | `2,048` tokens | `8,192` tokens（3.1 为 `131,072`） | 单次前向传播能“看见”的最大序列长度 $T_{\max}$ |
| **隐藏向量维度 $d_{\text{model}}$** | `12,288` | `4,096` | 残差流的“信息通道宽度” |
| **Block 堆叠层数 $L$** | `96` | `32` | 语义逐步提炼的“计算深度” |
| **总参数量** | `~175B`（3B1B 口径 `175,181,291,520`） | `8,030,261,248`（`8.03B`） | 模型权重总标量个数 |
| **权重矩阵总数** | `27,938` 个矩阵（3B1B 拆解口径） | `291` 个张量（HF 合并存储口径） | 注：`week_1207.md` 中 `metrics: ~28,000` 实为 **matrices（矩阵个数）**，详见 [06](06-parameter-and-memory-ledger.md) |

> **为什么同一架构既可以说“27,938 个矩阵”也可以说“几百个张量”？**
> 在 3Blue1Brown 的教学视角中，为了直观展示多头注意力，把每层 96 个头的 $W_Q^{(h)}, W_K^{(h)}, W_V^{(h)}$ 分别算作独立小矩阵（$96 \text{ 层} \times 96 \text{ 头} \times 3 = 27{,}648$ 个），加上每层 1 个合并输出矩阵 $W_O$（96）、2 个 MLP 矩阵（192）以及 Embedding/Unembedding（2），正好得到 **$27{,}938$ 个矩阵**。而在 PyTorch / HuggingFace 工程实现中，同一层所有头的 $W_Q$ 会拼成一整块大矩阵做一次 GEMM（矩阵乘法）以提高 GPU 利用率，底层总参数量完全一致。

---

## 4. AI Infra 视角（Systems & Performance Impact）

为什么工业界大语言模型几乎全部收敛到 **Decoder-Only**（而不是 2017 原论文的 Encoder-Decoder 或 BERT 的 Encoder-Only）？从系统工程看有三大硬原因：

1. **训练阶段高度并行（Teacher Forcing）**：给定一条长度为 $T$ 的训练文本，通过因果掩码（Causal Mask），一次前向传播就能同时计算所有 $T$ 个位置的下一个词预测损失，充分利用 GPU Tensor Core。
2. **推理阶段天然支持 KV Cache 复用**：生成第 $t+1$ 个词时，前面 $1 \dots t$ 个词因为只依赖更早的词，它们的 Key/Value 投影结果永远不会变化，可以直接缓存在显存中复用，避免重复计算。
3. **计算高度规则、易于分布式切分**：整个模型 99% 以上的参数和算力都集中在重复 $L$ 次的同构 Block 内的矩阵乘法（GEMM）上。这种极度规整的结构，使得 **Tensor Parallelism（层内切矩阵）** 和 **Pipeline Parallelism（按层切 Block）** 可以用极简的代码扩展到数万张 GPU。

同时，这个结构也埋下了 AI Infra 最核心的两大系统挑战（将在 [07-infra-bridge-prefill-decode-kv-cache.md](07-infra-bridge-prefill-decode-kv-cache.md) 深入展开）：
- **显存双头怪**：模型权重（静态显存）+ KV Cache（随 Batch 和序列长度动态线性膨胀）。
- **算力/带宽割裂**：处理提示词（Prefill）时是高并行的**计算受限（Compute-bound）**，逐词生成（Decode）时退化为矩阵乘向量，瞬间变成**访存带宽受限（Memory-bound）**。

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- Decoder-Only Transformer = `Embedding` + $L \times$ (`Pre-Norm → Causal Attention + Residual → Pre-Norm → MLP + Residual`) + `Final Norm → Unembedding → Softmax`。
- 残差流（Residual Stream）是贯穿全网的主干；Attention 负责 **Token 间路由**，MLP 负责 **Token 内加工**。
- `week_1207.md` 提到的 `~28,000` 指的是 3Blue1Brown 视角下 GPT-3 的 **`27,938` 个权重矩阵**（不是评估指标 metrics），而底层工程实现会把多头拼接成更少的大张量以提高 GPU GEMM 效率。

### 自检问题
1. 为什么在 Transformer 中，Attention 和 MLP 必须交替堆叠 $L$ 层，而不是只做一层很大的 Attention 再做一层很大的 MLP？
2. 给定输入 `[B, T]`，经过第 $\ell$ 层 Transformer Block 后输出张量的形状会发生变化吗？为什么保持形状不变对残差连接至关重要？
3. 在自回归推理（Decode）阶段，每生成一个新 Token 时，我们真正需要送进 `Unembedding (W_U)` 算 Logits 的是 `[B, T, d_model]` 全部位置，还是仅最后一个位置 `[B, 1, d_model]`？

---

**延伸阅读**：[Vaswani et al., 2017](references.md#vaswani-2017) · [Brown et al., 2020 (GPT-3)](references.md#brown-2020) · [3Blue1Brown Chapter 5](references.md#3b1b-gpt) · [Llama 3 Herd of Models](references.md#dubey-2024)
