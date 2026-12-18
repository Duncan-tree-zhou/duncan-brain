---
id: ai-infra.transformer.tokenization-embedding-position
title: 分词、词嵌入与位置编码（Tokenization, Embedding & Position）
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 解释文本如何通过 BPE 变成离散 Token ID、经词嵌入矩阵映射为高维语义向量，以及为什么注意力机制必须注入位置信息——对比 GPT-3 绝对位置编码与 LLaMA-3 旋转位置编码（RoPE）。
prerequisites:
  - ai-infra.transformer.overview
related:
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.parameter-memory-ledger
  - ai-infra.transformer.logits-softmax-decoding
tags:
  - tokenization
  - bpe
  - embedding
  - positional-encoding
  - rope
updated: 2026-12-11
---

# 分词、词嵌入与位置编码（Tokenization, Embedding & Position）

> **一句话导读**：神经网络只能对连续浮点数做矩阵运算，而人类语言是离散符号序列。**Tokenization** 把文本切分为词表编号，**Embedding** 把编号查表映射成高维语义向量，**Positional Encoding / RoPE** 则弥补自注意力“天生不分先后顺序”的短板。

---

## 1. 直觉与动机（Intuition & Why）

### 为什么需要子词分词（Subword / BPE）？
- 如果按**字符（Character）**切分：词表很小，但一句话会变成极长的序列（注意力 $O(T^2)$ 算力与 KV Cache 爆炸），且单个字符缺乏语义。
- 如果按**整词（Word）**切分：词表会膨胀到数百万，且遇到生僻词、拼写变化或代码标识符就会变成未知词 `<UNK>`。
- **BPE（Byte-Pair Encoding）** 取折中：从字节（256 个基础符号）出发，反复合并语料中出现频率最高的相邻符号对，最终得到大小适中（如 GPT-3 的 `50,257`、LLaMA-3 的 `128,256`）的子词词表——常见词占 1 个 Token，罕见词拆成若干有意义的词根，且永不出现 `<UNK>`。

### 为什么需要语义词嵌入（Semantic Embedding）？
Token ID（如 `cat = 9246`, `dog = 9703`）只是离散索引，编号大小本身没有任何语义关系（`9703 > 9246` 不代表狗比猫大）。通过可学习的查表矩阵 $W_E \in \mathbb{R}^{V \times d_{\text{model}}}$，每个 Token 被映射到高维连续向量空间。训练后，语义相近或语法角色相似的词会聚集在相近区域，甚至出现方向上的线性结构（如经典直觉 $\vec{v}_{\text{king}} - \vec{v}_{\text{man}} + \vec{v}_{\text{woman}} \approx \vec{v}_{\text{queen}}$）。

### 为什么必须注入位置信息？
自注意力本质上是把输入当作**无序集合（Set）**来算两两相似度（置换等变性，Permutation Equivariance）：如果不提供位置信息，`"狗咬人"` 与 `"人咬狗"` 在去掉因果掩码前拥有完全相同的 Token 集合，模型根本分不清谁是主语、谁是宾语。因此，必须显式告诉模型每个 Token 在序列中的位置。

---

## 2. 结构与数据流（Visuals & Tensor Shapes）

对比 **GPT-3（入口处相加绝对位置编码）** 与 **LLaMA-3（在每层 Attention 内用 RoPE 旋转 Q/K）** 的数据流差异：

```mermaid
flowchart LR
    Text["原始文本<br/>'AI Infra rocks'"] --> Tok["BPE Tokenizer"]
    Tok --> IDs["Token IDs<br/>[B, T] (int)"]
    IDs --> Lookup["Embedding 查表 W_E<br/>[V, d_model]"]
    Lookup --> X["词向量 X<br/>[B, T, d_model]"]

    X --> GPT["GPT-3 路径:<br/>X + W_pos[0:T]<br/>(在 Block 之前相加)"]
    X --> Llama["LLaMA-3 路径:<br/>直接进入 Block<br/>在每层 Attention 内对 Q, K 做 RoPE 旋转"]
```

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

### 3.1 词嵌入矩阵（Token Embedding）
对于长度为 $T$ 的输入序列 $x = (x_1, \dots, x_T)$，查表等价于用 One-Hot 向量乘以权重矩阵 $W_E \in \mathbb{R}^{V \times d_{\text{model}}}$：
$$
e_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}
$$

- **GPT-3 175B**：
  $$
  V \times d_{\text{model}} = 50{,}257 \times 12{,}288 = 617{,}558{,}016 \approx 0.618\text{B}
  $$
  仅占 GPT-3 总参数（175.18B）的 **0.35%**（与 `week_1207.md` 中的计算完全一致）。
- **LLaMA-3 8B**：
  $$
  V \times d_{\text{model}} = 128{,}256 \times 4{,}096 = 525{,}336{,}576 \approx 0.525\text{B}
  $$
  占 LLaMA-3 8B 总参数（8.03B）的 **6.54%**！如果加上不共享权重的输出头 `lm_head`（同样 `525,336,576`），词表两端合计占了 8B 模型的 **13.08%**。

### 3.2 绝对位置编码（GPT-3 / 早期 Transformer）
- **2017 原论文**：使用固定的正弦/余弦函数生成位置向量加到 $e_t$ 上。
- **GPT-3**：使用可学习的绝对位置查表矩阵 $W_{\text{pos}} \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}$：
  $$
  h_t^{(0)} = W_E[x_t] + W_{\text{pos}}[t]
  $$
  GPT-3 的参数量为 $2{,}048 \times 12{,}288 = 25{,}165{,}824 \approx 25.2\text{M}$。
- **核心缺陷**：
  1. **硬长度天花板**：超过训练长度 $T_{\max} = 2{,}048$ 就没有对应行可查，几乎无法外推。
  2. **语义与位置混叠**：把位置直接加到语义向量里，经过几十层非线性变换后，相对距离信号容易被稀释。

### 3.3 旋转位置编码 RoPE（LLaMA-3 等现代 LLM 标配）
**RoPE（Rotary Position Embedding，[Su et al., 2021](references.md#su-2021)）** 换了一个极其优雅的几何思路：**不往词向量里“加”位置，而是在每层计算注意力之前，把 Query 和 Key 向量按每 2 维一组，在二维平面上旋转一个与位置 $m$ 成正比的角度 $m\theta_i$。**

对第 $i$ 组二维分量 $(q_{2i}, q_{2i+1})$，在位置 $m$ 处施加二维旋转矩阵：
$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix}
=
\begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix},
\quad \theta_i = \text{base}^{-2i / d_{\text{head}}}
$$

**为什么旋转这么神奇？** 当位置 $m$ 的 Query 与位置 $n$ 的 Key 做点积时，根据旋转矩阵正交性 $R_m^\top R_n = R_{n-m}$：
$$
\langle R_m q,\; R_n k \rangle = q^\top R_m^\top R_n k = q^\top R_{n-m} k
$$
**内积结果天然只依赖于两者的相对距离 $(n - m)$！** 同时：
- 零额外可学习参数（只需要按位置算 $\cos/\sin$ 缓存表）；
- 高频分量（$i$ 小）捕捉近距离局部语法，低频分量（$i$ 大）捕捉长距离全局依赖；
- 通过调大基底 $\text{base}$（如 LLaMA-3 将传统 `10,000` 提升到 **`500,000`**，配合 YaRN/NTK 缩放），可以平滑扩展到 128K 甚至百万级上下文。

---

## 4. AI Infra 视角（Systems & Performance Impact）

1. **Embedding 查表几乎不算 FLOPs，但属于随机访存（Gather）**：推理时输入 Token 查表耗时极低；分布式训练下若词表极大（如 128K–256K），通常在 Tensor Parallelism 下沿词表维做 **VocabParallelEmbedding** 切分，避免单卡冗余存储。
2. **大词表（50K → 128K）的系统权衡**：
   - **收益**：同样一段中文、英文或代码，LLaMA-3 的 128K 词表比 32K/50K 切出的 Token 数少 15%–30%——这意味着**更短的序列长度 $T$、更小的 KV Cache 显存、以及更少的自回归 Decode 步数**（直接降低端到端延迟！）。
   - **代价**：Embedding 与输出端 `lm_head` 权重体积增大，且输出层 `[B, d_model] × [d_model, V]` 的矩阵乘与 Softmax 计算量按 $V$ 线性上升。
3. **RoPE 的内核优化**：RoPE 是纯逐元素（Elementwise）访存受限算子，在 vLLM / SGLang / FlashInfer 中通常会预先缓存 `cos/sin` 表并与 QKV 投影或 Attention 内核融合（Fused RoPE），避免额外读写一次 HBM。
4. **KV Cache 存的是 RoPE 之后的 Key**：工程实现中必须在把 Key 写入 KV Cache **之前**完成 RoPE 旋转（因为每个历史 Token 的绝对位置固定），从而在后续 Decode 步骤中直接复用旋转后的 Key。

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- BPE 分词在序列长度与词表大小之间取得平衡；大词表（如 LLaMA-3 128K）虽增加首尾参数占比，但能显著减少 Token 数量从而节省推理步数与 KV Cache。
- GPT-3 的词嵌入占 `617.6M`（0.35%），而 LLaMA-3 8B 因词表扩大到 `128,256` 且不共享输出头，Embedding + LM Head 合计占 8B 参数的 **13.08%**。
- RoPE 通过在每层对 $Q, K$ 施加与位置成正比的二维旋转，在点积中自然涌现相对位置 $(n-m)$，以零参数开销取代了绝对位置编码，成为现代长上下文 LLM 的标准配置。

### 自检问题
1. 如果把 GPT-3 入口处的位置编码全部置零，但保留因果掩码（Causal Mask），模型是否仍然完全失去位置感知能力？（提示：思考不同位置能“看到”的历史长度差异，以及为何仍远远不够。）
2. 为什么 LLaMA-3 要把 RoPE 的 $\theta$ 基底从早期的 `10,000` 调大到 `500,000`？这对低频旋转分量的周期有什么影响？
3. 在推理引擎的 KV Cache 中，应该缓存 RoPE 之前的 Key 还是 RoPE 之后的 Key？如果在 Prefix Caching 场景下把同一段前缀挪到不同偏移位置呢？

---

**延伸阅读**：[Su et al., 2021 (RoFormer)](references.md#su-2021) · [Llama 3 Herd of Models](references.md#dubey-2024) · [Brown et al., 2020 (GPT-3)](references.md#brown-2020)
