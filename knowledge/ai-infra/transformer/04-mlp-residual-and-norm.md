---
id: ai-infra.transformer.mlp-residual-norm
title: MLP/FFN、残差连接与归一化（MLP, Residual Stream & Norm）
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 解析 Transformer 中占 2/3 以上参数的 MLP/FFN（含 SwiGLU 演进）、维持深层信号流通的残差流，以及 Post-Norm → Pre-Norm 与 LayerNorm → RMSNorm 的演进原因。
prerequisites:
  - ai-infra.transformer.self-attention
related:
  - ai-infra.transformer.parameter-memory-ledger
  - ai-infra.transformer.infra-bridge
  - ai-infra.transformer.study-review-week-1207
tags:
  - transformer
  - mlp
  - ffn
  - swiglu
  - residual
  - rmsnorm
updated: 2026-12-11
---

# MLP/FFN、残差连接与归一化（MLP, Residual Stream & Norm）

> **一句话导读**：如果说 Attention 是让 Token 之间“开会交流”，那么 **MLP（Multilayer Perceptron，多层感知机，又称 FFN 前馈网络）** 就是每个 Token 散会后“独立深度思考并调用记忆”的模块——它悄悄占据了大模型 **2/3 以上的参数和大部分计算量**；而 **Residual（残差连接）** 与 **Normalization（归一化）** 则是让 32~96 层网络既能训得动又不爆炸的双保险。

> **术语纠偏提示**：原始学习笔记 `week_1207.md` 中写作 `multiplayer perception`，正确英文全称应为 **Multilayer Perceptron（MLP，多层感知机）**，在 Transformer 论文中也常称为 **Position-wise Feed-Forward Network（FFN）**。

---

## 1. 直觉与动机（Intuition & Why）

### 1.1 为什么有了 Attention 还需要 MLP？
Attention 本质上是**在 Value 向量之间做线性加权平均**（除了算注意力权重的 Softmax 之外，对信息内容本身的变换是线性的）。没有 MLP，模型只能把上下文中的旧特征搬来搬去，缺乏足够的非线性表达能力与事实存储容量。

在机制可解释性（Mechanistic Interpretability）与 3Blue1Brown Chapter 7（[3B1B MLP](references.md#3b1b-mlp)）的视角中，MLP 就像一个**海量关联键值记忆库（Key-Value Associative Memory）**：
- **升维（Up-projection）**：把 $d_{\text{model}}$ 维的 Token 向量投射到一个更宽的高维特征空间（如 GPT-3 的 $4 d_{\text{model}} = 49{,}152$ 维），让成千上万个“特征检测神经元”（例如“是否在讨论迈克尔·乔丹”、“当前语境是否是 Python 函数定义”）并行被激活；
- **非线性门控/激活（GELU / SwiGLU）**：只让匹配成功的神经元保留正向激活，屏蔽无关神经元；
- **降维（Down-projection）**：把激活神经元对应的“知识向量”写回 $d_{\text{model}}$ 维的残差流（例如激活了“迈克尔·乔丹”神经元，就往残差流里写入“篮球 / 公牛队”方向的特征）。

注意：**MLP 对序列中每个 Token 完全独立地做完全相同的计算（Position-wise）**，不发生跨 Token 交互。

### 1.2 为什么需要残差连接与归一化？
- **残差连接（Residual Connection, $y = x + F(x)$）**：如果没有直连捷径，梯度反向传播穿过 96 层矩阵乘法后会迅速指数级衰减或爆炸。加上 `+ x` 后，反向传播自带一条梯度恒为 `1` 的**高速公路**，同时让每层只需学习“微调增量”而非从零重构表示。
- **归一化（LayerNorm / RMSNorm）**：经过多层残差累加后，向量的数值尺度（方差/范数）会逐渐漂移。归一化把每个 Token 的向量重新拉回到稳定尺度，防止数值溢出（尤其在 FP16/BF16 低精度下）并大幅加速收敛。

---

## 2. 结构与数据流（Visuals & Tensor Shapes）

### 2.1 标准 MLP（GPT-3）vs 门控 SwiGLU MLP（LLaMA-3）

```mermaid
flowchart LR
    subgraph GPT3 ["GPT-3 标准 MLP (2 矩阵, d_ff = 4d)"]
        direction LR
        X1["X<br/>[B, T, d]"] --> Up1["W_up<br/>[d, 4d]"]
        Up1 --> Act1["GELU<br/>[B, T, 4d]"]
        Act1 --> Down1["W_down<br/>[4d, d]"]
        Down1 --> Y1["Δ_mlp<br/>[B, T, d]"]
    end

    subgraph LLaMA3 ["LLaMA-3 SwiGLU MLP (3 矩阵, d_ff = 3.5d)"]
        direction LR
        X2["X<br/>[B, T, d]"] --> Gate["W_gate<br/>[d, d_ff]"]
        X2 --> Up2["W_up<br/>[d, d_ff]"]
        Gate --> SiLU["SiLU(·)<br/>[B, T, d_ff]"]
        SiLU --> Mul(("⊙ 逐元素乘<br/>[B, T, d_ff]"))
        Up2 --> Mul
        Mul --> Down2["W_down<br/>[d_ff, d]"]
        Down2 --> Y2["Δ_mlp<br/>[B, T, d]"]
    end
```

### 2.2 Post-Norm（2017 原论文）vs Pre-Norm（GPT-2/3、LLaMA-3 标配）

```text
Post-Norm (2017 Original Transformer):
  x ──▶ [ Sublayer (Attn/MLP) ] ──▶ (+) ──▶ [ LayerNorm ] ──▶ out
  └──────────────────────────────────▲
  问题：主干路径每次都被 Norm 截断，深层模型训练极易发散，高度依赖 Warmup。

Pre-Norm (GPT-3 / LLaMA-3 现代标准):
  x ──▶ [ Norm ] ──▶ [ Sublayer (Attn/MLP) ] ──▶ (+) ──▶ out
  └───────────────────────────────────────────────▲
  优势：主干残差流保持完全“干净”的恒等映射通路，96 层乃至更深模型稳定收敛。
  代价：最后一层输出后必须额外补一次 Final Norm，避免残差累积幅值过大。
```

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

### 3.1 为什么经典 Transformer 中 MLP 占了恰好 2/3 的 Block 参数？

对单层标准 Transformer Block（MHA + 标准 MLP，$d_{ff} = 4d$）：
- **Attention 参数**：$W_Q, W_K, W_V, W_O$ 各为 $d \times d$，共 **$4 d^2$**。
- **MLP 参数**：
  $$
  \text{MLP}(x) = \text{GELU}(x W_{\text{up}} + b_1) W_{\text{down}} + b_2
  $$
  其中 $W_{\text{up}} \in \mathbb{R}^{d \times 4d}$ 占 $4d^2$，$W_{\text{down}} \in \mathbb{R}^{4d \times d}$ 占 $4d^2$，合计 **$8 d^2$**。
- **单层 Block 合计**：$4d^2 + 8d^2 = 12 d^2$，因此 MLP 占单层参数的 $\frac{8d^2}{12d^2} = \mathbf{66.7\%}$（精确的 **2/3**）！

**GPT-3 175B 算例（$L=96, d=12{,}288, d_{ff}=49{,}152$）**：
- `W_up`：$96 \times 12{,}288 \times 49{,}152 = 57{,}982{,}058{,}496 \approx 57.98\text{B}$
- `W_down`：$96 \times 49{,}152 \times 12{,}288 = 57{,}982{,}058{,}496 \approx 57.98\text{B}$
- **MLP 总计**：**`115,964,116,992`（115.96B，占全网 175.18B 的 66.20%）**——恰好是整个 Attention 总参数（57.98B）的 **2 倍**！

### 3.2 现代 SwiGLU MLP（[Shazeer, 2020](references.md#shazeer-2020)）

LLaMA 系列采用 **SwiGLU** 替代 GELU：
$$
\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}, \qquad \text{SiLU}(u) = u \cdot \sigma(u) = \frac{u}{1 + e^{-u}}
$$
由于多了一个门控矩阵 $W_{\text{gate}}$（共 3 个矩阵），如果维持 $d_{ff} = 4d$，MLP 参数会涨到 $12d^2$。为了保持接近 $8d^2$ 的预算，SwiGLU 通常将 $d_{ff}$ 设为约 $\frac{8}{3}d$ 并向上对齐到硬件友好倍数（如 128/256 的整数倍）；而 **LLaMA-3 8B** 进一步调大到 $d_{ff} = 14{,}336 = 3.5 \times 4{,}096$（以弥补 GQA 缩减 Attention 后释放的参数预算，并强化知识容量）：
- **LLaMA-3 8B MLP 总参数**（无 bias）：
  $$
  32 \times 3 \times 4{,}096 \times 14{,}336 = \mathbf{5{,}637{,}144{,}576} \approx \mathbf{5.64\text{B}}
  $$
  占 8.03B 总参数的 **70.20%**！（比 GPT-3 的 66.20% 更高，因为 GQA 压缩了 Attention 的参数占比。）

### 3.3 LayerNorm vs RMSNorm（[Zhang & Sennrich, 2019](references.md#zhang-2019)）

对单个 Token 的特征向量 $x \in \mathbb{R}^{d}$：
- **LayerNorm（GPT-3）**：减均值 + 除标准差 + 缩放 $\gamma$ + 平移 $\beta$（每层 $2d$ 参数）：
  $$
  \text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta, \quad \mu = \frac{1}{d}\sum_{i=1}^d x_i,\; \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2
  $$
- **RMSNorm（LLaMA-3）**：去掉均值中心化与偏置 $\beta$，只按均方根（Root Mean Square）缩放（每层仅 $d$ 参数）：
  $$
  \text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma
  $$
  在 LLaMA-3 8B 中，全网共有 $2 \times 32 + 1 = 65$ 个 RMSNorm，总参数仅 $65 \times 4{,}096 = 266{,}240$（占总参数 `0.0033%`），却实实在在减少了约 10%–30% 的归一化算子延迟。

---

## 4. AI Infra 视角（Systems & Performance Impact）

1. **MLP 是 Tensor Core 最爱的算子，也是并行与稀疏化的主战场**：
   - MLP 内部是规整的大矩阵乘法（GEMM），且 Token 间完全独立，不涉及复杂的 KV Cache 依赖。
   - **Tensor Parallelism（Megatron-LM）**：对 $W_{\text{up}} / W_{\text{gate}}$ 按列切分、对 $W_{\text{down}}$ 按行切分，整个 MLP 只需在末尾做 **1 次 AllReduce** 即可完成跨卡同步。
   - **MoE（Mixture of Experts）**：因为 MLP 占了 70% 左右参数且是逐 Token 独立计算，现代超大规模模型（如 Mixtral、DeepSeek-V3）直接把稠密 MLP 替换成多个专家（Experts）+ 路由器（Router），让每个 Token 只激活少数几个专家，实现“总参数暴涨，单 Token 计算量不变”。
2. **RMSNorm 与 SiLU/GELU 虽占极少 FLOPs，却是 HBM 访存“隐形杀手”**：
   - 这些逐元素/归约算子算术强度极低（Memory-bound），如果按 PyTorch 朴素写法一步步执行，每步都要把 `[B, T, d_ff]` 从 HBM 读出来再写回去。
   - 工业界推理与训练框架（vLLM、Triton、FlashInfer、`torch.compile`）普遍将 **Residual Add + RMSNorm** 融合成单内核（Fused Add-RMSNorm），把 **Gate/Up 合并成一次 GEMM + Fused SiLU-Mul**，大幅削减 HBM 读写次数。
3. **无线性层 Bias 趋势**：从 LLaMA 开始主流模型几乎全部去掉了线性层（Q/K/V/O、MLP）的 Bias 项——既不影响收敛，又简化了量化、算子融合与分布式切分。

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- MLP（Multilayer Perceptron / FFN）在标准 Transformer 中占 Block 参数的 **2/3（$8d^2 / 12d^2$）**，在采用 GQA + SwiGLU 的 LLaMA-3 8B 中占比更高达 **70.20%**。
- Pre-Norm 保持了残差流的恒等通路，使深层 Transformer 训练稳定；RMSNorm 省去均值计算与偏置项，在不损精度的情况下降低访存开销。
- 在 AI Infra 视角下，MLP 是最适合 Tensor Parallelism 和 MoE 稀疏化的模块，而 Norm 与激活函数是 Kernel Fusion 的核心目标。

### 自检问题
1. 为什么在 `week_1207.md` 中只统计了 Attention 而漏填 `up-projection` 和 `down-projection` 时，总权重会少了约 116B（整整三分之二）？
2. SwiGLU 有 3 个矩阵（`gate`, `up`, `down`），为什么工程上常把 `W_gate` 和 `W_up` 拼成一个 `[d, 2 * d_ff]` 的矩阵做一次 GEMM？
3. 既然 RMSNorm 参数只占 LLaMA-3 8B 的 `0.0033%`，为什么大家还要花精力把 LayerNorm 换成 RMSNorm 并手写 Fused Triton/CUDA Kernel？

---

**延伸阅读**：[3Blue1Brown Chapter 7 (MLP)](references.md#3b1b-mlp) · [Shazeer, 2020 (GLU Variants)](references.md#shazeer-2020) · [Zhang & Sennrich, 2019 (RMSNorm)](references.md#zhang-2019) · [Xiong et al., 2020 (Pre-LN)](references.md#xiong-2020)
