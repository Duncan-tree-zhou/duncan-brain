---
id: kb/transformer/02-attention
title: 注意力机制：每个 token 自己决定该看谁
domain: transformer
difficulty: 2
prereq: [kb/transformer/01-token-embedding]
infra: [flash-attention, kv-cache, t2-memory]
updated: 2026-12-10
---

# 注意力机制

## 一句话

用「我要找什么」（Q）去匹配「我是什么」（K），按匹配度加权取出「我能给什么」（V）——这就是全部。

## 直觉

RNN 处理「他把它给了她」这类句子时，要一个词一个词传状态，信息传几跳就淡了，而且没法并行。

注意力换了个思路：**每个位置直接看全句所有位置，自己决定看谁、看多重**。

- 当前 token 先自问一句「我需要什么信息？」→ 向量 **Q**（query）；
- 每个 token 挂一个「我是什么」的标签 → 向量 **K**（key）；
- Q 和所有 K 做点积，点积大 = 匹配度高；
- 匹配度归一化成权重，再按权重把所有 token 的「我能提供的内容」**V**（value）加起来。

一个具体场景：「小明把书放在桌上，它很重」里的「它」，要判断指的是书还是桌子。Q 由「它」产生，K 由前面每个词产生，「书」的 K 和「它」的 Q 匹配度更高，于是 V(书) 权重大——模型就把「书」的信息搬给了「它」。

关键点：**这套匹配是学出来的**，不是规则。Q/K/V 三组投影矩阵在训练中学会「什么样的词该被什么样的词关注」。

## 机制

### 1. 单头缩放点积注意力

```text
输入 x [B, T, d_model]
W_Q, W_K, W_V : [d_model, d_model]

Q = x W_Q,  K = x W_K,  V = x W_V        → 各 [B, T, d_model]

scores = Q Kᵀ / √d_k                      → [B, T, T]
A      = softmax(scores, dim=-1)          → 每行和为 1
out    = A V                              → [B, T, d_model]
```

**为什么要除以 √d_k**：假设 q、k 各维独立、均值 0 方差 1，则 `q·k` 的方差是 `d_k`。d_k=128 时点积标准差约 11，softmax 会立刻饱和成近似 one-hot，梯度趋近 0，训练不动。除以 √d_k 把方差拉回 1。

**因果掩码（causal mask）**：GPT 系列是自回归的，第 t 个位置不能看 t 之后的内容。做法是把上三角的 scores 置为 `-∞`，softmax 后权重为 0。

```text
scores = QKᵀ/√d_k + mask,   mask[i][j] = 0 if j ≤ i else -inf
```

### 2. 多头（multi-head）

一个头只能表达一种「关注模式」。多头把 `d_model` 切成 h 份，每个头在自己的子空间里独立做注意力，最后拼回来：

```text
每头 d_head = d_model / h
Q,K,V: [B, h, T, d_head]
scores: [B, h, T, T]        ← h 个独立的 T×T 矩阵
out:    [B, h, T, d_head] → reshape [B, T, d_model] → × W_O
```

GPT-3：`h = 96`，`d_head = 128`，`96 × 128 = 12,288 = d_model`。

不同头学到不同东西（指代、句法、局部/全局），这是可解释性研究的常见观察，不是设计保证。

### 3. 复杂度

| 项 | 每个 token 的 MACs | 说明 |
|---|---|---|
| Q/K/V/O 四个投影 | `4 T d²` | 与上下文 T 线性、与 d² 成正比 |
| 注意力打分 QKᵀ | `T² d` | 平方项 |
| 加权求和 AV | `T² d` | 平方项 |

两者打平的临界点：`4T²d = 8Td²` → `T = 2d`。GPT-3 的 `d=12288`，意味着**上下文超过约 24K 时，注意力平方项才在算力上超过投影**。在这之前，说「注意力 O(T²) 所以长上下文很贵」是对的方向、错的理由——真正的瓶颈是显存和带宽，见下文。

## 数字走一遍

GPT-3 175B 单层、单序列、`T = 2048`、`d = 12,288`：

```text
注意力投影   : 4 × 2048 × 12,288² = 1.24 × 10¹²  MAC
注意力打分   : 2 × 2048² × 12,288 = 1.03 × 10¹¹  MAC
MLP          : 8 × 2048 × 12,288² = 2.47 × 10¹²  MAC   （见 03 页）
-------------------------------------------------------------
每层合计     ≈ 3.81 × 10¹² MAC = 7.6 TFLOP
96 层合计    ≈ 731 TFLOP
```

交叉验证：推理 FLOPs 约 `2N × T = 2 × 175e9 × 2048 = 717 TFLOP`。差 2%，来自位置/嵌入项和取整，说明账本对了。

参数账（单层）：

```text
W_Q, W_K, W_V, W_O 各 12,288 × 12,288 = 150,994,944
单层 4 × 150,994,944 = 603,979,776 ≈ 0.604B
96 层             = 57,982,058,496 ≈ 58.0B   （占总参数 33%）
```

## AI Infra 视角

**1. T² 的显存，不是 T² 的算力，先撞墙。**
`[B, h, T, T]` 在 FP16 下：GPT-3 单序列 `96 × 2048² × 2B = 805 MB`。单层还能忍，但训练要保存每层中间结果做反向——96 层就是 77 GB，还没算 MLP。这就是 FlashAttention 的动机：**不把 T×T 矩阵落 HBM，分块在 SMEM 里算**，显存从 O(T²) 降到 O(T)，FLOPs 不变。

**2. 解码时 attention 是纯访存。**
decode 阶段每步只有 1 个 query，要和 T 个历史 K/V 做点积——这是一次 GEMV，算力极低、带宽吃满。所以 decode 的 attention 开销 ≈ 读一遍 KV cache 的字节数，见 [08 KV cache](08-kv-cache.md)。

**3. 因果掩码浪费约一半算力。**
训练时算完整 T×T 再遮一半。理论上可以省 50%，实际受 tile 划分限制省不到那么多。

**4. 头数不改变 FLOPs，但改变访存模式。**
h=96 意味着 96 个小矩阵，每个 `T × 128`。小矩阵的 GEMM 效率远低于大矩阵，所以 kernel 实现（合并 QKV 投影为一次 GEMM、把 head 维并进 batch）对实际性能影响很大。

**5. 现代变体都在动「省什么」：**
GQA/MQA 省 KV cache 显存；FlashAttention 省 HBM 流量；滑动窗口/稀疏注意力省 T²；MLA 用低秩压缩省 KV。没有一个改了 softmax(QKᵀ/√d)V 这个骨架。

## 自测

1. 把 `d_head` 从 128 改成 64、头数翻倍，参数量和 FLOPs 各怎么变？
2. 为什么推理时 decode 阶段的 attention 是带宽瓶颈，而 prefill 阶段不是？
3. `T=4096`、`d=4096`、`h=32`，单层单序列的注意力打分要多少 MAC？和四个投影比谁大？

## 答案

<details>
<summary>展开</summary>

1. 参数量不变：`d_model × d_model` 与头数无关（每头 `d_model × d_head`，乘 h 仍是 `d_model²`）。FLOPs 也不变：打分仍是 `T²·d_model` 的乘法量。变的是访存模式和 kernel 效率——头越多，单头矩阵越小，GEMM 越难打满。
2. prefill 时 T 个 query 一起算，是 `[T,d]×[d,T]` 的大 GEMM，算力密集；decode 时只有 1 个 query，是 `[1,d]×[d,T]` 的 GEMV，算力和访存比极低，性能由读 KV cache 的带宽决定。
3. `2 × T² × d = 2 × 4096² × 4096 = 1.37 × 10¹¹` MAC；四个投影 `4 × 4096 × 4096² = 2.75 × 10¹¹` MAC。投影仍是注意力的 2 倍——`T = 2d` 的临界点在这里同样成立。

</details>

## 延伸

- 掩码的工程实现与数值稳定性：[09 常见误区](09-faq-misconceptions.md)
- KV cache 怎么从 attention 长出来：[07](07-prefill-decode.md) → [08](08-kv-cache.md)
- 论文原文与图示：[99 参考资料](99-references.md) `[R1] [R2]`
