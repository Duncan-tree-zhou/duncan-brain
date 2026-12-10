---
id: kb/transformer/05-output-sampling
title: 输出层与采样：从 logits 到下一个 token
domain: transformer
difficulty: 1
prereq: [kb/transformer/01-token-embedding]
infra: [sampling, logits-memory, cross-entropy]
updated: 2026-12-10
---

# 输出层与采样

## 一句话

最后一层向量乘词表矩阵得到 logits，softmax 成概率，再按 temperature / top-k / top-p 抽一个 token。

## 直觉

模型不会「说」词，它只会给每个候选词打一个分。

最后一个 token 的向量是 `d_model` 维，我们想知道「下一个词是词表里每一个词的概率」。做法是乘一张 `[d_model, n_vocab]` 的反嵌入矩阵，得到 `n_vocab` 个数（logits）——每个词一个分。分数经过 softmax 变成概率。

然后要**选一个**：

- 永远选最高分（greedy / argmax）：稳定、可复现，但容易重复、无聊；
- 按概率抽（sampling）：有创造性，但会胡说；
- 中间地带：只保留前 k 个（top-k）或累积概率前 p（top-p），再按概率抽。

温度是「锐化/钝化」旋钮：`logits / T`。T 小 → 分布尖锐 → 保守；T 大 → 分布平坦 → 随机。

## 机制

```text
x  [B, T, d_model]
   │  LayerNorm（最后一次）
   ▼
h  [B, T, d_model]
   │  × W_U  W_U: [d_model, n_vocab]
   ▼
logits [B, T, n_vocab]          ← 我们只用最后一个位置 [-1]
   │  / T
   ▼
softmax(dim=-1) → probs
   │  top-k / top-p 截断 → 重新归一化
   ▼
sample → 下一个 token id
```

**训练时的用法**：所有位置同时算 loss，交叉熵

```text
loss = -log softmax(logits)[target]
```

**推理时的用法**：只要最后一个位置（前面位置的预测在生成时已经用过了）。

三种常见策略：

| 策略 | 做法 | 什么时候用 |
|---|---|---|
| greedy | `argmax(logits)` | 代码、抽取、要可复现 |
| temperature | `logits / T`，T ∈ (0, 2] | 通用对话，T≈0.7 |
| top-p (nucleus) | 保留累积概率 ≤ p 的最小集合 | 开放生成，p≈0.9–0.95 |
| top-k | 保留最高的 k 个 | 简单、和 top-p 可叠加 |

top-p 比 top-k 更合理：分布尖锐时自动保留很少的词，分布平坦时保留更多，而 k 是固定的。

## 数字走一遍

GPT-3 的 logits 张量：

```text
[B, T, 50257]  FP16
B=1, T=2048 →  2048 × 50257 × 2B = 205.9 MB   （单序列一份 logits）
B=32        →  6.6 GB
```

反嵌入的算力：

```text
d_model × n_vocab = 12,288 × 50,257 = 6.18 × 10⁸ MAC
对比整模型每 token 约 1.75 × 10¹¹ MAC → 占 0.35%
```

softmax 本身：

```text
n_vocab 次 exp + 一次求和 + 一次除法 ≈ 1.5 × 10⁵ 次运算
相对反嵌入的 6.18 × 10⁸ 可忽略
```

所以「softmax 很贵」是误解——**贵的是产生 logits 的那次大矩阵乘，以及存 logits 的显存**。

## AI Infra 视角

**1. 大词表在 decode 阶段是显性的带宽税。**
decode 每步要把 `W_U` 完整读一遍：`12,288 × 50,257 × 2B = 1.24 GB`。对 7B 级模型，`d_model=4096, vocab=128K` → `1.05 GB`，而整模型权重才 16 GB。**反嵌入能占到 decode 带宽的 5–10%**，并且它是 GEMV，效率极低。

**2. logits 显存要提前算。**
`[B, T, n_vocab]` 在训练时很容易爆：`B=64, T=4096, vocab=128K, FP16` 是 67.1 GB。所以训练框架都用 fused cross-entropy（分块计算 + 在线 softmax），不落完整张量。

**3. 采样参数是服务层的职责，不是模型的。**
同一份权重要同时支持 greedy（评测）和 T=0.9 top-p 0.95（对话），所以 vLLM 这类引擎把采样放在 CPU/GPU 的轻量步里，且**按请求配置**。这让 batch 变得异构：一个 batch 里每个序列的停止条件和采样参数都不同。

**4. 确定性是运维问题。**
temperature=0 也不是严格确定：batch 组合、浮点归约顺序、kernel 选择都会变。要可复现就固定 seed + 固定 batch 形状 + 关闭动态 batching，代价是吞吐。

**5. 结构化解码（constrained decoding）在输出层动手。**
JSON/正则约束的实现方式是：每步把不允许的 token 的 logits 置 `-inf` 再采样。成本是 `n_vocab` 大小的掩码，在 128K 词表下不能小看。

## 自测

1. temperature 为什么在 softmax **之前**作用于 logits，而不是直接改概率？
2. 一个 batch 里 8 条请求，采样参数各不相同，为什么这会拖累吞吐？
3. 训练时为什么不能只算最后一个位置的 loss？

## 答案

<details>
<summary>展开</summary>

1. 概率是 logits 的单调变换，直接改概率没有「温度」的自然定义；在 logits 上做除法再 softmax，等价于给分布的熵一个连续旋钮：T→0 退化为 argmax，T→∞ 退化为均匀分布。而且除法比在概率空间做幂运算数值稳定。
2. 引擎必须在同一次前向里服务 8 个不同配置：top-p 的截断是 per-sequence 的、长度不同导致 masking 不同、有人要 greedy 有人要采样。本来可以合并成一次大 kernel 的采样步骤被拆成 8 份小操作，GPU 利用率下降；再加上不同的停止条件会让 batch 频繁重排。
3. 训练是 teacher forcing：每个位置的「下一个词」都是已知的监督信号，所以一次前向能给 T 个训练样本；推理时后续 token 未知，只能一步一步来。这正是 prefill/decode 不对称的来源。

</details>

## 延伸

- 这个「一步一个 token」是怎么变成带宽瓶颈的：[07 prefill 与 decode](07-prefill-decode.md)
- 训练 vs 推理的整体差异：[07](07-prefill-decode.md)
