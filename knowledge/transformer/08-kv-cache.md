---
id: kb/transformer/08-kv-cache
title: KV cache：拿显存换计算，以及它为什么爆炸
domain: transformer
difficulty: 3
prereq: [kb/transformer/07-prefill-decode]
infra: [paged-attention, gqa, kv-quantization, capacity-planning]
updated: 2026-12-10
---

# KV cache

## 一句话

decode 每步都要用历史所有 token 的 K/V，重算太贵，于是缓存起来——缓存大小随上下文线性增长，成为长上下文的第一道墙。

## 直觉

生成第 100 个 token 时，注意力需要前 99 个 token 的 K/V。

不缓存：每一步都把这 99 个 token 重新过一遍 96 层，算出它们的 K/V。生成 T 个 token 的总计算量是 `O(T²)` 的前向——比训练还贵。

缓存：第一步算完就把 K/V 存下来，之后每步只算新 token 的 K/V，然后和缓存拼接。总计算量降到 `O(T)`（对 KV 而言），代价是显存里常驻一份 `2 · L · T · d_model` 的数据。

这是 Transformer 推理最重要的一笔交易：**用显存买计算**。它也直接决定了：为什么并发上不去、为什么 32K 会 OOM、为什么 GQA 成为标配。

## 机制

### 形状与增长

```text
第 ℓ 层，第 t 步：
  K_ℓ, V_ℓ : [B, h_kv, t, d_head]          ← 每步追加一列
  拼接后参与 attention：scores = q_t · K_ℓᵀ / √d_head
```

注意缓存的是**投影之后的 K、V**，不是原始隐藏状态——所以省掉的是 Q/K/V 投影和前面所有层的计算。

### 公式

```text
KV bytes = 2 · L · h_kv · d_head · bytes_per_elem · B · T
           ↑   ↑    ↑        ↑              ↑
           K和V 层数 KV头数  头维度         batch × 上下文
```

GQA 的 `h_kv` 可以远小于 `h`，这是现代模型省 KV 的主要手段。

### 为什么能省这么多

不做 cache 时，每生成一个 token 都要重算全部历史：`T` 步 × 平均 `T/2` 长度 = `O(T²)` 次投影。做 cache 后只有 `O(T)`。

对 2048 个 token：不做 cache 约 `2048²/2 ≈ 2.1M` 次 token-层计算，做 cache 只有 `2048` 次。**约 1000 倍**。

## 数字走一遍

### 每个 token 的 KV 有多大

| 模型 | L | h_kv | d_head | 每 token | 4K 上下文 | 32K 上下文 |
|---|---|---|---|---|---|---|
| GPT-3 175B | 96 | 96 | 128 | 4.5 MiB | 18 GiB | 144 GiB |
| LLaMA-2-7B | 32 | 32 | 128 | 0.5 MiB | 2 GiB | 16 GiB |
| LLaMA-3-8B (GQA) | 32 | 8 | 128 | 128 KiB | 0.5 GiB | 4 GiB |
| LLaMA-2-70B (GQA) | 80 | 8 | 128 | 320 KiB | 1.25 GiB | 10 GiB |

验算 LLaMA-3-8B：

```text
2 × 32 层 × 8 头 × 128 × 2B = 131,072 B = 128 KiB / token
4,096 tokens  → 512 MiB
32,768 tokens → 4 GiB
```

### 和权重比一比

```text
LLaMA-3-8B, FP16：
  权重     = 8.03B × 2B = 16.1 GB
  KV @4K × 1 条 = 0.5 GiB     → KV 是权重的 3%
  KV @32K × 8 条 = 32 GiB     → KV 是权重的 2 倍   ← 32K 为什么 OOM
```

### 反推并发（W1 的验收题）

```text
A100 80GB，gpu-memory-utilization = 0.90
  可用预算        = 80 × 0.9 = 72 GiB
  减去权重        = 72 − 16.1 = 55.9 GiB
  减去激活/CUDA 上下文/碎片 ≈ 4 GiB → 51.9 GiB 给 KV
  每条 4K 请求    = 0.5 GiB
  --------------------------------------------------
  最大并发        ≈ 103 条
```

把上下文改成 32K：每条 4 GiB → 只能放 **12 条**。这就是「上下文翻 8 倍，并发掉 8 倍」的口算方式。

## AI Infra 视角

**1. KV cache 是第二份模型。**
权重是固定成本，KV 是随流量增长的变动成本。做容量规划时，两个都要算：

```text
总显存 ≈ 权重 + (每 token KV × 平均上下文 × 并发) + 激活 + 碎片
```

**2. decode 的带宽里也含 KV。**
`T=4096, B=1` 时，每步读 `16.1 GB 权重 + 0.5 GiB KV`，KV 占 3%；`T=128K` 时 KV 到 16 GiB，**和权重一样大**，decode 速率直接腰斩。

**3. PagedAttention 解决的是碎片，不是总量。**
朴素实现要为每条请求预留「最大长度 × KV」的连续显存，实际用到一半就是 50% 浪费。vLLM 把 KV 切成固定大小的 block（如 16 token），按需分配、用页表映射，浪费降到几个百分点。**它让同样的显存能装更多并发，但不减少每 token 的字节数。**

**4. 省 KV 的四条路，按代价排序：**

| 方法 | 省多少 | 代价 |
|---|---|---|
| GQA / MQA | KV 头数降到 1/4 或 1/8 | 少量质量损失，需训练时决定 |
| KV 量化（FP8/INT8） | 减半 | 精度损失，kernel 支持 |
| 前缀共享 / prefix caching | 相同前缀部分复用 | 只对多轮对话、同 system prompt 有效 |
| 滑窗 / 稀疏注意力 | 只保留最近 N 个 | 丢失长距离信息 |
| MLA（DeepSeek） | 压到低秩潜向量，省一个量级 | 结构改动大，kernel 复杂 |

**5. 抢占与换出是显存不足时的兜底。**
并发超了，引擎会把某些请求的 KV 换到 CPU 内存（swap）或直接重算（recompute）。swap 受 PCIe 带宽限制（约 25 GB/s，比 HBM 慢 80 倍），recompute 则把 prefill 又做一遍。**两者都表现为延迟毛刺**，所以在线服务宁可降并发也不要频繁 swap。

**6. 观测点。**
`kv_cache_usage`（vLLM 有现成指标）持续 >90% 就说明并发被显存卡住，该降上下文、上 GQA 模型或加卡；同时看 swap/recompute 次数，那才是用户能感知的卡顿。

## 自测

1. 为什么缓存的是 K/V 而不是 Q？缓存隐藏状态（每层输入）行不行？
2. 一个 13B 模型（40 层、40 头、d_head=128、MHA、FP16），8K 上下文，单条 KV 多少？A100 80G 上只放权重后还能开几条？
3. GQA 把 KV 头从 32 降到 8，KV 省 4 倍。为什么 Q 头不跟着降？

## 答案

<details>
<summary>展开</summary>

1. Q 只属于当前 token，算完就丢，没有复用的必要；K/V 要被未来所有 step 用到。缓存「每层输入隐藏状态」也行（叫 recompute 派），但每步还要重做 Q/K/V 投影，多花约 `4Td²` 的算力，且省不了多少显存（隐藏状态是 `L×T×d`，KV 是 `2×L×T×d_head×h_kv`，GQA 下后者更小）——所以现代引擎缓存 K/V。
2. 每 token：`2 × 40 × 40 × 128 × 2B = 819,200 B = 800 KiB`；8K 上下文 = 6.25 GiB。权重 13B×2 = 26 GB，A100 80G 按 0.9 利用率有 72 GiB，减 26 减 4 ≈ 42 GiB → 约 6 条。这就是 MHA 在长上下文下不可用的原因。
3. Q 头决定「有几种问法」，保留多个 Q 头能维持表达能力；K/V 是被查询的对象，多个 Q 头共享一组 K/V 只是让它们查同一份资料，损失较小。这也是为什么 GQA 几乎不掉点，而 MQA 会掉。

</details>

## 延伸

- prefill/decode 的带宽账：[07](07-prefill-decode.md)
- 参数量与层数的关系：[06](06-parameter-ledger.md)
- vLLM 的 block 管理与调度：见知识地图「4. 推理系统」
