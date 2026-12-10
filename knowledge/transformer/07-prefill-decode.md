---
id: kb/transformer/07-prefill-decode
title: prefill 与 decode：同一个模型，两套性能模型
domain: transformer
difficulty: 3
prereq: [kb/transformer/06-parameter-ledger]
infra: [roofline, ttft, tpot, batching, continuous-batching]
updated: 2026-12-10
---

# prefill 与 decode

## 一句话

prefill 一次算 T 个 token，是算力受限的大 GEMM；decode 每步只算 1 个，是带宽受限的 GEMV。两者瓶颈完全不同。

## 直觉

训练时模型同时看到整句话，一次前向就能给每个位置算 loss。推理时不行：第二个 token 依赖第一个的输出，只能**一个一个吐**。

于是推理被切成两段：

**prefill（预填充）**：把用户给的整段 prompt（假设 2048 个 token）一次性喂进去。T 行输入 × 矩阵，是标准的大 GEMM，GPU 的 Tensor Core 吃得很饱。这一段决定 **TTFT**（首 token 延迟）。

**decode（解码）**：接下来每次只处理 1 个新 token。矩阵还是那些矩阵，但左边只有一个向量——大 GEMM 退化成了 GEMV（矩阵 × 向量）。GPU 有 108 个 SM、几万个计算单元，喂一个向量根本吃不饱，**绝大部分时间在等 HBM 把权重搬过来**。

一个类比：prefill 是「把一本书一次读完做摘要」，decode 是「每写一个字都要重新翻一遍全书」。翻书（搬权重）成了瓶颈，不是写字（算）。

## 机制

### 两段的形状

```text
prefill:  X [B, T, d]  ×  W [d, 4d]      → 左边是 T 行
decode :  x [B, 1, d]  ×  W [d, 4d]      → 左边只有 1 行
```

矩阵乘的 FLOPs 随左边行数线性增长，但**读 W 的字节数不变**。所以：

```text
算术强度 AI = FLOPs / 读的字节数
prefill: AI ∝ T      （T 越大越算力受限）
decode : AI ∝ B      （只随 batch 增大，单条永远是 1）
```

### 用 Roofline 判断

硬件有个「脊点」（ridge point）：`峰值算力 / 峰值带宽`。

```text
A100 80G SXM: 312 TFLOPS(FP16 dense) / 2.0 TB/s = 156 FLOP/Byte
```

- AI > 156 → compute-bound，优化方向是提高精度/融合/减少冗余计算；
- AI < 156 → memory-bound，优化方向只有两个：**少读字节**（量化、GQA）或**多算一点**（增大 batch、投机解码）。

### 每 token 的账（GPT-3 175B，FP16）

```text
prefill, T=2048:
  FLOPs = 2 × 175e9 × 2048 = 717 TFLOP
  读权重 = 350 GB
  AI    = 717e12 / 350e9 ≈ 2048 FLOP/Byte     ≫ 156 → 算力受限

decode, 每步:
  FLOPs = 2 × 175e9 = 350 GFLOP
  读权重 = 350 GB
  AI    = 350e9 / 350e9 = 1 FLOP/Byte         ≪ 156 → 带宽受限
```

同一块卡，同一份权重，**算术强度差 2000 倍**。这就是为什么「GPU 利用率 20%」在 decode 阶段是正常现象，也是为什么 decode 的吞吐上不去。

### decode 的理论上限

```text
单卡 tokens/s ≤ 带宽 / 每 token 读取字节
              = 2.0 TB/s / 350 GB ≈ 5.7 tok/s      （GPT-3 单卡，权重装不下）
```

8B 模型（16.1 GB，能装进 80G）：

```text
2000 GB/s ÷ 16.1 GB ≈ 124 tok/s          ← 单条请求的理论天花板
实测通常 60–100 tok/s（取决于 kernel 效率）
```

提高 batch 能摊薄权重读取：`B=32` 时 AI ≈ 32，仍是带宽受限但吞吐放大 30 倍；`B≈156` 才到脊点。**这就是连续批处理存在的理由**。

## AI Infra 视角

**1. TTFT 和 TPOT 是两种 SLA，不能混谈。**
- `TTFT`（首 token 延迟）≈ 排队 + prefill，长 prompt 时由 prefill 主导；
- `TPOT`（每 token 输出时间）≈ decode 单步，由带宽和 batch 大小主导；
- 吞吐（tokens/s）是总量指标，和上面两个经常**互相伤害**：加大 batch 提升吞吐，但 TTFT 和 TPOT 都会变差。

排容量规划时先问「SLA 保谁」，再定 batch 策略。

**2. `gpu-memory-utilization` 管的是哪块显存。**
它控制留给**KV cache + 运行缓冲**的比例：权重先扣掉，剩下的按比例划给 KV block。调高它 → 能塞更多并发序列 → 吞吐上升；代价是碎片和 OOM 风险。它**不影响权重显存**，这是 W1 的验收点之一。

**3. chunked prefill 是把两段揉进一个 batch。**
新的长 prompt 会打断 decode 的节奏（一大段算力密集的 prefill 挤进来，让正在生成的低延迟请求卡顿）。解法是把 prefill 切成小块，和 decode 一起组 batch（vLLM 的 chunked prefill、Sarathi）。代价是 prefill 的 MFU 下降。

**4. 训练和推理的账本完全不同。**
训练每 token 约 `6N` FLOPs（前向 2N + 反向 4N），还要存激活做反向；显存里除了权重，还有优化器状态（Adam 混精通常每参数 12–16 字节）、梯度、激活。所以「训练环境」和「推理环境」的显存公式不能互相套用。

**5. 观测上先分阶段再看指标。**
只看 GPU 利用率会误判：prefill 时 80%+ 是好的，decode 时 20% 也可能是好的。正确做法是把 QPS 拆成 TTFT 分布、TPOT 分布、每阶段耗时，再对照 roofline 判断是「模型该优化」还是「机器不够」。

## 自测

1. 为什么单条请求的 decode 吞吐有个硬上限，而这个上限和 GPU 算力无关？
2. batch 从 1 加到 32，TPOT 会怎么变？吞吐呢？为什么？
3. 一个服务 TTFT 达标但 TPOT 不达标，你会先怀疑哪三个环节？

## 答案

<details>
<summary>展开</summary>

1. 因为 decode 是 GEMV，每步必须把全部权重从 HBM 读进 SM，而 HBM 带宽是固定的：`tok/s ≤ 带宽 / 权重字节`。加算力或换更强的 Tensor Core 都不改变这个上限，只有减字节（量化）或摊薄读取（batch）才行。
2. TPOT 通常略升或持平：权重的读取被 32 条请求摊薄，但每条请求还要读自己的 KV cache，且计算量增加。吞吐大幅上升（接近 32 倍，直到撞到带宽上限或 KV 显存上限）。
3. 依次看：(a) decode 的 batch 是否被 KV 显存卡住（并发上不去）；(b) kernel 是否效率低（GEMV 没融合、用了慢的 attention 实现）；(c) 是否被长 prefill 挤占（没开 chunked prefill，或调度策略偏向吞吐）。

</details>

## 延伸

- decode 为什么要缓存 K/V：[08 KV cache](08-kv-cache.md)
- 批处理与调度的工程实现：见知识地图「4. 推理系统」
