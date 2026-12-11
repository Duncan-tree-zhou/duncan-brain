---
id: ai-infra.transformer.infra-bridge
title: 通往 AI Infra：Prefill/Decode、Roofline 与 KV Cache 瓶颈
type: concept
domain: ai-infra
topic: transformer
status: evergreen
difficulty: intermediate
summary: 架起从 Transformer 算法原理到 AI Infra 推理系统的桥梁：拆解 Prefill 与 Decode 的物理特性分化、用 H100 Roofline 算术强度解释“GPU 算力空转”、分析 KV Cache 显存与带宽双瓶颈，并映射至 FlashAttention、GQA/MLA 与 PagedAttention 等现代系统解法。
prerequisites:
  - ai-infra.transformer.parameter-memory-ledger
related:
  - ai-infra.map
  - ai-infra.transformer.self-attention
  - ai-infra.transformer.logits-softmax-decoding
tags:
  - ai-infra
  - prefill
  - decode
  - roofline
  - kv-cache
  - flashattention
  - pagedattention
updated: 2026-12-11
---

# 通往 AI Infra：Prefill/Decode、Roofline 与 KV Cache 瓶颈

> **一句话导读**：理解 Transformer 之后，迈入 AI Infra 的第一道认知跃迁是——**LLM 推理不是一个单一工作负载，而是由物理特性截然相反的两个阶段拼成的：Prefill（吃进 Prompt）是计算受限（Compute-bound），Decode（吐出回复）是显存带宽受限（Memory-bandwidth-bound）**。几乎所有现代推理引擎（vLLM / SGLang / TRT-LLM）和架构演进（GQA / MLA / FlashAttention / PagedAttention）都在围绕这对矛盾做文章。

---

## 1. 直觉与动机（Intuition & Why）

想象一家厨房（GPU）：
- **大厨切菜速度（Tensor Core 算力）**快到惊人——比如 NVIDIA H100 SXM 在 BF16 下每秒可做 **989 万亿次浮点运算（989 TFLOPS）**；
- **传菜通道（HBM3 显存带宽）**虽然也很快（**3.35 TB/s**），但相对于大厨的手速依然窄得多！

算一下两者的比值（硬件拐点 / **Ridge Point**）：
$$
\text{Ridge Point}_{\text{H100 BF16}} = \frac{989 \times 10^{12}\text{ FLOPs/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx \mathbf{295\text{ FLOPs/Byte}}
$$
这意味着：**每从 HBM 搬运 1 字节数据进芯片，大厨必须至少用它做 ~295 次计算，才能把 H100 的算力喂饱**；如果每搬 1 字节只做了 1 次计算，那么大厨 99.6% 的时间都在干等传菜！

现在看自回归 LLM 生成一次回复的两个阶段：
1. **Prefill（预填充阶段，决定 TTFT 首字延迟）**：用户发来一段 `1,024` 个 Token 的 Prompt。所有 Token 已知，可以**一次性打包成大矩阵并行前向计算**（GEMM：矩阵乘矩阵），顺手把每一层的 $K, V$ 填入 KV Cache。搬一次模型权重，可以同时服务 1,024 个 Token → **大厨满负荷运转（Compute-bound）**。
2. **Decode（解码阶段，决定 TPOT/ITL 每字延迟）**：模型只能一个词接一个词地顺序吐字（必须等第 $t$ 个词采样出来，才能算第 $t+1$ 个词）。当 Batch Size $B = 1$ 时，每次前向只处理 **1 个新 Token**（GEMV：矩阵乘向量）——为了吐出这 1 个词，GPU 必须把**整套 16 GB（LLaMA-3 8B）或 350 GB（GPT-3 175B）的模型权重 + 全部历史 KV Cache** 从 HBM 完整读一遍，却只做了区区几下乘加 → **极端 Memory-bound，Tensor Core 几乎全程空转！**

---

## 2. 结构与数据流（Visuals & Roofline Intuition）

### 2.1 Prefill vs Decode 时序与 KV Cache 复用

```mermaid
sequenceDiagram
    participant U as 用户 Prompt (T_in tokens)
    participant P as Prefill 阶段 (并行矩阵乘 GEMM)
    participant KV as HBM 中的 KV Cache
    participant D as Decode 阶段 (逐词 GEMV, 循环 T_out 次)

    U->>P: 一次性输入 [B, T_in]
    Note over P: Compute-bound<br/>决定 TTFT (Time To First Token)
    P->>KV: 写入全部 L 层前 T_in 个 Token 的 K, V
    P->>D: 输出第 1 个生成 Token

    loop 每生成一个新 Token (t = 1 .. T_out)
        Note over D: Memory-bandwidth-bound<br/>决定 TPOT / ITL (单 Token 间隔)
        KV-->>D: 读取全部历史 K, V + 整份模型权重
        D->>KV: 追加当前新 Token 的 1 份 K, V
    end
```

### 2.2 Roofline 模型直觉图（以 H100 SXM BF16 为例）

```text
实测性能 (TFLOPS)
  ▲
  │                         Compute Roof = 989 TFLOPS
  │                      ┌───────────────────────────────  ★ Prefill (T=1024, AI≈512+)
  │                     ╱                                    算力吃满 (Compute-bound)
  │                    ╱
  │       Bandwidth   ╱  Ridge Point ≈ 295 FLOPs/Byte
  │     Roof = 3.35  ╱
  │        TB/s     ╱   ● Decode (B=64, 仅看权重 AI≈64)
  │                ╱      仍在爬坡，增大 Batch 提升吞吐！
  │               ╱
  │   ● Decode (B=1, AI≈1)  ◀── 几乎完全被 HBM 带宽锁死！
  └──────────────────────────────────────────────────────▶ 算术强度 AI (FLOPs / Byte)
```

---

## 3. 核心数学与具体算例（Math + Worked Numbers）

### 3.1 线性层 FLOPs 与算术强度（Arithmetic Intensity）

一次乘加（MAC）计作 **2 FLOPs**（1 次乘 + 1 次加）。对于参数量为 $N_{\text{linear}}$ 的全部线性投影层（$W_Q, W_K, W_V, W_O, W_{\text{gate/up/down}}$），处理 $S$ 个 Token 的计算量与搬运量如下：
- **计算量**：$\text{FLOPs}_{\text{linear}} \approx 2 N_{\text{linear}} \cdot S$
- **权重搬运量（BF16，2 Bytes/param）**：$\text{Bytes}_{\text{weights}} = 2 N_{\text{linear}}$（假设权重只读一次，忽略相对极小的输入/输出激活搬运）
- **线性层算术强度**：
  $$
  \text{AI}_{\text{linear}} = \frac{\text{FLOPs}_{\text{linear}}}{\text{Bytes}_{\text{weights}}} \approx \frac{2 N_{\text{linear}} \cdot S}{2 N_{\text{linear}}} = \mathbf{S}\text{ FLOPs/Byte}
  $$

代入具体场景（数值经 `tools/verify_transformer_math.py` 核验）：
- **Decode ($B=1 \Rightarrow S=1$)**：$\text{AI}_{\text{linear}} \approx \mathbf{1}\text{ FLOP/Byte} \ll 295$！
  - 以 **LLaMA-3 8B（BF16 权重 `16.06 GB`）** 跑在 H100（`3.35 TB/s` 理论带宽）为例，哪怕忽略 KV Cache 与所有调度开销，单步仅搬运权重至少耗时：
    $$
    t_{\text{min}} = \frac{16.06\text{ GB}}{3{,}350\text{ GB/s}} \approx \mathbf{4.79\text{ ms / token}} \quad (\text{理论极限 }\approx \mathbf{208.6\text{ tokens/s}})
    $$
    若同时有 128K 上下文的 KV Cache（`17.18 GB` / `16.00 GiB`），每步总搬运量翻倍至 **`33.24 GB`**，理论单步延迟直接翻倍到 **`9.92 ms / token`**（极限骤降至 `~100.8 tokens/s`）！
- **Decode ($B=64 \Rightarrow S=64$)**：线性层算术强度升至 $\approx 64\text{ FLOPs/Byte}$——权重搬运成本被 64 条请求均摊，单步总吞吐暴涨近几十倍，而单用户延迟增加很少！**这就是为什么推理服务必须拼命做大 Batch Size（Continuous Batching）！**
- **Prefill ($B=1, T=1024 \Rightarrow S=1024$)**：$\text{AI}_{\text{linear}} \approx 1024 > 295$，牢牢跨过 H100 拐点进入 **Compute-bound** 区。

### 3.2 Attention 层的算术强度陷阱（为什么光增大 Batch 救不了长上下文？）

线性层权重可以跨 Batch 共享，**但不同请求的 KV Cache 彼此独立，无法跨 Batch 共享！**
- 在 Decode 阶段计算 Attention 时，对单条请求的第 $t$ 步：需要从 HBM 读取该请求全部历史 $K, V$（共 $2 \cdot H_{kv} \cdot d_{\text{head}} \cdot T \cdot 2$ 字节 / 层），而对每个历史 Token 只与当前 1 个 Query 做一次点积与一次加权累加（对 GQA 组大小 $g = H_q / H_{kv}$，每个历史 KV 元素被复用于 $g$ 个 Query 头）。
- 因此 Decode Attention 的算术强度上限约为：
  $$
  \text{AI}_{\text{decode-attn}} \approx \frac{4 H_q d_{\text{head}} T}{4 H_{kv} d_{\text{head}} T} = \mathbf{\frac{H_q}{H_{kv}} = g}\text{ FLOPs/Byte}
  $$
  - 在标准 MHA（GPT-3，$g=1$）下：无论 Batch Size 多大，Decode Attention 的算术强度永远锁死在 **`~1 FLOP/Byte`**！
  - 在 **LLaMA-3 8B（GQA $g = 32 / 8 = 4$）** 下：每读 1 份 KV 可以同时服务 4 个 Query 头，算术强度直接提升 **4 倍**，KV 带宽占用缩小 **4 倍**！

---

## 4. 现代 AI Infra 的系统化破局武器库（衔接知识地图）

从上面两套公式出发，就能一眼看透整个 AI Infra 推理优化的演进主线——**每一项明星技术都在精准打击公式里的某一个因子**：

| 瓶颈来源 | 对应数学因子 | 工业界核心解法 | 所属 AI Infra 支柱 |
|---|---|---|---|
| **Prefill 长序列 $O(T^2)$ HBM 读写爆炸** | 中间矩阵 $[B, H_q, T, T]$ | **FlashAttention / FlashAttention-2/3**（SRAM Tiling + Online Softmax，零 $T^2$ 物化） | Pillar 5（Kernels） |
| **Decode KV Cache 体积与带宽墙** | $2 L H_{kv} d_{\text{head}} \cdot \text{bytes} \cdot B \cdot T$ | **MQA / GQA（减 $H_{kv}$）**、**MLA（联合低秩压缩）**、**FP8/INT4 KV 量化（减 bytes）** | Pillar 1 & Pillar 6 |
| **静态预分配导致 60%–80% KV 显存碎片** | 无法做大有效 $B$ | **PagedAttention（vLLM）**（像操作系统虚拟内存一样按固定 Block 分页按需分配 KV） | Pillar 3（Serving） |
| **长短请求混跑导致 GPU 空等（木桶效应）** | 静态 Batch 利用率低 | **Continuous Batching**（Iteration 级调度，一条结束立刻插队补新请求） | Pillar 3（Serving） |
| **重复系统提示词 / 多轮对话重复 Prefill** | 重复计算 $T_{\text{prefix}}$ | **Prefix Caching / RadixAttention（SGLang）**（跨请求复用公共前缀 KV Block） | Pillar 3（Serving） |
| **Prefill 与 Decode 互相干扰 SLO** | TTFT 与 TPOT 冲突 | **Chunked Prefill** 与 **Prefill/Decode 分离部署（Disaggregated Serving）** | Pillar 3（Serving） |
| **Decode 阶段权重量纲太重（$B$ 小时带宽受限）** | $\text{Bytes}_{\text{weights}} = N \cdot \text{bytes}$ | **W4A16 / FP8 权重量化**（直接把搬运量砍半或砍到 1/4）+ **Speculative Decoding**（小模型起草、大模型一次并行验证多 Token，提高算术强度） | Pillar 3 & Pillar 6 |

---

## 5. 关键小结与自检问题（Key Takeaways & Self-Check）

### 关键小结
- **Prefill 是 Compute-bound（GEMM，决定 TTFT）**；**Decode 是 Memory-bandwidth-bound（GEMV，决定 TPOT/ITL）**。
- 在 H100 SXM BF16（`989 TFLOPS / 3.35 TB/s ≈ 295 FLOPs/Byte`）下，单路 Decode（$B=1$）的线性层算术强度仅 `~1 FLOP/Byte`，几乎完全受限于 HBM 带宽。
- 增大 Batch Size 可摊薄权重访存，却摊薄不了各自独立的 KV Cache 访存——因此需要 **GQA/MLA + PagedAttention + FlashAttention + 量化 + Continuous Batching** 组合拳协同破局。

### 自检问题
1. 假设你将 LLaMA-3 8B 的权重从 BF16（`2 B`）量化为 **W4A16（INT4 权重 `0.5 B`，FP16 激活）**，在 `B = 1` 且上下文很短（忽略 KV Cache）的 Decode 场景下，理论生成速度最多能提升几倍？如果是在 `T = 2048` 的 Prefill 场景下，W4A16 还能带来同样倍数的加速吗？为什么？
2. 为什么说在长上下文大 Batch 的 Decode 阶段，**GQA 把 $H_{kv}$ 从 32 降到 8** 不只是省了 4 倍显存容量，还同时把 Attention 的算术强度提高了 4 倍？
3. 为什么把一条长 Prompt 的 Prefill 和一群正在 Decode 的请求硬塞进同一个 Batch 会让正在 Decode 的用户感到明显卡顿（ITL 飙升），而 Chunked Prefill 或 PD 分离能缓解它？

---

**下一步阅读**：回到 [AI Infra 知识地图](../index.md) 查看 Pillar 2（Hardware & Roofline）与 Pillar 3（LLM Inference & Serving Systems）的完整规划。
**延伸阅读**：[Dao et al., 2022 (FlashAttention)](references.md#dao-2022) · [Kwon et al., 2023 (PagedAttention / vLLM)](references.md#kwon-2023) · [Ainslie et al., 2023 (GQA)](references.md#ainslie-2023) · [DeepSeek-V2 (MLA)](references.md#deepseek-v2-2024)
