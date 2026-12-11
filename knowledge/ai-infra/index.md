---
id: ai-infra.map
title: AI Infra 知识地图（First-Principles Knowledge Map & Roadmap）
type: map
domain: ai-infra
topic: overview
status: active
difficulty: foundational
summary: 从第一性原理拆解 AI Infrastructure 的七大核心支柱、底层依赖关系、工程关注点与分阶段构建路线图。
prerequisites: []
related:
  - kb.root
  - ai-infra.transformer.index
  - ai-infra.transformer.infra-bridge
tags:
  - ai-infra
  - roadmap
  - systems
  - knowledge-map
updated: 2026-12-11
---

# AI Infra 知识地图（First-Principles Knowledge Map）

> **核心命题**：AI Infra 本质上是在解决一个物理翻译问题——**如何把深度学习模型的数学计算图，高效、经济、稳定地映射到受限于算力（FLOPs）、显存容量（Capacity）、访存带宽（HBM/SRAM Bandwidth）和互联带宽（NVLink/RDMA）的分布式硬件集群上。**

如果不理解模型结构，系统优化就会变成盲目调参；如果不理解硬件物理约束，算法改进就无法变成真实的吞吐量（Throughput）或延迟（Latency）收益。因此，本知识地图按“**模型机理 → 硬件物理 → 推理/训练/算子/压缩系统 → 集群与可观测性**”的依赖顺序组织为七大支柱。

---

## 1. 七大支柱依赖关系图

```mermaid
flowchart TD
    P1["1. Model Architecture & Mechanics<br/>(Transformer / Modern LLM / Scaling Laws)<br/>[ACTIVE: Transformer v1]"]
    P2["2. Hardware & Compute Physics<br/>(GPU Hierarchy / Interconnect / Roofline / Precision)<br/>[PLANNED]"]
    P3["3. LLM Inference & Serving Systems<br/>(Prefill & Decode / KV Cache / PagedAttention / vLLM)<br/>[PLANNED]"]
    P4["4. Distributed Training & Parallelism<br/>(DP/ZeRO/FSDP / TP / PP / CP / EP / Collectives)<br/>[PLANNED]"]
    P5["5. Kernels & Compilers<br/>(FlashAttention / Triton / CUDA / torch.compile)<br/>[PLANNED]"]
    P6["6. Model Efficiency & Compression<br/>(Quantization / MoE Systems / Sparse & Latent Attn)<br/>[PLANNED]"]
    P7["7. Cluster, Scheduling, Profiling & Reliability<br/>(NCCL / RDMA / K8s-Slurm / Profiling / SLO Bench)<br/>[PLANNED]"]

    P1 --> P3
    P1 --> P4
    P1 --> P6
    P2 --> P3
    P2 --> P4
    P2 --> P5
    P2 --> P6
    P5 --> P3
    P5 --> P4
    P6 --> P3
    P3 --> P7
    P4 --> P7
```

---

## 2. 七大支柱详解与路线图状态

| # | 支柱（Pillar） | 当前状态 | 核心工程问题（What It Solves） | 关键主题（Scope） | 入口 |
|---|---|---|---|---|---|
| **1** | **Model Architecture & Mechanics**<br/>模型架构与计算机理 | **`active`** (Transformer v1 已建成) | 模型前向/反向到底算了什么？参数、FLOPs、激活值与 KV Cache 如何随维度和序列长度增长？ | **Transformer 详解（v1 已完成）**、现代 LLM 演进（RoPE/GQA/SwiGLU/RMSNorm）、Tokenization（BPE/词表权衡）、Scaling Laws（Kaplan / Chinchilla / Inference-optimal） | [transformer/index.md](transformer/index.md) |
| **2** | **Hardware & Compute Physics**<br/>硬件与计算物理 | `planned` | 芯片的算力上限和访存上限在哪？为什么同一段矩阵乘法在不同 batch 下瓶颈完全不同？ | GPU 微架构（SM / Tensor Core / Warp）、存储层级（HBM → L2 → SRAM/Shared Mem）、互联拓扑（PCIe / NVLink / NVSwitch / InfiniBand / RoCE）、Roofline 模型与算术强度、数值格式（FP32 / TF32 / BF16 / FP16 / FP8 / INT4） | *Roadmap* |
| **3** | **LLM Inference & Serving Systems**<br/>推理与服务系统 | `planned` | 如何在给定 TTFT / TPOT SLO 下最大化单卡吞吐与显存利用率？ | Prefill vs Decode 双阶段特性、KV Cache 管理、PagedAttention 与显存碎片治理、Continuous Batching（Iteration-level Scheduling）、Prefix Caching、Speculative Decoding、Prefill/Decode 分离部署（Disaggregated Serving）、引擎对比（vLLM / SGLang / TensorRT-LLM） | *Roadmap*（先导桥梁见 [07-infra-bridge](transformer/07-infra-bridge-prefill-decode-kv-cache.md)） |
| **4** | **Distributed Training & Parallelism**<br/>分布式训练与并行策略 | `planned` | 单卡装不下模型或算太慢时，如何切分权重、激活、优化器状态和梯度，并隐藏通信开销？ | 显存四件套（Weights / Gradients / Optimizer States / Activations）、Activation Checkpointing、DP / ZeRO-1/2/3 / FSDP、Tensor Parallelism (TP)、Pipeline Parallelism (PP / 1F1B / Zero-Bubble)、Context/Sequence Parallelism (CP/SP)、Expert Parallelism (EP for MoE)、集合通信原语（AllReduce / AllGather / ReduceScatter / AllToAll）与计算通信重叠 | *Roadmap* |
| **5** | **Kernels & Compilers**<br/>算子、内核与编译器 | `planned` | 当框架级调度已达极限，如何靠算子融合和片上 SRAM 分块打破 HBM 带宽墙？ | FlashAttention / FlashDecoding（IO-Aware Tiling & Online Softmax）、GEMM 分块与算子融合（Fused RMSNorm/RoPE/SwiGLU）、Triton 编程范式、CUDA 线程层次与 Bank Conflict、图编译与捕获（`torch.compile` / TorchInductor / CUDA Graphs） | *Roadmap* |
| **6** | **Model Efficiency & Compression**<br/>模型效率与压缩系统 | `planned` | 如何在尽量不损精度的前提下，直接减少参数字节数、KV Cache 体积或单 token 激活计算量？ | 量化（PTQ / QAT / SmoothQuant / GPTQ / AWQ / FP8 / W4A16 vs W8A8）、MoE 系统工程（Routing / Token Drop / Load Balancing / AllToAll 通信）、高效注意力（MQA / GQA / MLA / Sliding Window / Sparse & Linear Attention） | *Roadmap* |
| **7** | **Cluster, Scheduling, Profiling & Reliability**<br/>集群、调度、性能剖析与可靠性 | `planned` | 生产环境中如何发现真实瓶颈、保障千卡集群稳定运行、并科学评估服务质量？ | NCCL 调优与 RDMA（RoCEv2 / IB）网络拓扑、GPU 集群调度（Kubernetes / Volcano / Slurm / 拓扑感知）、容错与异步 Checkpoint、性能剖析工具链（Nsight Systems / Nsight Compute / PyTorch Profiler）、推理指标与压测（TTFT / TPOT / ITL / E2E Latency / Goodput） | *Roadmap* |

---

## 3. 推荐学习与工程切入路径

### 路径 A：零基础 → AI Infra 全景（当前主线）
1. **先打通 Pillar 1（Transformer）**：完整阅读 [transformer/index.md](transformer/index.md) 的 `01` → `07`，建立“公式 ↔ 张量形状 ↔ 参数/显存账本 ↔ Prefill/Decode 瓶颈”的闭环。
2. **接着补齐 Pillar 2（Hardware & Roofline）**：把 `07` 中引入的算术强度和 HBM 带宽墙落到具体 GPU（如 H100 / B200）的硬件指标上。
3. **再分叉深入 Pillar 3（推理系统）或 Pillar 4（分布式训练）**，并结合 **Pillar 5（算子/编译器）** 与 **Pillar 7（Profiling）** 做真机验证。

### 路径 B：面向 LLM 推理工程师（Serving Focus）
`Pillar 1 (Transformer + KV Cache)` → `Pillar 2 (Roofline & Quantization Formats)` → `Pillar 3 (vLLM / PagedAttention / Continuous Batching / Disaggregation)` → `Pillar 6 (W4A16 / FP8 / MLA)` → `Pillar 5 (FlashAttention / CUDA Graphs)` → `Pillar 7 (TTFT/TPOT Profiling)`

### 路径 C：面向大模型训练基础设施工程师（Training Focus）
`Pillar 1 (Transformer Forward/Backward & Memory)` → `Pillar 2 (NVLink / IB / BF16 & FP8)` → `Pillar 4 (ZeRO/FSDP + 3D/EP Parallelism)` → `Pillar 5 (Fused Kernels & torch.compile)` → `Pillar 7 (NCCL / Checkpointing / Fault Tolerance)`

---

## 4. 演进原则（本仓库如何迭代该地图）

- **单点打透，再向相邻支柱扩展**：v1 专注把 **Pillar 1: Transformer** 做深、做透、做准（所有公式与数值经脚本验证），避免为尚未深入学习的领域创建空壳占位文档。
- **规划态显式标注**：上述标记为 `planned` 的支柱目前只存在于本路线图中；当某支柱开始建设时，在其对应子目录（如 `knowledge/ai-infra/hardware/`、`knowledge/ai-infra/inference/`）落地 `index.md` 与模块化笔记，并将此处状态切换为 `active`。
