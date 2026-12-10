# AI Infra 知识地图 v1

> 这张图回答两个问题：**AI Infra 到底要懂哪些东西**、**我已经懂了哪些**。
> 每个域下列的是「能讲清就算掌握」的要点，不是论文清单。`✅` 已写进本库，`⬜` 待写。

## 怎么用

1. 想读某个主题 → 在下表找到域 → 进对应目录的 `README.md`；
2. 面试/复盘前自测 → 只看每域「要点」列，讲不出就打回；
3. 新增内容 → 先在对应域的 `⬜` 里认领一条，写完改成 `✅` 并链到页面。

目标岗位是**平台侧**（推理服务化、K8s GPU 调度、可观测、成本治理），所以每个域的落点都是「能不能算账、能不能定位瓶颈」，不是「能不能推导梯度」。

---

## 全景

```
        ┌──────────────────────────────────────────────┐
        │  8. Agent Infra  (运行时/工具/沙箱/评测/网关)   │
        ├──────────────────────────────────────────────┤
        │  7. 可观测与成本   6. 数据与存储               │
        ├──────────────────────────────────────────────┤
        │  5. 集群与编排 (K8s / 调度 / 拓扑)             │
        ├──────────────────────────────────────────────┤
        │  4. 推理系统      3. 训练系统                  │
        ├──────────────────────────────────────────────┤
        │  2. 模型原理 (Transformer 是地基)              │
        ├──────────────────────────────────────────────┤
        │  1. 基础: 数值格式 / 访存层级 / Roofline        │
        └──────────────────────────────────────────────┘
```

越往上越像「平台工程」，越往下越像「系统与数学」。你的优势在上四层，第 1–2 层是为了能和下四层的人对话。

---

## 1. 基础层 · 算力从哪来

| 要点 | 状态 | 页面 |
|---|---|---|
| 数值格式：FP32 / TF32 / FP16 / BF16 / FP8 / INT8 / INT4，为什么 LLM 用 BF16 | ⬜ | — |
| GPU 访存层级：寄存器 / SMEM / L2 / HBM，为什么 attention 是访存受限 | ⬜ | — |
| Roofline 模型：算术强度、带宽墙、算力墙 | ⬜ | — |
| CUDA 执行模型：grid / block / warp / occupancy | ⬜ | — |
| 从 kernel 视角看 GEMM 与 GEMV（decode 为什么是 GEMV） | ⬜ | — |

**能讲清就算掌握**：给一个 kernel 的实测带宽和理论带宽，能说出瓶颈在不在访存；能解释 `nsys` 与 `ncu` 各看什么。

## 2. 模型原理 · 一切账本的起点

| 要点 | 状态 | 页面 |
|---|---|---|
| Transformer 整体结构与数据流 | ✅ | [transformer/README.md](transformer/README.md) |
| 嵌入与反嵌入：为什么词表和 d_model 决定 0.6B 参数 | ✅ | [transformer/01-token-embedding.md](transformer/01-token-embedding.md) |
| 注意力机制：QKV、缩放、复杂度 O(T²d) | ✅ | [transformer/02-attention.md](transformer/02-attention.md) |
| FFN / 残差 / LayerNorm：为什么占 2/3 参数 | ✅ | [transformer/03-mlp-norm-residual.md](transformer/03-mlp-norm-residual.md) |
| 位置编码：绝对 / 正弦 / RoPE / ALiBi | ✅ | [transformer/04-position.md](transformer/04-position.md) |
| 输出层与采样：logits、softmax、temperature、top-p | ✅ | [transformer/05-output-sampling.md](transformer/05-output-sampling.md) |
| 参数量账本：逐项拆 GPT-3 175B | ✅ | [transformer/06-parameter-ledger.md](transformer/06-parameter-ledger.md) |
| prefill 与 decode 的计算特征差异 | ✅ | [transformer/07-prefill-decode.md](transformer/07-prefill-decode.md) |
| KV cache：公式、爆炸点、GQA/MQA/MLA | ✅ | [transformer/08-kv-cache.md](transformer/08-kv-cache.md) |
| 常见误区与面试口径 | ✅ | [transformer/09-faq-misconceptions.md](transformer/09-faq-misconceptions.md) |
| 现代架构演进：LLaMA / Qwen 相对 GPT-3 改了什么 | ⬜ | — |
| MoE：路由、专家并行、激活参数 vs 总参数 | ⬜ | — |
| 缩放定律：Kaplan / Chinchilla，算力怎么分配 | ⬜ | — |

## 3. 训练系统 · 把 1000 张卡用起来

| 要点 | 状态 |
|---|---|
| 并行策略：数据 / 张量 / 流水 / 专家 / 序列并行，各自切什么、通信量多少 | ⬜ |
| ZeRO 三阶段与 FSDP：显存省在哪，代价是什么 | ⬜ |
| 混合精度与 loss scaling | ⬜ |
| 通信原语与拓扑：NCCL、AllReduce、NVLink vs IB，带宽量级 | ⬜ |
| MFU 怎么算、怎么定位掉点（算子 / 通信 / 气泡） | ⬜ |
| Checkpoint：频率、异步保存、恢复时间与 GPU 小时成本 | ⬜ |
| 容错：慢节点、掉卡、弹性训练 | ⬜ |
| 数据管道：tokenizer、shuffle、预取，别让 GPU 等数据 | ⬜ |

## 4. 推理系统 · 平台岗主战场

| 要点 | 状态 |
|---|---|
| TTFT / TPOT / 吞吐 / 并发的关系，SLA 怎么定 | ⬜ |
| 批处理演进：静态 → 连续批处理 → chunked prefill | ⬜ |
| KV cache 管理：PagedAttention、前缀复用、抢占与换出 | ⬜ |
| 量化：W8A8 / W4A16、AWQ / GPTQ / FP8，精度与吞吐的取舍 | ⬜ |
| 投机解码：draft 模型、接受率、什么场景才划算 | ⬜ |
| PD 分离：为什么拆、拆完的通信代价 | ⬜ |
| 显存账本：权重 + KV + 激活 + 碎片，`gpu-memory-utilization` 到底管什么 | ⬜ |
| 网关与路由：多模型路由、限流、降级、A/B | ⬜ |

## 5. 集群与编排 · 你的加速带

| 要点 | 状态 |
|---|---|
| K8s GPU 栈：device plugin、nvidia-container-toolkit、operator | ⬜ |
| GPU 共享：MIG、时间分片、MPS，各自适用场景 | ⬜ |
| 调度：gang scheduling、拓扑感知、bin-packing、Volcano / Kueue | ⬜ |
| 配额与多租户：namespace quota、优先级、抢占 | ⬜ |
| 节点运维：驱动/CUDA 版本矩阵、Xid 错误、ECC、健康检查 | ⬜ |
| 存储挂载：CSI、并行文件系统、镜像拉取慢的解法 | ⬜ |

## 6. 数据与存储

| 要点 | 状态 |
|---|---|
| 训练数据：对象存储、并行读、shuffle 的 I/O 放大 | ⬜ |
| Checkpoint 存储：写入带宽、本地 NVMe 中转、恢复路径 | ⬜ |
| 模型分发：镜像 vs 权重挂载、冷启动时间 | ⬜ |

## 7. 可观测与成本 · JD 命中率最高（52%）

| 要点 | 状态 |
|---|---|
| 指标分层：集群 / 节点 / 进程 / 请求，各看什么 | ⬜ |
| GPU 指标：利用率、显存、SM 占用、DRAM 带宽、XID | ⬜ |
| 端到端追踪：一次请求的 TTFT 拆解（排队 / prefill / 调度 / 网络） | ⬜ |
| 成本模型：单 token 成本、单卡日成本、利用率与浪费 | ⬜ |
| 容量规划：从 QPS 和 SLA 反推卡数 | ⬜ |

## 8. Agent Infra · 差异化

| 要点 | 状态 |
|---|---|
| Agent 运行时：循环、状态、超时、重试 | ⬜ |
| 工具调用：schema、并行调用、失败恢复 | ⬜ |
| 沙箱：容器 / 微 VM / 文件系统隔离 | ⬜ |
| 上下文与记忆：压缩、检索、预算管理 | ⬜ |
| 评测：任务集、轨迹评估、回归 | ⬜ |
| 网关：多模型、配额、审计、成本归属 | ⬜ |

---

## 与 12 周计划的对应

| 周 | 主题 | 本库对应域 |
|---|---|---|
| W1 | LLM 系统基础、显存账本 | 2（已完成）+ 4 |
| W2 | CUDA / Triton / profiling | 1 |
| W3 | vLLM 源码 | 4 |
| W4 | 推理优化、量化 | 4 |
| W5 | K8s GPU 栈 | 5 |
| W6 | 调度、配额、可观测 | 5 + 7 |
| W7 | 分布式训练 | 3 |
| W8 | 容错与 checkpoint | 3 + 6 |
| W9 | Agent Infra | 8 |
| W10 | 推理网关 / PD 分离 | 4 + 8 |

## 当前进度

- 域：2 / 8 已开写
- 页：10 / 约 60
- 下一批建议：域 4「推理系统」的显存账本与批处理两页（直接对齐 W1 验收），再补域 1 的 Roofline（W2 用）
