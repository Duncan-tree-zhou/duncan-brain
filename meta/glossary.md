# 术语表（唯一来源）

> 正文首次出现术语时链到这里，不要就地重复定义。中英缩写都能查到。

## A–D

| 术语 | 英文 / 缩写 | 一句话定义 |
|---|---|---|
| 注意力 | attention | 用「查询-键-值」的匹配打分，让每个位置动态聚合其他位置的信息 |
| 自注意力 | self-attention | Q、K、V 都来自同一段序列的注意力 |
| 多头注意力 | multi-head attention, MHA | 把 d_model 拆成 h 个子空间各自做注意力，再拼接 |
| 分组查询注意力 | grouped-query attention, GQA | Q 有 h 个头、K/V 只有 h/g 个头，多个 Q 头共享一组 K/V，省 KV cache |
| 多查询注意力 | multi-query attention, MQA | GQA 的极端情况：所有 Q 头共享 1 组 K/V |
| 头维度 | head dim, d_head | 单个注意力头的宽度，通常 d_head = d_model / n_heads |
| 前馈网络 | feed-forward network, FFN / MLP | Transformer 块里的两层全连接，中间维度通常 4×d_model |
| 残差连接 | residual connection | 输出 = f(x) + x，保证梯度能直达浅层 |
| 层归一化 | LayerNorm, LN | 对单个 token 的特征维做归一化；RMSNorm 去掉均值中心化 |
| 预归一化 | pre-norm | 先归一化再进子层（现代 LLM 默认）；post-norm 是原始论文做法 |
| 位置编码 | positional encoding | 给无序的注意力注入顺序信息 |
| 旋转位置编码 | RoPE | 按位置旋转 q/k 向量，使内积只依赖相对距离 |
| 上下文长度 | context length | 一次前向能看到的 token 上限，决定注意力矩阵大小 |
| 词表 | vocabulary, vocab | 分词器能产出的 token 全集，GPT-3 为 50,257 |

## E–L

| 术语 | 英文 / 缩写 | 一句话定义 |
|---|---|---|
| 嵌入 | embedding | 把 token id 映射成 d_model 维向量 |
| 反嵌入 | unembedding / LM head | 把 d_model 映射回词表维度，得到 logits |
| 逻辑值 | logits | softmax 之前的未归一化分数 |
| 温度 | temperature | 采样时对 logits 的缩放系数，越大越随机 |
| 键值缓存 | KV cache | 推理时缓存历史 token 的 K/V，避免重复计算 |
| 预填充 | prefill | 一次性处理整段 prompt，算力密集 |
| 解码 | decode | 逐 token 生成，每步只算 1 个 token，访存密集 |
| 首次 token 延迟 | time to first token, TTFT | prefill 耗时 + 排队 + 调度 |
| 每 token 输出时间 | time per output token, TPOT | decode 阶段单步耗时 |
| 查表填充 | PagedAttention | 把 KV cache 按 block 管理，像虚拟内存一样消除碎片 |
| 连续批处理 | continuous batching | 每个 decode step 重新组 batch，不等最长序列 |

## M–Z

| 术语 | 英文 / 缩写 | 一句话定义 |
|---|---|---|
| 参数量 | parameter count, N | 模型权重总数，GPT-3 为 175B |
| 前向浮点运算 | FLOPs | 推理约 2N/token，训练约 6N×tokens |
| 算术强度 | arithmetic intensity | FLOPs / 访存字节，判断 compute-bound 还是 memory-bound |
| 内存墙 | memory wall | 算力增速快于带宽，导致大模型推理卡在搬权重上 |
| 模型浮点利用率 | MFU | 实测算力 / 硬件峰值算力 |
| 量化 | quantization | 用 INT8/FP8/INT4 表示权重或激活，换显存和带宽 |
| 专家混合 | mixture of experts, MoE | 每 token 只激活部分 FFN 专家，参数大但算力小 |
| 缩放定律 | scaling law | 损失随参数量、数据量、算力的幂律关系 |
| 字节对编码 | byte pair encoding, BPE | 主流分词算法，从字符逐步合并高频子串 |

## 易混

| 容易混 | 区别 |
|---|---|
| 参数量 vs 显存 | 参数量是元素个数；显存 = 参数量 × 每元素字节数（FP16 = 2B） |
| GB vs GiB | 1 GiB = 1.074 GB；买卡看 GB，算显存用 GiB |
| prefill vs training | prefill 是推理的第一步，不做反向传播，但同样是 compute-bound |
| 上下文长度 vs 显存 | 后者是结果；上下文翻倍，注意力矩阵面积翻 4 倍，KV cache 线性翻倍 |
