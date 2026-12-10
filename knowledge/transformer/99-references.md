# 参考资料

> 编号在正文里以 `[R1]` 形式引用。只收论文、官方文档、官方仓库；博客和视频放在最后。

## 论文

| 编号 | 资料 | 用在哪 |
|---|---|---|
| R1 | Vaswani et al., *Attention Is All You Need*, 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | 02/03/04：原始结构、复杂度表、正弦位置编码 |
| R2 | Brown et al., *Language Models are Few-Shot Learners*（GPT-3）, 2020 — [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | 06：Table 2.1 的层数/宽度/头数/上下文，参数量口径 |
| R3 | Xiong et al., *On Layer Normalization in the Transformer Architecture*, 2020 — [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | 03：pre-norm 与 post-norm 的稳定性差异 |
| R4 | Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022 — [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | 02/07：T² 显存、HBM 流量、分块计算 |
| R5 | Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021 — [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | 04：RoPE 的相对位置性质 |
| R6 | Zhang & Sennrich, *Root Mean Square Layer Normalization*, 2019 — [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | 03：RMSNorm |
| R7 | Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, 2023 — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | 08：GQA 省 KV 的原理与质量影响 |
| R8 | Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*（vLLM）, 2023 — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | 08：KV 分块管理、碎片、抢占 |
| R9 | Kaplan et al., *Scaling Laws for Neural Language Models*, 2020 — [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | 06：参数量/数据/算力的分配直觉 |
| R10 | Hoffmann et al., *Training Compute-Optimal Large Language Models*（Chinchilla）, 2022 — [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | 06：参数量不是越多越好 |
| R11 | Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*, 2016 — [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) | 01：BPE 原始动机 |
| R12 | Touvron et al., *LLaMA 2*, 2023 — [arXiv:2307.09288](https://arxiv.org/abs/2307.09288) / *LLaMA 3* 模型卡 | 06/08：现代架构参数与 GQA 配置 |

## 官方文档与代码

| 编号 | 资料 | 用在哪 |
|---|---|---|
| D1 | PyTorch `torch.nn.functional.scaled_dot_product_attention` — [docs](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | 02：融合 attention 的实际接口 |
| D2 | vLLM 文档（PagedAttention / 调度 / 指标）— [docs.vllm.ai](https://docs.vllm.ai/) | 07/08：工程实现与指标口径 |
| D3 | NVIDIA A100 数据表（带宽 2.0 TB/s、FP16 312 TFLOPS）— [product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 07：roofline 数字 |
| D4 | HuggingFace Transformers 模型实现（Llama/GPT2）— [github](https://github.com/huggingface/transformers) | 全章：可读的参考实现 |
| D5 | karpathy/nanoGPT — [github](https://github.com/karpathy/nanoGPT) | 全章：300 行能跑通的 GPT |

## 博客 / 讲解（非权威，用来建立直觉）

| 编号 | 资料 | 用在哪 |
|---|---|---|
| B1 | Jay Alammar, *The Illustrated Transformer* — [jalammar.github.io](https://jalammar.github.io/illustrated-transformer/) | 02：QKV 的图解 |
| B2 | Kipply, *Transformer Inference Arithmetic* — [kipp.ly](https://kipp.ly/transformer-inference-arithmetic/) | 07/08：推理 FLOPs 与带宽账的经典推导 |
| B3 | 3Blue1Brown, *Attention in transformers* 系列 | 02：可视化直觉 |
| B4 | Lilian Weng, *The Transformer Family v2.1* | 04/08：变体全景 |

## 维护规则

- 只增不改编号；论文有更新版本时在条目内注明（如 `v2, 2024`）；
- 链接失效先找官方存档（arXiv / 官方 docs），再考虑移除；
- 学习笔记（`week_1207.md`）属于个人材料，不进本表，在正文里以本地路径提及。
