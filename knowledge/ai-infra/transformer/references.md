---
id: ai-infra.transformer.references
title: Transformer 权威参考资料与延伸阅读（References）
type: reference
domain: ai-infra
topic: transformer
status: evergreen
difficulty: foundational
summary: 集中收录 Transformer 知识库引用的全部原始论文、现代 LLM 架构文献、AI Infra 系统论文、经典可视化教学资料与官方模型配置。
prerequisites: []
related:
  - ai-infra.transformer.index
  - ai-infra.transformer.overview
  - ai-infra.transformer.parameter-memory-ledger
  - ai-infra.transformer.infra-bridge
tags:
  - references
  - papers
  - transformer
  - ai-infra
updated: 2026-12-11
---

# Transformer 权威参考资料与延伸阅读（References）

> 本页集中维护 `knowledge/ai-infra/transformer/` 全部页面的权威引用来源。所有 arXiv 编号与模型规格均经核对。

---

## 1. 奠基论文（Foundational Transformer & GPT Papers）

- <a id="vaswani-2017"></a>**Vaswani et al. (2017)** — *Attention Is All You Need*. NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
  - 提出原始 Transformer 架构、Scaled Dot-Product Attention（$1/\sqrt{d_k}$）、Multi-Head Attention 与位置编码。
- <a id="brown-2020"></a>**Brown et al. (2020)** — *Language Models are Few-Shot Learners* (GPT-3). NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
  - GPT-3 175B（$L=96, d=12{,}288, H=96, d_{\text{head}}=128, T_{\max}=2{,}048$）原始架构与规模化定律实践。
- <a id="kaplan-2020"></a>**Kaplan et al. (2020)** — *Scaling Laws for Neural Language Models*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
  - 提出经典 $12 L d^2$ 非嵌入参数近似与早期训练算力/参数/数据缩放规律。
- <a id="hoffmann-2022"></a>**Hoffmann et al. (2022)** — *Training Compute-Optimal Large Language Models* (Chinchilla). [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
  - 修正计算最优缩放定律（参数量与训练 Token 数应等比例扩展，约 20 tokens / param）。

---

## 2. 现代 LLM 架构演进（RoPE, Pre-Norm, RMSNorm, SwiGLU, GQA, LLaMA-3）

- <a id="xiong-2020"></a>**Xiong et al. (2020)** — *On Layer Normalization in the Transformer Architecture*. ICML 2020. [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
  - 理论与实验证明 Pre-LN 相比 Post-LN 在深层梯度稳定性和免长 Warmup 上的优势。
- <a id="zhang-2019"></a>**Zhang & Sennrich (2019)** — *Root Mean Square Layer Normalization* (RMSNorm). NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
  - 提出移除均值中心化与偏置项的 RMSNorm，以更少计算与访存达到等价效果。
- <a id="shazeer-2020"></a>**Shazeer (2020)** — *GLU Variants Improve Transformer*. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
  - 系统对比 GEGLU、SwiGLU 等门控前馈网络，奠定现代 LLM 三矩阵 SwiGLU FFN 范式。
- <a id="su-2021"></a>**Su et al. (2021)** — *RoFormer: Enhanced Transformer with Rotary Position Embedding* (RoPE). [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
  - 提出旋转位置编码 RoPE，通过二维正交旋转在点积中自然编码相对位置。
- <a id="shazeer-2019"></a>**Shazeer (2019)** — *Fast Transformer Decoding: One Write-Head is All You Need* (MQA). [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
  - 首次指出自回归解码受限于 KV 显存带宽，提出 Multi-Query Attention。
- <a id="ainslie-2023"></a>**Ainslie et al. (2023)** — *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
  - 提出 Grouped-Query Attention（GQA），在 MHA 质量与 MQA 推理速度间取得工业界最佳平衡。
- <a id="dubey-2024"></a>**Meta AI / Dubey et al. (2024)** — *The Llama 3 Herd of Models*. [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)
  - LLaMA-3 8B/70B/405B 完整技术报告（128K tiktoken 词表、GQA、SwiGLU、RoPE $\theta=500{,}000$、长上下文与大规模训练系统）。
- <a id="llama3-config"></a>**Meta-Llama-3-8B Official Model Configuration** — `config.json` (`hidden_size=4096`, `num_hidden_layers=32`, `num_attention_heads=32`, `num_key_value_heads=8`, `intermediate_size=14336`, `vocab_size=128256`, `tie_word_embeddings=false`, `rope_theta=500000.0`). [HuggingFace Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)

---

## 3. AI Infra 推理与高效注意力系统（FlashAttention, PagedAttention, MLA）

- <a id="dao-2022"></a>**Dao et al. (2022)** — *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
  - 从 GPU HBM/SRAM 存储层级出发，用 Tiling + Online Softmax 消除 $O(T^2)$ HBM 读写。
- <a id="dao-2023"></a>**Dao (2023)** — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
  - 改进 Warp 分工与序列维并行度，进一步逼近 GPU Tensor Core 算力峰值。
- <a id="kwon-2023"></a>**Kwon et al. (2023)** — *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
  - 借鉴操作系统分页虚拟内存管理 KV Cache，消除显存碎片并大幅提高推理并发批大小。
- <a id="deepseek-v2-2024"></a>**DeepSeek-AI (2024)** — *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA). [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
  - 提出 Multi-head Latent Attention（MLA），将 KV 联合低秩压缩，显著突破长上下文 KV Cache 瓶颈。

---

## 4. 直观教学与工程参考（Visual Guides）

- <a id="3b1b-gpt"></a>**3Blue1Brown (Grant Sanderson)** — *But what is a GPT? Visual intro to transformers | Deep Learning, Chapter 5*. [3blue1brown.com/lessons/gpt](https://www.3blue1brown.com/lessons/gpt)
  - GPT-3 175B `27,938` 个矩阵与 `175,181,291,520` 参数分类可视化来源（直接对应 `week_1207.md`）。
- <a id="3b1b-attention"></a>**3Blue1Brown (Grant Sanderson)** — *Attention in transformers, visually explained | Deep Learning, Chapter 6*. [3blue1brown.com/lessons/attention](https://www.3blue1brown.com/lessons/attention)
  - 直观解释 Q/K/V 几何含义及 `value down` ($W_V$) + `value up` ($W_O$) 低秩分解直觉。
- <a id="3b1b-mlp"></a>**3Blue1Brown (Grant Sanderson)** — *How might LLMs store facts | Deep Learning, Chapter 7*. [3blue1brown.com/lessons/mlp](https://www.3blue1brown.com/lessons/mlp)
  - 以“关联键值记忆库”直觉解释 MLP 的 Up-projection、激活门控与 Down-projection。
