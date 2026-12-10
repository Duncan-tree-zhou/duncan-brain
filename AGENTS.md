# AGENTS.md —— agent 读写这份知识库的约定

> 人读 [README.md](README.md)。本文件只讲**怎么在这个仓库里找到答案、怎么写回去**。

## 1. 检索协议（先看这里，别全文 grep）

按代价从低到高，找到就停：

1. **查地图**：`knowledge/README.md` → 定位域（domain）→ 进目录的 `README.md` → 找页面 `id`；
2. **查术语**：`meta/glossary.md`，中文/英文/缩写都能命中；
3. **按 id 读页**：每个知识页 front-matter 里的 `id` 全局唯一，引用时用它；
4. **再 grep**：`rg -n "关键词" knowledge/`；
5. **查不到就明说**「知识库暂无」，不要用通用知识冒充库内容，也不要编造 `id`。

读完一页后，若 `prereq` 里有你不懂的 id，先读它——这是本库保证「深入浅出」的方式。

## 2. 页面格式（front-matter 必填）

```yaml
---
id: kb/transformer/02-attention     # 全局唯一，= 目录路径去掉 .md
title: 注意力机制：每个 token 自己决定看谁
domain: transformer                 # = knowledge/ 下一级目录名
difficulty: 2                       # 1 直觉 / 2 机制 / 3 推导 / 4 infra 取舍
prereq: [kb/transformer/embedding]  # 先读谁；没有就 []
infra: [kv-cache, flash-attention]  # 关联的工程主题，可空
updated: 2026-12-10
---
```

正文固定六段（顺序不变，缺段要写明「本文不涉及」）：

1. `## 一句话`——30 字内，先给结论；
2. `## 直觉`——不用公式，讲清「为什么需要它」；
3. `## 机制`——公式 + 张量形状 + 逐步流程；
4. `## 数字走一遍`——至少一个真实模型（GPT-3 / LLaMA-3）的具体数；
5. `## AI Infra 视角`——显存、带宽、算力、延迟，这一段是给平台岗用的；
6. `## 自测`——3 题，答案折叠在文件末尾 `## 答案`。

## 3. 写作红线

- **事实要有出处**：论文/官方文档进 `99-references.md`，正文用 `[R3]` 这种编号引用；
- **数字要能复算**：给出公式和代入值，别只写结果；
- **区分「论文口径」和「工程现状」**：2020 年的 GPT-3 和 2026 年的 LLaMA 架构差异要标年份；
- **中文为主，术语保留英文原词**（第一次出现时中英并列，之后可只用简称）；
- 单页超过 200 行就拆成两页，并更新父目录 `README.md` 的索引。

## 4. 改完必做

```bash
python3 tools/check-kb.py     # 一次查完：front-matter、id/路径、prereq、断链、索引覆盖
```

脚本覆盖的五件事：

1. `id` 与路径一致（`kb/<chapter>/<NN-slug>`）；
2. 六个必填字段齐全（`id/title/domain/difficulty/prereq/updated`）；
3. `prereq` 指向真实存在的 id；
4. 所有相对链接可解析；
5. 本章 `README.md` 索引了本章每一页。

新增/修改了术语 → 同步 `meta/glossary.md`；新增参考资料 → 追加到该章 `99-references.md`。

提交信息：`kb(transformer): 新增 kv-cache 页` / `kb: 修正 GPT-3 参数量口径`。

## 5. 不要做的事

- 不要把整篇论文翻译粘进来（那是存档，不是知识库）；
- 不要在没有出处的情况下写「实测」「业界普遍」；
- 不要改别人的页面结构——要改先改 `meta/conventions.md`，再全库统一。
