# duncan-brain

人类和多个 agent harness 共用的「第二大脑」，也是 Orca 的主工作目录。

它解决三个问题：

1. **我自己**：把 AI Infra 的知识从「看过」变成「讲得出、算得清」；
2. **agent**：给 Claude Code / dsh / Codex 之类的 harness 一个可检索、格式稳定的知识源，而不是每次重读论文；
3. **协作**：多个 agent 在同一套结构和约定上写，不会各写各的。

## 30 秒上手

| 你是谁 | 从这里开始 |
|---|---|
| 人（第一次来） | [knowledge/README.md](knowledge/README.md) —— AI Infra 知识地图，看哪块已写完、哪块待写 |
| 想直接读 Transformer | [knowledge/transformer/README.md](knowledge/transformer/README.md) |
| 是 agent | [AGENTS.md](AGENTS.md) —— 检索约定、写作规范、front-matter schema |
| 想知道为什么这么组织 | [meta/0001-仓库结构第一版.md](meta/0001-仓库结构第一版.md) |

## 目录

```
.
├── README.md                  # 人类入口（本文件）
├── AGENTS.md                  # agent 入口：约定 + 检索协议
├── knowledge/                 # ★ 知识正文，按学科树组织
│   ├── README.md              #   AI Infra 知识地图（总索引 / 进度）
│   └── transformer/           #   第一章：Transformer（v1 已完成）
├── meta/                      # 元信息：结构决策、写作规范、模板、术语表
│   ├── 0001-仓库结构第一版.md   #   架构决策记录（ADR）
│   ├── conventions.md         #   写作与命名规范
│   ├── glossary.md            #   中英术语对照（唯一来源）
│   └── templates/             #   知识页模板
├── tools/check-kb.py          # 知识库体检（front-matter / id / 断链 / 索引）
└── journal/                   # 碎片：周复盘、踩坑、待办（按日期命名）
```

## 三条约定

1. **一个知识页 = 一个可独立检索的最小单元**。太长就拆，不要写「大而全」的万字长文。
2. **正文只写结论和机制，出处集中在 `99-references.md`**。避免每个段落都挂链接。
3. **术语只在一处定义**（`meta/glossary.md`），正文首次出现时链接过去，不重复解释。

## 现状

- ✅ 仓库结构 v1（本 PR）
- ✅ AI Infra 知识地图 v1（8 个域 + 要点拆解）
- ✅ Transformer 章节 v1（10 篇正文 + 参考资料）
- ⬜ 推理服务、训练系统、K8s GPU 调度、Agent Infra（按知识地图排期）
