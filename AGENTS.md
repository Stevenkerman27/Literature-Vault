当前目录是面向 Agent 查阅与双机协同的 Obsidian 文献知识库（`Literature-Vault`），按照 `docs/summerize.md` 整理文献与维护专题索引。

- **统一本地 PDF 根目录**：`D:\3D\Projects\Papers`（仅同步与索引四大主题子目录 `01-传统飞行器设计`、`02-生成式设计`、`03-神经网络`、`04-势流与可微伴随` 及 `_inbox`；原件不进 Git，由 `Literature/pdf-manifest.jsonl` 追踪哈希，在 `192.168.3.9` 与 `192.168.3.58` 间通过 `python tools/lit.py pdf-serve` / `pdf-sync` 双向自动同步）
- **目录与索引结构**：
  - 单篇笔记按四大主题组织在 `Literature/01-传统飞行器设计`、`Literature/02-生成式设计`、`Literature/03-神经网络`、`Literature/04-势流与可微伴随`，并与 `Literature/Topics/` 中 4 篇专题页一一对应
  - 全库轻量检索索引：`Literature/catalog.jsonl`（通过 `python tools/lit.py index` 更新）
  - 开发 Agent 提问与定向寻源队列：`Literature/Questions/Q-*.md`（通过 `python tools/lit.py ask / questions / answer` 管理）
- **客观纯净红线**：每篇单篇笔记及 `Questions/` 问题单只陈述客观科学/工程问题与论文本身，严禁出现个人项目名称（GRASS-plane / freeAss / DPanel 等）；项目模块决策各自维护在对应项目仓库内
- **Agent 常用命令与技能**：
  - 检索与按章节切片阅读：`python tools/lit.py search "<关键词>"`、`python tools/lit.py read <id> --sec method,limits`
  - 每次修改笔记后必跑校验：`python tools/lit.py index` 与 `python tools/lit.py check`
  - 新机器首次拉取后注册全局技能：`python tools/install_skills.py`（安装 `consult-literature` 与 `curate-literature`）
- **规范文档**：编辑或新建笔记前阅读 `docs/summerize.md`、`docs/obsidian-math.md`、`docs/pdf-figure-extraction.md`
