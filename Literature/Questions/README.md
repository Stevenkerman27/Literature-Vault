# 文献调研问题单队列（Questions Queue）

本目录用于衔接**项目开发 Agent** 与**文献管理 Agent**：当开发 Agent 在做项目时遇到现有文献库尚未覆盖（或仅有摘要、缺少公式/边界/数值细节）的科学、数学或算法问题时，在此提交**自包含、不带个人项目名称**的问题单；文献管理 Agent 唤醒时优先针对 `status: open` 的问题单定向检索新论文、下载精读入库并回填解答。

## 维护约定

1. **一题一文件**：命名格式为 `Q-YYYYMMDD-<slug>.md`，避免多台机器并发提问与作答产生 Git 合并冲突。
2. **严禁出现个人项目名称**：提问与回答均必须转译为通用的数学、物理、数值计算或机器学习规范描述（具体项目与 `Q-*` 的对应关系记录在各自项目仓库内）。
3. **命令行工具（推荐）**：
   - 开发 Agent 提问：`python tools/lit.py ask --priority P0 --topic 04 --title "..." --body "..."`
   - 查看待处理问题：`python tools/lit.py questions --status open`
   - 文献 Agent 回填解答：`python tools/lit.py answer Q-YYYYMMDD-xxx --notes "新入库笔记文件名" --summary-file answer.md`
