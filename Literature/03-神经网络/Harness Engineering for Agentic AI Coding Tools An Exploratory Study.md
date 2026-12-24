---
title: "Harness Engineering for Agentic AI Coding Tools: An Exploratory Study"
authors:
  - Matthias Galster
  - Seyedmoein Mohsenimofidi
  - Jai Lal Lulla
  - Muhammad Auwal Abubakar
  - Christoph Treude
  - Sebastian Baltes
year: 2026
venue: "AIware '26 (Extended Version, arXiv:2602.14690v5)"
doi: "10.1145/3805760.3814887"
arxiv: "2602.14690"
source: "D:/3D/Projects/Papers/03-神经网络/Galster2026_HarnessEngineeringCodingTools.pdf"
status: read
tags:
  - paper
  - agent-harness
  - coding-agent
  - configuration
  - agents-md
  - empirical-study
  - llm-agent
---

> [!abstract] 原文摘要翻译
> 智能体式人工智能（Agentic AI）编码工具正日益广泛地自动化各类软件开发任务。开发者可以通过纳入版本控制的仓库级产物（例如 Markdown 与 JSON 文件）来配置这些工具。新兴术语 **Harness 工程（Harness Engineering）**拓展了上下文工程（Context Engineering）的范畴，将关注重点从单个模型的输入上下文延伸至围绕模型配置的整套机制。本文对智能体 AI 编码工具的仓库级配置机制进行了系统分析，覆盖 **Claude Code、GitHub Copilot、Cursor、Gemini 与 Codex** 五大主流工具。研究识别出从静态上下文到可执行模块与外部集成共 **8 类配置机制**，并在 **2,853 个 GitHub 开源仓库**上开展实证研究，检验这些机制是否以及如何被采纳，同时对 **上下文文件（Context Files）、技能（Skills）与子智能体（Subagents）**进行了细粒度深度剖析。核心发现有三：（1）上下文文件占据绝对主导地位，往往是仓库中唯一的配置机制，其中 `AGENTS.md` 正演变为跨工具互操作的事实标准；（2）采用技能与子智能体等高阶机制的仓库寥寥无几，且现有技能绝大多数仅依赖静态说明文档而非可执行脚本；（3）不同工具周边正在形成差异化的配置实践，其中 Claude Code 用户运用的配置机制谱系最为广泛。上述结论为理解 Harness 工程确立了首个跨工具实证基线，表明 `AGENTS.md` 是最自然的入门起点，并呼吁后续开展纵向追踪与受控实验，以评估配置策略如何演化及如何影响智能体实际效能。

# 一句话定位

**本文对五大主流 AI 编码工具（Claude Code、Copilot、Cursor、Gemini、Codex）建立 8 类仓库级版本化配置机制分类学，并对筛选自 37,249 个项目的 2,853 个活跃开源工程仓库（8.76%）开展横截面实证测绘：静态上下文文件占绝对主导（90.6%，其中 `AGENTS.md` 接收 364 次入向引用成为自下而上的跨工具事实标准），而高阶机制普遍低于 11%（Skills 5.5% 且 85.5% 无附加目录、仅 7.8% 含可执行脚本；Subagents 4.6% 且持久记忆采纳率 0/131）。** **硬边界：数据定格于 2026 年 2 月英文开源仓库静态快照（不可直接外推至闭源企业库），且仅刻画配置产物的存在形态而非受控效能因果增益。**

---

## 1. 问题与动机

基于大语言模型（LLM, Large Language Model）的智能体式 AI 编码工具正从被动问答的对话式助手，演进为能够以更少人工干预自主操作开发环境、项目文件、外部数据源与命令行工具的主动式工程系统。早期此类工具通常只运行由基础模型驱动的单一中央智能体循环（Central Agent Loop）；随后 GitHub Copilot、Cursor 等传统对话/编辑器工具也纷纷通过智能体模式（Agent Mode）提供类似能力，各厂商继而推出丰富的仓库级配置与扩展接口，甚至允许开发者定义在独立上下文中并行运行的自定义子智能体。

为建立清晰的研究边界，论文首先厘清了该领域容易混用的六组核心概念：

- **智能体（Agent）与细粒度工具（Tool）**：智能体是目标导向组件，负责解析用户目标、拆分步骤、选择并调用工具，并在循环中动态修正计划；细粒度工具则是具有确定性、有界功能的原子能力（如执行 Shell 命令的 Bash 工具），有别于 Claude Code、OpenAI Codex 这类广义的“智能体式 AI 编码工具”。
- **上下文（Context）与执行框架（Agent Harness）**：上下文指单次模型调用接收的完整输入；而**智能体 Harness** 是包裹在底座模型之外的软件运行层，负责驱动智能体循环、为每次调用拼装上下文、暴露工具模式（Tool Schema）以及维护跨轮状态。
- **上下文工程（Context Engineering）与 Harness 工程（Harness Engineering）**：前者聚焦于设计 Harness 在运行时拼装给模型的上下文内容；后者则上升到通过各类仓库级配置机制对整个 Harness 行为（静态上下文、权限与规则、生命周期钩子、工作流技能、子智能体及外部协议连接）进行系统化定制。
- **配置机制（Configuration Mechanism）与配置产物（Configuration Artifact）**：配置机制是开发者定制工具行为的抽象手段（如上下文文件或子智能体定义）；配置产物则是机制在仓库中的具象实例，既可以是单个文件（如 `CLAUDE.md`、`.claude/agents/reviewer.md`），也可以是聚合多文件的目录单元（如包含 `SKILL.md` 及 `scripts/`、`references/`、`assets/` 的技能目录）。

现有实证文献大多孤立地考察单一配置文件（如单独分析 `CLAUDE.md`、`AGENTS.md` 或 Cursor Rules），缺乏**跨工具的配置机制系统映射**，也缺乏对多机制共存格局、演化轨迹与高阶机制内部结构的大规模开源实证测绘。为此，论文将研究范围严格界定在**被智能体工具直接消费且随代码仓库进行版本控制（Repository-Versioned）**的配置机制（使其可审查、可追溯、可协同维护），并提出三个核心研究问题：

- **RQ1**：主流智能体 AI 编码工具提供了哪些仓库级配置机制？
- **RQ2**：开源软件（OSS, Open-Source Software）仓库实际采纳了哪些机制及其组合？
- **RQ3**：开发者具体是如何采纳与组织这些配置机制的（聚焦 Context Files、Skills、Subagents）？

---

## 2. 研究方法与八大仓库级配置机制体系

### 2.1 五大工具遴选与八大机制分类学构建（RQ1）

依据 2025 年 Stack Overflow 开发者调查，作者选取了受访开发者最常用的四款 AI 工具（用同厂商的智能体编码工具 Codex 替代对话式 ChatGPT），并纳入软件工程学术界近期重点关注的 Cursor，共计 **5 款主流智能体 AI 编码工具**。研究重点聚焦于 2025 年起集中涌现的命令行界面（CLI, Command-Line Interface）智能体形态（部分工具早先已有非智能体版本）：

| 智能体编码工具 / 标准 | 关键版本发布时间线（月/年） | 实证样本命中仓库数（$n = 2{,}853$，可多选） |
| :--- | :--- | :---: |
| **Claude Code** | `02/2025`（初版即含 CLI 与智能体） | 1,297 |
| **GitHub Copilot** | `10/2021`（初版）；`02/2025`（Agent Mode）；`09/2025`（Copilot CLI） | 957 |
| **仅 `AGENTS.md`（无工具专属配置）** | `05/2025`（Codex 率先采用）；`08/2025`（发布开放规范 `agents.md`） | 493 |
| **Cursor CLI** | `03/2023`（初版）；`06/2025`（Cursor Agents）；`08/2025`（Cursor CLI） | 327 |
| **Gemini CLI** | `02/2024`（初版）；`05/2025`（Gemini Agent Mode）；`06/2025`（Gemini CLI） | 175 |
| **Codex CLI** | `04/2025`（初版即含 CLI 与智能体） | 4 |

分类学构建流程采用多人交叉核查：先由一位作者系统研读 5 款工具的官方文档，梳理所有仓库级配置机制及对应的路径/文件名检测启发式规则；随后由另外两位作者独立复核，最后三位作者共同讨论对齐分歧。由此归纳出从**静态上下文**延伸至**可执行与外部集成**的 **8 类仓库级配置机制**及其跨工具完整映射（对应原文 Table 1）：

| 配置机制 | 功能定位 | Claude Code | GitHub Copilot | Codex CLI | Cursor CLI | Gemini CLI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Context Files**（上下文文件） | 每次会话自动加载至上下文的 Markdown 文档（“智能体 README”，记载架构、构建命令、规范、CI/CD 规则等） | `CLAUDE.md` | `.github/{copilot-instructions.md \| instructions/*.md}`<sup>a</sup> | `AGENTS.md`, `AGENTS.override.md` | `AGENTS.md`, `.cursorrules`<sup>c</sup> | `GEMINI.md` |
| **Settings**（项目级设置） | 以 JSON/TOML/YAML 声明的项目级工具行为与权限配置 | `.claude/settings(.local)?.json` | `–`<sup>b</sup> | `.codex/config.toml` | `.cursor/cli.json` | `.gemini/{settings.json \| config.yaml}` |
| **Skills**（技能包） | 封装可复用领域知识与按需调用工作流的目录单元（含 `SKILL.md` 及可选资源目录） | `.claude/skills/` | `.github/skills/` | `.codex/skills/` | `.cursor/skills/` | `.gemini/skills/` |
| **Subagents**（子智能体） | 与中央循环并行、运行在**独立上下文窗口**内的专职智能体，完成后回传结果 | `.claude/agents/` | `.github/agents/` | `–` | `.cursor/agents/` | `–` |
| **Commands**（自定义命令） | 由用户手动触发的预定义提示词快捷命令 | `.claude/commands/` | `–` | `–` | `.cursor/commands/` | `.gemini/commands/` |
| **Hooks**（生命周期钩子） | 在特定智能体生命周期事件节点自动触发执行的外部脚本 | `.claude/settings.json` | `.github/hooks/*.json` | `–` | `.cursor/hooks.json` | `.gemini/settings.json` |
| **Rules**（系统级规则） | 用于精细约束智能体行为的系统级规则文件 | `–` | `–` | `.codex/rules/` | `.cursor/rules/` | `–` |
| **MCP**（模型上下文协议） | 通过 Model Context Protocol 对接外部工具与数据源的声明式配置 | `.mcp.json` | `–`<sup>b</sup> | `.codex/config.toml` | `.cursor/mcp.json` | `.gemini/settings.json` |

> [!note] 跨工具支持细节与脚注说明
> - <sup>a</sup> GitHub Copilot 除自身目录外，还原生支持 `CLAUDE.md`、`AGENTS.md` 与 `GEMINI.md`。
> - <sup>b</sup> GitHub Copilot 的项目级 Settings 与 MCP 服务器在调研时系通过 GitHub Web 界面配置，而非仓库内版本化文件。
> - <sup>c</sup> Cursor 已正式弃用根目录 `.cursorrules`，现推荐改用开放标准 `AGENTS.md`（注意 `.cursorrules` 属于 Context Files，与 `.cursor/rules/` 下的 Rules 机制相互独立）。
> - **跨工具收敛度**：仅 **Context Files** 与 **Skills** 获得了全部五款工具的一致支持；其余机制呈现明显的生态割裂（如 Claude Code 缺少 `Rules`、Gemini 缺少 `Subagents` 与 `Rules`、Codex 缺少 `Subagents`/`Commands`/`Hooks`、Copilot 仅 4 项提供仓库文件配置）。注：论文 RQ1 摘要框指出“没有单一工具完整实现全部八类机制”，而在修订版 Table 1 中，随着工具持续演进，Cursor 列表的 8 个单元格均已填入对应路径（含工具无关的 `AGENTS.md` 及已弃用的 `.cursorrules`）。

---

### 2.2 GitHub 开源仓库采样、筛选与清洗流水线

为避免 GitHub 挖矿研究常见的玩具项目、复制分叉（Fork）与低活跃样本偏差，作者基于 **SEART GitHub Search** 工具构建了严格的四阶段过滤与清洗流水线（见论文中图 1）：

![[assets/galster-2026-coding-tool-configs/论文中图1_数据收集与仓库筛选流程.png]]
*图注：论文中图 1。从 2025 年 11 月初始检索的 37,249 个活跃 GitHub 仓库出发，依次经过英文 README 过滤、LLM 工程化项目分类与 2026 年 2 月 2 日仓库快照扫描，最终锁定 2,853 个包含有效 AI 编码工具配置产物的工程化软件项目。*

1. **第一阶段：基础工程与活跃度硬门槛（2025-11-06，得 37,249 仓库）**
   - 仅保留**非 Fork**、至少 **2 名贡献者**且具备 **OSI（Open Source Initiative）认证开源许可证**的仓库，排除个人实验与副本代码；
   - **创建时间截断（早于 2024-01-01）**：早于智能体编码工具大规模普及一年以上，确保检出的配置机制代表**成熟存量工程项目的主动采纳**，而非围绕 AI 工具新建的绿地测试项目；
   - **活跃度与规模截断**：自 `2025-06-01` 以来存在提交，排除已归档、停用或锁定仓库；限定 GitHub 十大主流编程语言（Python、TypeScript、JavaScript、Go、Java、C++、Rust、PHP、C#、C）；沿用先导工作抽样框中位数门槛，要求至少 **271 次提交（Commits）**且至少 **7 名关注者（Watchers）**。
2. **第二阶段：英文 README 过滤（2025-11-11，得 36,184 仓库）**
   - 克隆默认分支检测 README，剔除 11 个无法访问仓库、60 个无 README 仓库，并借助 Python 库 `lingua-language-detector` 剔除 994 个非英文 README 仓库。
3. **第三阶段：“工程化软件项目”自动分类（2026-01-18，得 32,564 仓库）**
   - 参照 Munaiah 等人的“工程化项目（Engineered Software Projects）”准则（具备明确项目目标以及构建、测试、维护等工程实践文档），作者在样本子集上迭代对比了 `GPT-5-mini`、`GPT-5-nano` 与 `GPT-5.2`，最终选用 `unsure` 最少且人工抽检误报/漏报最低的 **OpenAI GPT-5.2**（默认参数）完成 README 分类，剔除 1,416 个非工程项目与 2,204 个 `unsure` 项目（多因外部链接不可达）。
4. **第四阶段：仓库快照扫描与两轮噪声清洗（2026-02-02，定稿 2,853 仓库）**
   - 克隆全部 32,564 个工程化仓库默认分支（剔除期间归档/停用的 24 个仓库），按 Table 1 启发式规则扫描得到初检 2,926 个仓库；
   - **程序化两轮清洗**：第一轮剔除 45 个仓库（42 个仅在 `node_modules/`、`vendor/` 等第三方依赖目录或嵌套子模块误匹配规则中检出配置，3 个仅含空文件）；第二轮剔除 28 个仅在 `.claude/`、`.cursor/` 等专用目录存在未归属八类机制或 `AGENTS.md` 的杂项文件仓库，最终确立 **2,853 个有效采用仓库**（占 32,564 个工程化仓库的 **8.76%**），并保存所有配置产物与元信息快照。
   - **真实活跃使用交叉验证**：作者进一步扫描 2,853 个仓库完整提交历史中的官方机器人账号（如 `copilot-swe-agent[bot]`、`claude[bot]`）、Git 尾注（如 `Co-authored-by`）及提交消息模式，发现 **2,058 个仓库（72.1%）**存在显式 AI 署名提交（属保守下界）；同时调用 Claude Code（Opus 4.6 high effort）逐一核查全部 451 份 $\le 10$ 行的短配置文件，证实 396 份包含实质配置内容、51 份为纯引用文件、仅 4 份属边界案例。

---

### 2.3 实证统计检验方法

为严谨刻画机制间的共现强度以及不同工具采用者的仓库特征差异，论文引入两项非参数统计指标，并对全部多重假设检验施以 **Benjamini–Hochberg（BH）假发现率（FDR）校正**：

1. **机制两两共现关联强度（Cramér's $V$）**：对 8 类机制两两构成的 $\binom{8}{2} = 28$ 个 $2 \times 2$ 采纳列联表执行卡方检验，并以克莱姆 $V$ 系数衡量关联紧密程度（标准统计学定义如下，由于 $r = c = 2$，此处等价于 $\phi$ 系数）：

$$
V = \sqrt{\frac{\chi^2}{n \cdot \min(r - 1,\, c - 1)}} = \sqrt{\frac{\chi^2}{n}}
$$

**通俗解释：** 上式是标准列联表关联度公式，用于量化任意两种配置机制（如 `Settings` 与 `Hooks`）在 $n = 2{,}853$ 个仓库中“是否倾向于结伴出现或相互排斥”。其中 $\chi^2$ 为 $2 \times 2$ 卡方检验统计量，$r = c = 2$ 分别为行列类别数（采用/未采用）。$V$ 取值在 $[0, 1]$ 之间，越接近 0 表示两类机制独立采纳，越大表示共现（或排斥）结构越显著；实际方向（正共现还是负共现）需结合观测频次与独立期望频次判断。

2. **工具采用者与非采用者的仓库特征对比（Mann–Whitney U 检验 + Cliff's $\delta$）**：针对 6 个工具/标准类别 × 4 项仓库指标（项目年龄、贡献者数、提交次数、代码库体积），共执行 24 组双侧 Mann–Whitney U 检验（BH 校正），并用非参数效应量 Cliff's $\delta$ 刻画差异幅度（标准定义如下）：

$$
\delta = \frac{\#\bigl(x_i > y_j\bigr) - \#\bigl(x_i < y_j\bigr)}{n_1 n_2}
$$

**通俗解释：** 由于开源仓库的提交数、代码体积等指标严重右偏且不符合正态分布，论文采用无需正态假设的 Cliff's $\delta$ 衡量两组样本的随机优势。其中 $x_i$（共 $n_1$ 个）代表某工具采用者仓库的指标值，$y_j$（共 $n_2$ 个）代表其余非采用者补集仓库的指标值，分子统计所有配对中“前者严格大于后者”与“前者严格小于后者”的次数之差。$\delta \in [-1, 1]$，正值表示采用该工具的仓库整体偏大/偏老，负值表示偏小/偏年轻，绝对值越大差异越明显。

---

## 3. 关键概念与机制补充

- **LLM（Large Language Model，大语言模型）**：驱动编码智能体理解代码、规划任务与生成工具调用的底座语言模型。
- **CLI（Command-Line Interface，命令行界面）**：在终端中运行的字符交互界面；2025 年起 Claude Code、Codex CLI、Gemini CLI、Cursor CLI、Copilot CLI 均将命令行作为高自主度编码智能体的核心载体。
- **OSS（Open-Source Software，开源软件）与 OSI（Open Source Initiative，开源促进会）**：本文采用 OSI 认证开源许可证作为筛选规范化开源工程项目的标准之一，过滤缺乏复用治理意图的个人代码库。
- **CI/CD（Continuous Integration / Continuous Delivery，持续集成与持续交付）**：软件工程中自动化构建、测试与发布的流水线；仓库级上下文文件经常显式记载 CI/CD 检查规则以约束智能体提交。
- **JSON / TOML / YAML 与 YAML Frontmatter**：三类主流结构化配置序列化格式——JSON（JavaScript Object Notation）与 TOML（Tom's Obvious, Minimal Language）广泛用于 `Settings` 与 `MCP` 配置；YAML（YAML Ain't Markup Language）常作为 **YAML Frontmatter（前置元数据块）**嵌入 Markdown 文件顶部（夹在 `---` 之间），在 `SKILL.md` 与 Subagent 定义中用来声明 `name`、`description` 等机器可解析元字段。
- **MCP（Model Context Protocol，模型上下文协议）**：由 Anthropic 发起并获得跨厂商采纳的开放客户端-服务端协议，用于以标准化接口将 LLM 与外部数据库、工单系统、浏览器、自定义 API 等工具和数据源相连，避免为不同智能体与外部系统重复编写定制适配代码。
- **Agent Skills（`SKILL.md` 开放标准）与渐进式加载**：源自 Anthropic、现已演进为开放规范（`agentskills.io`）的能力扩展格式。每个 Skill 目录以 `SKILL.md` 为入口（规范建议不超过 500 行），可附带 `scripts/`（可执行脚本）、`references/`（参考文档）与 `assets/`（模板/图示/数据文件）；智能体按需发现并加载所需资源，从而避免将所有领域知识一次性灌入初始上下文。
- **Subagents（子智能体）与上下文隔离**：与 Skills 在调用方同一上下文窗口内执行不同，Subagents 在**独立的上下文窗口**中并行处理被委派的子任务（如代码审查、测试排查），仅将精炼结果返回父智能体，从而保护主循环上下文不被中间过程噪声稀释；在 Claude Code 中，Subagent 还支持跨交互持久化记忆目录。
- **SEART GitHub Search 与 MSR（Mining Software Repositories，软件仓库挖掘）**：SEART（Software Engineering Analytics and Research Tools）是面向 MSR 实证研究的 GitHub 项目元数据索引搜索引擎，支持按提交量、贡献者、许可证、活跃时间等多维条件进行可复现抽样。
- **Git Trailer（Git 提交尾注）**：位于 Git 提交信息正文末尾的标准化键值对元数据（例如 `Co-authored-by: Claude <...>`），常被编码智能体用于声明 AI 协作署名，也是本文验证配置文件对应真实使用活跃度的重要线索。
- **IQR（Interquartile Range，四分位距）与 Benjamini–Hochberg（BH）FDR 校正**：IQR 即第 75 百分位数与第 25 百分位数之差，用于刻画偏态分布的离散区间；BH 程序在执行大量同步假设检验（如本文的 28 对机制共现检验和 24 组仓库特征对比）时调整 $p$ 值，将**假发现率（FDR, False Discovery Rate）**控制在预设显著性水平以内，防止多重比较导致假阳性泛滥。

---

## 4. 关键贡献

1. **建立首个跨工具的仓库级 Harness 配置机制分类学（RQ1）**：系统梳理 Claude Code、GitHub Copilot、Cursor CLI、Gemini CLI 与 Codex CLI 五大工具官方文档，提炼出覆盖静态上下文、项目设置、可执行扩展与外部集成的 **8 类版本化配置机制**，并给出可复现的跨工具路径映射表与开源检测脚本。
2. **确立大规模工程化开源项目的 Harness 采纳实证基线（RQ2）**：对 37,249 个活跃仓库严格筛选出 32,564 个工程化项目并定位其中 **2,853 个**采用智能体配置的仓库（经 72.1% AI 署名提交下界交叉印证），系统刻画了单/多工具分布、编程语言偏好、仓库画像、8 类机制采用率、28 对共现结构及 2024.09–2026.02 时间演化轨迹。
3. **深入揭示三大核心机制的真实落地形态与“自下而上标准化”现象（RQ3）**：
   - 通过 **4,768 份上下文文件**的创建时序与 500 余组跨文件引用网络分析，首次用大规模实证数据证实 `AGENTS.md` 正由开发者实践驱动自下而上成为跨工具共享核心，即便最主流工具 Claude Code 尚未原生支持，开发者仍大量以 `CLAUDE.md` 作为指针适配器指向 `AGENTS.md`；
   - 剖析 **601 个 Skills** 与 **450 个 Subagents** 的内部构造，揭示出“单/双产物长尾分布”“85.5% Skills 无任何附加资源目录、以静态文档而非可执行脚本为主”“Claude Code Subagent 持久记忆零采用”等关键现实落差。

---

## 5. 实证分析结果

### 5.1 开源仓库采纳格局、多工具分布与项目画像（RQ2）

- **单工具占绝对多数，纯 `AGENTS.md` 成为重要第三极**：在 2,853 个采用仓库中，**2,015 个（70.6%）**仅配置单一特定工具；**295 个（10.3%）**配置 2 款工具；**50 个（1.8%）**配置 3 款及以上工具；另有 **493 个（17.3%）**仅部署工具无关的 `AGENTS.md` 而无任何工具专属文件（若仅看配置了特定工具的 2,360 个仓库，单工具占比达 **85.4%**）。
- **多工具共存以 Claude Code 为中心**：最常见的多工具配对依次为 Claude + Copilot（167 仓库）、Claude + Cursor（144 仓库）、Claude + Gemini（52 仓库）与 Copilot + Cursor（49 仓库）。尤为显著的是，**44.0% 的 Cursor 仓库同时也配置了 Claude Code**。
- **编程语言结构向 TypeScript、Go 与 C# 偏移（原文 Figure 2）**：相较 36,184 个初始英文样本的前五大语言——Python (22.5%)、TypeScript (13.8%)、Java (10.5%)、Go (10.5%)、JavaScript (10.3%)——采用 AI 编码工具的 2,853 个仓库中前五位变为 **TypeScript (736, 25.8%)、Python (479, 16.8%)、Go (420, 14.7%)、C# (228, 8.0%)、Java (223, 7.8%)**，TypeScript 占比近乎翻倍，C# 取代 JavaScript 跻身前五。分工具看，TypeScript 是 Cursor（高达 46.2%）、Claude（27.8%）与 Copilot（24.5%）的首要语言；Go 是 Gemini 的第一大语言（23.4%）；Java（10.0%）与 C#（15.4%）则主要集中于 GitHub Copilot 生态。
- **不同工具对应差异化的项目成熟度与体量画像（原文 Table 3）**：

| 工具 / 类别 | 样本数 $n$ | 项目年龄中位数（年，IQR / $\delta$） | 贡献者数中位数（IQR / $\delta$） | 提交数中位数（IQR / $\delta$） | 仓库体积中位数（KB，IQR / $\delta$） |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **全体采纳仓库** | 2,853 | 6.7 (4.3–9.4) | 41 (19–104) | 2,119 (965–5,073) | 39k (9,280–132k) |
| **Claude Code** | 1,297 | **6.2**<sup>***</sup> (4.1–9.2, $\delta=-0.08$) | 40 (19–110, $\delta=0.01$) | 2,216 (986–5,260, $\delta=0.03$) | 41k (9,915–152k, $\delta=0.04$) |
| **GitHub Copilot** | 957 | **7.1**<sup>***</sup> (5.0–9.7, $\delta=0.11$) | 42 (19–113, $\delta=0.03$) | 2,231 (1,001–5,607, $\delta=0.04$) | 45k (9,958–143k, $\delta=0.04$) |
| **仅 `AGENTS.md`** | 493 | 6.9 (4.2–9.5, $\delta=0.03$) | 42 (18–88, $\delta=-0.04$) | **1,841**<sup>**</sup> (869–3,980, $\delta=-0.10$) | **24k**<sup>***</sup> (7,753–81k, $\delta=-0.13$) |
| **Cursor CLI** | 327 | **5.5**<sup>***</sup> (3.4–7.9, $\delta=-0.20$) | **52**<sup>*</sup> (23–118, $\delta=0.10$) | **2,780**<sup>***</sup> (1,264–6,029, $\delta=0.14$) | **75k**<sup>***</sup> (21k–198k, $\delta=0.22$) |
| **Gemini CLI** | 175 | 6.7 (4.5–9.4, $\delta=0.01$) | **62**<sup>***</sup> (30–139, $\delta=0.19$) | **3,301**<sup>***</sup> (1,274–9,688, $\delta=0.19$) | **57k**<sup>*</sup> (15k–189k, $\delta=0.11$) |
| **Codex CLI**<sup>†</sup> | 4 | 7.6 (4.6–11, $\delta=0.12$) | 46 (32–62, $\delta=-0.07$) | 6,014 (4,997–6,514, $\delta=0.48$) | **505k**<sup>*</sup> (153k–939k, $\delta=0.66$) |

*表注：粗体表示经 BH 校正后的 Mann–Whitney U 检验显著差异（相比非采用者补集）：<sup>*</sup> $p < 0.05$，<sup>**</sup> $p < 0.01$，<sup>***</sup> $p < 0.001$。<sup>†</sup> Codex 样本仅 4 个，需审慎解读。整体可见：**Cursor 偏向更年轻但代码体量庞大的项目，Gemini 聚集于贡献者与提交量最高的大型高活项目，Copilot 偏向历史更悠久的老牌仓库，而纯 `AGENTS.md` 偏向体量较小、提交较少的中小项目**（作为低门槛、无工具绑定的起点）。*

---

### 5.2 八类机制采用率、工具生态分化与共现结构（RQ2）

从全局仓库覆盖数看（论文中图 1），**Context Files（2,586 仓库，90.6%）**形成压倒性断层领先；其后依次为 Settings（290，10.2%）、Rules（238，8.3%）、未归类其他配置 Other（208，7.3%）、Commands（169，5.9%）、Skills（158，5.5%）、Subagents（131，4.6%）、MCP（75，2.6%）与 Hooks（42，1.5%）。

将八类机制按工具展开（见论文中图 3），**差异化的工具生态配置文化**跃然纸上：

![[assets/galster-2026-coding-tool-configs/论文中图3_五大编码工具与八类配置机制采用热力图.png]]
*图注：论文中图 3。五大工具（排除仅用 `AGENTS.md` 而无工具专属配置的仓库）对八类配置机制的采用仓库数与占该工具仓库总数的百分比热力图。因单个仓库可配置多款工具，部分机制单元格会反映跨工具共存影响。*

- **Context Files 为全生态公共底座**：在五款工具中采用率均达 **61.5%–100.0%**（Claude 94.3%、Copilot 98.6%、Cursor 61.5%、Gemini 62.3%、Codex 100.0%），且大多数仓库仅配置单个上下文文件。
- **两处高辨识度工具专属峰**：Cursor 仓库中有 **72.8%（238/327）** 采用 `Rules`（因 Cursor 最早引入规则机制），同时在 `Commands`（19.0%）和 `MCP`（11.6%）上也高于其他主流工具；Gemini 仓库中有 **62.3%（109/175）** 采用 `Settings`。
- **高阶机制普遍低于 20%，生态宽窄分化明显**：除 Context Files 及上述两项专属高峰外，Claude、Copilot、Cursor、Gemini 其余任何高阶机制采用率均未突破 20%。其中 **Claude Code 用户运用的配置机制种类最全、分布最均衡**（Settings 15.7%、Commands 11.3%、Skills 9.6%、Subagents 6.8%、MCP 4.5%、Hooks 3.2%）；**GitHub Copilot 仓库则几乎停留在单一 Context Files**，其余所有机制均在 6.6% 以下（且 Hooks 仅 0.9%）。
- **共现关联结构（28 对 Cramér's $V$ 检验）**：
  - **显著正共现**：`Settings` 与 `Hooks` 关联最强（$V = 0.36$），主要因 Claude 与 Gemini 的 Hooks 通常内嵌于 `settings.json` 中；值得关注的是，`Settings` 与 `Hooks` 又均与采用独立目录结构的 `Skills` 呈显著正相关（$V = 0.15$ 与 $V = 0.24$），而 `Subagents` 也与 `Commands`（$V = 0.23$）、`Skills`（$V = 0.15$）和 `Hooks`（$V = 0.13$）显著共现，说明少数深度用户正在成体系地组合使用多类高阶机制。
  - **显著低共现（结构性排斥）**：`Context Files` 与 `Rules` 的共现频次显著低于随机独立预期（$V = 0.41$；实测 122 次 vs 期望 216 次），根源在于工具支持边界——市占率最高的 Claude Code 不支持 `Rules`，而大量 Cursor 项目仅凭 `.cursor/rules/` 替代了独立上下文文件。

---

### 5.3 时间演化轨迹：静态上下文加速扩张，高阶机制缓步爬坡（RQ2）

![[assets/galster-2026-coding-tool-configs/论文中图4_配置产物累计采用演化趋势.png]]
*图注：论文中图 4。2024 年 9 月至 2026 年 2 月期间（$n = 2{,}629$ 仓库）七类代表性配置产物的累计唯一采用仓库数曲线；其中 Copilot Instructions 合并统计 `copilot-instructions.md` 与 `instructions/*.md`。*

时间序列数据（论文中图 4）清晰勾勒出 2024 年底至 2026 年初的采纳格局演变：

- `.cursorrules` 与 `copilot-instructions.md` 于 2024 年秋季率先出现零星采纳（尽管 Cursor 与 Copilot 原生产品分别早在 2023 年和 2021 年发布，但其智能体模式均到 2025 年才正式落地）。
- **2025 年 5 月起进入三强陡增期**：`CLAUDE.md`、`Copilot Instructions` 与 `AGENTS.md` 三条曲线呈指数级攀升；其中 `AGENTS.md` 自 2025 年 5 月被 Codex 引入、8 月发布开放规范后增速最为凌厉，至 2026 年 1 月已强势反超 `Copilot Instructions` 位列第二，逼近 `CLAUDE.md`。
- **高阶机制显著滞后且剪刀差拉大**：`Subagents` 自 2025 年 7 月起、`Skills` 自 2025 年 10 月起虽有所抬头（`Skills` 在 2025 年 12 月至 2026 年 1 月迎来一小波跃升），但截至 2026 年 2 月累计仍仅停留在百余仓库量级，与突破千级仓库的三类上下文文件差距持续拉大；已弃用的 `.cursorrules` 与 `GEMINI.md` 亦长期在低位平缓运行。

---

### 5.4 三大核心机制的深度剖析（RQ3）

论文进一步对全部工具共同支持的 **Context Files** 与 **Skills**，以及与 Skills 格式相近但执行语义迥异的 **Subagents** 开展了结构级微观解剖。

![[assets/galster-2026-coding-tool-configs/论文中图5_单仓库配置产物数量分布.png]]
*图注：论文中图 5。单个仓库内 Context Files（$n=2{,}586$）、Skills（$n=158$）与 Subagents（$n=131$）的产物数量百分比分布（纵轴在 40%–65% 间断开以同时清晰展示单文件高峰与长尾分布）。*

#### （1）Context Files：事实标准化与跨文件互引用网络

- **数量与体量分布**：2,586 个仓库共包含 **4,768 份上下文文件**，高度集中于单/双文件（论文中图 5：约 **68%** 仅含 1 份，约 **19%** 含 2 份）。按文件份数统计：`CLAUDE.md` 占 **34.4%**（1,640 份）、`AGENTS.md` 占 **31.6%**（1,508 份）、`copilot-instructions.md` 占 **29.2%**（1,393 份），而 `GEMINI.md`（154 份，3.2%）与已弃用的 `.cursorrules`（73 份，1.5%）占比极低。按仓库覆盖率统计（以 2,586 为分母）：`CLAUDE.md` 达 **45.9%**（1,187 仓库）、`AGENTS.md` 达 **39.5%**（1,021 仓库）、`copilot-instructions.md` 达 **36.0%**（930 仓库）。在全部十大编程语言中，上下文文件采纳率均维持在 **88.5%–96.2%** 的高位；除 Java、C#、C++ 由 `copilot-instructions.md` 领跑外，其余语言均以 `CLAUDE.md` 居首。
- **多文件创建顺序（原文 Figure 6，$n = 594$ 个多类型仓库）**：
  - `{AGENTS.md, CLAUDE.md}` 同日创建：**142** 仓库（第 1）；
  - `CLAUDE.md → AGENTS.md`：**102** 仓库（第 2）；
  - `AGENTS.md → CLAUDE.md`：**54** 仓库（第 3）；
  - `Copilot Instructions → CLAUDE.md`：**43** 仓库（第 4）；
  - `Copilot Instructions → AGENTS.md`：**42** 仓库（第 5）；其他序列合计 211 仓库。
  - 这表明大量团队先因使用 Claude Code 而建立 `CLAUDE.md`，随后追加工具无关的 `AGENTS.md`；即便 Copilot 已原生兼容所有主流上下文文件，先建 `copilot-instructions.md` 的仓库也常补充 `CLAUDE.md` 或 `AGENTS.md`，强化了二者作为事实标准的地位。
- **三类跨文件纯引用模式与引用网络（论文中图 7）**：许多仓库并非在多个上下文文件中复制粘贴规范，而是让一个文件充当“纯引用指针”指向主文件，具体呈现三种惯用法：
  1. **直接指针（Direct pointer）**：仅单行文件名（`AGENTS.md`、`@./AGENTS.md`）、简短祈使句（`Read @AGENTS.md`）或 Markdown 链接；
  2. **带简短上下文的引用（Short reference with context）**：2–5 行指令说明如何消费目标文件（如 `"Use instructions from AGENTS.md to guide your work."`）；
  3. **简要摘要加引用（Brief summary plus reference）**：标题 + 1–2 句概览 + 指向核心文件的强调说明（如 `# AI Guidelines [...] **Read @AGENTS.md for comprehensive guidelines.**`）。

![[assets/galster-2026-coding-tool-configs/论文中图7_上下文文件互引用关系热力图.png]]
*图注：论文中图 7。纯引用型上下文文件之间的“引用源（纵轴）→ 引用目标（横轴）”关系热力图（$n = 514$ 组引用对；Other 包括 `README.md`、`CONTRIBUTING.md` 等常规项目文档）。注：论文正文中尚保留清洗前/旧口径数字（497 组引用对、`CLAUDE.md` 出向 344 次、指向 `AGENTS.md` 301 次、`AGENTS.md` 总入向 353 次），而图 7 呈现的最新完整统计为 514 组引用对、`CLAUDE.md` 总出向 355 次、指向 `AGENTS.md` 309 次、`AGENTS.md` 总入向 364 次，两者核心结论完全一致。*

论文中图 7 提供了最具说服力的实证证据：**`CLAUDE.md` 是压倒性的最大引用源（指向 `AGENTS.md` 高达 309 次，正文旧口径 301 次），而 `AGENTS.md` 是压倒性的最大引用汇聚目标（接收 364 次入向引用，正文旧口径 353 次），同样吸纳了 `GEMINI.md`（29 次）、`Instructions`（9 次）与 `.cursorrules`（8 次）的指向**。由于 Claude Code 截至调研时仍未原生支持 `AGENTS.md`（引发社区高关注 Feature Request #6235），开发者自发构造出“**`AGENTS.md` 作为单一真相核心 + 工具专属文件作为轻量指针适配器**”的分层架构，推动了跨工具的**自下而上标准化（Bottom-up Standardization）**。

#### （2）Skills：高扩展设计 vs 静态文档化的现实落差

- **数量与合规度**：在 **158 个仓库**中检出 **601 个 Skills**，平均每仓库 **3.8 个**（$\min = 1.0, \max = 28.0, \text{median} = 2$），右偏明显——超半数仓库仅定义 1–2 个，少数仓库达 8 个以上（论文中图 5）。绝大多数开发者严格遵守开放规范的篇幅约束，仅 **29 个（4.8%）**的 `SKILL.md` 超出 500 行建议上限；语言分布与总样本一致（TypeScript、Python 领先）。
- **附加资源目录构成（可执行脚本稀缺）**：尽管 Skills 规范明确支持 `scripts/`（Python/Bash/JS 可执行代码）、`references/`（按需读取的参考文档与结构化领域数据）与 `assets/`（模板、图示、查表等静态素材），实际扫描结果如下：

| 附加资源目录组合 | Skill 数量（$N = 601$） | 占比 | 性质归类 |
| :--- | :---: | :---: | :--- |
| 无任何附加资源目录（仅 `SKILL.md`） | 514 | 85.5% | 纯静态指令文本 |
| 仅 `references/` | 35 | 5.8% | 静态参考文档 |
| 仅 `scripts/` | 35 | 5.8% | 动态可执行脚本 |
| `scripts/` + `references/` | 11 | 1.8% | 混合（含可执行脚本） |
| 仅 `assets/` | 4 | 0.7% | 静态素材资源 |
| `references/` + `assets/` | 1 | 0.2% | 静态文档与素材 |
| `scripts/` + `references/` + `assets/` | 1 | 0.2% | 全栈混合（含可执行脚本） |

可见，**85.5% 的 Skills 不包含任何额外资源目录**，真正内嵌可执行 `scripts/` 的全部加总仅 47 个（**7.8%**）。在当前开源实践中，Skills 实质上主要被当作“按需加载的结构化 Markdown 说明文档”，尚未大规模发挥封装确定性脚本工具流的设计潜力。

#### （3）Subagents：浅层试水与持久记忆的零采纳

- **数量分布**：在 **131 个仓库**中检出 **450 个 Subagents**，平均每仓库 **3.44 个**（$\min = 1.0, \max = 17.0, \text{median} = 2$），右偏形态与 Skills 高度相似（多数仓库仅配置 1–2 个，见论文中图 5）。
- **跨会话持久记忆完全空白**：虽然 Claude Code 已支持为自定义 Subagent 挂载跨交互持久化记忆目录（用于在长期迭代中沉淀调试经验等项目知识），但在全部 131 个含子智能体的仓库中，**未检出哪怕 1 个仓库实际存储了持久记忆文件（0/131）**。

---

### 5.5 演化维护挑战、跨工具碎片化与工程启示

基于上述发现，论文对当前开源软件中的 Harness 工程现状做出核心诊断：**今日开源社区的 Harness 工程在实质上仍主要是上下文工程（static context engineering）**，并凝练出三类结构性挑战与四项实践建议：

1. **高阶机制采纳鸿沟与维护成本**：编写可执行的 Skills 脚本、编排隔离上下文的 Subagents、维护 Hooks 或 MCP 服务，相较于撰写纯 Markdown 文档需要显著更高的设计与长期维护投入；而目前尚缺乏充分的受控实证证据证明这类投入总能换来超过纯 Context Files 的净收益。
2. **跨工具碎片化与厂商锁定风险**：工具间的配置目录、机制边界与原生兼容性高度不齐（如 Claude 缺原生 `AGENTS.md` 与 `Rules`，Copilot 将 Settings/MCP 留在 Web UI，Codex/Gemini 缺 `Subagents`）。过度依赖 `Rules`、`Commands` 等工具专属机制会直接将团队研发工作流锁定在特定厂商生态中。
3. **多文件叠加的冗余与冲突隐患**：在同时支持多款编码工具的仓库内，若缺乏明确的分层引用治理，并存的多份上下文文件极易演化出过时、重复乃至互相矛盾的指令，迫切需要面向多配置文件的冲突检测与一致性维护工具。
4. **给实践者与工具厂商的直接启示**：
   - **实践者**：将 `AGENTS.md` 作为低门槛默认起点；多工具协作团队应采用**分层适配器模式**（`AGENTS.md` 作共享核心，工具专属文件作薄指针）；针对高频、边界清晰的工作流再逐步引入带 `scripts/` 的 Skills；审慎权衡 `Rules`/`Commands` 的工具绑定成本。
   - **工具厂商**：尽快弥合开发者实践与原生能力的断层（如补齐 `AGENTS.md` 原生支持），并大幅降低 Skills 与 Subagents 的脚手架创建与入门成本。

---

## 6. 局限与边界

论文参照软件工程实证研究规范系统剖析了三类效度威胁与适用边界：

- **构念效度（Construct Validity）**：基于文件名/目录路径的静态启发式只能检测到“配置产物存在”，无法直接等同于“智能体在日常开发中持续生效”（尽管 72.1% 的 AI 署名提交下界与 451 份短文件核查大幅缓解了此风险）；此外，Copilot、Cursor 与 Gemini 的部分文件同时服务于对话模式与智能体模式，无法完全剥离纯智能体使用量；少量多工具并存仓库（占工具配置仓库的 14.6%）可能对按工具分列的统计引入轻微混杂。
- **内部效度（Internal Validity）**：“工程化软件项目”打标完全依赖 README 文本且仅由 GPT-5.2 单次标注完成，因外链不可读等原因剔除了 2,204 个 `unsure` 仓库，缺乏多模型交叉验证；同时 AI 编码工具规范迭代极快，调研窗口之后新推出的配置机制无法被当前启发式捕获。
- **外部效度（External Validity）**：样本严格限定于 GitHub 英文活跃开源工程项目，未按软件应用领域分层，且**结论不能直接外推至闭源商业或企业内部代码库**（企业场景因安全合规、私有工具链集成与统一团队治理，对 Hooks、Settings、MCP 的采纳率可能显著高于开源社区）。
- **时点横截面与无效能因果验证**：数据采集定格于 **2026 年 2 月 2 日**的静态快照，所呈现的标准化趋势、工具分化与高阶机制冷遇均属于快速发展期内的早期实证信号；同时，本文未开展受控实验来度量各类配置机制对任务解决率、执行耗时或 Token 消耗的实际因果效应。

---

## 7. 核心相关文献与学术脉络

本领域的学术演进清晰呈现出**“单次提示词工程（Prompt Engineering）→ 单类文档上下文工程（Context Engineering）→ 跨工具多机制仓库级 Harness 工程（Harness Engineering）”**的三级跃迁，以下三篇核心相关文献构成了本文最直接的学术坐标：

1. **Mohsenimofidi et al. (2025, MSR 2026)** — *Context Engineering for AI Agents in Open-Source Software*（`arXiv:2510.21413`）：同一研究团队的先导实证工作，首次系统剖析了开源仓库上下文文件的内容结构（项目架构、构建命令、贡献规范等），并确立了本文沿用并升级的 SEART 仓库抽样与工程化项目筛选范式。
2. **Lulla et al. (2026, JAWs@ICSE 2026)** — *On the Impact of AGENTS.md Files on the Efficiency of AI Coding Agents*（`arXiv:2601.20404`）：同团队开展的受控因果实验，对比有无 `AGENTS.md` 时编码智能体的实际表现，证实配备上下文文件可在保持任务完成率相当的前提下显著降低运行耗时与 Token 消耗；与本文的宏观生态采纳测绘形成“实践现状 ↔ 因果效能”的直接互补。
3. **Robbes et al. (2026)** — *Agentic Much? Adoption of Coding Agents on GitHub*（`arXiv:2601.18341`）：覆盖 128,018 个 GitHub 仓库的宏观采纳统计，从文件、提交与 PR 层面仅将配置粗粒度划分为“结构化配置文件（如 YAML）”与“自然语言引导文件（含 `CLAUDE.md`/`AGENTS.md`）”，且未引入工程化项目分类步骤；本文通过**工程化过滤 + 8 类机制细粒度分类学 + 跨工具映射、共现矩阵、创建时序与互引用/内部资源解剖**，将实证粒度推进至 Harness 工程的微观结构层面。

---

## 8. 关联笔记

- 所属专题页：[[神经网络与物理场算子]]
- **互补视角（运行时源码 ↔ 仓库级配置面）**：[[Harness Engineering Anatomy Architecture and Evolution of Coding Agents|Harness 工程：11 个编码智能体系统源码解剖]] —— 该文自内而外对 11 款编码智能体运行时源码的七大规范子系统展开深度剖析（指出扩展面中 `SKILL.md` 供给采纳反超 MCP、各厂商模仿 Claude Code 配置格式），本文则自外而内从 2,853 个开源仓库统计开发者的实际配置落地，二者分别从“工具供给侧实现”与“社区需求侧采纳”互为印证。
- **机制合流 / 互补模块（静态仓库配置 ↔ 运行时效率优化）**：[[MiniMax Code Harness Engineering for Agent Efficiency|MiniMax Code：面向效率的 Harness 工程]] —— 聚焦如何通过运行时 Harness 机制设计提升编码智能体效率，与本文记录的“开源仓库目前普遍停留在静态文本配置、尚未充分利用脚本化 Skills 与 Subagents”的实践现状形成前后对照。
- **方法比较 / 理论延伸（静态手工维护 ↔ 自演化上下文）**：[[Agentic Context Engineering Evolving Contexts for Self-Improving Language Models|ACE：智能体上下文工程]] —— 本文正文直接引用该文，其将上下文视为经增量更新防止简洁偏见与上下文坍塌的自演化手册，直击本文发现的“多上下文文件人工维护冲突风险”与“Subagent 持久记忆零采用”两大痛点。
- **实证互补（开源采纳测绘 ↔ 受控组件消融）**：[[An Empirical Study of Harness Design for Coding Agents|编码智能体 Harness 设计实证消融研究]] —— 通过 176 组受控实验系统解耦规划、动作空间与分层上下文管理的条件化收益，直接回应了本文结论中提出的“亟需受控实验检验高阶 Harness 配置相对纯 Context Files 是否带来可量化性能提升”的核心研究议程。
