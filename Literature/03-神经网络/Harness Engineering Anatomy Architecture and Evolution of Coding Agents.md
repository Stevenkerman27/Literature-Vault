---
title: "Harness Engineering: Anatomy, Architecture, and Evolution of Coding Agents -- A Source-Code Study of Eleven Systems"
authors:
  - Paul Barbaste
  - Tristan Darrigol
  - Germain Vu
  - Tom Wiltberger
year: 2026
venue: "arXiv preprint (cs.SE)"
arxiv: "2609.00006"
source: "D:/3D/Projects/Papers/03-神经网络/Barbaste2026_HarnessEngineeringElevenSystems.pdf"
status: read
tags:
  - paper
  - agent-harness
  - coding-agent
  - software-architecture
  - empirical-study
  - llm-agent
  - mcp
  - agent-skills
  - multi-agent
---

> [!abstract] 原文摘要翻译
> 智能体等于模型加上脚手架运行时（Harness）：这一运行时通过控制循环、工具、上下文管理、安全控制、编排机制与扩展面，将大语言模型（LLM）与外部世界耦合在一起。“Harness 工程”于 2026 年初获正式命名，是专门研究这一运行时的设计与演化的工程学科。本文为这门年轻学科提供了迄今为止最全面的源码级实证基础，对 11 个生产级编码智能体 Harness 进行了源码解剖：Claude Code（Anthropic）、Codex CLI（OpenAI）、Gemini CLI（Google）、Mistral Vibe（Mistral）、OpenHands、Aider、Mini-SWE-Agent、Hermes（Nous Research）、Pi、OpenCode 与 OpenClaw，并将已知首个元脚手架（Meta-Harness）——Databricks 的 Omnigent——作为对比参照点纳入分析。论文清晰界定了什么是 Harness，绘制了其七大规范子系统及各自观察到的极简与极致实现谱系，并沿这七个子系统对全部 11 个系统逐一解剖。本文不做基准打分或排名，而是如实刻画并比较这些系统的构建方式。
>
> 源码审计产出了 13 条跨系统实证观察与一份包含 29 项复现设计模式的目录。在语料规模扩大三倍后，两大“共同缺失”依然稳固成立：在累计约 400 万行 Python、TypeScript 和 Rust 代码中，没有任何智能体运行时导入通用智能体开发框架（LangChain、LangGraph、AutoGen 等十余种框架，连 Gemini CLI 也未使用 Google 自家框架），且没有任何系统使用向量嵌入来检索代码；整个领域普遍运行在手写异步控制循环与确定性检索（`ripgrep`、`tree-sitter`、`glob` 与自动发现的 Markdown 上下文文件）之上。扩展性标准之争已见分晓：`SKILL.md` 技能标准的采用率反超 MCP（9/11 对比 8/11），并演化出注册表、信任分级以及语料中首批由智能体自主编写的技能；ACP 在 6 个系统中落地，并获得了原本设计定位之外的第三种角色——Harness 托管，例如 OpenHands 将 Claude Code、Codex 或 Gemini CLI 作为可互换后端运行。
>
> 由于原始 8 个系统采用了重新固定版本而非替换样本的策略，本研究还包含一份受控纵向演化样本：同一批 Harness 跨越一个季度的源码级对比（diff）。差异分析表明，行业趋同正演变为显式模仿（Codex 逐字照搬 Claude Code 的 Hook 词汇表，并内置导入其会话与配置的工具；OpenHands 直接兼容读取 Claude Code 的插件格式），行为策略正从提示词散文向配置文件迁移，同时前版研究中的三条观察结论不得不原地作出实质性修正。
>
> 这些线索共同指向本文的核心论点：2026 年上半年，编码智能体 Harness 完成了从“工具”到“平台”的转向。Harness 自身演化为可导入的 SDK，而传统框架厂商反过来开始发布 Harness；插件市场、迁移成本工具与企业治理层相继出现；智能体本身开始隐藏在兼容 OpenAI 的接口后作为“模型”被调用；更有一层元脚手架在统一 API 之下编排多达 11 家厂商的 Harness（涵括本文语料的近半数系统），重新实现昂贵基础设施并对各家私有能力进行套利。文末提炼出 18 条锚定源码证据的设计建议，并附带一个约 90 行代码的最小可行 Harness 脚手架（直接实现其中 10 条建议）。

# 核心定位

**本文是“Harness 工程（Harness Engineering）”领域迄今最系统的源码级实证解剖研究：基于 11 个生产级编码智能体与 1 个元脚手架共约 400 万行源码及一季度纵向 diff，确立了编码智能体的七大规范子系统架构，证实了“零通用智能体框架、零代码向量 RAG”的双重实证缺失，并论证了编码智能体 Harness 已从单点工具完成向生态平台（Platform）的结构性转向。**

---

## 1. 问题与动机

### 1.1 研究缺口

随着自主软件工程（Software Engineering, SWE）智能体的爆发，围绕编码智能体的文献迅速分化为三类，但均未触及决定系统可靠性、可扩展性与可部署性的核心工程实现：

1. **基准榜单综述**：聚焦于 SWE-bench 等任务通过率排名，却对模型之外的运行时架构语焉不详。
2. **概念层架构综述**：停留在“规划、工具、记忆”等高层模块归纳，脱离真实代码实现，遮蔽了“同一模式在生产中存在巨大实现分歧”的事实。
3. **同期开源脚手架源码分类学**：例如聚焦基准流水线的开源项目调研，明确排除了商业大模型厂商原生闭源或半公开旗舰系统（如 Claude Code），且未覆盖权限治理、多智能体编排、扩展面（Hooks/Skills/Plugins/MCP）、提示词修辞及时间维度的演化分析。

工程实践迫切需要一份**扎根于生产源码的参考解剖学（Reference Anatomy）**，回答三个核心问题：Harness 究竟是什么、由哪些规范子系统构成、领先系统在关键设计维度上如何分化，以及整个品类正演化向何方。

### 1.2 核心定义与四个边界辨析

论文沿用早期实践与操作化定义，用一行代数式界定智能体与 Harness 的边界：

$$
\text{Agent} = \text{Model} + \text{Harness}, \qquad \text{Harness} = \mathcal{F}\big(D_1, D_2, D_3, D_4, D_5, D_6, D_7;\, \mathcal{I}, \mathcal{S}\big)
$$

**通俗解释：** 上式第一部分直接引自原论文 2.1 节的核心定义，指明“大语言模型提供智能，而模型之外的一切运行时代码都是 Harness”；第二部分是对论文 2.3 节解剖图的紧凑符号化表达（示意形式），表示任何生产级 Harness 都是七大规范子系统 $D_1\text{–}D_7$（控制循环、LLM 集成、工具行动、记忆上下文、安全权限、多智能体编排、扩展机制）与两大横切面——人机/程序接口层 $\mathcal{I}$（TUI/IDE/SDK/Server）及持久化会话基座 $\mathcal{S}$（Session Substrate）——耦合而成的运行时系统。即便某个子系统在极简系统中缺省（如单智能体无编排），该系统在架构上仍对该维度做出了明确表态。

为消除术语混用，论文严格区分了四个最易混淆的概念边界：

- **Harness ≠ Scaffold（脚手架）**：二者在口语中常互换，但严格来说，Scaffold 指核心结构代码（循环、注册表等），而 Harness 指包含终端界面、权限体系与插件生态在内的完整交付运行时产物（如 Mini-SWE-Agent 的 100 行 Python 是脚手架，Claude Code 是完整 Harness）。
- **Harness ≠ Agentic Framework（智能体框架）**：传统框架（LangChain、AutoGen、CrewAI）是开发者导入代码以*构建*智能体的**库（Library）**；Harness 是开发者直接置身其中开展工作的**运行时（Runtime）**。这一界限在 2025 年泾渭分明，但在 2026 年正从双向加速消融。
- **Harness ≠ Evaluation Harness（评测脚手架）**：SWE-bench 的“测试 Harness”包裹智能体以在测试集上跑分；智能体 Harness 则是包裹语言模型使其能够操作代码库——封装方向恰好相反。
- **Harness ≠ Orchestrator / Meta-Harness（元脚手架/编排器）**：元脚手架凌驾于多个 Harness 之上负责跨系统调度，自身不实现代码编辑循环（如 Databricks Omnigent）。

---

## 2. 研究方法与 11 个生产级系统的源码剖析

### 2.1 语料选择与受控纵向方法论

研究沿**设计哲学、成熟度、市场定位**三个维度，精选了 11 个固定于 2026 年 7 月发行版的生产级系统（覆盖 Python、TypeScript、Rust 三种语言与从约 5K 行到 112 万行跨越三个数量级的代码规模），并引入两个特殊对比参照点：

1. **4 家商业大模型厂商原生旗舰**：Claude Code（Anthropic，TypeScript，基于 2026 年 3 月公开流传的源码快照，对应 7 月发行二进制 2.1.206）、Codex CLI（OpenAI，Rust，126 个 Crate）、Gemini CLI（Google，TypeScript，其后 Google 宣布消费者版切换为闭源 Go 二进制 Antigravity CLI，故 v0.50.0 成为该开源谱系最后一次主要开源快照）、Mistral Vibe（Mistral AI，Python）。
2. **7 个开源生态代表**：OpenHands（事件溯源型 SDK，并可托管竞争对手 Harness）、Aider（13 种多态编辑格式，已进入社区维护期）、Mini-SWE-Agent（约 100 行核心的学术极简下界）、Hermes（Nous Research，GitHub 增速最快的混合型个人/编码 Harness，具自改进技能循环）、Pi（极简内核+极致扩展的反潮流代表）、OpenCode（Star 数最高的专用开源编码智能体，彻底的客户端/服务端分离架构）、OpenClaw（多通道个人助理网关，作为**非 SWE 外部对比点**纳入 11 系统语料；文中所有受其影响的采纳率统计均同时报告 11 系统全量与 10 编码主体两个口径）。
3. **第 12 个系统（元脚手架外部对比点）**：Databricks Omnigent（v0.4.0，Apache 2.0，总代码约 100 万行，生产 Python 约 31.2 万行），不按七子系统打分，而是专门剖析哪些 Harness 能力正在向“元层”迁移。
4. **季度受控纵向样本（April → July 2026）**：前版（2026 年 4 月）已审计的 8 个系统被保留旧快照并与 7 月快照做源码级 `diff`，同时新增 Hermes、Pi、OpenCode 三大高热度开源系统，形成兼具广度与 90 天纵向深度的实证语料。

| 系统 | 开发方 / 语言 | 审计版本快照（2026） | 代码量级 | 模型提供方策略 | 内置工具数 | 多智能体 | 沙箱隔离 | 交互形态 | 标志性独特能力（Signature） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **OpenHands** | OpenHands / Python | V1 SDK v1.34.0（7 月） | 中（~80–110K） | 多厂商（LiteLLM + 自建路由） | 25+ | 是 | Docker / Apptainer / 远程云工作区 | Web + CLI + SDK | 资源锁并行工具执行；通过 ACP 托管竞争对手 Harness 作后端 |
| **Aider** | 社区（P. Gauthier）/ Python | v0.86.3.dev（5 月维护态） | 小（~20–40K） | 多厂商（LiteLLM + 350+ 注册表） | 13 种格式 | 否 | 无 | CLI | 13 种多态编辑格式；全语料唯一的排序代码库地图（RepoMap） |
| **Claude Code** | Anthropic / TypeScript | 3 月源码快照（二进制 2.1.206） | 大（~500K+） | 单厂商紧耦合（Anthropic SDK） | 43 | 是 | 可选 OS 沙箱（`sandbox-runtime`）+ Git worktree | CLI | 延迟工具加载；共享提示词缓存的上下文分叉；被同行竞相模仿的事实参考 |
| **Codex** | OpenAI / Rust | rust-v0.144.1（7 月） | 极大（~1.12M） | 单厂商紧耦合（Responses API） | 25–30 | 是 | 三平台原生 OS 沙箱（内置 Bubblewrap） | CLI / TUI | 智能体自主维护的跨会话记忆管道；将工具调用编译为 V8 代码执行 |
| **Gemini CLI** | Google / TypeScript | v0.50.0（7 月） | 极大（~600K+） | 单厂商紧耦合（`@google/genai` + Vertex） | 35+ | 是 | 三平台原生 OS 沙箱（复用系统二进制） | CLI / TUI | 分类器驱动的运行时模型调度路由；全语料唯一的 A2A 服务端 |
| **Mistral Vibe** | Mistral AI / Python | v2.19.1（7 月） | 小（~63K） | 主厂商优先 + 通用回退 | 12+ | 是 | 可选 `--worktree` 分支隔离 | CLI / TUI | 可组合中间件管道控制循环；通过 ACP 暴露会话回退（Rewind） |
| **Mini-SWE-Agent** | Princeton & Stanford / Python | v2.4.5（7 月） | 极小（~5K；核心百行） | 多厂商（LiteLLM） | 1（仅 `bash`） | 否 | Docker / Singularity / Bubblewrap | CLI | 百行级极简下界：以最低复杂度覆盖全部七大子系统 |
| **Hermes** | Nous Research / Python | 0.18.2 / 2026.7.7.2（7 月） | 极大（~642K） | 多厂商（5 种自研传输层） | 69（按工具集裁剪） | 是 | 6 种可插拔后端（本地无 OS 沙箱） | CLI / TUI / Web + 28 通道 | 自改进技能循环；血缘压缩（Lineage Compaction）；停止守卫 `verify-on-stop` |
| **Pi** | earendil-works / TypeScript | v0.80.6（7 月） | 中（~80–110K） | 多厂商（9 线协议 / 35 厂商） | 7（默认暴露 4） | 扩展提供 | 无（刻意留白，交由扩展） | CLI / TUI | “一切皆扩展”的极简内核；仅追加 JSONL 会话树版本控制 |
| **OpenCode** | Anomaly（原 SST）/ TypeScript | v1.17.18（7 月） | 大（~578K） | 多厂商（Vercel AI SDK + 变换矩阵） | 17 | 是 | 无（策略控制 + 影子 Git） | 客户端 / 服务端 | 嵌入式 HTTP 服务与多端客户端分离；语法感知命令权限控制 |
| **OpenClaw** *(非 SWE 对比)* | 社区 / TypeScript | v2026.6.11（7 月） | 大（~500K+） | 混合插件式（10+ 厂商） | 109+ | 是 | 无（本地网关执行） | 20+ 即时通讯多通道 | 多通道网关委派编码插件；每轮回复前运行主动记忆子智能体 |
| **Omnigent** *(元脚手架对比)* | Databricks / Python | v0.4.0（7 月） | 极大（~1M / 312K 生产 Python） | 编排 11 家厂商 Harness（含语料中 5 个） | 无原生编辑工具 | 跨厂商编排 | 统一三平台沙箱 + L7 MITM 代理 | 服务 / 守护进程 / 多端共享 | 元层抽象：23 个适配器、跨厂商策略面、一致性硬件式测试与交叉评审 |

### 2.2 七大规范子系统解剖（Canonical Anatomy）

论文归纳出所有编码智能体 Harness 绕不开的七大规范子系统（分析维度 D1–D7），加上接口层与会话基座两大横切面。图 1 展示了以控制循环为核心的规范架构拓扑，表 1 对照呈现了每个子系统在语料中观察到的“极简下界”与“极致上界”。

![[assets/barbaste-2026-harness-anatomy/论文中图1_编码智能体Harness规范解剖图.png]]

| 编号与子系统 | 核心职责 | 语料中的极简实现 | 语料中的极致实现 |
| --- | --- | --- | --- |
| **D1 控制循环**（Agent Loop） | 交替执行模型推理与工具动作；掌控终止条件与故障恢复 | Mini-SWE-Agent：围绕单一 `bash` 工具的线性 `while` 循环 | OpenHands：基于持久化事件日志的事件溯源会话引擎与并行动作批次 |
| **D2 LLM 集成**（LLM Integration） | 对接模型协议；组装提示词；管理缓存、思考预算与路由 | Mini-SWE-Agent：单次 LiteLLM 调用 + 单份 Jinja 模板 | Hermes：5 套自研传输协议 + 29 个厂商配置档案；Codex：服务端动态下发模型目录 |
| **D3 工具与行动**（Tools & Actions） | 定义并执行智能体动作，核心是代码检索与文件编辑 | Mini-SWE-Agent：仅 `bash` | Claude Code：43 个强类型工具 + 延迟按需加载；Codex：工具调用转 V8 脚本执行（Code Mode） |
| **D4 记忆与上下文**（Memory & Context） | 分配上下文窗口配额；跨轮次与跨会话持久化知识 | Mini-SWE-Agent：无裁剪线性历史列表 | Codex：智能体自主维护的跨会话记忆管线；Gemini CLI：基于上下文图的蒸馏管线 |
| **D5 安全与权限**（Safety & Permissions） | 裁定自动放行、弹窗审批与硬性禁止；隔离执行环境 | Mini-SWE-Agent：仅步数与费用上限 | Codex：Starlark 策略规则 + 生命周期 Hook + Guardian LLM 审批器 + 三平台原生 OS 沙箱 |
| **D6 多智能体编排**（Orchestration） | 派生并协调子智能体；跨进程或跨厂商对接外部智能体 | Aider：刻意缺省（纯单智能体） | Claude Code：共享提示词缓存的递归组合；Omnigent（元层）：跨厂商异构编排 |
| **D7 扩展机制**（Extensibility） | 允许用户与生态通过配置、钩子、技能、插件与 MCP 扩充能力 | Mini-SWE-Agent：Python Protocol 结构化子类型 | Pi：“一切皆扩展”的 33 事件运行时总线；Codex：带应用市场与企业管控的插件体系 |

### 2.3 D1：控制循环架构（Agent Loop）

尽管 11 个系统在底层都属于 ReAct（推理-行动交错）变体，但其控制流、并发调度、卡死检测与退出机制分化为**三种控制循环范式**（图 2），同时大多数生产系统实际在组合多种原语（例如将只读的 Plan-Execute 嫁接到 ReAct 上）：

1. **迭代式行动-观察循环（9 个系统）**：主循环不断执行“构建提示词 → 调用 LLM → 执行工具 → 收集观察”，其中 OpenClaw 为事件驱动 ACP 变体。
2. **反思增强循环（Aider）**：每次模型输出后执行编辑，随即触发三阶段 Python 静态检查（语法检查 → 编译检查 → `flake8`）、测试与未解析文件检测，利用 `grep_ast` 的 `TreeContext` 构造报错上下文并触发最多 3 轮嵌套反思（`run_one()`）。虽然只有 Aider 将反思直接嵌入主循环，但语料中出现了三个“结构近亲”：Gemini CLI 的工具内 LLM 编辑修复器、OpenCode 每次编辑自动回填 LSP 诊断、Hermes 将验证后移到退出条件的 `verify-on-stop` 守卫。
3. **协调者-工作者叠加层（Claude Code、Codex、配置门控的 Hermes）**：在迭代循环之上叠加层级派发，例如 Claude Code 结构化推进“研究 → 综合 → 实现 → 验证”。

此外，论文精准区分了 **Harness Engineering**（构造内部行动-观察循环）与 2026 年 6 月兴起的 **Loop Engineering**（在外部构造自动触发、验证并重跑智能体的外循环）。二者的接缝已在源码中显现为**外部验证循环（Outer Verification Loop）**：OpenHands 的 `/goal` 端点在每次运行结束后用 LLM 裁判决定继续追问还是停止，而 Hermes 的 `verify-on-stop` 守卫在代码发生修改却缺乏新验证证据时直接否决纯文本回答，以极低代价实现反思闭环。

![[assets/barbaste-2026-harness-anatomy/论文中图2_三种智能体控制循环范式.png]]

| 系统 | 循环架构类型 | 工具并发机制 | 卡死检测（Stuck Detection） | 停止条件 |
| --- | --- | --- | --- | --- |
| **OpenHands** | 事件溯源会话引擎（每事件独立落盘，树状可分支） | `ParallelToolExecutor` + 声明式资源锁（文件/终端/浏览器同资源串行） | 5 类预设场景（重复动作观察、重复报错、独白、交替循环、窗口溢出循环） | `State=FINISHED` |
| **Aider** | 生成器 + 嵌套反思循环（无传统工具调用循环） | 串行 | 最大反思次数（默认 3） | 流结束且无待处理反思 |
| **Claude Code** | SSE 流式循环 + 并发安全分批 | 单遍 `reduce` 按 `isConcurrencySafe`（默认 `false`）切分批次，信号量上限 10 | 无自动检测（人工干预） | `end_turn` |
| **Codex** | Rust Tokio 异步状态机（`Session` + `ToolCallRuntime`） | `FuturesOrdered` 有序并行；按 `supports_parallel` 持锁互斥 | 无 | `end_turn` |
| **Gemini CLI** | TypeScript 异步生成器 + 状态机调度器 | 并行执行；写文件工具强制串行；**向模型暴露 `wait_for_previous` 并发开关** | 混合两级：SHA-256 哈希（5 次重复调用/10 次重复块）+ 30 轮后自适应 LLM 自检 | `end_turn` 或 100 轮上限 |
| **Mistral Vibe** | Python `async/await` + **6 件套中间件管道** | `asyncio.create_task()` 并发执行并逐个返回事件 | 由中间件负责（轮次/费用/Token/压缩/警告/只读门控） | `end_turn` |
| **Mini-SWE-Agent** | 极简线性 `while True` | 串行 | 步数上限、墙钟限时、连续格式错误上限（v2.4 新增） | `exit` 消息 |
| **Hermes** | 线程安全 `IterationBudget`（默认 90，代码执行退还额度）+ 双停止守卫 | 8 线程安全门控并行（仅只读或路径前缀不重叠时并行） | SHA-256（工具名+排序 JSON）：2 次警告、8 次硬停（硬停默认关闭，优先信任警告） | 纯文本回复且未被 `verify-on-stop` 否决 |
| **Pi** | ~790 行函数式核心 + `steer()` / `followUp()` 双引导队列 | `Promise.all` 默认并行 + 按 `realpath` 分桶的逐文件修改队列；**截断投毒防护** | 刻意无（文档声明拒绝内置） | `end_turn`（无步数上限） |
| **OpenCode** | **日志即队列（Log-as-Queue）** `while(true)`（挂起任务持久化为消息部件，天然断点续传） | 无框架上限并发 | 连续 3 次字节完全一致调用触发 `doom_loop` 权限询问（交由用户裁定） | 无工具调用；步数默认无穷 |
| **OpenClaw** | 事件驱动 ACP 网关 | RPC 进程隔离 | 速率限制 | 会话结束 |

> [!tip] 值得关注的循环工程细节
> - **Pi 的截断投毒防护（Truncation-Poisoning Guard）**：流式生成工具参数时即便用容错解析器抢救出合法 JSON，若模型输出因长度上限截断，参数可能“语法有效却语义残缺”。Pi 检测到长度截断后会直接判定该轮全部工具调用未执行失败，防止破坏代码库。
> - **Mistral Vibe 的中间件解耦**：通过切换 6 个可组合中间件即可在同一控制循环上驱动 `default`、`plan`、`accept-edits`、`auto-approve`、`explore`、`lean` 六套智能体档案，而无需在循环体内堆积 `if/else` 分支。

### 2.4 D2：LLM 集成、模型-智能体协同设计与提示词工程

#### （1）提供方抽象的五段谱系与 Observation 2 修正

语料揭示出五种迥异的底层模型接入路线：

1. **单厂商紧耦合**（Claude Code 用 `@anthropic-ai/sdk`；Codex 用 OpenAI Responses API + WebSocket 预热与 `x-codex-turn-state` 头；Gemini CLI 用 `@google/genai` + Vertex AI + `ModelRouterService` 动态将简单查询路由至廉价变体乃至本地 LiteRT-LM 托管的 Gemma 分类器）。
2. **主厂商优先 + 通用回退**（Mistral Vibe：优先走官方 `mistralai` SDK 享受 5 级 `reasoning_effort` 与 `ThinkChunk`，非 Mistral 模型走通用后端）。
3. **通用抽象层 LiteLLM**（OpenHands、Aider、Mini-SWE-Agent：快速覆盖 100+ 模型；其中 Aider 维护 350+ 模型元数据注册表，OpenHands 叠加了 `LLMRegistry` 与 `RouterLLM`）。
4. **自研多协议传输层（7 月版新显现的第四极）**：Hermes 手写 5 套传输协议与 29 个声明式 `ProviderProfile`（覆盖 3,800+ 模型元数据）；Pi 手写 9 套线协议覆盖 35 家厂商及 ~20 个怪癖兼容标记（含 10 种思考格式方言），甚至采用全语料最大胆的 **Harness 伪装（Harness Mimicry）**——持消费级 OAuth 令牌时在网络层完整伪装成 Claude Code 的系统提示词开头、Beta 请求头与规范工具名大小写，以复用订阅额度；OpenCode 借 Vercel AI SDK 处理流式分发，但将核心协同设计浓缩在 ~1,400 行按厂商变换矩阵中（按发布日期门控推理档位、同时发射 6 套缓存方言）。
5. **混合插件式**（OpenClaw：10+ 厂商第一方适配器，支持认证档案轮转、故障冷却与上次可用追踪）。

前版研究曾认为“单厂商紧耦合才能享用高级特性”，但 Hermes、Pi 与 OpenCode 的源码推翻了这一二分法：**提示词缓存边界、扩展思考与推理力度不再受限于单厂商绑定，而是取决于谁愿意集中支付按厂商维护条件代码的成本**。单厂商紧耦合唯一不可复制的护城河是**服务端协同演化（Server-side Co-evolution）**：Codex 不再硬编码编译期提示词，而是通过远端 `/models` 接口（带 ETag 缓存）按 GPT 代际动态下发提示词模板、推理档位（新增 `max` 与可自动触发子智能体委派的 `ultra`）乃至多智能体工具协议版本，无需客户端发版即可随新模型当天重调脚手架行为。

#### （2）提示词工程、缓存经济学与修辞演进

- **提示词缓存成为一等架构约束**：Claude Code 用 `SYSTEM_PROMPT_DYNAMIC_BOUNDARY` 将 12–15 个模块切分为全局 Blake2b 哈希静态前缀与逐轮计算动态后缀；OpenHands 独立演化出 `CacheTier.STATIC/DYNAMIC` 双块组装；Hermes 采用三层结构并对工具调用 JSON 排序压缩序列化、日期只精确到天、会话内冻结记忆快照，实现**位级确定性前缀归一化（Bit-Perfect Prefix Normalization）**，连本地 `llama.cpp`/`vLLM` 的 KV Cache 都能跨轮命中；Pi 不仅设置分层 TTL 缓存断点，还内置**逐轮缓存未命中美元浪费审计指标**；OpenCode 则将系统提示词硬性封顶在至多两条消息（默认一条）以对齐 6 种厂商缓存槽位；Gemini CLI 在持久化历史时刻意剥离扩展思考片段（Thought Stripping），避免污染后续缓存查询。
- **提示词修辞的趋同、松动与绝对底线**：
  - *反镀金（Anti-Gold-Plating）高度趋同*：6 个独立开发的系统几乎用同构语言严禁模型擅自重构、创建后缀备份文件或超出需求做“改进”。
  - *废话与表面格式抑制*：9/11 系统包含简洁度约束（OpenCode 要求 4 行以内，Mistral Vibe 限制 150 词以内并列出禁用套话词表如 `"robust"`、`"Great!"` 及严禁 Emoji）。
  - *Git 自动提交禁令在一季度内瓦解*：4 月版中所有提及 Git 的提示词均严禁自动提交；到 7 月已分裂为三派——Claude Code/OpenCode/Hermes 坚守禁令，Mistral Vibe 反向删除“Never Commit”改为指导模型附带 `Co-Authored-By` 签名提交，Codex GPT-5.6 提示词中则完全抹去“commit”字样（与反镀金规则一同退场），反映出**随着模型内化规范，行为策略正从提示词散文变薄并迁入配置**；唯一仍全员坚守的红线是禁止自主 `push`、`force-push` 与改写历史。
  - *最显著的共同缺失（11/11 绝对成立）*：**没有任何一个系统的提示词包含政策级有害内容拒答指令**，仅涉及操作风险（破坏性 Git、密钥泄露）。内容安全对齐 100% 委托给底层模型预训练与服务端策略层。

### 2.5 D3：工具接口、延迟加载、文件编辑与代码检索

#### （1）工具数量谱系与延迟加载扩散

语料工具规模跨越两个数量级：从 Mini-SWE-Agent 的 1 个（仅 `bash`）、Pi 的 7 个内置（默认暴露 4 个，每个工具配备可插拔 `Operations` 远程执行接缝供 SSH/容器/微虚拟机接入）、Mistral Vibe 12+、OpenCode 17（GPT 系列自动替换为 `apply_patch` 并隐藏 `edit`/`write`）、OpenHands 25+、Codex 25–30（Rust `Arc<dyn CoreToolRuntime>` 及基于 V8 的代码执行模式）、Gemini CLI 35+、Claude Code 43（独立声明校验、权限、并发安全与 UI 渲染）、Hermes 69（注册与暴露解耦，带 30 秒可用性探针与面向开源模型的模式漂移类型修复 `"42"→42`），直到 OpenClaw 的 109+。

**延迟工具加载（Deferred Tool Loading）** 在 90 天内迅速从 Claude Code 独创变为行业扩散模式：
- **Claude Code**：标记 `shouldDefer = true` 的工具不进入初始提示词，模型按需经 `ToolSearchTool` 关键词搜索或 `select:<name>` 拉取，将初始提示词体积削减约 40%。
- **Codex**：默认对 MCP 工具启用 `defer_loading`，配合 BM25 词法索引的 `tool_search` 实现排序按需发现。
- **Hermes**：设置 10% 上下文窗口阈值，一旦 MCP 与插件 Schema 越界，自动折叠为 `tool_search` / `tool_describe` / `tool_call` 三个由内置 BM25 驱动的桥接工具。
- **OpenCode**：对技能延迟加载，并以实验性代码模式（单个 `execute` 工具运行脚本访问 MCP 目录）实现工具目录折叠。

#### （2）八类文件编辑策略与显式跨系统血缘

文件编辑是编码智能体准确率最关键的工程决定因素之一。11 个系统分化出八类策略，且在 2026 年二季度发生了显著重组：

| 系统 | 编辑格式 | 匹配机制 | 失败回退 | 核心工程创新 |
| --- | --- | --- | --- | --- |
| **Claude Code** | 精确字符串替换 | 文件内唯一子串匹配 | 报错 + 返回上下文 | Zod 严格模式校验；确立“前沿模型走严格契约”范式 |
| **Codex** | `*** Begin/End Patch` | 统一 Diff 代码块（Hunk） | Hunk 级别重试 | 自定义补丁 DSL；支持 Lark 文法约束变体 |
| **Aider** | 13 种多态格式（`SEARCH/REPLACE`、`udiff`、`whole` 等） | 精确 → 模糊（`diff_match_patch`，阈值 0.95） | 相似行建议 | **`RelativeIndenter`**：用 Unicode `←` 将绝对缩进转为相对缩进变化，解决跨缩进层编辑难题 |
| **OpenHands** | `str_replace_editor` + `apply_patch` + Gemini 移植版 `edit` | 精确唯一匹配 | 错误信息 | 支持 `undo_edit`；三套编辑方言共存按模型预设选用 |
| **Gemini CLI** | `edit`（旧/新串）+ `write_file` | 四级级联：精确 → 空白灵活 → 正则 → 模糊 | **LLM `edit fixer` 修复子调用** | 全语料首个在编辑工具内部嵌入辅助 LLM 修复失配块的设计 |
| **Mistral Vibe** | 精确 `edit`（含 `replace_all`）+ 仅新建 `write_file` | 精确唯一子串 | 歧义直接报工具错误 | **季度内主动架构迁移**：彻底删除模糊 `SEARCH/REPLACE`，向 Claude Code 严格契约收敛 |
| **Mini-SWE-Agent** | 通过 `bash` 调用 `sed`/`awk` | 正则 | Shell 报错 | 零专用编辑工具（完全依赖模型驱动 Shell） |
| **Hermes** | 单一 `patch` 工具（`SEARCH/REPLACE` + V4A DSL） | 9 阶段模糊匹配链（锚点 0.50/0.70 → 上下文感知 0.80） | 近似行提示；失败 3 次升级为 `write_file` | 源码注释明确写明“受 OpenCode 启发”；两阶段先验证后应用 |
| **Pi** | 多处精确替换 `edits[]`（拒绝重叠） | 精确 → Unicode NFKC 与空白规范化（无相似度阈值） | 唯一性指导错误 | **字节保真覆写**（未触碰行保留原字节）；执行前异步渲染 Diff 预览 |
| **OpenCode** | **按模型条件切换**：GPT 用 `apply_patch`，其余用 `SEARCH/REPLACE` | 9 阶段替换器级联（Levenshtein 0.65）/ 4 遍补丁放宽 | 区分未找到与多处歧义 | 源码致谢 Cline 与 Gemini CLI 评测；编辑结果自动附加 ~25 种 LSP 诊断 |
| **OpenClaw** | 不适用（非代码编辑器） | — | — | 通过外部插件委派给专用编码智能体 |

#### （3）零向量 RAG 的代码检索共识

在全部 11 个系统中，**没有任何一个系统使用向量嵌入或向量数据库检索源代码（0/11）**。原因高度贴合软件工程领域特性：代码富含确定性结构元数据（文件路径、符号定义、AST 语法树、类型与 LSP 诊断），且在编辑会话中分钟级变化，预建向量索引天生过时且维护代价高昂。生产系统全部采用**即时确定性检索（Just-in-Time Deterministic Retrieval）**：
- 核心主力：`ripgrep`（高速正则搜索）、`glob` / `fd`（文件查找）、按需 `read_file` 与 Shell 管道；
- 结构增强：Aider 的 `RepoMap`（`tree-sitter` 符号提取 + 类 PageRank 排序 + 令牌预算自适应，至今仍是全语料唯一排序代码库地图）、OpenCode（自动下载约 25 种 LSP 服务回传诊断但无持久化索引）；
- 层级 Markdown 约定文件：各系统普遍自动发现并按需懒加载 `CLAUDE.md`、`AGENTS.md`、`GEMINI.md`、`HERMES.md`、`.cursorrules`（其中 Mistral Vibe、Gemini CLI、OpenCode、Hermes 均在工具读取子目录文件时即时注入嵌套目录的规则文件，既省 Token 又保前缀缓存）。
- 唯一默认启用嵌入检索的边界案例是 OpenClaw 的默认对话记忆插件 `memory-core`（`sqlite-vec` KNN + `FTS5/BM25` 混合检索），但**仅用于聊天记录回忆，绝不用于代码库**；Hermes 则连跨会话聊天检索也刻意坚持零 LLM 调用的纯词法 SQLite `FTS5`（BM25 + 面向中日韩字符的 trigram 索引）。

### 2.6 D4：上下文管理、压缩策略与跨会话持久记忆

面对长程任务突破上下文窗口的必然挑战，11 个系统呈现出清晰的四级演进谱系（图 4），其中**阈值触发的 LLM 压缩（Threshold Compaction）**已在 7/11 系统中收敛为生产事实标准（涵括全部 4 家厂商旗舰及 7 月新增的 3 个开源项目）：

![[assets/barbaste-2026-harness-anatomy/论文中图4_上下文与记忆管理策略谱系.png]]

1. **线性无裁剪（Mini-SWE-Agent）**：直接依赖模型原生大窗口（最高 1M Token），换取完美轨迹可复现性。
2. **递归二分摘要（Aider、OpenClaw）**：Aider 的 `ChatSummary` 超出阈值（默认 1,024 Token）时按 Token 数折半保留后 50%，用弱模型摘要前 50%，最多递归 3 层。
3. **可插拔凝缩器（OpenHands）**：V0 曾内置 10 种 `Condenser`，V1 SDK 精简收敛为 3 种（`NoOp`、`LLMSummarizing`、`Pipeline`）并全面事件溯源化（压缩动作本身作为事件落盘可回放），且兼作上下文溢出异常恢复机制。
4. **阈值触发压缩（7 系统趋同，但各自嫁接了独特创新）**：
   - **Claude Code**：剩余窗口触及 `AUTOCOMPACT_BUFFER_TOKENS = 13,000` 触发——先剥离图片占位、按 API 轮次分组、调用 LLM 摘要、写入 `SystemCompactBoundaryMessage`，随后自动恢复最多 5 个文件（50K 预算）并将技能截断至单技能 25K 上限。
   - **Codex**：支持本地及云端 `/responses/compact` 压缩，并引入单线程 rollout Token 预算与耗尽中止保护。
   - **Gemini CLI**：达到窗口 50% 触发并保留最近 30% 原文；底层 `ContextManager` 维护“原始图 vs 活跃图”双缓冲，编排滚动摘要、节点蒸馏、大对象降级、工具掩码等处理器，配合**滞后阻尼（Hysteresis Damping）**防抖，并用实测 API 计数动态校准自适应 Token 估算器，还跟踪文件级四态压缩度（`FULL`/`PARTIAL`/`SUMMARY`/`EXCLUDED`）。
   - **Mistral Vibe**：通过 `AutoCompactMiddleware` 前置触发并在运行时溢出时被动响应；压缩后用“上下文信封”重新注入历史用户消息以防遗忘初始目标；配合 `RewindManager` 按用户消息创建文件系统检查点并支持 ACP 驱动回退与分叉。
   - **Hermes（血缘压缩 Lineage Compaction）**：在 50% 窗口（保底 64K）触发，保护前 3 条消息与近期尾部；独特之处在于**压缩绝不改写原记录，而是以 `end_reason='compression'` 结束当前 SQLite 会话，并通过 `parent_session_id` 派生子会话**，将上下文压缩与会话持久化统一为永不损毁历史的祖先链。
   - **Pi（会话树版本控制）**：在窗口减 16,384 处触发（保留最近 20K），采用迭代合并摘要并允许 `session_before_compact` 钩子否决；其会话底层是每条记录带 `id/parentId` 的仅追加 JSONL 树，移动叶节点指针即统一实现 `/tree` 导航、`/fork`、`/clone` 及分支放弃摘要（权衡是不回滚文件系统）。
   - **OpenCode（锚定增量摘要 + 影子 Git）**：用无分词器的 `chars/4` 估算，由禁用全部工具的隐藏压缩智能体将 `<previous-summary>` 增量合并为固定五节 Markdown（目标/重要细节/状态/下一步/相关文件），保留最近两轮对话；同时通过独立 `--git-dir` 的**影子 Git 仓库**在流前、步前、步后自动快照，实现单步级对话+文件系统双向回滚。

#### 跨会话持久化记忆写入路径的四大治理范式（Observation 5）

随着压缩机制趋同，**持久化记忆（尤其是“谁来写记忆、谁来审记忆”）** 成为 2026 年中差异化最剧烈的前沿：

1. **智能体自主维护（Codex）**：后台两阶段流水线——先逐会话提取结构化记忆进 SQLite（带租约、重试退避与密钥脱敏），再派生无网、无审批、仅限本地写的沙箱子智能体审查类似 Git Diff 的工作区变更，自主整合写入 `~/.codex/memories/` 并在新会话按引用频次排序注入。
2. **人工审核收件箱（Gemini CLI）**：刻意移除旧版 `save_memory` 工具，一方面允许模型用普通编辑工具直接维护 `GEMINI.md`/`MEMORY.md`，另一方面由异步提取子智能体将提炼的技能与记忆补丁投递至 `.inbox/`，必须经用户通过 `/memory` 审核后才持久化。
3. **模型直写但有界冻结（Hermes / OpenHands / Claude Code）**：Hermes 强制将 `MEMORY.md`（2,200 字符）与 `USER.md`（1,375 字符）作为极小有界快照在会话开始时冻结注入，中途写入直接落盘而不破坏提示词缓存。
4. **回复前主动记忆召回（OpenClaw）**：Active Memory 插件在主智能体每次回复之前先运行专门记忆子智能体检索背景。

### 2.7 D5：安全边界、权限控制与执行沙箱

安全是 11 个系统中设计哲学跨度最大、代码开销最昂贵的维度。

![[assets/barbaste-2026-harness-anatomy/论文中图5_ClaudeCode三层权限控制体系.png]]

- **Claude Code 的三层权限漏斗（图 5）**：第 1 层静态 `PreToolUse` Hook 模式匹配（最快、最少上下文）→ 第 2 层 LLM 权限分类器输出 `allow/ask/deny` → 第 3 层交互式用户弹窗（最慢、最可靠）。后台与分叉子智能体关闭第 3 层（需询问即直接拒绝），并独立维护本地拒绝计数器以防跨智能体污染。执行层提供基于 Anthropic `sandbox-runtime`（Bubblewrap/Seatbelt）的可选 OS 沙箱与 Git worktree 分支隔离。
- **Codex 的四层纵深防御**：
  1. *Starlark 可执行策略（`execpolicy/`）*：使用 Starlark 编写 `prefix_rule` 与 `network_rule`，独特之处在于策略文件内嵌 `match`/`not_match` 断言，**解析期即执行自测**；
  2. *生命周期 Hook*：事件词汇表几乎逐字照搬 Claude Code（`PreToolUse`、`PermissionRequest`、`PostToolUse`、`PreCompact`、`SubagentStart/Stop` 等，另增 `PostCompact`）；
  3. *Guardian LLM 审批审查器*：对需人工审批的命令重建紧凑轨迹、要求严格 JSON 裁决、超时或格式异常时**故障关闭（Fail-Closed）**并带单轮熔断器，补齐了与 Claude Code 之间的中间层差距；
  4. *三平台原生 OS 沙箱*：Linux 将 Bubblewrap 直接 vendored 源码树内编译并经 C FFI 调用（`--ro-bind`、`--unshare-net/user/pid`，Landlock 降级为遗留回退），macOS 调用 `sandbox-exec` Seatbelt，Windows 使用受限令牌进程，并在可写根目录内将 `.git`/`.agents`/`.codex` 重新挂为只读。
- **Gemini CLI 的四模式 + 三平台沙箱**：提供 `PLAN`（只读计划）、`DEFAULT`（逐次弹窗）、`AUTO_EDIT`（自动放行编辑但拦截 Shell）、`YOLO`（全放行）四种显式模式，配 TOML 分模式沙箱策略、`isTrustedFolder()` 信任目录门控、命令执行前正则擦洗凭证环境变量，并复用系统已有 Docker/Bubblewrap/gVisor/Seatbelt/受限令牌二进制以大幅降低维护成本。
- **OpenHands 的集成安全分析器**：V1 SDK 将 `LLMSecurityAnalyzer`（模型自评风险）、外部对抗 API（`GraySwanAnalyzer`）与基于 Shell AST 解析的确定性护栏（`PatternSecurityAnalyzer`、`PolicyRailSecurityAnalyzer` 拦截 `fetch-to-exec`、裸盘操作与灾难性删除）组合成**最坏情况胜出、异常故障关闭为 `HIGH`** 的 `EnsembleSecurityAnalyzer`，并用 `<UNTRUSTED_CONTENT>` 标记隔离仓库来源文本。
- **Hermes 与 OpenCode 打破“代码规模大必然建 OS 沙箱”旧推论（Observation 6 修正）**：
  - **Hermes**（~642K 行 Python）本地零 OS 沙箱（隔离交给 Docker/SSH/Singularity/Modal/Daytona 等 6 种后端），而是把约 3,200 行安全代码重兵投入**内容承载威胁**：设置穿透 `--yolo` 的 12 条不可绕过硬底线（并在模块导入期冻结 YOLO 环境变量以防提示词注入篡改）、47 种经去引号拼接与命令替换折叠反混淆的危险命令模式、外部 Rust 内容扫描器 Tirith、辅助 LLM 审批器 `_smart_approve`、上下文/记忆/MCP 描述/技能安装的 Promptware 提示词恶意载荷扫描、禁止访问云元数据端点的 SSRF 防护，以及防伪边界符清洗的 `<untrusted_tool_result>` 包装。
  - **OpenCode**（~578K 行 TS）同样零 OS 沙箱且默认项目内 `allow`，但投入重金打造**语法感知命令权限控制（Syntax-Aware Command Permissioning）**：用 `web-tree-sitter` 解析 Bash 与 PowerShell 语法树，并结合一份约 130 条由 LLM 生成的命令参数元数词典（如 `git→2`、`npm run→3`），将用户点击的“始终允许”精确收窄为 `git commit *` 而非整条命令族放行；同时通过最后匹配胜出的规则层控制工具可见性（对某工具配置 `deny "*"` 即将其从模型视野彻底移除）。
- **Pi 的刻意留白与安全论点**：文档明确主张“半吊子进程内沙箱容易让人误以为存在安全边界”，仅对仓库级可执行配置（扩展、技能、主题）做规范路径信任门控，把权限拦截（~80 行 `tool_call` 事件扩展）与 QEMU 微虚拟机隔离完全留在扩展空间。

### 2.8 D6：多智能体编排与跨智能体协议

9/11 系统支持多智能体（含 Pi 通过官方参考扩展实现），按隔离方式与协调拓扑可分为**六种编排模式**（图 6）：

![[assets/barbaste-2026-harness-anatomy/论文中图6_六种多智能体编排拓扑模式.png]]

1. **单智能体无内置派发**（Mini-SWE-Agent、Aider、Pi 核心）。
2. **进程内串行委派**（Mistral Vibe：`task` 工具创建独立 `AgentLoop`，仅允许委派给标记为子智能体的只读 `explore` 档案，父进程阻塞 `await`，以极简换取安全隔离）。
3. **并行子会话**（OpenHands `task`/`delegate` 线程并发独立事件日志；OpenCode `task` 工具派生带 `parentID` 的同构子会话，**非对称权限继承——仅继承父级 `deny` 规则**，默认禁止递归）。
4. **层级线程树与扇出**（Codex：`AgentControl` + `AgentRegistry` + `agent-graph-store` 持久化拓扑；`SpawnAgentForkMode` 支持全历史或 `LastNTurns(N)` 且滤除中间工具噪声；邮箱消息融入输入队列；支持 `spawn_agents_on_csv` 按 CSV 行做 Map-Reduce 扇出，且 `ultra` 推理档由模型自主决定委派）。
5. **共享提示词缓存的递归组合**（Claude Code：派生子智能体时沿 6 个维度分叉上下文——单向级联 `AbortController`、克隆 LRU 文件状态缓存、异步抑制权限弹窗、空操作应用状态、独立拒绝追踪、独立工具决策映射；关键优化是在分叉瞬间**冻结父级 `renderedSystemPrompt` 逐字传给子智能体**，确保跨分叉命中提示词缓存；协调者模式下工作节点受限于 16 工具白名单，经 `<task-notification>` XML 回报）。
6. **注册表 + 跨进程协议 / 黑板**（Gemini CLI 用对称本地/远端会话协议统一进程内执行与远端 **A2A** JSON-RPC 服务端；OpenClaw 通过 **ACP** 派生子进程并转发增量事件；Hermes 在进程内交集权限委派之上额外提供基于 SQLite 黑板的看板集群 `Kanban Swarm` 及最多 8 并发参考模型的 `/moa` 混合智能体）。

#### 跨智能体协议的“三角色新格局”（Observation 11 修正）

在 4 月版中，协议呈现出“外向标准化、内向全缺席”的二元图景；到 7 月，**ACP（Agent Client Protocol）** 已在 6/11 系统中落地生产，且演进出三种截然不同的架构角色：

1. **编辑器 ↔ 智能体（外向服务端）**：类似语言服务器（LSP）定位，Zed、JetBrains 等 IDE 通过 ACP 驱动本地智能体（Mistral Vibe、OpenCode、Hermes、OpenClaw 等）。
2. **Harness 托管 / Agent-as-Backend（内向宿主，4 月版时尚不存在的新角色）**：OpenHands 的 `ACPAgent` 直接把 `claude-agent-acp`、`codex-acp`、`gemini --acp` 当作可互换的大脑后端来驱动其 `step()`；Hermes 把 GitHub Copilot CLI 包装为 ACP 模型传输层；Omnigent 亦经 ACP 驱动 Goose 与 Qwen。原本为编辑器设计的协议意外成为了**跨 Harness 托管的通用语言**。
3. **跨厂商网格（A2A）**：仍仅 Gemini CLI 独押（现已附带跨厂商用量统计）。

但在**自身父子智能体协调**层面，8/9 多智能体系统依然坚持进程内原语，或即便跨进程也避开标准协议（Pi 用纯 JSONL 标准输出、Hermes 集群用 SQLite 黑板），仅 OpenClaw 一家内外统一使用 ACP。

### 2.9 D7：扩展面、技能标准与“平台化转向”演化规律

#### （1）技能标准反超 MCP，步入包管理与自演化阶段（Observation 8）

4 月版中，MCP（Model Context Protocol）与基于 `SKILL.md` 的技能标准（`agentskills.io`）以 6/8 打成平手；7 月扩充语料后平局打破——**技能标准以 9/11（仅 Aider 与 Mini-SWE-Agent 缺席）反超 MCP 的 8/11**，决定性一票来自 Pi 明确采纳技能标准而从架构哲学上拒绝 MCP（主张“写带 README 的 CLI 工具”替代线协议）。技能层同时展现出三项二阶成熟特征：

- **延迟渐进披露（8/9 采纳）**：仅将技能名称与简介放进初始提示词，正文按需经专用工具（`SkillTool`/`ActivateSkill`/`invoke_skill`）、Codex 的 `$-mention` 或 Pi 的普通 `read` 工具拉取。
- **条件激活**：Claude Code 的 `paths`、OpenHands 的 `PathTrigger`（触及匹配路径自动激活）与 OpenClaw 的 `requires`（按本机二进制/环境变量/操作系统过滤，无 `kubectl` 则不污染提示词）将即时上下文工程推进到了扩展层。
- **供应链与非人类作者**：4 个系统上线远程技能注册表，OpenCode 甚至主动扫描 `~/.claude/skills` 兼容竞品技能；Hermes 建立三层信任分级（builtin/trusted/community）、安装前静态扫描与隔离区；更具标志性的是**智能体开始自主编写与维护技能**（Hermes 后台复盘智能体与策展器闭环创建/修补技能；Gemini CLI 提取会话生成技能补丁入人工收件箱）。

#### （2）90 天受控纵向源码演化（2026 年 4 月 → 7 月）

对比原始 8 个系统的双季度源码快照，论文记录了四股清晰演化动能：

1. **独立趋同演变为显式模仿**：Codex 逐字复制 Claude Code 的 Hook 事件名并引入计划模式；OpenHands 直接兼容读取 `.claude-plugin/plugin.json` 与 `TaskTool` 签名；OpenCode 扫描竞品技能目录；Hermes 源码注释公开致谢 OpenCode、Codex、OpenClaw 与 Goose。
2. **差异化特性的半衰期以“周”计**：一季度内，延迟工具加载 1→3，只读计划模式 2→4（全厂商覆盖），LLM 审批分类器 1→2，轮次文件系统检查点 1→3，安全感知调度分批 1→2。
3. **行为策略加速移出提示词散文**：Codex 删除提交流程与反镀金散文改由特性开关控制；Mistral Vibe 重构为七级指令优先级契约并做服务端 A/B 测试。
4. **代码树以平台级速度扩张，库存型观察快速过期**：Codex 一季度从 62.1 万行涨至 ~112 万行 Rust（89→126 crates），Mistral Vibe 增长 77%（35.6K→63K 行），OpenHands 完成向 SDK 的解耦重构；Aider 在同一季度仅有 18 次提交步入社区维护。4 月版的 3 条重要观察（Obs. 2 紧耦合二分法、Obs. 6 规模必然建沙箱、Obs. 11 协议二元论）均在 90 天内被新源码推翻并原地修正。

#### （3）核心论点：从工具到平台的转向（The Platform Turn）与元脚手架 Omnigent

论文最终论证编码智能体 Harness 在 2026 年上半年完成了品类跃迁，四大证据链闭环互证：

- **Harness 与框架的双向合流（Harness–Framework Merger）**：Harness 全面 SDK 化成为可导入库（Claude Agent SDK、`pip install openai-codex`、`openhands-sdk`、`pi-agent-core`、`@opencode-ai/sdk`），而传统框架厂商反过来发布内置 `SKILL.md`/`AGENTS.md`/子智能体/待办规划的 Harness（LangChain Deep Agents、Pydantic AI Harness、Strands `harness-sdk`）。这在历史上彻底解开了“零通用框架”之谜——**不是 Harness 拒绝了框架，而是 Harness 取代并成为了新的框架本身**。
- **服务面与“智能体即模型”**：OpenCode 内嵌暴露 OpenAPI 规范的 HTTP 服务端，使 TUI/Web/桌面端/IDE/CI 全为客户端（占去近 3/5 非测试代码）；OpenHands 暴露兼容 OpenAI 对话补全接口的网关，使整个智能体可以伪装成一个模型被外部系统调用。
- **平台经济学三要素落地**：插件/技能应用市场与安全审计（SkillProbe）；迁移成本工具出现（Codex 内置转换器，可直接扫描导入 `~/.claude/projects` 的 JSONL 会话与 `~/.claude/settings.json`）；企业级治理与商业收口（Codex 在用户配置之上叠加 MDM 移动设备管理、系统级与云端强制约束引擎；Google 停掉开源 Gemini CLI 消费免费层转向闭源 Antigravity CLI；SpaceX 收购 xAI 后宣布以 \$60B 收购 Cursor）。
- **元脚手架（Meta-Harness）Databricks Omnigent 的套利验证**：Omnigent 采用“服务端 ⇄ 宿主守护进程 ⇄ 执行器 ⇄ 单会话子进程”四层拓扑，内置 23 个规范适配器（涵盖 5 种集成模式：进程内 SDK、CLI 子进程、ACP 子进程、原生 TUI、原生服务）编排 11 家厂商 Harness（含本文语料中 5 个），并像测硬件一样对其跑一致性基准。它在元层统一叠加了四项能力：跨厂商子智能体组合（其旗舰示例 **Polly** 用 Claude Code 编排 6 家 Harness 在独立 worktree 并行开发，并强制规定审查者必须与实现者来自不同厂商）、三层跨 Harness 策略面（借 CEL/Python/LLM 经由各家原生 Hook 强行执行故障关闭策略，把各家锁定接口变成了元层适配面）、跨平台沙箱 + L7 MITM 无密钥凭据代理（真实密钥永不进沙箱，仅在出站代理层在线替换占位符），以及多端共享且可中途切换 Harness 的持久化会话。值得注意的是，Omnigent 同样在百万行代码中保持了“零通用框架、零代码 RAG”，唯独直接依赖 `claude-agent-sdk` 与 `openai-agents`。

---

## 3. 关键概念与机制补充

为便于具备机器学习基础但未深耕系统工程与编码智能体源码的读者准确理解，以下补充论文涉及的所有非基础英文缩写全称与核心机制：

| 缩写 / 术语 | 英文全称 | 中文含义与机制说明 |
| --- | --- | --- |
| **ACI** | Agent-Computer Interface | 智能体-计算机接口。类比人机交互（HCI），指专门面向 LLM 设计的文件浏览、搜索、编辑与报错反馈接口（如行号上下文、唯一匹配约束、防截断策略）。 |
| **ReAct** | Reasoning and Acting | 推理与行动交错范式，模型在单循环中交替生成思考（Thought）、调用外部工具（Action）并消费返回结果（Observation）。 |
| **MCP** | Model Context Protocol | 模型上下文协议（Anthropic 提出）。基于客户端-服务端架构的线协议，用于将智能体标准化连接到外部工具进程、数据源与提示词模板，支持 `stdio`、SSE、Streamable HTTP 传输与 OAuth。 |
| **ACP** | Agent Client Protocol | 智能体客户端协议（Zed/Google 推动的面向编辑器 JSON-RPC 标准，区别于 IBM 同名协议）。最初用于让 IDE 像驱动 LSP 一样驱动编码智能体，现演进为跨 Harness 托管后端的通用接口。 |
| **A2A** | Agent-to-Agent Protocol | 智能体间协议（Google 提出）。面向跨进程、跨主机乃至跨厂商智能体发现、鉴权与消息通信的 JSON-RPC 网格标准。 |
| **RAG** | Retrieval-Augmented Generation | 检索增强生成。传统做法是将语料切块编码为稠密向量并存入向量数据库（如 FAISS、LanceDB、`sqlite-vec`），推理时按语义相似度召回；在生产编码智能体源码检索中已被确定性工具全面取代。 |
| **AST / Tree-sitter** | Abstract Syntax Tree | 抽象语法树。Tree-sitter 是一种高速增量式多语言语法解析器，能把源码或 Shell 命令解析为结构化语法树，既用于 Aider 提取跨文件符号图，也用于 OpenCode/Mistral Vibe 精确解析命令参数防止 Shell 注入或过度授权。 |
| **LSP** | Language Server Protocol | 语言服务器协议。IDE 后台为编程语言提供语法检查、类型诊断、跳转定义等静态分析服务的标准协议；OpenCode 与 Hermes 在写入代码后拉取 LSP 诊断反馈给模型纠错。 |
| **SSE / JSON-RPC** | Server-Sent Events / JSON Remote Procedure Call | SSE 是基于 HTTP 的服务端单向流式事件推送协议，用于逐 Token/逐内容块流式返回模型响应；JSON-RPC 是基于 JSON 的轻量远程过程调用协议，广泛用于 MCP、ACP、A2A 通信。 |
| **Event Sourcing** | Event Sourcing | 事件溯源架构（OpenHands 核心）。不直接原地修改可变状态，而是将每次动作、观察、压缩请求作为不可变事件顺序追加到持久化日志，当前会话视图由日志投影重构，天然支持回放、分叉与审计。 |
| **Bubblewrap / Landlock / Seatbelt** | OS-Level Sandboxing Primitives | 三大操作系统级沙箱机制：Bubblewrap（`bwrap`）利用 Linux 用户/挂载/网络/PID 命名空间构造无容器守护进程开销的轻量隔离；Landlock 是 Linux 内核非特权文件系统访问控制模块；Seatbelt 是 macOS 通过 `sandbox-exec` 执行的内核级沙箱配置文件。 |
| **Starlark** | Starlark Configuration Language | 起源于 Bazel 构建系统的确定性 Python 子集配置语言（无任意副作用、可终止）。Codex 用其编写 `execpolicy` 权限规则并支持在规则文件内嵌解析期自检用例。 |
| **FFI** | Foreign Function Interface | 外部函数接口，允许 Rust（Codex）直接以零子进程开销调用 C 语言编译的 Bubblewrap 底层库。 |
| **FTS5 / BM25** | SQLite Full-Text Search 5 / Best Matching 25 | SQLite 内置全文检索引擎与经典词法相关性排序算法（基于词频与逆文档频率），零神经网络开销，用于 Hermes 跨会话检索与 Codex/Hermes 的工具延迟搜索排序。 |
| **Blake2b / SHA-256** | Cryptographic Hash Functions | 密码学哈希函数：Claude Code 用高速 Blake2b 哈希静态提示词前缀定位全局提示词缓存；Gemini CLI 与 Hermes 用 SHA-256 哈希工具调用签名低成本检测死循环。 |
| **Promptware / Indirect Prompt Injection** | Indirect Prompt Injection | 间接提示词注入/提示词恶意软件：攻击者将恶意指令埋藏在代码仓库注释、`AGENTS.md`、网页抓取结果或第三方技能包中，诱导智能体越权执行命令或泄露密钥。 |
| **SSRF / DoS（CWE-400）** | Server-Side Request Forgery / Denial of Service | SSRF 指诱导服务端或智能体请求内网及云元数据端点（如 `169.254.169.254`）窃取凭证；CWE-400 指未受控资源消耗导致的拒绝服务漏洞（OpenClaw 通过 2MB 单提示词上限防护）。 |
| **MDM** | Mobile Device Management | 移动/终端设备管理。企业 IT 统一向员工电脑下发不可篡改系统级配置与安全策略的管控体系，现已被 Codex 接入作为高于用户配置的企业治理层。 |
| **CEL** | Common Expression Language | Google 开源的非图灵完备、安全可终止的表达式求值语言，被 Omnigent 用于高效评估跨 Harness 策略规则。 |
| **MITM Proxy** | Man-in-the-Middle Egress Proxy | 应用层（L7）中间人出站代理。Omnigent 通过自签 CA 拦截沙箱发出的 HTTPS 流量，将沙箱内无害的占位符动态替换为真实 API 密钥（Secretless Proxy），杜绝容器内代码窃取凭据。 |
| **OTel / OTLP** | OpenTelemetry / OpenTelemetry Protocol | 云原生可观测性标准与遥测导出协议，Gemini CLI 与 Mistral Vibe 用其记录循环、工具与钩子跨度（Span）及 Token 费用。 |
| **KV Cache / TTL / NFKC** | Key-Value Cache / Time-To-Live / Normalization Form Compatibility Composition | KV Cache 是大模型推理缓存历史前缀注意力键值以节省重算成本的机制；TTL 为缓存存活时间档位；NFKC 是 Unicode 兼容性规范化标准（Pi 用其统一全角/智能引号等字符差异）。 |
| **AHE** | Agentic Harness Engineering | 由 Lin et al.（2026）提出的观测驱动自动 Harness 演化框架，从单 `bash` 种子出发自动迭代工具、中间件与长期记忆。 |
| **LoC / TUI** | Lines of Code / Terminal User Interface | 代码行数（文中仅作数量级定位）与终端交互界面。 |

---

## 4. 关键贡献

论文共系统性提出了七大贡献：

1. **学科参考解剖学**：给出 Harness 的精确定义与四大概念边界，提炼出由七大规范子系统（D1–D7）与两大横切面组成的标准架构图谱，并界定每个子系统的极简与极致实现跨度。
2. **迄今最全的 11 系统源码对比**：首次在源码层同时覆盖四大商业大模型厂商原生 Harness（含 Claude Code 快照）、两大最热门开源系统（OpenCode、Hermes）、极简反潮流代表（Pi）、多通道网关（OpenClaw）与极简学术基线（Mini-SWE-Agent），提炼出每个系统的标志性独特能力。
3. **13 条实证观察与 29 项复现设计模式目录**：不仅更新了 17 项经典模式，更首次系统命名并记录了 12 项前沿模式（智能体自维护记忆管道、停止验证守卫、血缘压缩、会话树版本控制、日志即队列、语法感知命令权限、缓存方言发散、Harness 伪装等）。
4. **90 天受控纵向源码演化分析**：通过对同一批 8 个系统跨越 2026 年 4 月与 7 月的源码 diff，量化揭示了“趋同变模仿、特性周级扩散、策略迁出提示词、库存认知快速老化”的动态演化规律，并坦诚记录了 3 条旧观察的原地修正。
5. **经得起三倍扩容检验的“双缺失”实证及历史解释**：证实约 400 万行生产代码中 0/11 使用通用智能体框架、0/11 使用代码向量 RAG，并通过“Harness–框架双向合流”给出结构性历史解释。
6. **“平台化转向”核心论点与元脚手架实证**：以可核验源码产物（SDK 化、市场与供应链安全、跨厂商会话导入器、MDM 治理、OpenAI 兼容智能体网关）与首个元脚手架 Databricks Omnigent 的深度解剖，证明竞争单元已从控制循环转向生态平台面。
7. **可落地的 18 条工程实践指南与 90 行最小可行 Harness**：将实证发现转化为附带依据与权衡条件的 18 条建议（含 4 条反模式警示），并提供可直接复制裁剪的约 90 行 Python 脚手架实现。

---

## 5. 主要实证发现、设计模式与工程建议总结

### 5.1 全部 13 条跨系统实证观察（Observations 1–13）

| 编号 | 核心实证结论 | 关键源码与量化证据 |
| --- | --- | --- |
| **Obs. 1** | **代码规模横跨三个数量级，但循环复杂度不预测基准分数** | Mini-SWE-Agent 约 100 行线性循环自报 SWE-Bench Verified 74%+，与百倍规模系统同区间；生产系统的海量代码花在安全、体验、扩展与多端传输上（OpenCode 约 3/5 非测试代码是客户端；Codex 投入数十万行做应用服务、插件与实时语音）。 |
| **Obs. 2** *(已修正)* | **厂商原生优化不再受限于紧耦合，紧耦合真正买到的是服务端协同演化** | Hermes（5 传输+前缀归一化）、Pi（缓存断点+浪费审计）、OpenCode（6 方言发散）在多厂商底座上同样跑通高级优化；唯独 Codex 借助远端 `/models` 目录实现无需客户端升级的按模型代际热调优。 |
| **Obs. 3** | **提示词修辞随工程经验趋同，又随信任校准变薄，且零策略级安全拒答** | 6 系统反镀金同构；4 月一致的 Git 禁止提交到 7 月裂为三派；11/11 提示词均无政策级有害内容拒答文本。 |
| **Obs. 4** | **文件编辑策略是代码修改准确率关键决定因素，且形成显式跨系统继承血缘** | Aider（提示词工厂）与 OpenCode（工具注册表）均按模型切换编辑方言；Hermes 公开继承 OpenCode，OpenCode 致谢 Cline/Gemini CLI；Mistral Vibe 季度内由模糊切换回精确匹配；Gemini CLI 首创工具内 LLM 修复器。 |
| **Obs. 5** | **跨会话持久化记忆取代上下文压缩成为上下文工程新前沿** | 7/11 已收敛至阈值压缩；分化焦点转至记忆写入治理（Codex 智能体自维护、Gemini CLI 人工审核收件箱、Hermes 有界冻结快照、OpenClaw 回复前主动召回），且全部核心记忆仍坚持无向量嵌入主导。 |
| **Obs. 6** *(已修正)* | **原生 OS 沙箱极其昂贵，但它是架构选择而非规模的必然副产品** | Hermes（~642K）与 OpenCode（~578K）零本地 OS 沙箱，转投内容威胁防御与语法级权限；Codex 需内置源码编译 Bubblewrap，元脚手架 Omnigent 亦在更高层再付一遍同等高昂成本。 |
| **Obs. 7** | **协调者-工作者层级模式在语料中独立趋同，但优化目标各异** | 7 个核心编码系统（含 OpenClaw 协议层为 8 个）收敛至父派子模式，唯独 Pi 刻意将其推入扩展空间；各家分别针对缓存成本（Claude Code）、规模隔离（Codex）、跨进程便携（Gemini CLI）、极简（Mistral Vibe）与权限收敛（Hermes）优化。 |
| **Obs. 8** | **技能标准（`SKILL.md`）反超 MCP，成为采纳率最高的扩展标准** | Skills 9/11 > MCP 8/11（Pi 打破平局）；8/9 采用延迟加载，3 系统支持条件激活，4 系统上线注册表，出现智能体自主创作技能。 |
| **Obs. 9** | **“双缺失”经受住三倍语料扩容与季度复查：零通用框架、零代码 RAG** | ~400 万行代码中 0/11 在运行时导入 LangChain/LangGraph/AutoGen/ADK 等框架（仅 OpenCode 借用提供方抽象层 Vercel AI SDK）；0/11 用向量嵌入检索代码，全员采用 `ripgrep`/`tree-sitter`/`glob`/Markdown 上下文。 |
| **Obs. 10** | **Anthropic 2024–2025 四篇工程指南与四大独立厂商实现高度吻合** | 避用框架、重视 ACI、即时检索优于 RAG、协调者-工作者、外部化计划、压缩+笔记+子智能体、应对多智能体约 $15\times$ Token 开销的缓存共享优化在独立代码库中悉数印证。 |
| **Obs. 11** *(已修正)* | **跨智能体协议演进为三角色：编辑器边界、Harness 托管、跨厂商网格** | ACP 落地 6/11 系统并意外成为托管竞争对手 Harness 的通用接口（OpenHands/Hermes/Omnigent）；A2A 仍仅 Gemini CLI 实现；内部子智能体在 8/9 系统中依然留在进程内或非标准通道。 |
| **Obs. 12** | **编码智能体 Harness 已于 2026 年上半年完成平台化转向** | SDK 化与框架双向合流、市场/信任分级/智能体作者、跨厂商状态导入器、MDM 治理、OpenAI 兼容网关及元脚手架 Omnigent 全面落地，竞争单元从循环变为生态面。 |
| **Obs. 13** | **90 行最小可行 Harness 即可落地 10/18 条建议且零框架零 RAG** | 证明基础任务完成门槛极低；在前沿模型上进一步提分主要是模型能力问题，而非堆砌脚手架复杂度。 |

### 5.2 29 项复现设计模式全景分类

- **17 项既有核心模式（4 月版基座，7 月版扩编成员）**：事件溯源（Event Sourcing）、策略即代码（Policy-as-Code）、递归组合（Recursive Composition）、多态编辑（Polymorphic Edits）、延迟加载（Deferred Loading）、模板方法（Template Method）、协议接口接缝（Protocol Interfaces）、LLM 对话摘要（9/11）、卡死检测（Stuck Detection）、反思循环（Reflection Loop）、提示词缓存（Prompt Caching）、上下文分叉（Context Forking）、中间件管道（Middleware Pipeline）、即时仓库上下文（JIT Repo Context）、技能能力包（Skills，9/11）、条件激活（Conditional Activation）、轮次检查点与回滚（Turn-Level Checkpoint）。
- **12 项 2026 年中新增/结晶前沿模式**：智能体自维护记忆（Codex/Gemini CLI）、外部验证循环（OpenHands/Hermes）、自改进技能循环（Hermes/Gemini CLI）、血缘压缩（Hermes）、会话树版本控制（Pi/OpenHands）、极简内核+扩展事件总线（Pi）、客户端/服务端分离 Harness（OpenCode/OpenHands）、模型家族提示词矩阵（Codex/OpenCode/Hermes）、缓存方言同时发散（OpenCode）、语法感知命令权限（OpenCode/Mistral Vibe/Hermes）、不可信内容定界与防伪清洗（Hermes/OpenHands）、Harness 伪装（Pi）。

### 5.3 五大架构权衡轴与“脚手架-能力前沿”直觉模型

论文将所有设计分歧抽象为五条核心权衡轴：① **简明性 vs 能力**；② **安全性 vs 自治度**；③ **厂商耦合 vs 提供方无关**；④ **单体集成 vs 模块/扩展解耦**；⑤ **脚手架复杂度 vs 模型能力**。

在第 5 条轴上，作者提出一个待后续受控实验检验的引导性直觉——**脚手架-能力前沿（Scaffold–Capability Frontier）**：给定固定任务分布 $T$、固定模型 $M$、某种脚手架复杂度度量 $C(h)$（代码行数、工具数或结构特征加权）与目标成功率 $p$，定义该三元组下的最小可行脚手架（Minimum Viable Scaffold, MVS）复杂度为：

$$
C_{\min}(T, M, p) = \inf \Big\{ C(h) \;\Big|\; \mathbb{E}_{x \sim T}\big[\text{Success}(h, M, x)\big] \ge p \Big\}
$$

**通俗解释：** 上式是对论文 15.5 节文字定义（给定 $(T, M, p)$ 求实证成功率超过 $p$ 的脚手架复杂度下包络）的数学形式化呈现（公式符号为便于阅读的紧致记法，原论文仅以文字表述并明确指出其尚未通过跨系统受控实测验证）。其核心算法直觉是：在固定模型与任务下，任务成功率随脚手架复杂度呈**凹曲线**——存在一个无法运行的下界、一段加入少量关键结构要素（`bash`、文件读写、Markdown 上下文）即可快速攀升的陡峭增益区，随后迅速进入**边际收益递减平台期**。越过平台期后，继续投入几十万行代码换来的不再是基准分数，而是企业生产必需的安全性、用户体验、成本控制与平台扩展性。

### 5.4 面向实践者的 18 条工程设计建议与 90 行最小可行脚手架

| 子系统 | 核心工程建议（附编号） |
| --- | --- |
| **控制循环** | **R1**：从线性 `while` 循环起步，待出现 3 个以上正交轮次策略（步数/费用/压缩/只读）再升级为 Mistral Vibe 式中间件管道。 |
| **模型接入** | **R2**：自研模型厂商走“主厂商紧耦合 + 通用回退”；多厂商独立 Harness 则通过集中维护按模型元数据/传输档案层来同样获取原生优化。 |
| **工具设计** | **R3**：从单个 `bash` 工具出发，仅针对观测到的真实失败模式增量添加工具（输出截断→加读写，查找不便→加 `grep`/`glob`，全量覆写费 Token→加替换）。<br>**R4**：工具数超过约 15 个时启用延迟工具加载（低于 15 个得不偿失）。 |
| **文件编辑** | **R5**：按模型档位匹配契约——前沿模型用精确唯一子串替换，弱/开源模型用模糊级联，或引入 LLM 编辑修复子调用；**绝不使用基于行号的编辑**。 |
| **记忆与上下文** | **R6**：跨项目/用户/扩展多层级自动发现 Markdown 上下文文件并兼容竞品文件名，子目录文件按需即时注入。<br>**R7**：在窗口下方固定缓冲处触发阈值压缩、保留近期原文尾部、采用增量合并摘要而非从零重摘要，并将同一套压缩逻辑接入溢出异常恢复。<br>**R8**：**不要为代码构建向量 RAG**，坚持 `ripgrep` + `glob` + `tree-sitter` + 文件系统遍历。 |
| **安全分级** | **R9**：半信任开发者工具场景实现 `PLAN`/`DEFAULT`/`YOLO` 三模式 + 作用域匹配。<br>**R10**：企业/共享/自动化场景实施 OS 级沙箱 + 策略即代码 + 分智能体审计日志（可仿照 Gemini CLI 复用 OS 现有二进制控制成本）。<br>**R11**：安全规则一律数据化/配置化；若支持 `YOLO` 模式，必须在其下方保留不可绕过的硬底线并冻结开关。 |
| **多智能体与协议** | **R12**：在能明确指出并行广度探索显著优于串行搜索之前，保持单智能体（规避多智能体约 $15\times$ Token 消耗）。<br>**R13**：**优先交付 ACP 服务端**（一次同时解锁 IDE、宿主 Harness 与元编排器三类生态），但自身子智能体坚持进程内通信；A2A 视作尚待验证的远期押注。 |
| **扩展性** | **R14**：优先采用 `SKILL.md` 封装流程与领域知识，再用 MCP 接入外部系统进程；将第三方技能视作软件包实施信任分级、扫描与隔离。 |
| **明确不要做的反模式** | **R15**：不要在智能体运行时使用 LangChain/LangGraph/AutoGen/CrewAI/ADK 等传统通用框架（若需开箱底座，直接选用 Harness SDK）。<br>**R16**：不要建代码向量检索层（除非先在留出测试集上证明能打赢 `ripgrep` + `tree-sitter`）。<br>**R17**：不要把上游 SaaS API 机械做 1:1 工具封装，应合并为高信号粗粒度动作。<br>**R18**：不要过度工程化卡死检测，但务必用十几行代码补齐廉价上限（步数/费用/墙钟/连续格式错/重复调用询问）。 |

论文 16.10 节附带了一段约 **90 行 Python 最小可行 Harness（Listing 3）**：采用 `Protocol` 模型接口、4 个带 25,000 字符截断的核心工具（`bash`、`read_file`、`write_file`、唯一匹配 `search_replace`）、从根目录到当前目录逐级收集 `AGENTS.md`、步数（50）/费用（\$5.00）限制、以及按 `chars/4` 估算在 120K Token 处触发且保留尾部 30% 原文的阈值压缩循环——无任何框架依赖、无 RAG、无沙箱、无多智能体，却直接兑现了 18 条建议中的 10 条并向其余 8 条留出平滑演进接口。

---

## 6. 局限与边界

1. **静态源码审计而非受控运行时评测**：本文只刻画“系统如何构建”，不测量端到端延迟、Token 成本或统一模型/统一配置下的真实通过率；文中提及的 SWE-Bench Verified 数字均来自各项目自报，不同模型代际与沙箱条件不可直接横向排名。
2. **Claude Code 的可复现性不对称**：其余 10 个主体系统与 Omnigent 均锚定公开 Git 标签/提交可完全复现，但 Claude Code 仅基于 2026 年 3 月公开流传的源码快照，与 7 月发行二进制（2.1.206）之间可能存在未进入源码审计的演化差异。
3. **库存指标的极速老化风险**：编码智能体迭代速度惊人（如 90 天内即有三项观察结论需原地修正），工具计数、版本特性等“库存型声明”的半衰期仅以周计，仅控制循环分类、子系统解剖与双缺失等“结构性声明”具备较高持久度。
4. **定性归类主观性与“框架缺失”的保守边界**：架构维度归类依赖源码阅读判断；依赖清单检查与 `grep` 扫描覆盖了静态导入，但未穷尽内部私有 Fork、运行时动态 `importlib`/`require` 加载或转译打包产物。
5. **相关不等于因果**：Anthropic 四篇工程指南与各厂商独立实现高度一致，但仅靠源码无法区分这是共享客观工程约束导致的趋同演化，还是受公开技术博客直接影响，需借助工程师访谈与提交历史考古验证。
6. **AI 辅助研究透明度声明**：作者在致谢中披露本文源码分析与行文借助了 Claude（通过 Claude Code CLI），所有架构结论、模式与模块命名均经人工回查对应版本源码核验后保留。

---

## 7. 核心相关文献与学术脉络

编码智能体 Harness 工程的学术脉络沿着**“交互界面定义（ACI）→ 自动演化消融（AHE）→ 源码级系统解剖与平台化理论”**三条主线快速汇流，其中三篇核心文献与本文构成最紧密的对话关系：

1. **Yang et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*（NeurIPS 2024）**：首次系统提出智能体-计算机接口（ACI）概念，证明面向 LLM 定制文件浏览、编辑与报错反馈工具可显著提升自主软件工程成功率，奠定了本文 D3（工具与文件编辑策略）子系统的理论源头。
2. **Rombaut, *Inside the Scaffold: A Source-Code Taxonomy of Coding Agent Architectures*（arXiv:2604.03515, Apr 2026）**：与本文方法论最接近的同期源码分类学研究，基于 13 个开源基准脚手架（AutoCodeRover、Agentless、SWE-agent 等）总结出三层 12 维度，并提出生产循环通常组合多种控制原语（ReAct、Plan-Execute、生成-测试-修复等）。本文与其高度互补：将视野拓展至全部 4 家商业厂商原生旗舰、最新高热度开源系统、权限安全、多智能体编排、扩展生态、提示词修辞、季度纵向演化及元脚手架平台化。
3. **Lin et al., *Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses*（arXiv:2604.25850, Apr 2026）**：提出基于可观测性反馈自动演化 Harness 的框架，从类似 Mini-SWE-Agent 的纯 `bash` 种子出发在 SWE-Bench Verified 上达到 71.9% 且可跨四个模型家族迁移。其组件消融结果——工具（$+3.3$ pp）、中间件（$+2.2$ pp）、长期记忆（$+5.6$ pp）贡献显著正向收益，而仅优化系统提示词反而下降（$-2.3$ pp）——为本文通过静态源码解剖得出的“结构化脚手架比提示词散文更具迁移性、行为策略正迁出提示词”等核心论断提供了独立定量支撑。

*(背景脉络补充：Anthropic 2024–2025 年发布的四篇工程系列文章为业界提供了核心设计基线，而 Macedo（arXiv:2606.10106）为 Harness 提供了最早的充要条件操作化定义，本文在其上补全了七大子系统的源码解剖底座。)*

---

## 8. 关联笔记

- **所属专题**：[[神经网络与物理场算子]]
- **直接继承（ACI 源头）**：[[SWE-agent Agent-Computer Interfaces Enable Automated Software Engineering|SWE-agent：智能体-计算机接口 (ACI)]] — 确立面向编码智能体的专用文件交互与编辑接口设计原则，对应本文 D3 工具与编辑子系统的学术起点。
- **机制合流与定量消融对照**：[[An Empirical Study of Harness Design for Coding Agents|编码智能体 Harness 设计实证消融研究]] — 从受控消融实验维度量化各 Harness 组件对任务表现的边际贡献，与本文静态源码解剖和“脚手架-能力前沿”直觉形成互证。
- **方法比较（效率导向工业实践）**：[[MiniMax Code Harness Engineering for Agent Efficiency|MiniMax Code：面向效率的 Harness 工程]] — 聚焦单系统内面向推理与执行效率的 Harness 工程优化，与本文跨 11 系统的横向架构谱系形成微观与宏观对照。
- **互补模块（仓库级配置治理）**：[[Harness Engineering for Agentic AI Coding Tools An Exploratory Study|AI 编码工具的仓库级 Harness 配置研究]] — 聚焦代码仓库侧的指令文件（如 `AGENTS.md`/`CLAUDE.md`）与环境配置实践，细化呼应本文 D4/D7 中即时仓库上下文与平台化配置契约的发现。
- **机制对照（脚手架隐变量效应）**：[[The Scaffold Effect in Coding Agents Harness Choice as a Hidden Variable|编码智能体中的支架效应]] — 揭示 Harness 选择本身作为评测隐变量对模型表现的显著调制作用，直接补足本文“静态源码审计未做跨系统受控评测”的实证维度。
