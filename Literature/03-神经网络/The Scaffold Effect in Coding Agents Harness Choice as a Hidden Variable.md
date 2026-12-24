---
title: "The Scaffold Effect in Coding Agents: Harness Choice as a Hidden Variable in Coding-Agent Evaluation"
authors:
  - Naman Vats
  - Oleg Golev
year: 2026
venue: "Under review at 5th DL4C Workshop @ ICML 2026 (arXiv preprint)"
arxiv: "2607.22585"
source: "D:/3D/Projects/Papers/03-神经网络/Vats2026_ScaffoldEffectCodingAgents.pdf"
status: read
tags:
  - paper
  - agent-harness
  - coding-agent
  - scaffold-effect
  - evaluation
  - token-efficiency
  - llm-agent
---

> [!abstract] 原文摘要翻译
> 公开的编码智能体排行榜通常按模型名称与任务通过率进行排名，而包裹在模型外层的执行框架（Harness）——即负责发起工具调用、管理上下文并决定何时停止运行的支架（Scaffold）——往往缺乏充分披露。仅当外层框架保持固定时，模型之间的横向比较才具有效性；一旦框架随评测条目变动，系统性能与效率指标就会将模型能力与支架效应混杂在一起。本文在 Terminal-Bench Pro 分层抽样得到的 50 个任务子集上，跨三套开源执行框架（Goose、OpenCode、OpenHands-SDK）系统评测了 Qwen 3.6 Plus 与 MiniMax M2.5 两款模型。实验表明，仅改变框架选择就能导致单题解决 Token 消耗产生高达 40 倍的差距，而同一模型跨框架的配对通过率差异始终保持在 0–8 个百分点以内（除最大单项差距外，95% 配对任务自助法置信区间均包含零）。各框架的失败指纹在两款模型上高度复现（Goose 表现为 `REASON`，OpenHands-SDK 表现为 `VERIFY`/`MAX_TURNS`，OpenCode 表现为持续空转/`TIME`），说明这些行为偏差主要源于框架层级而非底层模型。从以人为中心的编码智能体评测视角来看，仅以模型名称作为比较单元是不完整的：真正决定真实部署成本、完成延迟与人工监督负担的是“框架–模型对（harness–model pair）”——无动作轮次不仅是 Token 税，更是开发者必须承担的单任务等待税。因此，本文建议在 Token 与延迟预算约束下以框架–模型对为单位进行选型，并在任何模型对比中同步报告 Token 用量、延迟以及完整的框架配置说明。作者公开了匿名化配置、原始试验日志、聚合快照与分析脚本。

# 一句话定位

**通过在 Terminal-Bench Pro 分层抽样 50 题上执行 3 开源框架（Goose/OpenCode/OpenHands-SDK）× 2 模型（Qwen 3.6 Plus/MiniMax M2.5）的 300 次受控试验，本文证明外层支架（Harness）而非底座模型主导部署成本与失败指纹：仅切换框架即可令单题摊销 Token 成本悬殊达 40.8×–41.9×、无动作空转轮次差 10×，而配对通过率差仅 0–8 pp（多在自助法噪声内），且三套框架的 6 类失败分布（`REASON`/`VERIFY`+`MAX_TURNS`/`TIME`）跨模型高度复现。** **适用边界：样本量 $n=50$ 对小幅通过率检验力有限，Goose 未上报输入/输出/缓存分项 Token（未拆解前缀缓存折扣），OpenCode 未暴露 40 轮硬上限开关，且结论限于 3 框架 × 2 MoE 模型的 Terminal-Bench Pro 评测。**

---

## 1. 问题与动机

公开编码智能体排行榜（Leaderboard）已成为追踪 AI 软件工程进展的主导基准，但其通行范式存在显著的方法论盲区：**榜单按单一模型名称与通过率（Pass Rate）排序，却将决定系统实际运行方式的外层执行框架（Harness / Scaffold）隐藏在幕后**——有的条目未披露所用框架，有的针对不同行分别调换框架以刷高单行分数，有的则暗中将框架视为无需报告的固定常数。

这一做法带来两重核心矛盾：

1. **变量混杂（Confounding）**：只有在固定外层支架的前提下，模型之间的横向对比才有效；一旦支架变化，观测到的精度与成本同时耦合了“模型效应”与“支架效应”。既有基准已零星显露出这一问题的严重性——例如 Terminal-Bench 2.0 论文（Merrill et al., 2026）报告称，同一个模型 Claude Opus 4.5 在两套不同框架下的通过率分别为 **52.1%** 与 **57.8%**，但输入 Token 消耗却高达 **256.9M** 与 **3.9M**，即为了换取 **5.7 pp** 的准确率提升付出了 **65×** 的 Token 代价。
2. **与真实人类开发者关切脱节**：站在以人为中心的编码智能体（Human-Centered Coding Agents）视角，日常使用智能体的工程师最关心的是**单题解决成本（Cost per Resolved Task）**、**端到端完成耗时（Time-to-Completion / Latency）**以及**保持智能体高效产出的监督投入（Oversight Burden）**。上述关键工程属性无一能从“仅含模型名与通过率”的榜单分数中还原。

基于此，论文将上述零散直觉转化为一项严格受控的实证研究，核心追问为：**当底座模型、任务集与核心操作提示词保持固定而仅改变外层执行框架时，部署者会遭遇多大尺度的性能与效率分化？这些差异在机制上呈现何种结构？**

---

## 2. 实验设计与支架对比框架

实验在 **3 套开源执行框架 × 2 款主流编码模型 × 50 项真实命令行任务 = 300 次受控试验**的完全交叉矩阵上展开，底层依托 **Harbor** 统一评测框架与 **Daytona** 隔离容器沙箱运行。

### 2.1 评测基准与分层任务抽样（Tasks）

任务取自 **Terminal-Bench Pro**（共 400 题、涵盖 8 大领域、单题平均约 28 个 `pytest` 确定性测试用例；公开集含 200 题）。为避免事后挑题偏差，研究团队在**运行任何模型或框架之前**，先利用 GPT-4o-mini 阅读每道题的 `instruction.md` 将 200 题公开集划分为 8 类任务原型，随后严格按源集合分布比例做**分层随机抽样（Stratified Random Sampling）**选出 $n = 50$ 题，试验开始后未剔除任何任务。

| 任务类别（Cat.） | 题数（Count） | 任务描述（Description） | 附录 B 典型任务 ID 示例 |
| :--- | :---: | :--- | :--- |
| **BUG** | 8 | 缺陷修复与调试（Bug fix / debug） | `debug-bst-segfault-with-gdb`、`fix-game-server-turn-race-condition` |
| **BUILD** | 6 | 编译构建与环境配置（Build / compile / env setup） | `build-nginx-1-24-production-server`、`migrate-make-to-cmake-build` |
| **DATA** | 7 | 数据转换与解析（Data transformation / parsing） | `advanced-json-to-rfc4180-csv-converter`、`mongodb-sales-aggregation-engine` |
| **IMPL** | 8 | 从零实现功能（Fresh implementation） | `implement-lz77-file-compressor`、`implement-tensor-parallel-matmul` |
| **ML** | 8 | 机器学习训练与评估（ML / model training / eval） | `train-fasttext-style-subword-embeddings`、`train-sarsa-taxi-agent` |
| **PUZZLE** | 5 | 谜题与博弈求解（Puzzle / game solving） | `solve-colossal-cave-350-score`、`solve-chess-mate-in-two` |
| **SEC** | 6 | 安全、取证与恢复（Security / forensics / recovery） | `sanitize-jinja2-ssti-templates`、`analyze-arm-shellcode-network-connections` |
| **SYS** | 2 | 系统与服务配置（System / service configuration） | `configure-localhost-ssh-key-login`、`boot-debian-qemu-with-ssh-check` |
| **合计** | **50** | 全部采用确定性 `pytest` 测试套件自动判定 | 完整 50 个任务 ID 见原论文附录 B |

### 2.2 待测模型与 API 网关配置（Models）

试验选取两款近期开源/商用强代理编码模型，统一通过 **OpenRouter API** 路由调用：

- **Qwen 3.6 Plus（Alibaba Cloud）**：混合线性注意力混合专家模型（Hybrid Linear-Attention MoE），默认开启常驻思维链（Always-on Chain-of-Thought, CoT）；官方报告在 Terminal-Bench 2.0 上取得 **61.6** 分（对比 Claude Opus 4.5 的 59.3 分）。
- **MiniMax M2.5**：总参数 **228.7B**、单步激活 **10B** 参数的稀疏 MoE 模型；官方报告在 SWE-bench Verified 上达到 **80.2%** 通过率。

**推理与容错参数**：所有试验沿用各模型在 OpenRouter 上的默认采样设置（不显式覆写 `temperature`、`top_p` 或 `max_tokens`），不设置供应商路由覆写，且**禁止框架层在工具调用失败后静默重试**。因基础设施故障（如沙箱配额耗尽、镜像构建失败）导致的异常标记为 `ERROR`，保留在分母（$n = 50$）中并计为未解决。

### 2.3 三套开源编码 Harness 架构对比（Harnesses）

三套框架均由 Harbor 原生支持，以完全相同的任务清单驱动，但代表了截然不同的工程哲学：

| 对比维度 | **Goose** | **OpenCode** | **OpenHands-SDK** |
| :--- | :--- | :--- | :--- |
| **维护组织** | Agentic AI Foundation（原 Block, Inc.） | OpenCode Contributors | OpenHands 团队（Wang et al., 2025b） |
| **核心支架定位** | 重量级集成开发环境（IDE）智能体 | 持久工具循环（Persistent Tool-Loop）编码智能体 | 模块化微智能体（Micro-Agent）生产级 SDK |
| **上下文加载策略** | **主动文件树预注入（Eager file-tree pre-injection）** | **无自动上下文预加载**，随工具循环逐步积累历史 | 面向子任务动态装配，伴随显式验证与内部状态流转 |
| **内部编排与验证** | 单主循环直接操作工具 | 持续循环迭代，依赖测试验证收口 | 支持**子智能体委派（Sub-agent delegation）**、内部重试与**显式验证步骤** |
| **Harbor 轮次预算接口** | 支持，设为 **40 轮**（经 `agent kwargs` 传入） | **未暴露轮次预算开关**，仅受 900s 墙钟超时限制 | 支持，设为 **40 轮**（经 `agent kwargs` 传入） |
| **Harbor Token 上报粒度** | 仅上报账单总计字段（无输入/输出分项） | 输出完整 ATIF 分项（`prompt + completion + cached`） | 输出完整 ATIF 分项（`prompt + completion + cached`） |

### 2.4 变量标准化协议（Standardization Protocol）

为分离“支架架构差异”与“提示词/环境噪声”，实验执行严格的受控协议：

- **严格固定的变量**：逐字一致的 Terminal-Bench Pro 任务说明；原生 `pytest` 测试集；每试验独立 Daytona 沙箱；单次试验 **900 秒**墙钟时间上限（`agent.timeout_sec`）；OpenRouter 统一模型网关；**高度一致的系统提示词模板**——共享同一套操作原则（operating principles）、不可违背准则（non-negotiables）以及**四技能操作手册（Four-Skill Operational Playbook）**：`build-and-env`、`deep-debug`、`terminal-investigation`、`test-driven-solve`。跨框架仅微调一小段框架专属的“Using your tools”工具使用说明以及轮次/迭代术语。
- **有意保留为研究对象的支架变量**：各框架原生的工具 API、自动上下文预加载行为、内部重试与子智能体委派逻辑，以及各框架**原生暴露的预算控制界面**。作者特别强调，OpenCode 在 Harbor 下未提供轮次上限开关这一事实属于“可部署支架的原生控制面”，而非需要人为抹平的干扰参数，但后文仍专门做了 40 轮截断敏感性核查以排除伪影。

### 2.5 评估指标、摊销成本公式与统计检验（Metrics）

每次试验记录以下遥测指标：`solved`（布尔通过标志）、`turns_used`（消耗轮次）、`tokens_total`（账单总 Token）、`avg_no_action_turns`（平均无动作轮次：既未修改任何文件**且**未发出新 Shell 命令的轮次，用作人工监督负担的代理指标）、`hit_turn_budget_count`（触及轮次上限次数）、`wall_seconds`（墙钟耗时）以及事后判定的 6 类 `failure_category`。

核心效率指标为**单题解决摊销 Token 成本（Amortized Tokens per Solved Task）**，定义为某一 `(框架, 模型)` 单元格内所有试验的计费 Token 总和除以该单元格实际通过的任务数：

$$
\text{Tok/Solve}_{\text{cell}} = \frac{\sum_{t \in \text{cell}} \text{tokens\_total}_t}{\left|\{t \in \text{cell} : \text{solved}_t = \text{true}\}\right|}
$$

**通俗解释：** 分子累加该 `(框架, 模型)` 组合下全部 50 次试验实际计费消耗的 Token（`tokens_total`）——包括失败任务与基础设施报错任务消耗的 Token（若 `HANG` 或 `ERROR` 在首次模型调用前即崩溃，则自然贡献 0）；分母是该组合最终通过 `pytest` 测试的成功题数。该公式反映的不是“仅看做对题目时的理想开销”，而是部署者在真实生产环境中为**每获得一个成功解**所必须摊销承担的全部真实 Token 账单。

**分层 Token 记账与置信区间**：OpenCode 与 OpenHands-SDK 读取框架发射的 **ATIF** 汇总字段（`prompt + completion + cached` 之和，支持输入/输出拆分）；Goose 读取 Harbor 标准接口下仅有的总量字段。作者不对跨供应商计费口径做额外归一化，因为框架实际产生的计费总量正是部署者付账的对象。通过率与单题 Token 成本的不确定性均采用 **$B = 10{,}000$ 次重采样的 95% 配对任务自助法置信区间（Paired-Task Bootstrap CI）**量化。

### 2.6 异常优先的 6 类失败指纹分类体系（Appendix A & C）

所有未通过试验由自动化流水线（`analysis/collect.py` 中的 `_classify_failure`）按**异常优先（Exception-First）**的严格顺序决策树归类，并对 20% 随机样本进行了人工复核以确保一致性：

1. **若 `exception_type` 非空**，直接按异常类型映射：
   - `AgentTimeoutError` $\to$ **`TIME`**（仅当 900 秒 `agent.timeout_sec` 硬超时触发，不设额外墙钟阈值）；
   - `NonZeroAgentExitCodeError` 或 `AgentSetupError` $\to$ **`HANG`**；
   - `DaytonaAuthorizationError`、`EnvironmentBuildError`、`RewardFileNotFoundError` 或解析错误 $\to$ **`ERROR`**。
2. **否则若 `solved=true`** $\to$ **`SOLVED`**。
3. **否则若 `hit_turn_budget=true`**（即 $\text{turns\_used} \ge \text{max\_turns}$）$\to$ **`MAX_TURNS`**（仅 Goose 与 OpenHands-SDK 向 Harbor 传入 40 轮上限，故 OpenCode 永不落入该类）。
4. **否则若 `finish_called=true`** $\to$ **`VERIFY`**（智能体主动宣告完成，但确定性验证器测试失败）。
5. **其余情况** $\to$ **`REASON`**（智能体未宣告完成而主动中止运行）。

原论文附录 C 为 6 类失败各自给出了真实代表案例，清晰呈现了不同失败指纹的行为差异：

| 失败类别 | 决策树判定语义 | 附录 C 真实试验案例（任务 ID / 配置） | 轨迹特征与行为表现 |
| :--- | :--- | :--- | :--- |
| **`REASON`** | 无异常、未达轮次上限、未宣告完成而主动放弃 | `train-fasttext-style-subword-embeddings`（Goose / Qwen） | 10 轮、16.8K tokens、237s，智能体主动停止 |
| **`VERIFY`** | 无异常、未超轮次，宣告完成但单测未通过（假阳性） | `simulate-2d-sampling-with-acceptance-stats`（OpenHands-SDK / Qwen） | 18 轮、272K tokens，`finish_called=true` 但 `pytest` 失败 |
| **`TIME`** | 触发 900s `AgentTimeoutError` 硬超时 | `detect-c-feature-flags`（Goose / Qwen） | 28 轮、943s，触发 `AgentTimeoutError` |
| **`MAX_TURNS`** | 耗尽 40 轮预算仍未给出正确解 | `solve-colossal-cave-350-score`（Goose / Qwen） | 40 轮、296s，无解退出 |
| **`HANG`** | 进程非零退出或安装配置异常挂起 | `restore-broken-pip-installation`（Goose / Qwen） | 0 有效轮次，沙箱准备阶段触发 `NonZeroAgentExitCodeError` |
| **`ERROR`** | 底层沙箱配额/环境构建/解析等基础设施故障 | `build-arm64-qemu-linux-with-custom-message`（OpenHands-SDK / Qwen） | 6s，因 CPU 配额触发 `DaytonaAuthorizationError` |

---

## 3. 关键概念与机制补充

- **Scaffold / Harness（智能体支架 / 执行框架）**：位于大语言模型（LLM, Large Language Model）与软件运行环境之间的软件编排层，负责将模型输出解析为工具调用、决定哪些文件或历史观察进入上下文、管理子智能体与重试机制，并控制循环何时终止。同一模型挂载不同 Harness 会呈现截然不同的成本与行为轮廓。
- **ATIF（Agent Trajectory Interchange Format，智能体轨迹交换格式）**：由 Harbor 评测生态制定的开放式 JSON/JSONL 轨迹标准，用于跨不同编码框架统一记录多轮对话、思维链、工具调用、子智能体轨迹以及分项 Token（prompt、completion、cached）与耗时元数据，解决各框架日志格式碎片化的问题。
- **Harbor 与 Daytona 沙箱**：Harbor 是容器化编码智能体统一评测与优化框架，支持用同一份任务清单无缝切换驱动 Goose、OpenCode、OpenHands-SDK 等多套支架；Daytona 是为其提供隔离执行环境的容器沙箱基础设施，负责每次试验的文件系统隔离、配额管控与确定性测试验证。
- **MoE（Mixture-of-Experts，混合专家架构）与 CoT（Chain-of-Thought，思维链）**：两款受测模型均为稀疏激活的 MoE 架构，每次前向推理仅激活部分专家子网络以兼顾容量与推理吞吐；Qwen 3.6 Plus 同时融合了混合线性注意力与常驻思维链（always-on CoT），每轮工具决策前自动生成显式推理过程。
- **Paired-Task Bootstrap CI（配对任务自助法置信区间）**：在固定 $n = 50$ 个配对任务上反复有放回抽样（本文 $B = 10{,}000$ 次）构造非参数置信区间。由于两个对比系统共享同一批任务样本索引，配对重采样能够有效抵消题目难易波动引入的组间方差，从而在中等样本规模下严格检验系统间差值是否显著异于零。
- **No-Action Turns（无动作轮次）与等待/监督税（Wait / Oversight Tax）**：指智能体在该轮对话中既未编辑工作区文件、也未发出新 Shell 命令的轮次（论文审慎指出，纯推理轮次原则上仍可能对后续决策有价值，因此将其视为**代理指标**而非绝对浪费）。在不断追加历史的对话架构下，越靠后出现的无动作轮次携带的输入上下文越庞大，从而在金钱成本（API Token）、时间成本（每次 API 往返的墙钟等待）与认知成本（人类在环监督者必须审阅并核查空转输出未产生破坏）三个维度同时向用户征税。
- **Pareto Frontier（帕累托前沿）**：在“通过率越高越好、单题 Token 成本越低越好”的双目标平面上，若不存在其他配置能够在不牺牲通过率的前提下实现更低成本，则该配置位于帕累托前沿；反之若存在另一配置在相同或更高通过率下成本更低，则称前者处于**帕累托劣势（Pareto-Dominated）**。
- **DL4C（Deep Learning for Code Workshop）与交互感知基准（Interaction-Aware Benchmarks）**：ICML 2026 第五届代码深度学习研讨会围绕“以人为中心的编码智能体”提出的评测议程，主张跳出单一 `pass@k` 正确率范式，建立涵盖交互质量、人工监督开销与结果可验证性的多维评测体系。

---

## 4. 关键贡献

1. **揭示 40× 成本悬殊与 0–8 pp 窄幅精度差的剧烈不对称**：在 300 次受控试验中，仅切换开源执行框架就会令单题解决 Token 成本飙升至 **40×**（Qwen 40.8×、MiniMax 41.9×），而同模型跨框架的配对通过率差距仅 **0–8 pp**（除最大单对差距外，95% 配对自助法置信区间均覆盖零）。
2. **确立跨模型复现的框架级失败指纹（Failure-Mode Fingerprints）**：发现三套框架呈现截然不同且独立于底座模型的失败分布——Goose 为 `REASON` 主导（零 `VERIFY`）、OpenHands-SDK 为 `VERIFY` + `MAX_TURNS`、OpenCode 为 `TIME` + 空转（零 `VERIFY`）——证明失败模式是支架的固有属性而非模型属性。
3. **提出连接空转行为与人本开销的机制代理**：测得 OpenCode 的平均无动作轮次为 Goose 的 **10×**（2.00–2.16 vs. 0.20–0.30），揭示上下文累加如何将少量空转放大为 40× Token 鸿沟，并将无动作轮次重新定义为人类开发者必须支付的“等待税”与“监督税”。
4. **倡议“框架–模型对（Harness–Model Pair）”评测标准并开放复现资产**：主张公开排行榜放弃单一模型名排序，转而以框架–模型对为比较单位，强制并列报告单题 Token 成本、平均无动作轮次与 6 类失败向量，并同步发布匿名化配置、原始 Harbor 日志与分析脚本。

---

## 5. 实验结果与深度分析

### 5.1 通过率对比（原论文 Table 2）

下表汇总全部 6 组 `(框架, 模型)` 配置在 $n = 50$ 任务集上的通过率及 95% 配对任务自助法置信区间（$B = 10{,}000$）：

| 执行框架（Harness） | Qwen 3.6 Plus 通过率 `[95% CI]` | MiniMax M2.5 通过率 `[95% CI]` | 跨模型差（Qwen − MiniMax） |
| :--- | :---: | :---: | :---: |
| **Goose** | `48.0% [34.0, 62.0]` | `38.0% [24.0, 52.0]` | `+10.0 pp` |
| **OpenCode** | `50.0% [36.0, 64.0]` | `46.0% [32.0, 60.0]` | `+4.0 pp` |
| **OpenHands-SDK** | `50.0% [36.0, 64.0]` | `46.0% [32.0, 60.0]` | `+4.0 pp` |
| **同模型跨框架极差** | **2.0 pp** | **8.0 pp** | — |

配对差值与置信区间显示：

- **最大跨框架差值**：MiniMax M2.5 上 Goose 对比 OpenCode 为 **$-8.0\text{ pp}$**，95% 配对自助法 CI 为 `[-18.0, 0.0]`（上界恰好落在 0）；
- **Qwen 3.6 Plus 上跨框架差值**：Goose 对比 OpenCode 仅为 **$-2.0\text{ pp}$**，95% CI 为 `[-12.0, +8.0]`；
- **OpenCode vs. OpenHands-SDK**：在两款模型上差值均为 **$0.0\text{ pp}$**（50.0% vs. 50.0%、46.0% vs. 46.0%）。

由此可见，在 $n = 50$ 规模下，**框架选择带来的通过率极差（2–8 pp）与更换模型带来的通过率极差（4–10 pp）处于同一量级**，且绝大多数配对通过率差异在统计上无法与零区分。

### 5.2 单题解决 Token 成本与轮次解耦（原论文 Table 3）

与平缓的通过率形成鲜明对比，效率维度出现了跨两个数量级的断崖分化，且排序在两款模型上完全一致：**Goose $\ll$ OpenHands-SDK $<$ OpenCode**。

| 执行框架（Harness） | 模型（Model） | 单题解决 Token（Tok/Solve） | 95% 配对自助法 CI | 相对 Goose 倍数（×Goose） | 平均轮次（Avg. Turns） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Goose** | Qwen 3.6 Plus | **28,142** | `[21K, 40K]` | `1.0×` | 17.96 |
| **Goose** | MiniMax M2.5 | **36,950** | `[25K, 61K]` | `1.0×` | 25.25 |
| **OpenHands-SDK** | Qwen 3.6 Plus | 841,201 | `[610K, 1.21M]` | `29.9×` | 25.95 |
| **OpenHands-SDK** | MiniMax M2.5 | 843,286 | `[537K, 1.35M]` | `22.8×` | 24.19 |
| **OpenCode** | Qwen 3.6 Plus | 1,147,740 | `[733K, 1.84M]` | **`40.8×`** | 21.71 |
| **OpenCode** | MiniMax M2.5 | 1,546,977 | `[1.01M, 2.50M]` | **`41.9×`** | 27.46 |

关键机制检验如下：

1. **自助法统计稳健性**：Goose 的 95% CI 上界（`40K–61K`）远低于 OpenHands-SDK 与 OpenCode 的 95% CI 下界（`537K–1.01M`），置信区间完全不重叠，表明数量级成本差距对抽样波动高度稳健。
2. **并非由多跑轮次引起**：OpenCode 的平均轮次为 **21.71–27.46 轮**，仅比 Goose（**17.96–25.25 轮**）多约 **1.2×**，且远低于 Goose 的 40 轮上限。
3. **OpenCode 无轮次上限的敏感性核查**：为排查 40× 差距是否源于 OpenCode 缺乏 40 轮硬截断而产生极长轨迹，作者检查了记录轮次的全部试验——Qwen 有 **88%（42/48）**、MiniMax 有 **71%（34/48）**的 OpenCode 运行本身未超过 40 轮，观测最大轮次也仅 **67–69 轮**。即便强制补加 40 轮上限，也仅截断 12%–29% 多已陷入失败尾部的运行。因此，40× 鸿沟的本质原因在于**单轮 Token 体积（per-turn token volume）**——即单轮上下文增长速度、工具调用序列化冗余以及框架级 Token 记账结构。

### 5.3 通过率–成本帕累托前沿（论文中图 1）

![[assets/vats-2026-scaffold-effect/论文中图1_通过率与单题Token成本帕累托前沿.png]]
*图注：论文中图 1。帕累托散点图：纵轴为通过率（%），横轴为单题解决摊销 Token 数（对数坐标）。虚线连接左上角 Goose（Qwen，48.0% @ 28.1K）与右上角 OpenHands-SDK（Qwen，50.0% @ 841.2K）构成效率前沿；Goose 在两个模型上均占据低成本前沿，而 OpenCode 在两个模型上均处于严格帕累托劣势。*

图 1 直观呈现了单维度榜单的误导性：

- 纵轴全部 6 个数据点挤在 **38%–50%** 的狭小带内，横轴对数成本却横跨 $2.8 \times 10^4$ 至 $1.55 \times 10^6$ 两个数量级。
- **Goose** 稳居帕累托前沿，不存在任何配置能以更少 Token 换取持平或更高通过率；在 Qwen 上，OpenHands-SDK 虽然将通过率从 48.0% 推高至 50.0%（+2 pp，且在统计噪声内），却付出了近 **30×** 的 Token 成本。
- **OpenCode** 在两款模型上均被**双重帕累托支配**：与 OpenHands-SDK 相比，通过率完全相等（50.0% / 46.0%），Token 消耗却高出 36%–83%；与 Goose 相比，成本高出 40.8×–41.9× 而通过率优势微弱且不具统计显著性。

### 5.4 无动作轮次与“等待/监督税”（论文中图 2）

![[assets/vats-2026-scaffold-effect/论文中图2_跨框架与模型的平均无动作轮数对比.png]]
*图注：论文中图 2。每项任务的平均无动作轮次（`avg_no_action_turns`）。无论运行 Qwen 还是 MiniMax，OpenCode（2.00 / 2.16）的无动作轮次均达到 Goose（0.20 / 0.30）的约 10 倍，OpenHands-SDK（0.72 / 0.66）居中。*

图 2 给出了连接交互行为与 40× 成本鸿沟的直接机制线索：

- **10× 空转倍数跨模型复现**：Goose 仅为 **0.20（Qwen）/ 0.30（MiniMax）** 次/题，OpenHands-SDK 为 **0.72 / 0.66** 次/题，而 OpenCode 高达 **2.00 / 2.16** 次/题。
- **上下文复利放大**：由于消息历史随轮次不断叠加，出现在平均第 **$\sim 10$ 轮**和第 **$\sim 20$ 轮**位置上的每次无动作轮次都必须携带完整上下文窗口重新输入模型，单次空转即白白消耗数千 Token。
- **对人类开发者的三重现实代价（Section 5.1）**：
  1. **美元 API 成本**：同一模型与同一任务下约 40× Token 差距直接意味着约 **40× 的 API 账单差距**，远超当前主流顶尖模型之间仅 **1–2×** 的单位定价差；
  2. **墙钟等待税（Wait Tax）**：无动作轮次并非静默执行，每一次都是一次完整的 API 网络往返等待，每题约 2 次空转直接拖慢交互体验；
  3. **监督审阅负担（Oversight Burden）**：人工监督者必须通读或扫视这些无动作输出以确认智能体未引入破坏性改动——正如论文指出的，“反复重读同一个文件三次对模型而言很廉价，但对人类审阅者而言极其昂贵”。

### 5.5 跨模型稳定复现的失败指纹（原论文 Table 4）

按附录 A 异常优先决策树统计的 6 组试验结果分布如下表所示（每组 $n = 50$；列缩写：`Sv` = `SOLVED`，`Rs` = `REASON`，`Vf` = `VERIFY`，`Tm` = `TIME`，`MT` = `MAX_TURNS`，`Hg` = `HANG`，`Er` = `ERROR`）：

| 执行框架（Harness） | 模型（Model） | `Sv` | `Rs`（REASON） | `Vf`（VERIFY） | `Tm`（TIME） | `MT`（MAX_TURNS） | `Hg`（HANG） | `Er`（ERROR） | 主导失败指纹 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Goose** | Qwen 3.6 Plus | 23 | **20** | 0 | 3 | 1 | 2 | 1 | `REASON` 主导（零 `VERIFY`） |
| **Goose** | MiniMax M2.5 | 17 | **15** | 0 | 7 | 8 | 2 | 1 | `REASON` 主导（零 `VERIFY`） |
| **OpenCode** | Qwen 3.6 Plus | 25 | 15 | 0 | **5** | 0 | **4** | 1 | `TIME` + 空转（零 `VERIFY`、零 `MT`） |
| **OpenCode** | MiniMax M2.5 | 22 | 16 | 0 | **10** | 0 | 1 | 1 | `TIME` + 空转（零 `VERIFY`、零 `MT`） |
| **OpenHands-SDK** | Qwen 3.6 Plus | 25 | 3 | **6** | 5 | **6** | 4 | 1 | `VERIFY` + `MAX_TURNS` |
| **OpenHands-SDK** | MiniMax M2.5 | 21 | 1 | **8** | 6 | **6** | 7 | 1 | `VERIFY` + `MAX_TURNS` |

> [!note] 原文统计口径细节说明
> 1. **OpenHands-SDK 的 `hit_turn_budget_count` 与 `MAX_TURNS` 差值**：论文正文明确说明，OpenHands-SDK 触及 40 轮上限的实际次数为 **8（Qwen）/ 9（MiniMax）**，高于上表 `MAX_TURNS` 列的 **6 / 6**，原因是部分同时触碰轮次上限并抛出了异常的试验被附录 A 的异常优先规则优先分流进了 `HANG`。
> 2. **Table 2 通过率与 Table 4 `Sv` 列计数核对**：原文 Table 2 的通过率（48%/38%/50%/46%/50%/46%，对应 24/19/25/23/25/23 题）与 Table 4 `Sv` 列（23/17/25/22/25/21 题）在 4 个单元格存在 1–2 题的差值；按附录 A 决策树顺序，第 1 步先于第 2 步（`solved=true`）判定 `exception_type`，亦或源于预印本不同聚合口径，此处忠实保留原论文两表原始数值并标明待核对。

三类失败指纹对应三种截然不同的**人类监督纪律（Oversight Discipline）**：

- **Goose——诚实早停型**：`REASON` 占失败主体（20 / 15 例）且 `VERIFY` 恒为 **0**，配合最低的无动作轮次（0.20 / 0.30），说明其决策果断——卡住时干脆停下来告知“无法解决”，而不强行提交看似合理实则错误的补丁。
- **OpenHands-SDK——执着收口型**：唯一大量产生 `VERIFY` 失败（6 / 8 例）且高频触及 `MAX_TURNS`（6 / 6 例，实际触限 8 / 9 次）的框架。其子智能体与显式验证机制促使其坚持交付方案，但也带来更高比例的“宣告通过实则单测失败”假阳性，要求人类审阅者更严格地核验产出。
- **OpenCode——高耗保守型**：`VERIFY` 同样恒为 **0**，正面完成宣告较可信；但由于缺乏轮次上限控制且频繁空转，原本会在其他框架中表现为 `MAX_TURNS` 的轨迹在此转化为高频 `TIME` 超时（5 / 10 例）与 `HANG`（4 / 1 例），让用户以高昂的时间与 Token 换取结果可信度。

### 5.6 分任务类别通过率（原论文 Table 5）

将两款模型合并池化后（每框架在每类任务上的试验数为 $n = 2 \times |\text{cat}|$），分领域通过率如下：

| 任务类别（Cat.） | 题数（#Tasks） | Goose | OpenCode | OpenHands-SDK | 跨框架观察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BUG** | 8 | 62% | **75%** | 62% | OpenCode 略占优 |
| **BUILD** | 6 | **50%** | **50%** | 42% | 接近持平 |
| **DATA** | 7 | 57% | **71%** | 64% | OpenCode 略占优 |
| **IMPL** | 8 | 38% | 38% | **69%** | **最显著分化：OpenHands-SDK 领先 +31 pp** |
| **ML** | 8 | **56%** | **56%** | 44% | Goose 与 OpenCode 略高 |
| **PUZZLE** | 5 | 30% | 30% | **40%** | OpenHands-SDK 略高 |
| **SEC** | 6 | 8% | **17%** | **17%** | 三框架普遍吃力 |
| **SYS** | 2 | 0% | 0% | 0% | 全部失败 |

分析指出：除从零实现类任务 **`IMPL`** 上 OpenHands-SDK（69%）大幅领先 Goose 与 OpenCode（均 38%）外，其余多数类别中三套框架的排位并不稳定；而安全取证（`SEC`，8–17%）与系统服务配置（`SYS`，0%）对全部组合构成共性瓶颈。这一现象同样警示：在子类别题量有限时，切勿过度解读分领域子榜单的局部名次波动。

### 5.7 框架选择 vs. 模型升级的综合效应对比（原论文 Table 6）

将“固定模型切换框架”与“固定框架升级模型”两类干预并置比较，呈现出强烈的**成本–行为不对称性**：

| 评估维度（Variable） | 切换执行框架（Harness） | 升级底层模型（Model upgrade） | 核心结论 |
| :--- | :---: | :---: | :--- |
| **配对通过率变化（Pass rate）** | `0–8 pp` | `4–10 pp` | 量级相当，且在 $n = 50$ 下大多落在自助法噪声内 |
| **单题解决 Token 成本（Tokens/solved task）** | **`40×`** | `1.0–1.3×` | 成本完全由框架主导，模型切换几乎不改变量级 |
| **失败模式分布（Failure profile）** | **指纹化分化（fingerprint）** | **保持一致（consistent）** | 失败归因由框架结构锁定，跨模型高度迁移 |
| **平均无动作轮次（No-action turns）** | **`10×`** | `<1.1×` | 空转等待与监督税由框架循环策略决定 |

基于此，论文提出面向下一代编码智能体排行榜的明确报告规范（Section 5.3）：以**框架–模型对（harness–model pair）**作为一等评测单元，并在通过率之外强制并列报告三项核心指标——**单题解决 Token 成本**、**平均无动作轮次**与**6 类失败分布向量**，同时公开完整框架配置与延迟数据。

---

## 6. 局限与边界

1. **样本规模与通过率检验力约束**：主评测集为 $n = 50$ 题（单题权重 2 pp），因此多数配对通过率差值落在 95% 自助法噪声带内，作者将其定位为描述性证据而非统计确证结论；相对地，40× 成本鸿沟的置信区间上下界完全隔离，结论高度稳健。
2. **Token 记账口径不对称**：通过 Harbor 标准接口采集数据时，Goose 仅暴露账单总计字段而不提供输入（prompt）/输出（completion）/缓存（cached）拆分，因此无法在三套框架间做分方向 Token 结构归因，也无法定量拆解真实前缀缓存（Prefix Caching）命中率对实际账单折扣的贡献；但基于计费总量的 40× 倍数关系依然成立。
3. **轮次预算控制面与“轮次”定义不对称**：Goose 与 OpenHands-SDK 显式设置了 40 轮上限，OpenCode 因 Harbor 未暴露轮次参数而仅受 900s 超时约束；尽管敏感性检验排除了长尾轨迹主导 40× 成本的可能，但“Turn”本身属于各框架自定义概念，单轮内部实际触发的 LLM API 调用次数（如子智能体调用或内部重试）在框架间并不等价。
4. **被测系统覆盖范围有限（3 框架 × 2 模型）**：结论源自三款开源命令行/编码框架与两款 MoE 模型在 Terminal-Bench Pro 上的实证，不能未经验证地直接推广至所有支架架构、纯仓库补丁类基准或商业闭源编码智能体产品。
5. **第三方网关与默认采样漂移风险**：所有请求经 OpenRouter 路由并沿用上游默认采样超参及路由策略，供应商随时间升级权重或调整路由可能导致精确数值漂移；严格复现需锁定公开运行元数据中记录的路由与采样配置。

---

## 7. 核心相关文献与学术脉络

1. **Merrill et al. (2026), *Terminal-Bench* (`arXiv:2601.11868`) & Wang et al. (2025a) / Alibaba (2026), *Terminal-Bench Pro* (`arXiv:2512.24873`)**：建立了贴近真实开发环境的命令行与系统工程评测基准（覆盖编译、环境搭建、调试、安全等 8 类原型）。Terminal-Bench 2.0 首次报告同一模型在不同框架下产生 65× 输入 Token 差（256.9M vs. 3.9M）的现象；本文正是承接这一观测，通过固定模型、任务集与四技能提示词协议，将其从零星现象推进为可复现的受控支架效应研究。
2. **Jimenez et al. (2024), *SWE-bench* (ICLR 2024) & Wang et al. (2024), *A Survey on Large Language Model Based Autonomous Agents* (FCS 2024)**：SWE-bench 及其后续工作虽已注意到支架选择会影响榜单成绩，却始终将其当作需要屏蔽的干扰混杂因子（confound）；Wang et al. (2024) 则从概念层面主张“智能体是系统而非单纯模型”，但缺少固定模型与任务集下的定量效率测量。本文首次把外层支架提升为显式研究变量，在统一沙箱中对成本、失败指纹与人工监督税做出定量刻画。
3. **Wang et al. (2025b), *The OpenHands Software Agent SDK* (`arXiv:2511.03690`) & Hsieh et al. (2024), *RULER* (`arXiv:2404.06654`)**：前者提出了可组合的微智能体生产级编码 SDK（也是本文三套对比支架之一），后者则在长上下文语言模型评测中率先系统审视 Token 效率与有效上下文容量。本文将“效率感知评估”从静态长文本基准拓展至多轮交互式编码智能体，并与 DL4C 2026“交互感知基准（Interaction-Aware Benchmarks）”议程合流，推动评测范式从“单点通过率榜单”转向“成本–延迟–监督三维人本评测”。

---

## 8. 关联笔记

- **专题归属**：[[神经网络与物理场算子]]
- **组件解耦 / 从整机支架到单维因果消融**：[[An Empirical Study of Harness Design for Coding Agents|编码智能体 Harness 设计实证消融研究]] —— 本文从整机视角证明框架选择可引发 40× 成本差异与稳定失败指纹；该实证消融研究进一步打开黑箱，在固定执行基底上将支架拆解为规划、动作空间与分层上下文管理三大正交维度，定位各自收益随模型规模与窗口预算的相变规律。
- **架构对照 / 跨系统源码级剖析**：[[Harness Engineering Anatomy Architecture and Evolution of Coding Agents|Harness 工程：11 个编码智能体系统源码解剖]] —— 从主流编码智能体（含 OpenCode、OpenHands 等）的真实源码解剖工具协议、上下文组装与停止策略差异，为本文观测到的单轮 Token 膨胀与三类失败指纹提供底层工程实现对照。
- **效率实践 / 面向效率的支架工程**：[[MiniMax Code Harness Engineering for Agent Efficiency|MiniMax Code：面向效率的 Harness 工程]] —— 围绕推理吞吐、上下文压缩与成本效率设计编码执行框架，直接回应本文揭示的“支架主导 40× Token 效率鸿沟”问题。
- **机制互补 / 前缀缓存下的真实账单经济学**：[[Context Has a Price Adding and Removing Context for LLM Coding Agents under Prefix Caching|前缀缓存下的上下文代价]] —— 补足本文因 Goose 缺乏分项 Token 拆分而未展开的前缀缓存计费维度，定量分析上下文增删与历史膨胀在 KV 前缀缓存机制下的真实成本权衡。
- **机制互补 / 循环轮次与缓存感知优化**：[[TurnCost Turns Not Observations Cache-Aware Loop Engineering for Coding Agents|TurnCost：缓存感知循环工程]] —— 剖析多轮交互循环中轮次开销与缓存复用的耦合机理，与本文“无动作轮次在累积上下文上触发复利式 Token 与等待税”的发现形成深度呼应。
