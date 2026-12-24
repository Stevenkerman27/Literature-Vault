---
title: "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models"
authors:
  - Qizheng Zhang
  - Changran Hu
  - Shubhangi Upasani
  - Boyuan Ma
  - Fenglu Hong
  - Vamsidhar Kamanuru
  - Jay Rainton
  - Chen Wu
  - Mengmeng Ji
  - Hanchen Li
  - Urmish Thakker
  - James Zou
  - Kunle Olukotun
year: 2025
venue: "ICLR 2026"
arxiv: "2510.04618"
url: "https://arxiv.org/abs/2510.04618"
source: "D:/3D/Projects/Papers/03-神经网络/Zhang2025_AgenticContextEngineering_ACE.pdf"
status: read
tags:
  - paper
  - agent-harness
  - context-engineering
  - self-improving
  - playbook
  - llm-agent
  - test-time-adaptation
  - memory
  - kv-cache
---

> [!abstract] 原文摘要翻译
> 大语言模型（LLM）应用（如智能体与特定领域推理）日益依赖上下文自适应（Context Adaptation）——即通过向输入中注入指令、策略或证据来改进模型行为，而非更新模型权重。现有方法虽提升了可用性，但常受困于两类失效模式：**简洁偏置（Brevity Bias）**（为了精炼摘要而丢弃领域洞见）以及**上下文坍缩（Context Collapse）**（迭代式整体重写使细节随时间不断流失）。为此，本文提出 **ACE（Agentic Context Engineering，智能体上下文工程）** 框架，将上下文视作一份持续演化的战术手册（Evolving Playbook），通过**生成（Generation）—反思（Reflection）—编纂（Curation）**的模块化流程不断积累、提炼与组织策略。ACE 借助结构化的增量更新防止上下文坍缩，在保留详尽领域知识的同时随长上下文模型平滑扩展。在智能体基准与特定领域基准上，ACE 同时支持离线优化（如系统提示词）与在线优化（如智能体记忆），持续大幅领先强基线：智能体任务平均提升 **+10.6%**，金融推理任务平均提升 **+8.6%**，同时显著降低自适应延迟与采样轮次（Rollout）成本。尤为值得注意的是，ACE 无需人工标注监督，仅凭自然执行反馈即可实现有效自进化。在 AppWorld 排行榜上，尽管仅采用更小的开源模型，ACE 在总平均分上追平排名第一的生产级智能体，并在更难的 `test-challenge` 切分上实现反超。这些结果表明，详尽且持续演化的上下文能够以极低开销构建可扩展、高效率、可自我改进的 LLM 系统。

# 一句话定位

**通过将上下文解耦为 Generator–Reflector–Curator 三角色流水线、带唯一 ID 与效用计数的结构化条目 Playbook 以及非 LLM 确定性增量 Delta 合并与 Grow-and-Refine 去重剪枝，ACE 根除了整体重写引发的简洁偏置与上下文坍缩，在智能体（AppWorld）与金融推理（FiNER/Formula）上分别平均提升 +10.6% 与 +8.6%，并将自适应延迟降低 86.9%、Rollout 减少 75.1%。** **硬前提与边界：该方法依赖可靠的外部执行反馈或标注信号（纯标注且无标签时在线 FiNER 会因误反思退化 -3.4%），主要适用于富含细粒度规则与多轮工具交互的领域，且评测期长上下文（原始输入 +117.4%）的经济性高度依赖稳定前缀 KV 缓存复用（实测命中率 91.8% 时计费输入成本降 82.6%）。**

## 1. 问题与动机

现代 LLM 应用（如多轮交互智能体与复合 AI 系统）越来越依赖**上下文自适应（Context Adaptation）**而非参数微调来提升后训练阶段的表现。相比修改模型权重，通过系统提示词、外部经验记忆与事实证据来塑造模型输入具有三大天然优势：**人类可解释与可审计**、**运行时快速注入新知识**，以及**可在复合系统的多模型/多模块间直接共享**。与此同时，长上下文模型（Long-Context Language Models, LCLM）与键值缓存（Key-Value Cache, KV Cache）复用等推理系统技术的成熟，大幅压低了长上下文的实际部署门槛。

然而，以自然语言反馈驱动的现有上下文优化与自适应记忆方法（如 Reflexion、TextGrad、GEPA、Dynamic Cheatsheet）在面对复杂智能体与知识密集型任务时，普遍暴露出两类根本性失效模式：

1. **简洁偏置（Brevity Bias）**：许多提示词优化器默认将“简短、高度抽象的通用指令”视作更优解（例如 GEPA 将简洁性作为设计亮点）。Gao et al. (2025) 在单元测试生成提示优化中记录了这一退化现象：迭代优化反复收敛到几乎雷同的空泛指令（如 *"Create unit tests to ensure methods behave as expected"*），抹杀了领域特有的启发式规则、工具调用规范与典型失效陷阱，不仅收窄了搜索空间，还会把种子提示词中的固有缺陷在迭代中持续遗传。
2. **上下文坍缩（Context Collapse）**：当方法要求 LLM 在每一步对累积上下文执行**端到端整体重写（Monolithic Rewriting）**时，随着上下文不断变长，模型会倾向于将其骤然压缩为极短、信息贫乏的摘要，导致先前辛辛苦苦积累的知识在单步内几乎全部蒸发。

作者在 AppWorld 智能体基准上对 Dynamic Cheatsheet 进行案例追踪，直观揭示了上下文坍缩的破坏力（见图 2）：无上下文基线的任务目标完成率为 **63.7%**；经 60 步自适应后，上下文增长至 **18,282 Tokens**，准确率提升至 **66.7%**；然而紧接着在第 61 步的一次整体重写中，上下文长度断崖式暴跌至仅 **122 Tokens**，准确率随之跌至 **57.1%**——反而比完全不做自适应的基线还低 6.6 个百分点。这种坍缩并非某个框架的实现漏洞，而是由 LLM 端到端全量改写长文本所固有的结构性风险。

![[assets/zhang-2025-ace/论文中图2_上下文坍缩现象.png]]
*论文中图 2（Figure 2）：AppWorld 基准上的上下文坍缩（Context Collapse）实证。第 60 步累积至 18,282 Tokens（准确率 66.7%）的上下文，在第 61 步整体重写后骤缩为 122 Tokens（准确率 57.1%），劣于无上下文基线（63.7%）。*

基于上述诊断，论文提出了一个核心认知反转：**人类受益于高度凝练的抽象摘要，而现代长上下文 LLM 恰恰在详尽、包容、结构化的上下文中表现更强，并能在推理时自主甄别与当前查询相关的证据**。因此，上下文不应被压缩成干瘪的短摘要，而应演进为一份详尽、持续增长且条目清晰的专业**战术手册（Playbook）**。

---

## 2. 核心方法：ACE 智能体上下文工程框架

为同时解决简洁偏置与上下文坍缩，并兼顾离线提示优化与在线测试时记忆演化，论文提出 **ACE（Agentic Context Engineering）** 框架。其核心包含三大创新：**三角色智能体解耦分工**、**结构化条目化的增量 Delta 更新**，以及**成长-精炼（Grow-and-Refine）防坍缩维护机制**。

### 2.1 三角色智能体架构与分工

受 Dynamic Cheatsheet 的智能体式记忆设计启发，ACE 进一步避免让单个模型身兼数职所带来的认知过载，将上下文演化拆解为三个职责正交的 LLM 角色，辅以一个轻量级非 LLM 确定性合并引擎（见图 4）：

![[assets/zhang-2025-ace/论文中图4_ACE三角色架构与增量更新流程.png]]
*论文中图 4（Figure 4）：ACE 整体框架。Query 与 Context Playbook 输入 Generator 产出轨迹；Reflector 对轨迹执行多轮迭代反思并提炼洞见；Curator 仅生成紧凑的 Delta Context Items，经确定性逻辑增量写回 Playbook。*

1. **生成器（Generator）**：接收当前任务查询（Query）与完整的上下文战术手册（Context Playbook），执行多轮推理、代码编写或工具调用，生成完整的**推理/交互轨迹（Trajectory）**与最终答案。尤为关键的是，Generator 在输出中显式标注本次解答所引用且认为相关的条目编号（`bullet_ids`，例如金融任务中的 `["calc-00001", "fin-00002"]`），为下游细粒度归因提供锚点。
2. **反思器（Reflector）**：ACE 相比 Dynamic Cheatsheet 独立拆分出的关键角色，专门将**轨迹评估与洞见提炼**从**上下文编纂**中解耦出来。Reflector 审查 Generator 的推理轨迹、环境执行反馈（如 Python 解释器异常、API 返回数据结构与预期不符、单元测试报告）以及可用时的真实标签/参考代码，输出结构化 JSON 诊断结果，包含：
   - `reasoning`（详细推演与核对过程）
   - `error_identification`（精确界定出错步骤）
   - `root_cause_analysis`（深层根因，如选错权威数据源、分页循环固定上限截断、时间字符串误比对、认证缺失等）
   - `correct_approach`（应采取的分步正确做法）
   - `key_insight`（高度可操作的策略、计算公式、API Schema 澄清或硬性规则）
   - `bullet_tags`（对 Generator 所用到的每条已有 Playbook 条目给出 `helpful`、`harmful` 或 `neutral` 效用标签）
   
   Reflector 支持**多轮迭代精炼（Iterative Refinement）**（默认最多 5 轮），在交付给 Curator 之前反复推敲，使洞见更具体、可执行。
3. **编纂器（Curator）**：接收当前 Playbook、统计信息与 Token 预算、当前任务上下文及 Reflector 产出的反思洞见。其提示词严格约束：**禁止重新生成整份 Playbook，只能找出当前手册中缺失的、非冗余的新增洞见**，并以纯 JSON 输出紧凑的增量操作列表（Delta Context Items），例如：
   ```json
   {
     "reasoning": "...",
     "operations": [
       {
         "type": "ADD",
         "section": "strategies_and_hard_rules",
         "content": "Always resolve identities from the correct source app..."
       }
     ]
   }
   ```
   若无新增有效信息，则直接返回空的 `operations` 列表。Curator 无需自行编造条目编号，系统会自动分配全局唯一 ID。
4. **轻量级非 LLM 确定性合并引擎**：由确定性代码而非 LLM 将 Curator 输出的 Delta 条目与 Reflector 的 `bullet_tags` 计数器更新直接写回 Playbook。由于每条更新彼此独立且高度局部化，多个样本产生的 Delta 可**并行合并**，天然支持大规模批处理（Batched Adaptation）以及离线场景下的**多轮次（Multi-Epoch，默认最多 5 个 Epoch）**重访强化。

### 2.2 结构化条目化 Playbook 与元数据追踪

ACE 摒弃了单体长文本提示词，而是将上下文组织为按主题分节的**结构化条目集合（Structured, Itemized Bullets）**（例如 AppWorld 中的 `STRATEGIES AND HARD RULES`、`USEFUL CODE SNIPPETS AND TEMPLATES`、`TROUBLESHOOTING AND PITFALLS`、`apis_to_use_for_specific_information`、`verification_checklist`，以及金融任务中的 `formulas_and_calculations` 等；见图 3）。

![[assets/zhang-2025-ace/论文中图3_ACE生成的Playbook上下文示例.png]]
*论文中图 3（Figure 3）：ACE 在 AppWorld 基准上生成的 Playbook 局部示例，包含结构化分区、唯一条目 ID、领域硬性规则、即用型 Python 代码模板以及系统化排错指南。*

每条知识条目（Bullet）包含两类信息：
- **元数据（Metadata）**：全局唯一标识符（如 `[shr-00009]`、`[code-00013]`、`[ts-00003]`、`[ctx-00263]`）以及记录历史反馈效用的双计数器 `helpful=<int> harmful=<int>`（典型序列化格式如 `[ctx-00263] helpful=1 harmful=0 :: <content>`）。
- **知识内容（Content）**：最小粒度的可复用经验单元——一段领域硬规则、经过验证的代码片段、API 返回 Schema 澄清、金融计算公式或高频踩坑清单。

这种条目化表示赋予系统三大结构性质：**局部化编辑（Localization）**（仅修改相关条目而不扰动既有知识）、**细粒度检索与聚焦（Fine-grained Retrieval）**（Generator 可直接按需锁定相关条目），以及**增量式演化（Incremental Adaptation）**（高效支持合并、去重与剪枝）。

### 2.3 增量 Delta 更新与 Grow-and-Refine 防坍缩机制

为简明刻画第 3.1–3.2 节的演化过程，下方以概念形式化示意（由论文算法流程提炼，非原论文显式编号公式）总结 Playbook 状态与增量更新算子。记第 $t$ 步的 Playbook 为条目集合 $\mathcal{P}_t$，每条条目 $b_i = (\mathrm{id}_i, s_i, c_i, h_i^+, h_i^-)$ 分别对应唯一 ID、所属分区、文本内容及“有帮助/有害”计数；面对样本 $q_t$ 与反馈信号 $f_t$，三角色协同与成长-精炼过程可写为：

$$
\tau_t = \mathrm{Gen}(q_t, \mathcal{P}_t), \qquad (\mathcal{I}_t, \mathcal{T}_t) = \mathrm{Ref}^{(K)}(q_t, \tau_t, f_t, \mathcal{P}_t), \qquad \Delta_t = \mathrm{Cur}(\mathcal{P}_t, \mathcal{I}_t),
$$

$$
\mathcal{P}_{t+1} = \mathrm{Refine}\!\Big(\mathrm{Grow}(\mathcal{P}_t, \Delta_t, \mathcal{T}_t);\; \theta_{\text{dedup}}, L_{\max}\Big).
$$

**通俗解释：** 该式为论文第 3.1–3.2 节机制的概念化总结。输入为当前查询 $q_t$、环境/标注反馈 $f_t$ 与现有战术手册 $\mathcal{P}_t$：生成器 $\mathrm{Gen}$ 产出轨迹 $\tau_t$；反思器 $\mathrm{Ref}^{(K)}$ 经至多 $K$ 轮迭代精炼产出洞见 $\mathcal{I}_t$ 与已有条目的效用标签 $\mathcal{T}_t$；编纂器 $\mathrm{Cur}$ 仅输出增量条目集合 $\Delta_t$。随后，非 LLM 确定性引擎分两步更新手册：
1. **成长（$\mathrm{Grow}$）**：为 $\Delta_t$ 中的新洞见分配全新 ID 并直接追加（Append）到对应分区，同时依据 $\mathcal{T}_t$ 对已有条目就地递增 $h_i^+$（`helpful`）或 $h_i^-$（`harmful`）计数，完全规避 LLM 重写旧内容，从根源上杜绝上下文坍缩与简洁偏置。
2. **精炼（$\mathrm{Refine}$）**：利用语义嵌入向量（Semantic Embeddings）计算条目间余弦相似度，在阈值 $\theta_{\text{dedup}}$ 下合并或去除语义冗余条目，并结合元数据（如高频标记为 `harmful` 的条目）与最大长度阈值 $L_{\max}$ 剪枝过时或有害片段。精炼操作既可**主动式（Proactive）**在每次 Delta 后即时执行，也可**惰性式（Lazy）**仅在上下文长度超过 $L_{\max}$ 触发器时才运行，以在推理延迟与手册紧致度之间灵活折中。

此外，针对“长 Playbook 是否会导致评测期推理账单飙升”的工程疑虑，论文第 4.7 节指出：当 Playbook 作为稳定前缀被 KV 缓存复用（命中率 $r_{\text{hit}}$，缓存读价仅为未命中预填充单价的折扣系数 $\alpha_c \ll 1$）时，评测期实际计费输入成本与原始输入 Token 数 $N_{\text{in}}$ 之间存在缓存摊销关系（概念示意）：

$$
C_{\text{billed}} \propto N_{\text{in}} \cdot \big[(1 - r_{\text{hit}}) + \alpha_c\, r_{\text{hit}}\big].
$$

**通俗解释：** 变量 $N_{\text{in}}$ 为单次请求的原始输入 Token 数，$r_{\text{hit}} \in [0, 1]$ 为命中前缀缓存的比例，$\alpha_c$ 为缓存读取相对常规输入的计费系数（如 OpenAI Prompt Caching 中约 0.1）。在论文实测的 GPT-5.1 评测场景下，$r_{\text{hit}} = 91.8\%$，即便 Playbook 使原始输入 Token 增加逾一倍，绝大部分前缀直接从 KV 缓存读取而免去重复预填充计算，最终实际计费输入成本相对按原始长度计费大幅下降 **82.6%**。

### 2.4 离线与在线自适应统一工作流

ACE 用同一套架构同时覆盖两类部署形态：
- **离线自适应（Offline Adaptation，如系统提示词优化）**：在训练集上逐样本（默认 `batch_size = 1`）运行多轮 Epoch（默认最多 5 轮），每样本允许 Reflector 最多 5 轮精炼；既可使用训练集真实标准答案（Ground Truth, GT），也可在无标签条件下仅依赖环境执行反馈（如代码执行成功/报错、单元测试结果）构建 Playbook。离线演化结束后冻结 Playbook，在测试集上以 `pass@1` 一次性评测。
- **在线自适应（Online Adaptation，如测试时记忆演化）**：在统一乱序的测试集上顺序执行——面对第 $t$ 条测试样本，先用当前 Playbook $\mathcal{P}_t$ 生成预测并记录得分（杜绝未来信息泄露），随后立即利用该样本的执行轨迹与自然反馈（或在对照设置下利用延迟揭晓的 GT）触发 Reflector 与 Curator 生成 Delta 更新为 $\mathcal{P}_{t+1}$ 供后续测试样本使用。进一步地，还可结合**离线预热（Offline Warmup）**，先在训练集离线产出初始 Playbook，再进入测试集继续在线自演化。

---

## 3. 关键概念与机制补充

为便于阅读本笔记及对照原文，以下对文中涉及的核心概念与非基础英文缩写给出全称与解释：

- **ReAct（Reasoning and Acting）**：交错执行“思维链推理（Thought）—环境动作（Action）—环境观察（Observation）”的经典智能体范式（Yao et al., ICLR 2023），本文 AppWorld 全部方法均构建在官方 ReAct 实现之上。
- **ICL（In-Context Learning，上下文学习）**：在提示词中直接提供任务示例（少样本或尽可能填满窗口的多样本）以引导模型泛化，不更新参数。
- **MIPROv2（Multiprompt Instruction PRoposal Optimizer Version 2）**：DSPy 框架中经典的自动化提示词优化器（Opsahl-Ong et al., EMNLP 2024），通过贝叶斯优化联合搜索系统指令与少样本示例组合。
- **GEPA（Genetic-Pareto，遗传-帕累托反思式提示演化）**：基于执行轨迹自然语言反思与遗传帕累托前沿搜索的样本高效提示优化器（Agrawal et al., 2025），在部分任务上曾以更少采样超越 **GRPO（Group Relative Policy Optimization，组相对策略优化）** 等强化学习方法，但仍以优化整段提示词变体为主。
- **DC（Dynamic Cheatsheet，动态速查表）**：测试时自适应外部记忆方法（Suzgun et al., 2025），支持无标签自更新，分为全量累积重写模式 **DC-CU（Cumulative）** 与检索综合重写模式 **DC-RS（Retrieval-Synthesis）**；因其每步整体重写记忆，易在长程任务中发生上下文坍缩。
- **REPL（Read-Eval-Print Loop，读取-求值-输出循环）**：交互式代码执行环境。AppWorld 中智能体在持久化的 Python REPL 里分步编写代码、调用应用 API 并观察输出，变量状态跨步保留。
- **TGC 与 SGC（Task Goal Completion / Scenario Goal Completion）**：AppWorld 官方双评测指标。TGC 衡量所有测试任务中通过全部单元测试的单个任务比例；SGC 衡量同一用户场景（Scenario）下所有关联子任务**全部完成**的场景比例，要求更为严苛。
- **XBRL（eXtensible Business Reporting Language，可扩展商业报告语言）**：全球上市公司财报披露的标准化结构化标记语言，是金融基准 **FiNER（Financial Numeric Entity Recognition，金融数值实体识别，含 139 个细粒度实体标签）** 与 **Formula（金融公式数值推理）** 的共同数据底座。
- **KV Cache（Key-Value Cache，键值缓存）与 Prompt Caching**：Transformer 自回归推理时缓存历史前缀的注意力键（Key）与值（Value）张量；现代推理框架（如 Prompt Cache、CacheBlend、CacheGen、InfiniGen、Continuum）通过复用、压缩与卸载静态前缀的 KV Cache，使高频复用的长 Playbook 避免重复预填充开销。
- **AWM（Agent Workflow Memory）与 A-MEM（Agentic Memory）**：代表性智能体外部记忆工作。AWM 从过往轨迹归纳可复用工作流模板；A-MEM 借鉴卡片盒笔记法（Zettelkasten）为记忆条目标注结构化属性并自动建立跨条目链接。ACE 在此基础上将适用范围扩展到系统提示词与领域知识库，并系统解决了简洁偏置与上下文坍缩问题。

---

## 4. 关键贡献

1. **精准诊断上下文自适应的两大核心退化机制**：系统界定并实证揭示了阻碍现有提示优化与记忆演化框架扩展的**简洁偏置**与**上下文坍缩**，确立了“面向长上下文 LLM 构建详尽演化战术手册（Playbook）而非短摘要”的设计范式。
2. **提出解耦式三角色架构与增量防坍缩机制（ACE）**：通过 Generator–Reflector–Curator 分工、带唯一 ID 与 `helpful`/`harmful` 元数据的条目化 Playbook、非 LLM 确定性增量 Delta 合并以及 Grow-and-Refine 语义去重剪枝，彻底消除整体重写带来的知识抹除与方差。
3. **验证无监督自然反馈自进化与榜单级性能**：在智能体与金融领域基准分别取得 **+10.6%** 与 **+8.6%** 平均相对强基线的增益；在无真实标签条件下仅凭执行反馈仍可在 AppWorld 提升至 **+17.1%**（在线），以开源模型 DeepSeek-V3.1 追平基于 GPT-4.1 的榜首生产级智能体 IBM CUGA 并在 `test-challenge` 切分反超。
4. **兼顾极低自适应开销与生产级推理经济性**：得益于去除验证循环与全量重写，自适应延迟平均降低 **86.9%**，离线 Rollout 减少 **75.1%**、输入/输出 Token 分别节省 **80.8% / 83.6%**，在线 Token 美元成本直降 **83.6%**；同时实证在 KV 缓存复用（91.8% 命中率）下，评测期更长的 Playbook 计费输入成本可被摊销 **82.6%**。
5. **展示跨模型、跨领域普适性与可解释持续学习潜力**：零修改迁移至 GPT-OSS-120B、GPT-5.1、Llama-3.3-70B-Instruct 以及医学诊断（DDXPlus）、Text-to-SQL（BIRD-SQL）均稳定有效；且人类可读的条目化上下文天然支持合规导向的**选择性遗忘（Selective Unlearning）**与专家人工审计修正。

---

## 5. 实验设置与结果

### 5.1 基准数据集、模型与基线设置

- **测试基准**：
  - **多轮交互智能体**：**AppWorld**（涵盖邮箱、文件系统、Spotify、Venmo、通讯录、Supervisor 等多应用 API 与 Python REPL 执行环境），在 `Test-Normal` 与 `Test-Challenge` 切分上报告 TGC↑ 与 SGC↑。
  - **金融领域推理**：**FiNER**（XBRL 财报 139 类细粒度数值实体标注）与 **Formula**（XBRL 金融概念与公式数值计算），均报告精确匹配准确率（Acc↑）。
  - **跨领域扩展（StreamBench 离线非流式）**：**DDXPlus**（医学鉴别诊断，Acc↑）与 **BIRD-SQL**（数据库文本转 SQL，按 Simple / Moderate / Challenging 切分，采用 GPT-4o-mini 作为 LLM-as-a-Judge 评分）。ACE 与 GEPA 均使用 1,000 条随机训练样本，GEPA 另留出 372 条（DDXPlus）或 500 条（BIRD-SQL）独立验证集。
- **模型公平性控制**：主实验全部三个角色（Generator / Reflector / Curator）严格统一使用 **DeepSeek-V3.1-671B（非思考模式 / non-thinking mode）**，避免由更强模型充当反思者或编纂器向弱生成器“隐性知识蒸馏”，纯粹隔离上下文工程本身的效果。跨模型泛化实验进一步在 **GPT-OSS-120B**、**GPT-5.1** 与 **Llama-3.3-70B-Instruct** 上全角色同步替换，算法与提示零改动。
- **基线实现**：`Base LLM` 使用官方默认提示词（AppWorld 为官方 ReAct）；`ICL` 装入全部或填满窗口的训练示例；`MIPROv2` 与 `GEPA` 均采用官方 DSPy 实现并设 `auto="heavy"` 以发挥最强优化性能；`DC` 采用官方累积模式 `DC-CU`。ACE 默认 `batch_size = 1`，离线最多 5 个 Epoch，Reflector 最多 5 轮迭代精炼。

### 5.2 主基准实验结果

整体对比概览见图 1：ACE 在智能体（AppWorld）、领域知识（FiNER）与数值推理（Formula）三大核心任务上均显著领先 Base LLM、ICL、GEPA 与 Dynamic Cheatsheet。

![[assets/zhang-2025-ace/论文中图1_整体基准性能对比.png]]
*论文中图 1（Figure 1）：整体基准性能总览（DeepSeek-V3.1-671B）。ACE 在 AppWorld、FiNER 与 Formula 上均全面超越强基线（注：图中 Formula 展示在线有标签 ACE 的 76.5%，离线有标签 ACE 更进一步达到 85.5%）。*

#### 1) 智能体基准：AppWorld（Table 1 & Figure 5）

| 方法（DeepSeek-V3.1-671B） | 适应模式 | GT 标签 | Test-Normal TGC↑ | Test-Normal SGC↑ | Test-Challenge TGC↑ | Test-Challenge SGC↑ | Average↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ReAct（Base LLM） | 无 | — | 63.7 | 42.9 | 41.5 | 21.6 | 42.4 |
| ReAct + ICL | Offline | ✓ | 64.3 (+0.6) | 46.4 (+3.5) | 46.0 (+4.5) | 27.3 (+5.7) | 46.0 (+3.6) |
| ReAct + GEPA | Offline | ✓ | 64.9 (+1.2) | 44.6 (+1.7) | 46.0 (+4.5) | 30.2 (+8.6) | 46.4 (+4.0) |
| **ReAct + ACE** | Offline | ✓ | **76.2 (+12.5)** | **64.3 (+21.4)** | 57.3 (+15.8) | 39.6 (+18.0) | 59.4 (+17.0) |
| **ReAct + ACE** | Offline | ✗ | 75.0 (+11.3) | **64.3 (+21.4)** | 54.4 (+12.9) | 35.2 (+13.6) | 57.2 (+14.8) |
| ReAct + DC (CU) | Online | ✗ | 65.5 (+1.8) | 58.9 (+16.0) | 52.3 (+10.8) | 30.8 (+9.2) | 51.9 (+9.5) |
| **ReAct + ACE** | Online | ✗ | 69.6 (+5.9) | 53.6 (+10.7) | **66.0 (+24.5)** | **48.9 (+27.3)** | **59.5 (+17.1)** |
| *参考：IBM CUGA（GPT-4.1）*\* | *榜单榜首* | *—* | *73.2* | *62.5* | *57.6* | *48.2* | *60.3* |

*\*注：IBM CUGA 数据来自 2025 年 9 月 20 日 AppWorld 公开榜单（论文图 5），作为量级参照而非受控方法学基线，因其采用 GPT-4.1 与专属企业级智能体架构。*

- **核心观察**：离线设置下，ACE（均值 58.3%）大幅领先 ICL（+12.3%）与 GEPA（+11.9%）；在线设置下，ACE（59.5%）领先 DC-CU（+7.6%）；综合平均领先基线 **+10.6%**。尤为关键的是，即使在**完全无 GT 标签**的离线（57.2%）和在线（59.5%）设置下，ACE 凭借代码执行报错与环境反馈信号仍实现 +14.8% 至 +17.1% 的跃升；在线 ACE 在更难的 `Test-Challenge` 切分上反超 IBM CUGA **+8.4% TGC** 与 **+0.7% SGC**。

#### 2) 金融领域推理基准：FiNER & Formula（Table 2）

| 方法（DeepSeek-V3.1-671B） | 适应模式 | GT 标签 | FiNER (Acc↑) | Formula (Acc↑) | Average↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base LLM | 无 | — | 70.7 | 67.5 | 69.1 |
| ICL | Offline | ✓ | 72.3 (+1.6) | 67.0 (-0.5) | 69.6 (+0.5) |
| MIPROv2 | Offline | ✓ | 72.4 (+1.7) | 69.5 (+2.0) | 70.9 (+1.8) |
| GEPA | Offline | ✓ | 73.5 (+2.8) | 71.5 (+4.0) | 72.5 (+3.4) |
| **ACE** | Offline | ✓ | **78.3 (+7.6)** | **85.5 (+18.0)** | **81.9 (+12.8)** |
| **ACE** | Offline | ✗ | 71.1 (+0.4) | 83.0 (+15.5) | 77.1 (+8.0) |
| DC (CU) | Online | ✓ | 74.2 (+3.5) | 69.5 (+2.0) | 71.8 (+2.7) |
| DC (CU) | Online | ✗ | 68.3 (-2.4) | 62.5 (-5.0) | 65.4 (-3.7) |
| **ACE** | Online | ✓ | 76.7 (+6.0) | 76.5 (+9.0) | 76.6 (+7.5) |
| **ACE** | Online | ✗ | 67.3 (-3.4) | 78.5 (+11.0) | 72.9 (+3.8) |

- **核心观察**：有标签离线设置下，ACE（81.9%）相对 ICL、MIPROv2、GEPA 平均高出 **+10.9%**；在线设置下相对 DC 平均高出 **+6.2%**；综合平均领先 **+8.6%**。
- **关键边界信号（反馈质量依赖）**：在 FiNER 这种缺少外部执行校验信号的纯标注任务上，撤掉 GT 标签后，在线 ACE（67.3, -3.4）与在线 DC（68.3, -2.4）均因虚假/错误自反思污染上下文而低于基线；相反，在具备较强内在数学逻辑校验能力的 Formula 上，无标签 ACE 依然取得 **+15.5%**（离线）与 **+11.0%**（在线）的显著增益。

#### 3) 跨领域扩展与跨模型泛化（Appendix A.1–A.2, Tables 5–11）

- **跨领域迁移（DeepSeek-V3.1 离线自适应）**：
  - **医学推理（DDXPlus）**：Base LLM **75.2%** → GEPA 76.4% (+1.2) → **ACE 90.2% (+15.0)**。
  - **Text-to-SQL（BIRD-SQL）**：Base LLM **47.8%** → GEPA 52.2% (+4.4) → **ACE 52.9% (+5.1)**（ACE 在 Simple 子集达 53.5% / +7.1 优势显著，在 Moderate 50.7% 与 Challenging 56.6% 上均高于基线但略逊于 GEPA 的 51.9% / 57.2%）。
- **跨模型家族泛化（全角色同模替换，算法零修改）**：

| 骨干模型 | 基准与切分 | Base LLM | GEPA (Offline, GT✓) | DC (Online, GT✗) | ACE (Offline, GT✓) | ACE (Online, GT✗) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GPT-OSS-120B** | AppWorld (Avg) | 34.6 | 37.7 (+3.1) | 33.1 (-1.5) | 40.5 (+5.9) | **42.2 (+7.6)** |
| **GPT-OSS-120B** | Finance (Avg) | 69.1 | 69.7 (+0.6) | 60.9 (-8.2) | **81.2 (+12.1)** | 77.8 (+8.7) |
| **GPT-5.1** | AppWorld (Normal Avg) | 54.2 | 56.2 (+2.0) | 58.9 (+4.7) | 60.2 (+6.0) | **65.8 (+11.6)** |
| **GPT-5.1** | Finance (Avg) | 73.3 | 73.8 (+0.5) | 69.5 (-3.8) | **82.8 (+9.5)** | 77.1 (+3.8) |
| **Llama-3.3-70B-Instruct** | FiNER (Acc) | 62.5 | 59.41 (-3.09) | 59.0 (-3.5) | **64.9 (+2.4)** | 63.6 (+1.1) |

结果显示，在全部 4 个迥异规模与训练范式的模型家族上，ACE 均稳定实现正增益（在较弱的 Llama-3.3-70B 上 GEPA 与 DC 均出现负收益，唯有 ACE 在全部设定下保持正提升，尽管绝对增幅受限于模型自身反思能力而相对收敛）。

### 5.3 消融实验、Reflector 鲁棒性与超参数敏感性

#### 1) 核心组件消融（AppWorld, DeepSeek-V3.1, Table 3 & Table 18）

| 消融变体 | 适应模式 | GT 标签 | Test-Normal TGC↑ | Test-Normal SGC↑ | Test-Challenge TGC↑ | Test-Challenge SGC↑ | Average↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ReAct（基线） | 无 | — | 63.7 | 42.9 | 41.5 | 21.6 | 42.4 |
| ACE w/o Reflector & multi-epoch | Offline | ✓ | 70.8 (+7.1) | 55.4 (+12.5) | 55.9 (+14.4) | 38.1 (+17.5) | 55.1 (+12.7) |
| ACE w/o multi-epoch（+Reflector） | Offline | ✓ | 72.0 (+8.3) | 60.7 (+17.8) | 54.9 (+13.4) | 39.6 (+18.0) | 56.8 (+14.4) |
| **完整 ACE（+multi-epoch）** | Offline | ✓ | **76.2 (+12.5)** | **64.3 (+21.4)** | 57.3 (+15.8) | 39.6 (+18.0) | 59.4 (+17.0) |
| ACE（无离线预热） | Online | ✗ | 67.9 (+4.2) | 51.8 (+8.9) | 61.4 (+19.9) | 43.2 (+21.6) | 56.1 (+13.7) |
| **ACE + Offline Warmup** | Online | ✗ | 69.6 (+5.9) | 53.6 (+10.7) | **66.0 (+24.5)** | **48.9 (+27.3)** | **59.5 (+17.1)** |

- **增量 Delta 更新专项消融（Table 18, AppWorld Test-Normal）**：关闭增量更新（退化为全量重写）时，离线 ACE 的 Test-Normal 指标从 **TGC 76.2 / SGC 64.3（均值 70.3）** 骤降至 **TGC 67.3 / SGC 46.4（均值 56.9）**，相对暴跌 **-11.7% TGC** 与 **-27.8% SGC**，强力证实增量 Delta 更新是防止上下文坍缩、撑起 ACE 性能的核心支柱。

#### 2) Reflector 强弱与对抗噪声鲁棒性（FiNER, Appendix A.4, Tables 16–17）

- **弱/强 Reflector 替换（固定 Generator/Curator 为 DeepSeek-V3.1，基线 70.7%）**：即便换用显著更弱的 **GPT-OSS-120B** 作为 Reflector，准确率仍高达 **76.6% (+5.9)**；换用更强的 **GPT-5.1** 仅小幅升至 **78.5% (+7.8)**（同模型 DeepSeek-V3.1 为 78.3%），说明 ACE 并不苛求超强反思模型。
- **对抗噪声压力测试**：人为安排一个“有害 Reflector”每隔 $X$ 步注入冲突或误导条目。结果在 $X=100$、$50$、$25$、$10$、$5$ 时，准确率分别为 **78.2% (+7.5)**、**78.2% (+7.5)**、**77.8% (+7.1)**、**77.0% (+6.3)**、**76.1% (+5.4)**，呈现极其平缓的优雅降级；仅当极端对抗地**每一步（$X=1$）都注入恶意更新**时才跌至 **66.7% (-4.0)**。

#### 3) 超参数敏感性（Appendix A.6, Tables 19–21）

- **反思迭代轮数（AppWorld Test-Normal，基线 53.3%）**：1 轮 61.3% → 3 轮 65.8% → **5 轮 67.6%（最佳平衡）** → 10 轮 65.2%（过度反思引入噪声）。
- **语义去重相似度阈值（FiNER，基线 70.7%）**：50% 为 77.0%，70% 为 73.9%，90% 为 78.6%，全区间大幅领先基线。
- **剪枝触发最大长度（FiNER）**：10K、50K、100K Tokens 分别取得 **78.6%、78.4%、78.3%**，几乎不受阈值变化影响。

### 5.4 适应延迟、Rollout 成本与 KV 缓存复用经济学

| 场景与对比方法（Table 4） | 自适应总延迟 (s)↓ | 相对延迟变化 | Rollout 次数↓ / Token 费用（美元）↓ | 相对成本变化 |
| :--- | :---: | :---: | :---: | :---: |
| **Offline AppWorld**：ReAct + GEPA | 53,898 | — | 1,434 Rollouts | — |
| **Offline AppWorld**：ReAct + ACE | **9,517** | **-82.3%** | **357 Rollouts** | **-75.1%** |
| **Online FiNER**：DC (CU) | 65,104 | — | \$17.7 | — |
| **Online FiNER**：ACE | **5,503** | **-91.5%** | **\$2.9** | **-83.6%** |

平均而言，ACE 将上下文自适应延迟降低了 **86.9%**。论文在 Appendix A.3（Tables 12–15）进一步对 AppWorld 离线设置（ACE 取 1 Epoch、1 轮反思；GEPA 取 DSPy `auto="heavy"`）进行了分阶段、分组件的细粒度 Token 账单拆解：

- **适应阶段大幅减负**：ACE 将总输入 Token 从 GEPA 的 **204.08M 压降至 39.25M（-80.8%）**（其中 Generator 31.01M、Reflector 4.69M、Curator 3.55M），总输出 Token 从 **1.870M 压降至 0.307M（-83.6%）**。核心差距源于两点：① GEPA 需在 57 条验证查询上反复执行昂贵的候选提示验证循环（仅验证环节就耗掉 139.07M 输入 Token 与 1,026 次 Rollout），而 ACE 无需独立验证集；② ACE 的局部 Delta 输出远短于反复重写整段提示词。
- **评测阶段与 KV Cache 复用效应（160 条评测查询）**：由于携带详尽 Playbook，ACE 在评测期原始输入 Token 高于 GEPA（**58.62M vs 26.96M，+117.4%**，单次 Rollout 均值 24.9k vs 10.9k），输出 Token 基本持平（270.7k vs 251.4k，+7.6%），总交互 Rollout 反而略少（2,354 vs 2,470，-4.7%）。然而，在 OpenAI API（GPT-5.1）开启默认 Prompt Caching 的实测中，评测期 **91.8%** 的输入 Token 直接命中前缀缓存，使实际计费输入成本相对原始 Token 计费大降 **82.6%**，实证了在现代长上下文服务基础设施下“更长的结构化上下文 $\ne$ 更高的推理成本”。

---

## 6. 局限与边界

1. **对反思质量与外部反馈可靠性的依赖**：ACE 依赖 Reflector 从轨迹与环境信号中提取有效归因；一旦进入既无真实标注、又缺乏可靠执行校验信号的任务（如无标签在线 FiNER），错误自反思会持续污染 Playbook，导致性能劣于基线模型。同样，在模型本身难以理解或反思的领域，ACE 难以凭空产生洞见。
2. **并非所有任务都需要长上下文 Playbook**：对于依赖高层简洁检索策略的多跳问答（如 HotpotQA）或仅需单一固定算法的逻辑小游戏（如 Game of 24），冗长的 Playbook 往往构成冗余信息，收益反而不及精简指令。ACE 的主场在于**多轮工具交互、复杂环境规范与富含细粒度特例的专业领域**。
3. **评测期吞吐成本高度依赖前缀缓存基础设施**：虽然适应期大幅省钱，但评测期原始输入 Token 增长约 117.4%；在缺乏稳定 KV Cache / Prompt Caching 复用机制、或者 Playbook 在高频在线场景中每步修改前缀头部导致缓存失效的部署环境下，长上下文带来的预填充延迟与显存带宽压力仍不可忽视。
4. **长期演化中的冲突治理仍待加强**：当前版本主要依靠语义嵌入相似度去重和 `helpful`/`harmful` 计数进行初级防噪；在超长周期运行或外部 API / 业务规则发生分布漂移时，如何引入显式矛盾检测（Contradiction Detection）、高置信度写入门控与定期陈旧条目淘汰，仍是留待后续扩展的方向。

---

## 7. 核心相关文献与学术脉络

本文处在“自然语言反馈优化 → 轨迹驱动提示演化 → 测试时外部自适应记忆”三条研究脉络的合流点上，最核心的三篇脉络文献如下：

1. **Reflexion（Shinn et al., NeurIPS 2023）与 TextGrad（Yuksekgonul et al., Nature 2025）**：确立了以自然语言反馈替代参数梯度更新来优化 LLM 智能体规划与提示词的核心范式。然而，这类早期工作主要面向单任务局部纠错或静态单体提示词微调，缺少跨任务、长周期持续累积结构化领域知识库的能力。
2. **GEPA（Agrawal et al., 2025）**：进一步结合执行轨迹反思与遗传帕累托前沿搜索进行离线提示演化，在采样效率与最终精度上显著超越 MIPROv2 及部分强化学习基线。但 GEPA 依然把上下文视作待进化的完整单体提示词，不仅在离线优化阶段因频繁在验证集重评候选提示而开销高昂，还易陷入简洁偏置，难以沉淀成百上千条细粒度领域规则与代码模板。
3. **Dynamic Cheatsheet（Suzgun et al., 2025）**：开创性地提出测试时自适应外部速查表，使模型无需监督标签即可在推理期积累策略与代码片段，也是 ACE 智能体角色分工的直接灵感来源。但其采用每步由 LLM 整体重写整份速查表的更新方式（DC-CU / DC-RS），在多轮长程交互任务中极易触发剧烈的上下文坍缩。ACE 通过拆分独立 Reflector、设计带效用计数的条目化 Playbook，并用确定性增量 Delta 合并配合 Grow-and-Refine 彻底取代整体重写，完成了从“易坍缩速查表”向“可扩展演化战术手册”的范式跃迁。

---

## 8. 关联笔记

- **所属专题**：[[神经网络与物理场算子]]
- **互补方向（自动化底座演化）**：[[Meta-Harness End-to-End Optimization of Model Harnesses|Meta-Harness 端到端优化]]（将优化对象从上下文战术手册进一步扩展至模型外围的完整 Harness 代码与流程端到端搜索，与本文固定 ReAct 底座、专注上下文 Playbook 演化的路线形成对照与互补）
- **机制合流（可观测性驱动的自动演化）**：[[Agentic Harness Engineering Observability-Driven Automatic Evolution of Coding-Agent Harnesses|可观测性驱动的智能体 Harness 自动演化]]（同样强调基于运行轨迹与可观测执行反馈驱动系统自演化，可与本文“无 GT 标签仅凭自然执行反馈完成 Reflector–Curator 闭环”互参）
- **机制合流（前缀缓存与上下文经济学）**：[[Context Has a Price Adding and Removing Context for LLM Coding Agents under Prefix Caching|前缀缓存下的上下文代价]]（系统剖析前缀缓存条件下增删上下文对计费与命中率的真实影响，直接呼应本文第 4.7 节“91.8% 缓存复用率使长 Playbook 计费成本降 82.6%”与在线频繁改写前缀的潜在代价权衡）
- **方法比较（仓库级静态配置 vs 动态 Playbook）**：[[Harness Engineering for Agentic AI Coding Tools An Exploratory Study|AI 编码工具的仓库级 Harness 配置研究]]（调研真实工程项目中静态维护的仓库级指令与上下文配置文件，可与本文通过 ACE 自动演化维护条目化 Playbook 的动态范式形成鲜明对比）
- **机制合流（长上下文与缓存感知系统工程）**：[[MiniMax Code Harness Engineering for Agent Efficiency|MiniMax Code：面向效率的 Harness 工程]]（从 Token、注意力与复用杠杆三层建模前缀缓存下的上下文持有税与复用收益，为本文“详尽 Playbook 与 KV Cache 复用协同部署”提供了更系统的成本核算视角）
