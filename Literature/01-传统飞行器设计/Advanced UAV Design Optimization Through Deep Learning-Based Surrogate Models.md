---
title: Advanced UAV Design Optimization Through Deep Learning-Based Surrogate Models
authors:
  - Hasan Karali
  - Gokhan Inalhan
  - Antonios Tsourdos
year: 2024
venue: Aerospace
doi: 10.3390/aerospace11080669
tags:
  - literature
  - uav-design
  - multidisciplinary-design-optimization
  - surrogate-model
  - deep-neural-network
  - multiobjective-optimization
status: read
source: "未提供本地 PDF；原文 https://doi.org/10.3390/aerospace11080669"
---

> [!abstract] 摘要直译
> 无人机（Unmanned Aerial Vehicle，UAV）的概念设计面临显著的多学科挑战，需要同时优化气动与结构性能、隐身性和推进效率。本文通过将深度神经网络（Deep Neural Network，DNN）与多目标遗传算法相结合来优化无人机构型，以应对这些挑战。所提出的框架通过估计不同运行需求所需的关键性能指标，使设计备选方案能够得到全面评估。与传统方法相比，该设计过程的计算时间提升超过三个数量级。研究结果表明，该框架能够为多种任务场景优化 UAV 设计，包括情报、监视与侦察（Intelligence, Surveillance and Reconnaissance，ISR）、战斗空中巡逻（Combat Air Patrol，CAP）和防空压制（Suppression of Enemy Air Defenses，SEAD）等专门任务。一个案例研究展示了这种灵活性与适应性：该方法能在气动效率、隐身性和结构重量之间权衡，并将 UAV 构型定制为符合具体运行需求的方案。此外，结果表明，在设计早期阶段引入人工智能可促进快速原型开发和航空航天工程创新。因此，本文证明了人工智能驱动优化有望通过为复杂工程问题提供稳健而有效的工具，革新 UAV 设计。

# 一句话定位

**本文面向高亚声速 UAV 概念阶段的多学科设计优化（MDO），以 OpenVSP 参数化几何及含 Helmbold–Diederich 升力斜率在内的物理派生特征为输入，通过低阶耦合分析（可压缩面元法+经验阻、简化梁壳 FEM、PO 射线追踪及 Breguet 重量闭合）生成训练表，再以多组独立 MLP 代理配合 NSGA-II 求解升阻比、平均 RCS 与空重的帕累托前沿。** **测试集各指标 $R^2$ 达 `0.9929`–`0.9971`、训练后在线优化仅需 `4`–`5 s`（约快三个数量级）并给出适配 ISR/SEAD/CAP 的折中构型，但低阶物理标签、未披露的离线样本生成预算及缺少代表点回代原物理模型的闭环验证限制了其定型可靠性。**

## 问题与动机

概念设计阶段需要在极少时间内决定翼面尺度、翼展弦比、后掠、机身和发动机等高杠杆变量；这些决定又同时影响升阻比、可探测性、结构质量、燃油和任务可达性。若在优化中直接反复调用各学科的高成本分析，候选方案数量会受限；若只用传统经验公式，面对非常规高亚声速 UAV 构型时，模型的适用域与精度又不足。

本文将问题定义为一个端到端的多学科设计优化（Multidisciplinary Design Optimization，MDO）流程：先把任务指标转为初步尺寸和约束，再由参数化几何生成跨学科数据，以 DNN 替代在线的气动、雷达散射和重量分析，最后在代理模型上寻找互相冲突目标的帕累托解。重点不在提出一种新的流场求解器，而在把已有的物理分析、特征工程、代理回归和多目标搜索组织成可在概念设计阶段快速响应任务需求的工作流。

## 总体框架

![[assets/advanced-uav-deep-learning-surrogate-models/multidisciplinary-framework-p006.png]]

*图 3：三层框架。任务层给出巡航速度、航程、续航、雷达散射截面和载荷等需求；中层在混合变量空间做 MDO；底层的气动、结构、重量、雷达散射截面和推进代理模型提供瞬时性能预测。*

系统按自上而下、再由优化结果向上反馈的逻辑运行：

1. **任务级规划。** 将航程、续航、巡航速度、最大起飞重量、有效载荷和升限等任务要求转换为性能目标及等式/不等式约束。
2. **初步尺寸设计。** 用飞行力学的翼载荷 $W/S$ 与推重比 $T/W$ 约束图，依据失速速度、最大速度、爬升率、起飞滑跑距离和升限确定可行设计域。随后由目标最大起飞重量求翼面积与所需推力，并从发动机库中选取满足推力的型号。
3. **多学科高保真数据生成。** 对参数化 UAV 进行气动、结构、雷达散射截面（Radar Cross Section，RCS）、推进与重量计算，形成“几何和工况 -> 性能”的训练表。
4. **DNN 代理与优化。** 代理对每个候选点立即输出 $C_L$、$C_D$、RCS 与空重；非支配排序遗传算法 II（Nondominated Sorting Genetic Algorithm II，NSGA-II）据此维护多样化的帕累托前沿，供任务设计者按侧重点选型。

这里的“数字孪生”并不表示在线实测校正的完整运行期孪生体，而是概念设计域中各物理分析模型的快速替身。速度提升因此来自将昂贵的批量数据生成移到离线训练阶段，而非消除了原始模型的计算成本。

## 多学科数据与物理模型

### 参数化设计域与采样

作者以美国国家航空航天局（National Aeronautics and Space Administration，NASA）的 OpenVSP 参数化建模接口（Application Programming Interface，API）自动生成构型。拉丁超立方采样（Latin Hypercube Sampling，LHS）在各维度均匀覆盖设计域，优于简单随机抽样的空间聚集问题。对每个采样点，算法依次建立机翼、尾翼和机身，更新几何模型，并写入所有学科输出。

案例的数据域包含：翼面积 $15$--$25\ \mathrm{m^2}$、翼展弦比 $2$--$8$、锥度比 $0.2$--$0.6$、后掠角 $15^\circ$--$40^\circ$；机身长度 $5$--$15\ \mathrm{m}$、水力直径 $1$--$2\ \mathrm{m}$、细长比 $2.5$--$15$；发动机推力 $5$--$20\ \mathrm{kN}$；并覆盖迎角 $0^\circ$--$4^\circ$、马赫数 $0.6$--$0.8$ 和雷诺数 $6\times10^6$--$18\times10^6$ 的流动条件。优化时只在其中选取与任务直接相关的变量，避免把所有采样维度都交给遗传算法搜索。

### 各学科分析链

- **气动。** 对压缩性三维面元法求解，再以 Karman-Tsien 压缩性修正校正压力系数；由于势流解不含黏性损失，寄生阻力另由表面摩擦、形状阻力和干扰阻力估计。输出升力、阻力、俯仰力矩系数以及供结构分析使用的气动载荷。
- **结构。** 机身采用简化壳模型；翼面采用空间梁有限元法（Finite Element Method，FEM），在轴向、弯曲和扭转载荷下求解刚度方程，并在失效约束内进行内部结构轻量化。关键点是结构重量由气动模块的载荷驱动，而不是完全独立的统计回归。
- **RCS。** 电尺寸较大的目标用物理光学（Physical Optics，PO）近似结合射线追踪计算后向散射，避免全波电磁算法的高成本；输出不同观察方向散射值的均值，单位为 dBsm。
- **推进与重量。** 基于选定发动机的比油耗（Specific Fuel Consumption，SFC）以及任务分段重量比，使用航程或续航的 Breguet 型关系估计燃油重量。空重由结构、发动机和固定系统组成，并与燃油、载荷合成为最大起飞重量闭合关系。

因此，训练标签并非单一 CFD 数据：每条样本都保留同一构型在气动、载荷、结构、RCS 和任务重量模型之间的耦合结果。这是其代理可用于跨学科权衡的前提，也意味着标签精度受每个低阶物理模块共同限制。

## 代理模型

### 物理启发特征工程

先以皮尔逊相关系数筛选几何和工况特征，减少与目标关系弱或高度冗余的输入。作者发现仅使用原始几何和流动特征时，特别是升力预测的泛化不足，因而没有把“物理启发”停留在口号上，而是显式补入由翼展弦比、马赫数和半弦后掠角计算的 Helmbold-Diederich 可压缩升力曲线斜率。

这个派生特征把已知的薄翼、后掠与压缩性趋势提前编码给网络：网络无需完全从有限样本中重新学习基本升力规律，可将容量集中于锥度、机身干扰和非线性耦合等残差。它不是物理信息神经网络（Physics-Informed Neural Network，PINN）意义上的方程残差约束，训练损失中没有加入控制方程；更准确地说，这是**带解析空气动力学先验的特征增强**。

### 网络与训练目标

每个性能量分别以多层感知机（Multilayer Perceptron，MLP）回归。网络输入为特征向量，首隐藏层含 512 个 Sigmoid 神经元，输出层是线性单元；文中将中间隐藏层概括为同类全连接层，但未明确给出层数、每层宽度、批大小、训练轮数和学习率。训练采用 Yogi 优化器，动量衰减参数为 $\beta_1=0.9$、$\beta_2=0.999$，最小化平均绝对误差（Mean Absolute Error，MAE）。

论文只说“DNN 代理模型”，实际实现更接近多个针对不同标量输出的 MLP，而非一个共享主干的多任务网络。该区别很重要：$C_L$、$C_D$、RCS 与空重的耦合主要由共用训练样本和后续优化体现，模型架构本身并未明确利用多任务表示学习。

在案例测试集上，预测与物理模型标签的决定系数 $R^2$ 分别为：$C_L$ 0.9971、$C_D$ 0.9939、RCS 0.9956、空重 0.9929。作者报告的最大残差约为 $\pm0.075$、$\pm0.003$、$\pm0.15$ dBsm 和 $\pm20$ kg。这些指标说明代理对其训练分布内的拟合较好，但未报告训练样本总数、独立外推测试或优化候选点的再分析误差。

## 优化问题与案例设置

论文以一架高亚声速、高航程、内置任务载荷的通用 UAV 演示流程，任务要求为最大起飞重量 3000 kg、有效载荷 500 kg、巡航马赫数 0.7、续航 5 h、航程 3000 n mile、最大高度 45,000 ft。

优化变量是锥度比 $\lambda$、翼展弦比 $AR$、后掠角 $\Lambda$ 和迎角 $\alpha$，约束为 $0.2\le\lambda\le0.6$、$4\le AR\le8$、$15^\circ\le\Lambda\le40^\circ$、$0^\circ\le\alpha\le2^\circ$。三个目标写为：

$$
\min F=\left\{-\frac{C_L}{C_D},\ \mathrm{RCS},\ W_{empty}\right\}.
$$

即最大化升阻比，同时最小化 RCS 与空重。物理冲突是明确的：大翼展弦比通常有利于升阻比和航程，却会增加梁弯矩与结构质量；后掠有助于隐身形态和高亚声速特性，但可能影响低速升力与结构布局；减重又会限制翼面尺度、燃油和任务载荷裕度。

NSGA-II 使用种群规模 50、迭代 200 代。它先按帕累托支配关系分层，再以拥挤距离保留同一前沿上的分散样本，因而不会像加权和方法那样在一次运行中只给出一个权重预设下的折中点。

## 结果与解读

优化在一台 Intel Core i7-11800H、32 GB 内存的笔记本上用时 4--5 s；作者估计，同环境下直接采用传统分析循环约需 4--5 h，约快三个数量级。这个比较反映的是**训练完成后**代理优化阶段的墙钟时间，不能等同于包括样本生成、训练、调参在内的端到端总设计成本。

帕累托面给出三类代表解：

- **构型 1，气动效率优先。** 续航和航程最突出，论文称其气动效率约高 43%，适合 ISR；其隐身和载荷仍可满足侦察设备搭载，但并非 RCS 最低。
- **构型 2，隐身优先。** 平均 RCS 为 $-8.69$ dBsm，约等于 $0.1357\ \mathrm{m^2}$；同时速度和机动性较高，适合 SEAD 或战术突击。
- **构型 3，轻量和机动优先。** 空重约 1350 kg，速度、机动性与载荷表现较高，但以更差的续航和航程为代价，更接近 CAP 的快速响应需求。

结果的工程价值不在声称某一单点构型“全局最优”，而在给决策者保留可见的三维折中关系：任务变动时，可以从同一帕累托族中改选，而不用从头指定一组难以辩护的目标权重。

## 关键贡献

- 构建从任务需求、初步尺寸、参数化多物理分析、DNN 代理到 NSGA-II 的完整概念设计闭环，而非孤立地预测单一气动系数。
- 用由翼面理论导出的升力曲线斜率增强输入，在纯数据代理与显式物理约束之间采用了简单、可复现的折中方式。
- 把气动载荷传入结构分析、把气动效率和发动机比油耗传入燃油与重量估计，保留了早期设计中最重要的跨学科因果路径。
- 以帕累托解对应 ISR、SEAD、CAP 三种任务叙事，展示如何把优化结果转回工程任务选择，而非只报告抽象的数学前沿。

## 局限与启发

- **训练预算不可见。** 文中只称设计空间含“数百个构型”，没有给出每类代理的样本数、分析耗时、训练/验证划分和随机种子；因此无法严谨评估 4--5 h 离线数据生成是否抵消了在线 4--5 s 的收益。
- **缺少闭环验证。** 没有对帕累托代表点重新运行原始气动、结构和电磁模型，也未量化代理误差如何改变帕累托排序。尤其 RCS 对几何和观测角敏感，$R^2$ 高并不自动保证隐身最优解的排序可靠。
- **模型保真度受限。** 面元法加经验寄生阻力、简化梁结构和 PO 射线追踪适用于早期快速评估，不能替代黏性 CFD、细节结构设计或全波电磁验证。结果应作为构型筛选，而非详细设计定型依据。
- **任务和推进耦合较粗。** 发动机由初步尺寸阶段从库中选取，SFC 与任务重量关系则主要用解析公式处理；进气道安装、发动机工作线、热特征和多工况推进性能未进入优化变量。
- **可扩展方向。** 适合将 [[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]] 的多保真不确定度，或 [[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]] 的物理驱动采集规则加入本流程：用少量高保真复核来主动修正帕累托面，而不是一次性相信固定训练集。

## 关联

- [[SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN]]：同样将代理模型置于多学科优化外环；SURROOPT 更强调可泛化的软件工作流与试验设计，本文则展示一个具体 UAV 任务的 DNN 实现。
- [[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]]：同属无人作战飞机的多学科代理建模；后者通过协同克里金显式耦合高低保真数据，本文依赖单一数据源训练 DNN。
- [[Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning]]：二者都以神经网络降低优化调用成本；该文使用迁移学习融合多保真 CFD，因而能进一步处理高精度样本稀缺的问题。
- [[Data-driven surrogate model for aerodynamic design using separable shape tensor method]]：可将其紧凑的形状表示与本文的任务级多学科代理组合，以降低高维构型描述给训练数据带来的负担。

## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|气动优化与设计空间探索]] · [[传统飞行器设计与优化|整机设计与工程智能体]] · [[传统飞行器设计与优化|气动代理与多保真学习]]

**重点关联**：

- **系统应用**：[[SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN|SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN]] — 通用 SBO 与 UAV 多学科代理优化流程。
- **整机任务对照**：[[A comparison of methodologies for generating design-requirement-driven conceptual aircraft designs|A comparison of methodologies for generating design-requirement-driven conceptual aircraft designs]] — 多目标任务定制与无条件概念分布建模不同。
- **工作流互补**：[[Aerodynamic Design and Optimization via a Specialized Agentic Generative AI Framework|Aerodynamic Design and Optimization via a Specialized Agentic Generative AI Framework]] — 多学科优化算法与优化脚本自动生成和执行。
