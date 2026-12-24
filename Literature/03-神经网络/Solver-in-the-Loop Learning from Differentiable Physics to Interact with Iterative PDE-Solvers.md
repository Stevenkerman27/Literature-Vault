---
title: "Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers"
authors:
  - Kiwon Um
  - Robert Brand
  - Yun (Raymond) Fei
  - Philipp Holl
  - Nils Thuerey
year: 2020
venue: "NeurIPS 2020"
arxiv: "2007.00016"
url: "https://arxiv.org/abs/2007.00016"
source: "D:/3D/Projects/Papers/03-神经网络/Um2020_SolverInTheLoop.pdf"
status: read
tags:
  - paper
  - solver-in-the-loop
  - differentiable-physics
  - PDE
  - iterative-solver
  - hybrid-modeling
  - discretization-error-correction
  - navier-stokes
  - conjugate-gradient
  - phiflow
---

> [!abstract] 摘要译述
> 求解偏微分方程（Partial Differential Equation，PDE）的高精度解是几乎所有科学与工程学科的核心任务。近期研究表明，机器学习方法能够通过补偿离散化 PDE 未能捕捉的效应来提升数值求解精度。本文聚焦于降低迭代式 PDE 求解器的数值离散误差，并系统比较了多种用于学习复杂修正函数的训练范式。研究发现，将可微物理求解器直接嵌入训练循环、使神经网络在训练期间与 PDE 求解器实时交互的方法，显著超越了以往各类学习范式。求解器在环（Solver-in-the-Loop，SOL）机制能够为模型提供兼顾历史修正影响的真实输入分布，从而在长达数百步的循环滚出（recurrent rollout）中保持数值稳定性与高精度，甚至大幅超越经过专门设计的监督学习变体。本文在涵盖非线性对流—扩散方程、二维/三维纳维—斯托克斯（Navier–Stokes）流动以及隐式共轭梯度（Conjugate Gradient，CG）泊松求解器在内的多类典型 PDE 上验证了可微物理网络的有效性。开源代码发布于 `https://github.com/tum-pbs/Solver-in-the-Loop`。

# 一句话定位

**本文提出将可微粗网格 PDE 求解器直接嵌入深度网络训练循环的“求解器在环（Solver-in-the-Loop，SOL）”范式，通过跨多步物理迭代的端到端自动微分反向传播，消除自回归推理时的输入分布偏移（distribution shift），使结构与参数量完全相同的卷积修正网络在显式/半隐式流体演化与隐式共轭梯度求解器上均实现显著精度提升与长时程稳定滚出。**

---

## 1. 问题与动机

数值求解偏微分方程（Partial Differential Equation，PDE）支撑着气候模拟、飞行器翼型分析与生物流体力学等关键科学计算应用，但在实际问题中面临两难矛盾：

1. **高分辨率数值离散代价高昂，而粗离散引入难以解析刻画的截断误差**：连续 PDE 在计算机上必须离散化，从而产生随时间步长与空间网格尺寸变化的截断误差 $O(\Delta t^k)$。在实际非线性或混沌系统（如湍流、涡街脱落）中，截断误差既缺乏封闭解析形式，又会在时间积分过程中呈指数级放大，导致粗网格仿真迅速失真甚至完全抑制关键物理结构（如涡旋脱落消失）。
2. **传统离线监督学习在迭代求解中遭遇严重的分布偏移（distribution shift）**：绝大多数数值方法的核心是迭代过程——包括显式/半隐式时间推进中的逐帧更新，以及隐式求解器单步内部的线性系统迭代。若仅在预计算好的粗/细网格成对轨迹上训练人工神经网络（Artificial Neural Network，ANN），网络在训练时从未见过“经过自身修正后再由 PDE 求解器演化一步”的状态分布。在推理阶段，即便是微小的单步预测误差也会随迭代不断累积，使输入状态迅速漂移出训练分布，轻则精度退化，重则触发数值发散与求解器崩溃。
3. **纯“物理残差损失”难以感知迭代求解器的全局响应**：即便在损失函数中直接加入 PDE 残差项（如物理信息神经网络 Physics-Informed Neural Networks，PINN 或散度残差惩罚），由于优化过程并未展开后续求解器迭代，网络只能优化局部逐网格点残差，无法感知边界附近微小误差对全局迭代收敛速度造成的滞后影响。

本文的核心洞察在于：**离散化误差虽无解析表达式，却在相空间中呈现规律且可重复的局部结构，适合由全卷积神经网络局部学习；而将基础物理推进交给粗网格 PDE 求解器、仅让网络在可微求解器反馈下学习残差修正，能同时兼顾物理模型的强泛化能力与深度网络的高精度局部补偿。**

![[assets/um-2020-solver-in-the-loop/论文中图1_三维尾流可微物理修正对比.png]]
*论文中图 1：三维圆柱绕流尾迹问题（以涡量幅值可视化）。(a) 仅使用粗网格常规求解器（Source simulation，SRC）时，数值耗散迅速抹平尾迹涡旋动力学，相对参考解的平均绝对误差（Mean Absolute Error，MAE）为 $0.167$；(b) 将同一粗网格求解器与经可微物理训练的修正网络耦合后，能够稳定维持数百步复杂三维涡结构，MAE 降至 $0.130$；(c) 空间分辨率高 $4\times$ 的精细参考仿真（Reference Simulation）。*

---

## 2. 核心方法：相空间流形修正与三种求解器交互范式

### 2.1 问题形式化：参考流形、源流形与加性修正算子

考虑在 $d$ 维空间域 $\Omega \subseteq \mathbb{R}^d$ 与正时间轴 $t \in \mathbb{R}^+$ 上离散求解同一偏微分方程 $\mathcal{P}$ 的两种不同离散格式：

- **参考流形（reference manifold）$\mathcal{R}$**：由更高精度的参考求解器 $\mathcal{P}_R$ 生成的相空间状态 $\boldsymbol{r} \in \mathcal{R}$ 构成，沿固定时间步长 $\Delta t$ 演化形成参考轨迹 $\{\boldsymbol{r}_t, \boldsymbol{r}_{t+1}, \dots, \boldsymbol{r}_{t+k}\}$（文中用下标 $t+k$ 简记 $t+k\Delta t$），满足 $\boldsymbol{r}_{t+1} = \mathcal{P}_R(\boldsymbol{r}_t)$。
- **源流形（source manifold）$\mathcal{S}$**：由较粗糙的近似求解器 $\mathcal{P}_s$ 生成的相空间状态 $\boldsymbol{s} \in \mathcal{S}$ 构成，演化形成源轨迹 $\{\boldsymbol{s}_t, \boldsymbol{s}_{t+1}, \dots, \boldsymbol{s}_{t+k}\}$。
- **流形映射算子（transfer operator）$\mathcal{T}$**：将参考流形中的状态投影到源流形，例如统一初始条件为 $\boldsymbol{s}_t = \mathcal{T}\boldsymbol{r}_t$，反向映射到参考流形记为 $\mathcal{T}^\top$。算子 $\mathcal{T}$ 通常既非双射也不唯一（即 $\mathcal{T}^\top \mathcal{T}\boldsymbol{r}_t \neq \boldsymbol{r}_t$），本文实验统一采用计算高效且精度足够的双线性（2D）或三线性（3D）空间降采样实现，并聚焦于在源空间中逼近投影参考轨迹 $\mathcal{T}\boldsymbol{r}_t$。

由于离散格式或网格分辨率不同，对绝大多数状态均有 $\mathcal{P}_s(\mathcal{T}\boldsymbol{r}_t) \neq \mathcal{T}\boldsymbol{r}_{t+1}$。使用指数记号表示算子递归作用 $n$ 次，未修正的粗网格演化轨迹记为（原文 Eq. 1）：

$$
\boldsymbol{s}_{t+n} = \mathcal{P}_s\big(\mathcal{P}_s(\cdots \mathcal{P}_s(\mathcal{T}\boldsymbol{r}_t) \cdots)\big) = \mathcal{P}_s^n(\mathcal{T}\boldsymbol{r}_t)
$$

**通俗解释：** 该式描述从投影初值 $\mathcal{T}\boldsymbol{r}_t$ 出发，连续调用 $n$ 次粗网格求解器 $\mathcal{P}_s$ 得到的未修正状态 $\boldsymbol{s}_{t+n}$。其中 $\mathcal{T}\boldsymbol{r}_t \in \mathcal{S}$ 为初始时刻的粗网格状态，输出 $\boldsymbol{s}_{t+n}$ 始终停留在粗求解器的源流形 $\mathcal{S}$ 内。在混沌或非线性流体系统中，它与真实投影轨迹 $\mathcal{T}\boldsymbol{r}_{t+n}$ 的偏离通常随步数 $n$ 呈指数增长，直至饱和在两个流形的平均差异水平。

为了缩小两类流形之间的误差，论文定义 $L^2$ 偏差度量 $\mathcal{L}(\boldsymbol{s}_t, \mathcal{T}\boldsymbol{r}_t) = \|\boldsymbol{s}_t - \mathcal{T}\boldsymbol{r}_t\|_2$（在附录 A 训练目标 Eq. 3、9、12 中采用平方形式 $\|\cdot\|^2$），并引入由深度神经网络（权重为 $\theta$）参数化的**加性修正算子** $\mathcal{C}(\boldsymbol{s} \mid \theta)$，其接收当前粗网格状态 $\boldsymbol{s}$ 并输出同维度的修正增量场，使修正后的状态 $\tilde{\boldsymbol{s}} = \boldsymbol{s} + \mathcal{C}(\boldsymbol{s} \mid \theta)$ 满足 $\mathcal{L}(\mathcal{P}_s(\mathcal{C}(\mathcal{T}\boldsymbol{r}_{t_0})), \mathcal{T}\boldsymbol{r}_{t_1}) < \mathcal{L}(\mathcal{P}_s(\mathcal{T}\boldsymbol{r}_{t_0}), \mathcal{T}\boldsymbol{r}_{t_1})$。在单步混合推进中，先执行一步粗求解器再施加网络修正，记为紧凑形式：

$$
\tilde{\boldsymbol{s}}_{t+1} = \mathcal{P}_s(\boldsymbol{s}_t) + \mathcal{C}\big(\mathcal{P}_s(\boldsymbol{s}_t) \mid \theta\big) \equiv (\mathcal{P}_s \mathcal{C})(\boldsymbol{s}_t), \qquad \tilde{\boldsymbol{s}}_{t+k} = (\mathcal{P}_s \mathcal{C})^k(\boldsymbol{s}_t)
$$

**通俗解释：** 变量 $\boldsymbol{s}_t$ 为未修正源状态，带波浪线的 $\tilde{\boldsymbol{s}}_{t+1}$ 表示经修正后的新状态；此处论文用 $(\mathcal{P}_s \mathcal{C})(\boldsymbol{s}_t)$ 作为“先推进一次物理求解器 $\mathcal{P}_s$、再对输出叠加神经网络修正 $\mathcal{C}(\cdot \mid \theta)$”的简写。反复交替执行 $k$ 步即得到长时程混合轨迹 $\tilde{\boldsymbol{s}}_{t+k}$。每一步物理求解器都可能引入强非线性变换，这使该混合系统本质上区别于纯循环神经网络（Recurrent Neural Network）结构。

![[assets/um-2020-solver-in-the-loop/论文中图2_参考流形与源流形迭代修正示意.png]]
*论文中图 2：相空间流形演化与迭代修正示意图。左图为高精度参考流形 $\mathcal{R}$ 中的参考轨迹（蓝色）；中图经映射算子 $\mathcal{T}$ 投影至源流形 $\mathcal{S}$ 后，未修正粗求解器沿橙色轨迹迅速偏离投影参考轨迹（蓝色），而施加修正算子 $\mathcal{C}$ 后的绿色轨迹紧贴参考轨迹演化；右图展示沿时间轴（Time）逐步展开过程，每步推进后绿色修正算子 $\mathcal{C}$ 将粗状态 $s_k$ 拉回修正状态 $\tilde{s}_k$。*

### 2.2 三类求解器交互训练范式与前瞻步数 $n$

论文指出，训练期间**修正器与 PDE 求解器的交互方式**以及**每次梯度更新的前瞻展开步数（look-ahead horizon）$n$** 是决定最终精度的两个核心因素，并将方法划分为三大范式：

#### 1. 无交互监督学习（Non-interacting，NON / $\mathrm{NON}_n$）

训练轨迹完全由未修正粗求解器离线生成：$\boldsymbol{s}_{t+n} = \mathcal{P}_s^n(\mathcal{T}\boldsymbol{r}_t)$，始终停留在原始源流形 $\mathcal{S}$ 内部（对应图 2 中橙色与蓝色轨迹的直接差值）。对于任意展开长度 $n$（正文中默认单步版本记为 $\mathrm{NON}$，多步发散版本在附录中记为 $\mathrm{NON}_n$ 或 $\mathrm{NON}_{dn}$），其监督优化目标为（原文 Eq. 3）：

$$
\arg\min_{\theta} \sum_{i=0}^{n} \left\| \boldsymbol{s}_{t+i} + \mathcal{C}(\boldsymbol{s}_{t+i} \mid \theta) - \mathcal{T}\boldsymbol{r}_{t+i} \right\|^2
$$

**通俗解释：** 上式要求网络在未修正源状态 $\boldsymbol{s}_{t+i}$ 上直接预测到投影参考状态 $\mathcal{T}\boldsymbol{r}_{t+i}$ 的差值。其根本缺陷在于训练与推理存在剧烈的分布偏移：作者在二维流体案例中统计发现，推理时经修正后的真实输入状态与训练时的未修正源状态在 MAE 上相差超过 $50\%$；若进一步采用多步未修正发散轨迹 $\mathrm{NON}_{dn}$，输入偏离更加严重，反而会显著劣化甚至破坏流场。

#### 2. 预计算交互学习（Pre-computed interaction，PRE / $\mathrm{PRE}_{\mathrm{SR}}$）

为缩小训练输入分布与推理分布的鸿沟，借鉴气象数据同化（data assimilation）思想，先离线构造一个无需神经网络的解析/数值预计算修正算子 $\mathcal{C}_{\mathrm{pre}}$，生成接近参考轨迹的修正训练集 $\tilde{\boldsymbol{s}}_{t+n} = (\mathcal{P}_s \mathcal{C}_{\mathrm{pre}})^n(\mathcal{T}\boldsymbol{r}_t)$，再用监督学习训练网络 $\mathcal{C}(\cdot \mid \theta)$ 拟合预计算修正场，并在推理时以 $\mathcal{C}$ 替换 $\mathcal{C}_{\mathrm{pre}}$。

论文采用带等式约束的**最佳线性无偏估计（Best Linear Unbiased Estimate，BLUE）**框架构造 $\mathcal{C}_{\mathrm{pre}}$。设高分辨率空间 $\mathbf{R} \in \mathbb{R}^\chi$ 与低分辨率空间 $\mathbf{S} \in \mathbb{R}^\xi$（$\xi < \chi$）均满足物理约束 $\boldsymbol{M}\boldsymbol{r} = \boldsymbol{0}, \boldsymbol{M}\boldsymbol{s} = \boldsymbol{0}$（例如不可压缩流动的散度约束 $\boldsymbol{M} = (\nabla\cdot)$），$\boldsymbol{W}: \mathbb{R}^\xi \to \mathbb{R}^\chi$ 为从粗网格到细网格的插值算子。

- **仅空间正则化（Spatial Regularization，$\mathrm{PRE}_{\mathrm{SR}}$，原文 Eqs. 4–8）**：寻找满足约束的最优粗网格修正场 $\boldsymbol{c}_S$：

$$
\arg\min_{\boldsymbol{c}_S} \|\boldsymbol{W}\boldsymbol{c}_S - \boldsymbol{c}_R\|^2 \quad \text{subject to} \quad \boldsymbol{M}\boldsymbol{c}_S = \boldsymbol{0}
$$

**通俗解释：** 变量 $\boldsymbol{c}_R$ 是细网格上的目标场（实际取参考解与插值源解之差 $\boldsymbol{r}_t - \boldsymbol{W}\boldsymbol{s}_t$），$\boldsymbol{c}_S$ 是待求的粗网格修正场，$\boldsymbol{W}\boldsymbol{c}_S$ 将其升采样回细网格以衡量逼近误差，$\boldsymbol{M}\boldsymbol{c}_S = \boldsymbol{0}$ 强制修正量不破坏不可压缩等守恒约束。引入拉格朗日乘子 $\lambda$ 并利用舒尔补（Schur complement）可加速求解：

$$
\boldsymbol{M}^\top (\boldsymbol{W}^\top \boldsymbol{W})^{-1} \boldsymbol{M}\lambda = \boldsymbol{M}^\top (\boldsymbol{W}^\top \boldsymbol{W})^{-1}\boldsymbol{W}^\top \boldsymbol{c}_R, \qquad \boldsymbol{c}_S = (\boldsymbol{W}^\top \boldsymbol{W})^{-1}(\boldsymbol{W}^\top \boldsymbol{c}_R - \boldsymbol{M}\lambda)
$$

**通俗解释：** 第一式先消去 $\boldsymbol{c}_S$ 求解规模更小的拉格朗日乘子 $\lambda$，第二式再回代得到满足约束的最优粗网格修正场 $\boldsymbol{c}_S$。代入 $\boldsymbol{c}_R = \boldsymbol{r}_t - \boldsymbol{W}\boldsymbol{s}_t$ 即得每步预计算修正场 $\boldsymbol{c}_t$。

- **时空联合正则化（$\mathrm{PRE}$，原文 Eqs. 10–11）**：逐帧独立求出的空间修正场在时间上可能剧烈抖动，使神经网络难以从平滑流场中学习高度非线性的映射关系。为此加入权重为 $\beta$（全文统一取 $\beta = 1.0$）的时间变化率惩罚项：

$$
\arg\min_{\boldsymbol{c}_S} \left(\|\boldsymbol{W}\boldsymbol{c}_S - \boldsymbol{c}_R\|^2 + \beta \left\|\frac{\mathrm{d}\boldsymbol{c}_S}{\mathrm{d}t}\right\|^2\right) \quad \text{subject to} \quad \boldsymbol{M}\boldsymbol{c}_S = \boldsymbol{0}
$$

**通俗解释：** 在空间逼近误差与约束 $\boldsymbol{M}\boldsymbol{c}_S = \boldsymbol{0}$ 之外，新增项 $\beta \|\mathrm{d}\boldsymbol{c}_S / \mathrm{d}t\|^2$ 抑制同一空间网格点上修正场随时间的剧烈跳变，从而降低目标修正函数对流场微小扰动的敏感度，使其更易于神经网络拟合。采用时间有限差分近似导数后，得到如下鞍点线性方程组（原文 Eq. 11）：

$$
\begin{bmatrix} \boldsymbol{W}^\top \boldsymbol{W} + \beta \frac{2}{\Delta t}\mathbf{I} & -\boldsymbol{M} \\ -\boldsymbol{M}^\top & \boldsymbol{0} \end{bmatrix} \begin{bmatrix} \boldsymbol{c}_S \\ \lambda \end{bmatrix} = \begin{bmatrix} \boldsymbol{W}^\top \boldsymbol{c}_R + \beta \frac{2}{\Delta t}\boldsymbol{c}_S^{t-1} \\ \boldsymbol{0} \end{bmatrix}
$$

**通俗解释：** 其中 $\Delta t$ 为时间步长，$\mathbf{I}$ 为单位矩阵，$\boldsymbol{c}_S^{t-1}$ 为上一时间步求得的修正场。左上角对角块加入正则化项 $\beta \frac{2}{\Delta t}\mathbf{I}$ 并向右侧引入上一帧修正场 $\boldsymbol{c}_S^{t-1}$，即可顺序递推出时空平滑且守恒的预计算修正序列 $\{\boldsymbol{c}_{t+i}\}$。随后神经网络通过标准监督目标拟合这些预计算修正场（原文 Eq. 9）：

$$
\arg\min_{\theta} \sum_{i=0}^{n} \left\| \boldsymbol{c}_{t+i} - \mathcal{C}(\tilde{\boldsymbol{s}}_{t+i} \mid \theta) \right\|^2
$$

**通俗解释：** 网络以预计算修正轨迹上的状态 $\tilde{\boldsymbol{s}}_{t+i}$ 为输入，直接回归对应的预计算修正向量 $\boldsymbol{c}_{t+i}$。尽管 $\mathrm{PRE}$ 缓解了分布偏移且推理无额外开销，但 $\mathcal{C}_{\mathrm{pre}}$ 只能近似理想修正，无法感知并适应学习到的网络 $\mathcal{C}(\cdot\mid\theta)$ 自身在推理时产生的特有误差，因此提升上限受限。

#### 3. 求解器在环可微物理学习（Solver-in-the-Loop，$\mathrm{SOL}_n$）

本文的核心范式是将**可微粗网格 PDE 求解器** $\mathcal{P}_s$ 直接嵌入深度学习计算图，使神经网络在训练期间实时修改物理状态、经 $\mathcal{P}_s$ 演化 $n$ 步，并通过自动微分（Automatic Differentiation，AD）反向传播获取修正操作对未来多步演化的精确梯度。其训练优化目标为（原文 Eq. 12）：

$$
\arg\min_{\theta} \sum_{i=0}^{n-1} \left\| \mathcal{P}_s(\tilde{\boldsymbol{s}}_{t+i}) + \mathcal{C}\big(\mathcal{P}_s(\tilde{\boldsymbol{s}}_{t+i}) \mid \theta\big) - \mathcal{T}\boldsymbol{r}_{t+i+1} \right\|^2, \qquad \tilde{\boldsymbol{s}}_{t+k} = (\mathcal{P}_s \mathcal{C})^k(\mathcal{T}\boldsymbol{r}_t)
$$

**通俗解释：** 每个小批量（mini-batch）从投影参考状态 $\mathcal{T}\boldsymbol{r}_t$ 出发，沿 $(\mathcal{P}_s \mathcal{C})^n$ 递归展开 $n$ 步物理演化与网络修正，并在全部 $n$ 个中间状态上累计与投影参考解 $\mathcal{T}\boldsymbol{r}_{t+i+1}$ 的平方 $L^2$ 误差。当 $n > 1$ 时，梯度需反向穿越可微 PDE 求解器 $n - 1$ 次，从而形成修正状态 $\tilde{\boldsymbol{s}}$ 与修正网络 $\mathcal{C}$ 之间的闭环反馈。

该设计具备四项关键机制特性：

1. **从根源消除分布偏移**：一旦训练收敛，网络在训练时输入的正是自身历史修正叠加物理求解器演化后产生的相空间状态 $\tilde{\boldsymbol{s}}$（即便这些状态与原始粗仿真 $\mathrm{SRC}$ 偏离超过 $75\%$，也与推理时分布完全一致）。
2. **仅需粗网格源求解器可微，参考求解器可为任意黑箱**：训练梯度仅流经 $\mathcal{P}_s$，参考轨迹 $\boldsymbol{r} \in \mathcal{R}$ 可由任意外部、高阶、不可微的既有 CFD 求解器离线生成（下文浮力驱动流实验专门验证了跨算法/高阶参考求解器配置）。
3. **可微引擎实现与自定义伴随梯度**：实验基于开源可微物理库 $\Phi_{\mathrm{Flow}}$（构建于 TensorFlow 自动微分之上），并对纳维—斯托克斯方程的压力投影步骤实现了自定义解析梯度以保证计算效率；框架不依赖 $\Phi_{\mathrm{Flow}}$ 特有功能，可泛化至任意可微物理求解器。
4. **单帧马尔可夫充分性与预训练稳定策略**：作者测试了将多帧历史状态 $\boldsymbol{s}_{t-k}, \dots, \boldsymbol{s}_{t-1}$ 一并输入网络，并未观察到精度收益，说明对确定性 PDE 而言单帧相空间状态已足以推断离散误差修正。同时，为防止训练初期未经收敛的修正场剧烈扭曲状态并在长时程 PDE 积分中指数发散，论文先用短前瞻模型（通常为 $\mathrm{SOL}_2$，三维尾流为 $\mathrm{SOL}_8$）预训练，再切换至更长前瞻步数（如 $\mathrm{SOL}_{16}, \mathrm{SOL}_{32}, \mathrm{SOL}_{128}$）继续训练。

### 2.3 隐式线性求解器场景：共轭梯度初始猜测的三种损失对比

除显式/半隐式时间演化 PDE 外，论文还将“求解器在环”思想推广至隐式线性方程组迭代求解——以流体压力投影与静电学中核心的二维泊松方程（Poisson equation）$\nabla \cdot \nabla p = \nabla \cdot \boldsymbol{u}$（记作 $\boldsymbol{A}p = \nabla \cdot \boldsymbol{u}$，残差 $\boldsymbol{r} = \nabla \cdot \boldsymbol{u} - \boldsymbol{A}\hat{p}$）为例，训练 U 型卷积网络（U-shaped Convolutional Network，U-Net）$\mathcal{C}$ 预测压力初始猜测 $\hat{p} = \mathcal{C}(\boldsymbol{u})$（输入为散度场 $\nabla \cdot \boldsymbol{u}$），再交由标准共轭梯度（Conjugate Gradient，CG）求解器迭代至指定残差容限。论文对比了三种损失函数（原文 Eqs. 17–19）：

$$
\mathcal{L}_{\mathrm{NON}} = \|\mathcal{C}(\boldsymbol{u}) - p\|^2
$$

**通俗解释：** 无交互监督损失（原文 Eq. 17），直接让网络输出 $\mathcal{C}(\boldsymbol{u})$ 逐像素拟合预先用高精度 CG 求得的参考压力场 $p$，不考虑后续 CG 迭代动力学。

$$
\mathcal{L}_{\mathrm{SOL}_{\mathrm{DIV}}} = \|\nabla \cdot \boldsymbol{u}^* - \nabla \cdot \nabla \mathcal{C}(\boldsymbol{u})\|^2
$$

**通俗解释：** 散度物理残差损失（Divergence-loss，$\mathrm{SOL}_{\mathrm{DIV}}$，原文 Eq. 18，复现 Tompson et al., 2017 的无监督物理约束设定），直接将泊松方程残差 $\nabla^2 \hat{p} - \nabla \cdot \boldsymbol{u}^* = 0$ 作为可微损失函数。论文将其精准定性为“**损失中求解器（solver-in-the-loss）**”而非“求解器在环”，因为它没有展开迭代过程。

$$
\mathcal{L}_{\mathrm{SOL}_n} = \|\mathcal{P}_s^n(\mathcal{C}(\boldsymbol{u})) - \mathcal{C}(\boldsymbol{u})\|^2
$$

**通俗解释：** 求解器在环损失（原文 Eq. 19），其中线性算子 $\mathcal{P}_s$ 代表一步可微 CG 迭代（近似 $\nabla^{-2}(\nabla\cdot\boldsymbol{u})$）。该目标度量从初始猜测 $\mathcal{C}(\boldsymbol{u})$ 出发执行 $n$ 步 CG 迭代后的总修正位移（等价于仅在最终第 $n$ 步输出处反传残差信号，迫使初始猜测与前 $n$ 步 CG 迭代协同快速降低全局残差；仅当初始残差为零时该损失为零）。反向传播穿越 $n$ 步可微 CG 迭代，使网络直接获知边界附近微小误差如何影响全局求解收敛速度。

---

## 3. 实验设置与定量结果

### 3.1 统一物理方程框架与五类基准设置

论文考察的连续物理系统统一抽象为带约束的对流—扩散方程族（原文 Eq. 2）：

$$
\frac{\partial \boldsymbol{u}}{\partial t} = -\boldsymbol{u} \cdot \nabla \boldsymbol{u} + \nu \nabla \cdot \nabla \boldsymbol{u} + \boldsymbol{g} \quad \text{subject to} \quad \boldsymbol{M}\boldsymbol{u} = \boldsymbol{0}
$$

**通俗解释：** 变量 $\boldsymbol{u}(\boldsymbol{x}, t)$ 为速度场，$\nu$ 为扩散系数（流体中即运动黏度），$\boldsymbol{g}$ 为外力源项（如浮力或随机正弦强迫），$\boldsymbol{M}\boldsymbol{u} = \boldsymbol{0}$ 表示施加在速度场上的等式约束（不可压缩流中即无散度体积守恒约束 $\nabla\cdot\boldsymbol{u} = 0$，伯格斯方程中 $\boldsymbol{M} = \boldsymbol{0}$）。

所有时间演化基准均采用**分布外（Out-of-Distribution，OOD）测试集**（测试集雷诺数 Reynolds number，记为 $\mathrm{Re}$、初始分布或外力场均未在训练集中出现），优化器统一使用自适应矩估计优化器（Adaptive Moment Estimation，Adam）。五类完整实验配置与网络架构（汇总自原文 Section 3、Appendix B 与 Table 7）如下：

| 场景 | 控制方程与数值离散 | 网格与空间缩放 | 训练 / 测试 OOD 划分与评估步数 | 修正网络结构与参数量 | 关键训练超参数 |
| --- | --- | --- | --- | --- | --- |
| **1. 二维非定常尾流**（App. B.1，卡门涡街） | 2D 不可压缩 Navier–Stokes（Eq. 13），算子分裂 + 隐式 Chorin 压力投影；域 $1\times 2$，开放边界，底面入流 $\boldsymbol{u}_{\text{in}}=(0,1)^\top$，圆障碍直径 $0.1$ 位于 $(1/2, 1/2)^\top$ | 交错网格；参考 $128\times 256$，源 $32\times 64$（$4\times$） | 训练 $\mathrm{Re}\in\{97.7, 195.3, 390.6, 781.3, 1562.5, 3125.0\}$（500 步，$\approx 8$ 个脱涡周期）；测试 $\mathrm{Re}\in\{146.5, 293.0, 585.9, 1171.9, 2343.8\}$（记为 $\times 1\sim\times 16$，500 步，3 随机种子） | 常规：5 个残差块（Residual Block，ResBlock）共 12 层全卷积残差网络（ResNet），32 通道，$5\times 5$ 卷积，带泄漏线性整流单元（Leaky ReLU），$260{,}354$ 参数（输入含常数 $\mathrm{Re}$ 场）；小模型消融：3 层顺序卷积（32/64 通道，$56{,}898$ 参数） | SOL/NON：99.8k 步，批大小 3，学习率 $10^{-4}$；PRE：36k 步，批大小 32，学习率 $10^{-3}\to 5\times 10^{-7}$，水平翻转增广，5% 验证 |
| **2. 二维浮力驱动流**（App. B.2，密闭热烟雾） | 2D 无显式黏度不可压缩 Navier–Stokes + Boussinesq 浮力 $\eta d$ + 被动标量密度对流 $\partial_t d + \boldsymbol{u}\cdot\nabla d = 0$（Eq. 14）；参考采用**二阶对流—反射压力投影**（Zehnder et al., 2018）+ 低耗散无条件稳定 MacCormack 对流（Selle et al., 2008） | 密闭域 $1\times 2$ 交错网格；参考 $128\times 256$，源 $32\times 64$（$4\times$） | 训练：48 组单圆烟团 $r\sim\mathcal{U}(0.1, 0.25)$ × 1000 步（验证 5 组 × 300 步）；测试（OOD 双峰分布）：10 组 × 300 步，其中 5 组双小圆 $r\sim\mathcal{U}(0.05,0.1)$（慢流）、5 组双大圆 $r\sim\mathcal{U}(0.2,0.3)$（快流） | 常规：4 个 ResBlock 共 10 层 ResNet，16 通道，$5\times 5$ 与 $3\times 3$ 卷积，$35{,}954$ 参数；输入为速度 $\boldsymbol{u}$ 与密度 $d$，**仅输出速度修正**（$d$ 仅经对流间接改变）；容量消融含 $M_{XS}(1.3\text{k})$ 至 $M_{XL}(400.9\text{k})$ | SOL/NON：294k 步，批大小 4，学习率 $10^{-4}$；PRE：仅在 $d_{i,j}>10^{-4}$ 单元求解 $\mathcal{C}_{\mathrm{pre}}$，训练 300k 步，批大小 32 |
| **3. 二维强迫对流—扩散**（App. B.3，2D Burgers） | 无约束 2D Burgers 方程（Eqs. 15–16，$\boldsymbol{M}=\boldsymbol{0}$），半拉格朗日对流（Stam, 1999），外力 $\boldsymbol{g}(t)$ 为 20 个随机方向/振幅/频率/相位正弦波叠加（将 Bar-Sinai et al., 2019 推广至 2D）；另设无外力确定性对照组 | 单位正方形 $1\times 1$ 交错网格；参考 $128\times 128$，源 $32\times 32$（$4\times$） | 训练：10 组 × 200 步；测试：5 组全新初值与外力场 × 200 步 | 5 个 ResBlock 共 12 层 ResNet，32 通道，$5\times 5$ 卷积，$261{,}154$ 参数 | SOL/NON：38.4k 步，批大小 5，学习率 $10^{-4}$；PRE：25k 步，批大小 32，学习率 $10^{-3}\to 5\times 10^{-7}$ |
| **4. 共轭梯度泊松求解器**（App. B.4） | 2D 泊松方程 $\nabla\cdot\nabla p = \nabla\cdot\boldsymbol{u}$，密闭边界，$\Phi_{\mathrm{Flow}}$ 可微 CG 求解器，参考解容限 $10^{-6}$ | $64\times 64$ 网格 | 训练：3000 组随机密度/速度流场 × 16 步；测试：100 组未见流场，评估收敛至 $10^{-1}\sim 10^{-6}$ 所需 CG 迭代数 | 22 层步幅卷积 U-Net（通道 $4, 8, 16, 32$，$5\times 5$ 卷积，线性整流单元 ReLU，下采样与 $2\times 2$ 上采样跳连），$127{,}265$ 参数 | 300k 步，批大小 16，学习率 $2\times 10^{-4}$ |
| **5. 三维非定常尾流**（App. B.5） | 3D 不可压缩 Navier–Stokes（Eq. 20），域 $1\times 1\times 2$，直径 $0.1$、沿 $z$ 轴长 $1$ 的圆柱障碍位于 $(1/2, 1/2, 0)^\top$，三轴旋转产生局部湍流涡旋 | 交错网格；参考 $128\times 128\times 256$，源 $32\times 32\times 64$（$4\times$） | 训练：8 个 $\mathrm{Re}\in[58.6, 625.0]$（500 步）；验证 3 个 $\mathrm{Re}\in\{61.0, 305.2, 470.0\}$；测试：7 个未见 $\mathrm{Re}\in\{68.4, 97.7, 136.7, 195.3, 273.4, 390.6, 546.9\}$ × 300 步 | 6 个 3D ResBlock 共 14 层 ResNet（$5^3$ 与 $3^3$ 卷积核，通道 $24\to 48$），$1{,}002{,}411$ 参数（输入含常数 $\mathrm{Re}$ 场） | 总计 300k 步，批大小 4，学习率 $10^{-4}$；$\mathrm{SOL}_{16}$ 先以 $\mathrm{SOL}_8$ 预训练 200k 步，再以 $\mathrm{SOL}_{16}$ 训练 100k 步 |

![[assets/um-2020-solver-in-the-loop/论文中图3_三类二维PDE场景修正效果总览.png]]
*论文中图 3：三类二维时间演化 PDE 场景的可视化对比（从上到下依次为未修正源仿真 Source、可微物理修正 Corrected、投影参考解 Reference；从左至右为递增时间步）。(a) 二维圆柱尾流涡量场；(b) 浮力驱动烟雾传输密度场；(c) 随机强迫对流—扩散（2D Burgers）速度方向角。*

### 3.2 五大场景核心定量结果汇总（Table 1 及附录详表）

论文以速度场 MAE（共轭梯度场景以达到 $10^{-3}$ 残差容限所需迭代次数）及相对源仿真（SRC）的误差改善百分比作为主指标（$100\%$ 表示完美复现投影参考解，负值表示劣于未修正粗仿真）。下表完整整理原文 Table 1 的主结果（$\mathrm{SOL}_s$ 在演化场景表示较短前瞻步数的 SOL 变体，在 CG 场景表示物理残差损失版本 $\mathrm{SOL}_{\mathrm{DIV}}$）：

| 实验场景 | 未修正源仿真 SRC | 预计算交互 PRE | 无交互监督 NON | 短前瞻 / 物理损失 $\mathrm{SOL}_s$ | 长前瞻求解器在环 SOL | 相对改善（PRE / NON / $\mathrm{SOL}_s$ / SOL） |
| --- | --- | --- | --- | --- | --- | --- |
| **二维尾流**（$\mathrm{SOL}_{32}$ vs $\mathrm{SOL}_4$） | $0.146 \pm 0.004$ | $0.031 \pm 0.010$ | $0.049 \pm 0.012$ | $0.041 \pm 0.009$ | **$0.013 \pm 0.003$** | $79\%$ / $67\%$ / $72\%$ / **$91\%$** |
| **二维浮力流**（$\mathrm{SOL}_{128}$ vs $\mathrm{SOL}_4$） | $1.590 \pm 1.033$ | $1.373 \pm 0.985$ | $1.080 \pm 0.658$ | $0.944 \pm 0.614$ | **$0.620 \pm 0.390$** | $19\%$ / $29\%$ / $41\%$ / **$60\%$** |
| **强迫对流—扩散**（$\mathrm{SOL}_8$ vs $\mathrm{SOL}_4$） | $0.248 \pm 0.019$ | $0.218 \pm 0.017$ | $0.159 \pm 0.015$ | **$0.152 \pm 0.015$** | $0.158 \pm 0.017$ | $12\%$ / $36\%$ / **$39\%$** / $36\%$ |
| **CG 泊松求解器**（达 $10^{-3}$ 迭代数，$\mathrm{SOL}_5$ vs $\mathrm{SOL}_{\mathrm{DIV}}$） | $121.6 \pm 13.44$ | — | $52.16 \pm 17.54^*$ | $79.03 \pm 10.02$ | **$29.59 \pm 14.83$** | — / $57\%^*$ / $35\%$ / **$76\%$** |
| **三维尾流**（$\mathrm{SOL}_{16}$） | $0.167 \pm 0.061$ | — | $0.144 \pm 0.074$ | — | **$0.130 \pm 0.058$** | — / $14\%$ / — / **$22\%$** |

*\*注：CG 场景中 NON 的迭代数 $52.16 \pm 17.54$ 引自附录 Table 5（相对 SRC 减少约 $57\%$），正文 Table 1 仅列出了 SRC、$\mathrm{SOL}_{\mathrm{DIV}}$ 与 $\mathrm{SOL}_5$。此外，附录 Table 6 中三维尾流跨 7 个测试雷诺数的标准差分别为 SRC $0.035$、NON $0.070$（均值 $0.143$）、$\mathrm{SOL}_{16}$ $0.024$。*

![[assets/um-2020-solver-in-the-loop/论文中图4_五类PDE定量误差与前瞻步数消融.png]]
*论文中图 4：(a)–(e) 五类 PDE 场景上未修正仿真（SRC）与不同学习修正方法的定量误差对比；(f, g) 二维尾流与浮力流上相对改善率随可微前瞻步数（最高至 $\mathrm{SOL}_{32}$ 与 $\mathrm{SOL}_{128}$）单调攀升的趋势；(h) 二维尾流在不同雷诺数下的速度频谱 $L_2$ 误差对比。*

### 3.3 逐场景关键现象与物理量深层评估

1. **二维非定常尾流（Table 2）**：在完全相同的 260k 参数网络上，$\mathrm{SOL}_{32}$ 将速度 MAE 从 $0.146$ 压低至 **$0.013$**（误差降低 **$11.2\times$**，仅为源仿真误差的不到 $9\%$），相比 $\mathrm{NON}$（$0.049$）再降误差超过 $73\%$，相比耗时预计算的 $\mathrm{PRE}$（$0.031$）再降误差 $58\%$；而在频域 $u_x$ 速度 $L_2$ 误差上，$\mathrm{SOL}_{32}$ 达到 **$0.051$**，全面超越 $\mathrm{SRC}$（$0.557$）、$\mathrm{NON}$（$0.202$）与 $\mathrm{PRE}$（$0.087$），证明充分的前瞻步数能让网络精确调控涡街脱落频率，并在跨越 $16\times$ 范围的未见雷诺数上保持一致的高精度。
2. **二维浮力驱动流（Table 3）**：随着前瞻步数从 $\mathrm{SOL}_2 \to \mathrm{SOL}_4 \to \mathrm{SOL}_{16} \to \mathrm{SOL}_{32} \to \mathrm{SOL}_{64} \to \mathrm{SOL}_{128}$ 递增，速度 MAE 单调下降（$1.027 \to 0.944 \to 0.859 \to 0.775 \to 0.695 \to \mathbf{0.620}$），改善率从 $\approx 35\%$ 持续攀升至 **$60\%$**。尤为关键的是，网络**并不直接修改被动标量密度场 $d$**，但经 $\mathrm{SOL}_{128}$ 修正后的速度场对流出的密度场 MAE 依然从 $0.677$ 降至 **$0.391$**（显著优于 $\mathrm{NON}$ 的 $0.499$ 与 $\mathrm{PRE}$ 的 $0.579$），动能误差同样最小，充分验证了方法对高阶异构参考求解器及双峰 OOD 初值的强泛化性。
3. **二维强迫对流—扩散（Table 4，揭示关键适用边界）**：当系统受随机正弦外力持续注入能量时，$\mathrm{SOL}_2$（$0.148$）、$\mathrm{SOL}_4$（$0.152$）、$\mathrm{SOL}_8$（$0.158$）与无交互基线 $\mathrm{NON}$（$0.159$）差距微弱，长前瞻不再带来显著收益——这精准复现并解释了 Bar-Sinai et al. (2019) 在强迫一维 Burgers 方程上未见多步展开优势的现象：不可预测的随机外部扰动限制了从单帧状态预见未来演化的步数上限。相反，**移除外力项进入确定性 Burgers 场景后**（Table 4 下半部，MAE $\times 100$），长前瞻优势立即回归：$\mathrm{SRC} = 0.306$、$\mathrm{NON} = 0.272$，而 $\mathrm{SOL}_{32}$ 降至 **$0.253$**（相对 SRC 改善 $17\%$）。
4. **共轭梯度泊松求解器（Table 5，揭示“求解器在环”与“损失中求解器”的本质差异）**：
   - 虽然“损失中求解器” $\mathrm{SOL}_{\mathrm{DIV}}$ 拥有最低的初始逐点散度残差（零步即达 $10^{-1}$ 精度），但在真正接入 CG 求解器后迅速落后：达到 $10^{-2}$ 精度需 $27.79$ 步（$\mathrm{SOL}_5$ 仅需 **$1.97$ 步**，$\mathrm{NON}$ 需 $9.33$ 步，零初值 $\mathrm{SRC}$ 需约 $78$ 步）；达到 $10^{-3}$ 精度 $\mathrm{SOL}_{\mathrm{DIV}}$ 需 $79.06$ 步（比 $\mathrm{SOL}_5$ 的 **$29.59$ 步**多耗约 $167\%$ 迭代，即 $\mathrm{SOL}_5$ 相对 $\mathrm{SOL}_{\mathrm{DIV}}$ 削减了约 $63\%$ 步数）。直至 $10^{-6}$ 极高精度，$\mathrm{SOL}_5$（$167.37$ 步）仍稳定领先 $\mathrm{SOL}_{\mathrm{DIV}}$（$181.07$ 步）与 $\mathrm{NON}$（$186.12$ 步）。
   - 误差可视化（附录 Fig. 23）揭示了深层机理：$\mathrm{SOL}_{\mathrm{DIV}}$ 虽压低了内部逐点残差，却在计算域外边界附近残留系统性误差，这类误差单点幅值虽小却严重扭曲全局低频解结构，迫使 CG 耗费大量迭代去修复；$\mathrm{SOL}_5$ 通过反向传播穿越 5 步可微 CG，直接学会了消除对边界传播有害的低频误差。同时，在传统 CG 求解器前端叠加学习初值，**保留了传统迭代法收敛至任意指定精度的严格数学保证**。
   - 前瞻消融（附录 Fig. 24）表明 $\mathrm{SOL}_1, \mathrm{SOL}_2$ 明显偏弱，$\mathrm{SOL}_5$ 最优，而 $\mathrm{SOL}_{10}, \mathrm{SOL}_{15}$ 略有回退（作者推测源于 Eq. 19 仅在最后第 $n$ 步计算损失）。
5. **三维非定常尾流（Table 6 & Fig. 26）**：三维化使旋转自由度由 1 增至 3，流场迅速演变为复杂局部湍流涡旋。此时**所有尝试均未能训出长时程稳定的 $\mathrm{NON}$ 模型**：尽管 $\mathrm{NON}$ 在前 $100\sim 150$ 步表现尚可（第 100 步附近甚至短暂略优于 $\mathrm{SOL}_{16}$），但修正引入的小尺度振荡不断累积并在后期剧烈发散，约 230 步后误差反超未修正 $\mathrm{SRC}$，且其域中心 $5^3$ 探针阵列动能频谱 MAE 恶化至 $0.074$（劣于 $\mathrm{SRC}$ 的 $0.0614$）。相比之下，$\mathrm{SOL}_{16}$ 在长达数百步的滚出中保持完全稳定，速度 MAE 降至 **$0.130$**（改善 $22\%$），动能频谱 MAE 降至 **$0.058$**，成功恢复了被粗网格数值耗散抹除的高频涡旋能量。

### 3.4 消融分析与计算性能评估（Section 5 & Appendix C）

- **前瞻步数 vs. 网络容量（浮力流，Table 3 & Fig. 13）**：在 $\mathrm{SOL}_2$ 设定下，将参数量从 $35.9\text{k}$ 扩增近 3 倍至 $M_L(100.1\text{k})$ 仅带来 $3.6\%$ 改善（MAE $1.027 \to 0.982$），再扩增 4 倍至 $M_{XL}(400.9\text{k})$ 仅多出 $0.3\%$（MAE $0.969$）；相反，**不增加任何网络参数**，仅将前瞻步数从 $\mathrm{SOL}_2$ 增至 $\mathrm{SOL}_{128}$ 就将相对改善率从 $\approx 35\%$ 跃升至 **$60\%$**。这强有力地表明，可微物理多步反馈提供的梯度信息质量远比单纯堆叠网络规模关键。
- **对比输入高斯噪声注入（浮力流，Table 3 & Fig. 14）**：复现 Sanchez-Gonzalez et al. (2020) 在基于图网络的物理仿真器（Graph Network-based Simulator，GNS）中采用的输入加噪稳定策略，向 $\mathrm{SOL}_2$ 输入特征施加 $\mathcal{N}(0, \sigma)$ 扰动（$\sigma \in [10^{-6}, 0.3]$）。最优甜点位于 $\sigma \approx 10^{-4}$，但改善率仅从 $30.6\%$ 微增至 $34.6\%$（MAE $1.056$），远不及 $\mathrm{SOL}_{128}$ 的 $59.8\%\sim 60.0\%$。作者认为，确定性可微物理展开提供了与物理动力学一致的系统性状态修正，而非盲目随机扰动。
- **多步无交互发散与无时间正则化预计算消融（浮力流，Fig. 17）**：允许无交互轨迹发散 $n$ 步的 $\mathrm{NON}_{d2}, \mathrm{NON}_{d4}, \mathrm{NON}_{d8}$ 全面失败（如 $\mathrm{NON}_{d4}$ 速度 MAE 高达 $3.196$，相对 SRC 为严重负改善）；去除时间正则化的 $\mathrm{PRE}_{\mathrm{SR}}$ 与去除密度阈值的全空间域正则化（Full-domain，$\mathrm{PRE}_{\mathrm{F}}$）均劣于标准 $\mathrm{PRE}$。
- **训练开销与推理加速比（Appendix C）**：测试平台为 Intel Xeon E5-1650 中央处理器（Central Processing Unit，CPU，12 虚拟核心，3.60 GHz，基于开放多处理并行接口 OpenMP 运行高分辨率参考仿真）与 NVIDIA GeForce GTX 1080 Ti 图形处理器（Graphics Processing Unit，GPU，运行 $\Phi_{\mathrm{Flow}}$ + TensorFlow 混合求解器）：
  - **训练代价**：由于每次迭代需前向/反向穿越 $n$ 步 PDE，训练单步耗时随 $n$ 近似线性增长（浮力流：$\mathrm{SOL}_2$ $0.21\,\text{s}$、$\mathrm{SOL}_4$ $0.42\,\text{s}$、$\mathrm{SOL}_{16}$ $1.25\,\text{s}$；二维尾流：$\mathrm{SOL}_8$ $0.6\,\text{s}$、$\mathrm{SOL}_{16}$ $1.3\,\text{s}$、$\mathrm{SOL}_{32}$ $2.5\,\text{s}$），但训练是一次性离线成本，且**不增加任何推理耗时**。
  - **推理加速**：全卷积神经网络推理复杂度严格为自由度 $N$ 的线性阶 $\mathcal{O}(N)$，而高分辨率 PDE 求解器通常呈超线性增长。在二维浮力流中，100 步 CPU 参考仿真耗时 $5.79\,\text{s}$，而源求解器仅需 $0.476\,\text{s}$ 加上 $\mathrm{SOL}_{128}$ 网络累计推理 $0.43\,\text{s}$（合计约 $0.91\,\text{s}$）；在**三维尾流**中，100 步 CPU 参考仿真耗时 **$913.2\,\text{s}$**，而 $\mathrm{SOL}_{16}$ 混合求解器平均仅需 **$13.3\,\text{s}$**，实现了 **超过 $68\times$ 的端到端加速**。

---

## 4. 关键贡献

1. **确立“求解器在环（SOL）”可微物理混合训练范式**：系统对比了无交互监督（$\mathrm{NON}$）、时空正则化预计算数据同化（$\mathrm{PRE}$）、物理残差损失（$\mathrm{SOL}_{\mathrm{DIV}}$）与求解器在环可微展开（$\mathrm{SOL}_n$）四类机制，证明仅靠将可微求解器纳入训练闭环即可在相同网络架构与参数量下大幅降低误差（最高较粗仿真降低 $11.2\times$、较传统监督学习再降 $>70\%$），并稳定支撑三维湍流尾迹数百步滚出。
2. **揭示并量化了迭代混合求解中的输入分布偏移与长前瞻机制**：实证指出了 $\mathrm{NON}$ 训练分布与推理修正分布超过 $50\%$ 的偏移鸿沟，证明在确定性 PDE 中加长可微前瞻步数（高达 128 步）比单纯扩增 10 倍网络参数或注入高斯输入噪声有效得多；同时在随机强迫 Burgers 方程中诚实划定了长前瞻依赖状态可预测性的清晰边界。
3. **打通显式时间演化与隐式线性迭代两类数值求解场景**：首次在共轭梯度泊松求解器上剖析了“损失中求解器（$\mathrm{SOL}_{\mathrm{DIV}}$）”因忽略边界误差全局传播而拖慢收敛的机理，展示了“学习初值 + 可微迭代反传 + 传统求解器收尾”这一兼具加速与严格收敛保证的混合算法形态。
4. **验证了黑箱高阶参考求解器兼容性与显著工程加速潜力**：证明参考流形解无需可微且可采用不同高阶数值格式（如二阶对流—反射投影），只需构建轻量可微粗求解器作为骨干即可在三维非定常流动中实现 $>68\times$ 的加速。

---

## 5. 局限与适用边界

1. **高度依赖系统动力学的确定性与可预测性**：如强迫 2D Burgers 实验所示，当系统受不可观测的随机外部强迫主导时，从当前状态难以预判多步后的演化轨迹，长前瞻可微展开的优势随之消失，退化至接近单步监督水平。
2. **要求构建可微粗网格源求解器，工程迁移存在门槛**：虽然参考求解器可为黑箱，但训练仍依赖能够高效反向传播梯度的粗网格可微求解器 $\mathcal{P}_s$；正如作者在 Broader Impact 中指出，科学与工程界大量既有遗留求解器基于 FORTRAN 等非可微语言编写，将其核心步重构为可微算子或手写伴随梯度（如压力投影自定义梯度）仍有较高工程成本。
3. **长前瞻展开的训练显存/时间开销与初期发散风险**：前向展开 $n$ 步并反向传播 $n-1$ 次使单次迭代计算与显存随 $n$ 线性增长，在三维大网格下受限于算力（如三维尾流仅能展开至 $\mathrm{SOL}_{16}$）；且训练初期易因过大修正导致 PDE 数值发散，必须依赖短前瞻预训练（如 $\mathrm{SOL}_2$ 或 $\mathrm{SOL}_8$）的课程式策略。
4. **规则欧拉网格与固定空间缩放的局限**：本文五个实验全部建立在均匀结构化欧拉网格（交错网格）与全卷积网络（ResNet / U-Net）上，映射算子 $\mathcal{T}$ 仅采用规则双/三线性降采样，尚未在复杂曲面贴体网格、非结构网格、自适应加密网格或变几何边界流场中验证。
5. **硬件平台对比的口径限制与局部修正的守恒性质**：性能测试中参考求解器运行于 CPU（OpenMP）而混合求解器运行于 GPU（TensorFlow），跨硬件架构对比会放大表观加速比（作者亦坦承性能测试为初步结果）；此外，由于网络直接向速度场施加无硬约束加性修正，在强非线性或极端 OOD 区域仍可能轻微偏离无散度或能量守恒（实际依赖下一步粗求解器中的压力投影重新拉回约束流形）。

---

## 6. 核心相关文献与学术脉络

本文处于“**可微物理（Differentiable Physics）与混合神经数值求解器**”发展的里程碑位置，将前人“数据驱动离散格式”与“物理约束残差损失”推进至“跨多步迭代的求解器闭环交互”：

1. **Bar-Sinai et al. (PNAS 2019)，*Learning data-driven discretizations for partial differential equations***：提出用神经网络在粗网格上学习数据驱动的空间有限差分模板以逼近高精度 PDE 演化，是最早系统面向粗网格离散误差补偿的代表工作。本文直接将其一维强迫 Burgers 基准推广至二维，不仅解释了前作中多步展开收效甚微的根源（随机外力破坏可预测性），更在无外力及三维流体基准上补齐了长前瞻可微训练的决定性证据。
2. **Tompson et al. (ICML 2017)，*Accelerating Eulerian fluid simulation with convolutional networks***（及 PINN 与深度伽辽金方法 Deep Galerkin Method，DGM；Raissi et al., 2018；Sirignano & Spiliopoulos, 2018）：以最小化离散散度/PDE 方程残差作为无监督物理损失训练卷积网络替代压力泊松求解。本文将其归类为“损失中求解器（$\mathrm{SOL}_{\mathrm{DIV}}$）”并实施对照实验，揭示了仅靠局部残差损失会残留边界全局误差、严重拖累迭代求解器收敛的盲区，从而在方法论上完成了从“loss 级物理约束”到“solver 迭代级闭环反传”的跃迁。
3. **Holl, Koltun & Thuerey (ICLR 2020)，*Learning to control PDEs with differentiable physics*（$\Phi_{\mathrm{Flow}}$）与 Sanchez-Gonzalez et al. (ICML 2020)，*Learning to simulate complex physics with graph networks*（GNS）**：前者提供了本文实验依托的端到端可微流体求解器框架 $\Phi_{\mathrm{Flow}}$，用于多尺度 PDE 最优控制，本文将其拓展为面向通用离散误差修正的混合前向求解框架；后者针对自回归图网络仿真器的长时程误差累积问题提出向输入注入随机噪声的稳定策略，本文在欧拉 PDE 网格下对其进行了直接消融对比，证明跨多步可微物理求解器反传比随机加噪在精度与稳定性上更具根本优势。

---

## 7. 文献库关联

- **方法比较（离散求解器在环修正 vs. 连续动力学最小范数增强）**：[[Augmenting Physical Models with Deep Networks for Complex Dynamics Forecasting|APHYNITY (Yin et al., 2021)]] 面向**方程本身不完备**的连续时间动力学系统，通过带最小范数约束的加性分解 $F = F_p + F_a$ 与伴随法可微常微分方程（Ordinary Differential Equation，ODE）积分，实现缺失物理补偿与无偏物理参数辨识；而本文假定控制 PDE 形式已知、聚焦**粗网格数值离散误差**，通过离散时间步交替耦合 $(\mathcal{P}_s \mathcal{C})^n$ 与长前瞻可微物理反传消除自回归分布偏移。两者分别刻画了“方程级物理缺失”与“离散级数值截断”两类混合神经物理建模的核心范式。
- **机制合流（可微物理求解器嵌入训练闭环）**：[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] 将神经网络残差嵌入边界元法（Boundary Element Method，BEM）的基本解核函数中，并通过可微线性系统求解与自动微分从高保真 CFD 数据中学习可压缩气动核；两者共享“保留低成本物理求解器骨架、借由可微求解器反向传播端到端训练神经修正项”的核心机制，区别在于前者修改算子内部核函数、后者在迭代状态步之间施加外置残差修正或初始猜测。
- **方法比较（多步闭环在线修正 vs. 离线闭合回归与一步场反演）**：[[Closure Modeling for Three-Dimensional Integral Boundary Layer Using Physics-Constrained Neural Network and Model Inversion|Zhang, Drela et al. (2022)]] 面向三维积分边界层（Integral Boundary Layer，IBL）采用带物理对称硬约束的前馈神经网络回归离线闭合关系，并辅以一步式场反演标定湍流耗散系数，本质上更接近于本文定义的离线/预计算范式；本文关于分布偏移与求解器在环梯度的剖析为理解离线闭合模型耦合进迭代流体求解器时的潜在失配与改进路径提供了直接参照。
- **互补模块（瞬态欧拉迭代修正 vs. 稳态三维体场多保真代理）**：[[Multifidelity Graph Neural Networks for 3D Flow Prediction in Aircraft Design Optimization|Sperry, Bryson & Hwang (2026)]] 在面向大规模梯度多学科设计优化（Multidisciplinary Design Optimization，MDO）的稳态三维流场预测中，将低保真面元法或欧拉求解器嵌入多尺度图神经网络（Graph Neural Network，GNN）进行单步残差校正向雷诺平均纳维—斯托克斯（Reynolds-Averaged Navier–Stokes，RANS）流场逼近；本文则系统解决了**瞬态多步迭代**与**线性求解器内循环**中的误差累积与分布偏移难题，二者在稳态空间多保真修正与瞬态/迭代可微闭环修正两个维度形成互补。
- **所属主题专题页**：[[神经网络与物理场算子]]
- **跨主题关联专题页**：[[势流面元法与可微伴随]]（与可微物理求解器、自定义压力投影伴随梯度及迭代线性系统加速机制高度呼应）
