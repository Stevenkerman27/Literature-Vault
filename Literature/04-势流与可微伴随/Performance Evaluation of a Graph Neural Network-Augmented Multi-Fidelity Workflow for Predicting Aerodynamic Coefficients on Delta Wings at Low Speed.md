---
title: Performance Evaluation of a Graph Neural Network-Augmented Multi-Fidelity Workflow for Predicting Aerodynamic Coefficients on Delta Wings at Low Speed
authors:
  - Yiren Shen
  - Juan J. Alonso
year: 2025
venue: "AIAA SCITECH 2025 Forum, AIAA 2025-2360"
doi: "10.2514/6.2025-2360"
url: "https://doi.org/10.2514/6.2025-2360"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Shen2025_VortexNet_DeltaWingWorkflow.pdf"
status: read
tags:
  - literature
  - multi-fidelity
  - surrogate-model
  - graph-neural-network
  - vortex-lattice-method
  - delta-wing
  - conceptual-design
  - supersonic-transport
  - low-speed-aerodynamics
  - stability-derivatives
---

> [!abstract] 摘要译述
> 在超音速运输机（Supersonic Transport，SST）概念设计中，起飞与着陆阶段的高迎角（Angle of Attack，AOA）会诱发涡升力与流动分离等复杂气动现象，使得稳定且高效的气动设计极具挑战性。现有分析方法普遍面临保真度与计算成本的权衡：计算流体力学（CFD）等高保真（High-Fidelity，HF）方法精度高，但在优化闭环中的计算开销过大；涡格法（Vortex Lattice Method，VLM）等低保真（Low-Fidelity，LF）方法计算迅速，却无法刻画非线性流动物理。针对这一缺口，本文提出一种多保真概念设计分析工作流，将基于图神经网络（Graph Neural Network，GNN）的代理模型集成至 VLM 中，以提升低保真工具的分析保真度。该代理模型学习低保真与高保真压力场之间的差异，从而能够高效、准确地计算任意关注气动量（Quantities of Interest，QOIs）。在包含多种三角翼几何外形的数据集上进行评估时，与单独使用 VLM 相比，所提出的工作流在升力系数、阻力系数和俯仰力矩系数的归一化均方根误差（Normalized Root Mean Square Error，NRMSE）上实现了约 5 倍的降低。结果还展示了该工作流在新来流条件与未见机翼几何上的泛化能力，同时也指出了其在测试集不同构型间预测精度方差方面的局限。总体而言，该工作流为概念设计阶段提供了兼具高效率与高保真度的气动评估框架。

# 一句话定位

本文将预训练的场预测图神经网络代理模型 `VortexNet` 无缝嵌入开源概念设计环境 `SUAVE` 的涡格法模块，构建了一套“离线 RANS 投影训练 + 在线 VLM 载荷替换”的端到端多保真气动分析工作流，并在孤立三角翼家族上系统定量拆解了**认知离散误差**与**代理建模误差**，全面评估了积分气动系数（$C_L$、$C_D$、$C_M$）及纵向俯仰刚度（$\partial C_M / \partial \alpha$）在插值、外推与未见几何上的精度边界。

---

## 1. 问题与动机

新一代超音速运输机（Supersonic Transport，SST）不仅要满足高马赫数巡航效率和低音爆目标，还必须在低速起降阶段满足严格的稳定性与控制（Stability and Control，S&C）约束。美国国家航空航天局（National Aeronautics and Space Administration，NASA）资助的低速超音速构型（Supersonic Configurations at Low Speeds，SCALOS）项目正是围绕该矛盾展开：大后掠三角翼/双三角翼在起降大迎角（Angle of Attack，AOA）下会出现显著的**前缘涡升力（vortex lift）、涡破裂（vortex breakdown）与大尺度流动分离**，使巡航优化与低速静/动稳定性目标剧烈冲突。在概念设计阶段尽早引入纵向静稳定性约束（如俯仰刚度 $\partial C_M / \partial \alpha$ 及静裕度），是避免后期返工的关键。

然而，在多学科设计优化（Multidisciplinary Design Optimization，MDO）闭环中评估高迎角力与力矩导数时，传统气动工具存在难以调和的**保真度—成本权衡（fidelity-cost trade-off）**：

- **飞行试验与风洞/水洞试验**：保真度最高，但成本与周期在概念设计大范围构型探索中完全不可行。
- **分离涡模拟（Detached Eddy Simulation，DES）与雷诺平均纳维—斯托克斯（Reynolds-Averaged Navier-Stokes，RANS）CFD**：DES 能精确捕捉涡破裂位置，RANS 在 $15^\circ$ 迎角内也能较准确预测 SCALOS 类构型的俯仰力矩系数 $C_M$，但两者在高维几何大幅变形的优化闭环中计算代价仍过高。
- **涡格法（Vortex Lattice Method，VLM）与半经验修正**：VLM 求解极快，但基于无黏、附着势流假设，无法刻画非线性涡流与分离；虽然可叠加 Polhamus 前缘吸力类比（Polhamus suction analogy）估算涡升力，但此类半经验模型具有强工况/构型依赖性，在宽迎角范围内仍难以捕捉 SCALOS 类构型的力矩导数变化趋势。
- **传统标量代理模型**：多项式混沌展开（Polynomial Chaos Expansion，PCE）、层级克里金（Hierarchical Kriging）等方法虽然能接入 MDO，但通常只针对预先固定的一组标量关注量（Quantities of Interest，QOIs）建模——一旦设计流程新增新的关注量，就必须重新训练代理模型，且无法向工程师提供用于物理诊断的表面流场分布。

针对上述局限，同一课题组在姊妹篇 [[VortexNet A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions|VortexNet (Shen et al., 2025a)]]（`AIAA 2025-0494`）中提出了面向概念设计网格数据结构的 GNN 多保真场代理模型 `VortexNet`，将 VLM 面板局部载荷系数 $\Delta C_p^{LF}$ 修正为准高保真载荷分布 $\Delta C_p^{\text{pred}}$。**但姊妹篇仅停留在表面载荷场预测本身，尚未回答工程概念设计最关心的问题：将 `VortexNet` 集成进 MDO 软件后，由预测场 $\Delta C_p^{\text{pred}}$ 积分得到的升力、阻力、俯仰力矩系数以及俯仰刚度导数究竟有多准确？误差究竟来自网格投影离散还是神经网络本身？在超迎角外推和未见几何插值下的失效边界在哪里？** 这正是本文（`AIAA 2025-2360`）的核心研究动机。

---

## 2. 方法论：SUAVE-VortexNet 多保真概念设计工作流

本文与姊妹篇 `AIAA 2025-0494` 存在明确分工：后者聚焦 GNN 架构、消息传递机制与表面压力场重建；本文则聚焦**端到端概念设计多保真工作流的系统集成与积分气动系数评估**，将低保真概念设计套件 `SUAVE`、参数化几何工具 `OpenVSP`、网格生成软件 `Pointwise`、高保真偏微分方程（Partial Differential Equation，PDE）求解器 `SU2` 与预训练代理模型 `VortexNet` 耦合为统一分析链路。

### 2.1 低保真求解器：SUAVE 中的涡格法（VLM）

低保真模块采用开源概念级飞行器设计环境 `SUAVE` 内置的 Python 版 `VORLAX` 涡格法求解器，用于模拟经过压缩性修正的无黏附着流。机翼由位于中弧面上的无限薄面元离散，每个面元在 $1/4$ 弦长处布置附着涡并向无穷远延伸形成马蹄涡，控制点 $[x_c, y_c, z_c]$ 位于 $3/4$ 弦长处。

根据毕奥—萨伐尔定律（Biot-Savart Law），单根强度为 $\Gamma_n$、长度为 $c$ 的涡丝在空间点产生的诱导速度为：

$$
\mathbf{v} = \frac{\Gamma_n}{4\pi} \int_c \frac{d\mathbf{l} \times \mathbf{r}}{r^3}
$$

**通俗解释：** 该式描述涡丝对周围流场的“搅动”作用：$\Gamma_n$ 是第 $n$ 个面元的环量（涡丝强度），$d\mathbf{l}$ 是涡丝微元切向量，$\mathbf{r}$ 是从涡丝指向空间观测点的位置向量，$r = |\mathbf{r}|$ 是两者距离。它表明诱导速度与涡强成正比、随距离平方衰减，且方向垂直于涡丝与连线构成的平面。

对于由 $N$ 个马蹄涡面元组成的系统，对所有面元在控制点 $m$ 处的诱导速度线性叠加，并施加物面与尾迹无穿透边界条件 $\mathbf{n} \cdot \mathbf{v} = 0$，可组装为关于全部面元涡强向量 $\boldsymbol{\Gamma}$ 的线性方程组：

$$
\mathbf{v}_m = \sum_{n=1}^{N} C_{m,n} \Gamma_n, \qquad AIC\,\boldsymbol{\Gamma} = RHS
$$

**通俗解释：** $C_{m,n}$ 是仅由几何位置决定的几何影响系数，表示单位强度的第 $n$ 个马蹄涡在第 $m$ 个控制点产生的诱导速度；将各控制点法向无穿透条件组合后，得到气动影响系数矩阵（Aerodynamic Influence Coefficient matrix，$AIC$）与自由来流法向分量决定的右端向量（Right-Hand Side，$RHS$）。求解该线性方程组即可一次解出所有面元的环量分布 $\boldsymbol{\Gamma}$。

求得诱导速度分量 $u, v$ 后，面元压力系数（对无限薄面元即上下翼面局部载荷压差系数 $\Delta C_p$）按线化公式计算：

$$
C_p = -\frac{2}{q_\infty^2} (U_\infty u + V_\infty v)
$$

**通俗解释：** 其中 $U_\infty, V_\infty$ 是自由来流速度向量分量，$q_\infty$ 在原文中被记为自由来流速度幅值（注：标准压力系数定义为 $C_p = (P - P_\infty)/q_\infty$，此处按原文记号保留，表示由线化伯努利关系从扰动速度换算得到的表面压差载荷）。因为采用零厚度中弧面面元，该式算出的 $C_p$ 直接等价于上下翼面压差局部载荷系数 $\Delta C_p^{LF}$。

随后，`SUAVE` 将各面元法向载荷 $\Delta C_p$ 叠加求和，分解到垂直于来流（升力 $C_L$）和平行于来流（阻力 $C_D$）方向，并叠加侧滑角与 Polhamus 前缘吸力修正。**需要特别指出一个关键物理边界**：VLM 对无黏薄面元积分得到的阻力本质上仅为**诱导阻力系数 $C_{D,i}$**（不含黏性摩阻与厚度压差阻力），文中为便于多保真对比统一记作 $C_D$，这一定义差异直接导致了后续实验中 $C_D$ 出现显著的认知离散误差。本文在所有算例中均采用 **$30 \times 30$ 面元划分**（共 900 个面板）：展向采用余弦加密分布（cosine spacing），弦向采用均匀分布（even spacing），并对前缘面元开启 Polhamus 吸力类比修正。

### 2.2 高保真求解器：SU2 RANS CFD 与表面压力投影

高保真数据由开源多物理场套件 `SU2` 求解三维定常可压缩 RANS 方程获得：

$$
\begin{aligned}
&\mathcal{R}(U) = \frac{\partial U}{\partial t} + \nabla \cdot \bar{F}^c(U) - \nabla \cdot \bar{F}^v(U, \nabla U) = 0, \\
&U = [\rho, \rho \bar{v}, \rho E]^T, \quad
\bar{F}^c = \begin{bmatrix} \rho \bar{v} \\ \rho \bar{v} \otimes \bar{v} + \bar{\bar{I}} p \\ \rho E \bar{v} + p \bar{v} \end{bmatrix}, \quad
\bar{F}^v = \begin{bmatrix} 0 \\ \bar{\bar{\tau}} \\ \bar{\bar{\tau}} \cdot \bar{v} + \kappa \nabla T \end{bmatrix}
\end{aligned}
$$

**通俗解释：** 这是可压缩流体的质量、动量与能量守恒控制方程组。$U$ 是守恒变量向量，包含密度 $\rho$、动量 $\rho \bar{v}$（其中 $\bar{v}=[u,v,w]^T$ 为三维速度）和单位质量总能 $\rho E$；$\bar{F}^c$ 表示对流通量（流体宏观运动输运与静压 $p$ 作用，$\bar{\bar{I}}$ 为单位张量），$\bar{F}^v$ 表示黏性通量（黏性应力张量 $\bar{\bar{\tau}}$ 与热传导项 $\kappa \nabla T$，原文质量方程黏性项写作占位符 `·` 即 0）。定常收敛时时间导数项趋零，残差 $\mathcal{R}(U)=0$。

方程由理想气体状态方程与牛顿流体黏性应力本构关系封闭：

$$
p = (\gamma - 1)\rho \left( E - 0.5 (\bar{v} \cdot \bar{v}) \right), \qquad \bar{\bar{\tau}} = \mu \left( \nabla \bar{v} + \nabla \bar{v}^T \right) - \frac{2}{3}\mu \bar{\bar{I}} (\nabla \cdot \bar{v})
$$

**通俗解释：** 第一式由比热比 $\gamma$、密度和内能（总能减去动能）求得静压 $p$；第二式给出与速度梯度相关的黏性剪应力张量 $\bar{\bar{\tau}}$。层流动力黏度 $\mu_d$ 由萨瑟兰公式（Sutherland's law）计算，导热系数 $\kappa = \mu c_p / Pr$（$c_p$ 为定压比热容，$Pr$ 为普朗特数）。在 RANS 框架下遵循 Boussinesq 假设，有效黏度为层流黏度 $\mu_d$ 与湍流涡黏度 $\mu_t$ 之和。

**高保真 CFD 数值与网格配置（可复现细节）：**
- **湍流模型**：带旋转与曲率修正的一方程 Spalart-Allmaras（SA）模型（Spalart-Shur 修正，简称 SA-RC），在可控成本下较好地预测定常大迎角涡流效应。
- **离散与收敛**：对流项采用 Jameson-Schmidt-Turkel（JST）中心差分格式；时间推进采用带自适应库朗—弗里德里希斯—勒维数（Courant-Friedrichs-Lewy，CFL）的隐式格式；收敛判据采用基于阻力系数 $C_D$ 的柯西（Cauchy）判据——连续 100 次迭代内 $C_D$ 变化量小于 $1 \times 10^{-4}$。
- **计算域与网格**：远场计算域在机翼上下游各延伸约 **46 倍根弦长**；使用 `Pointwise` 脚本化生成非结构/各向异性边界层网格（T-Rex 算法），物面网格相对真实几何的最大偏差 $< 1 \times 10^{-5}\,\text{m}$，机翼绝大部分区域满足 $y^+ < 1$（仅翼尖后缘附近局部略高），确保边界层解析精度；物面为无滑移绝热壁面，远场为基于特征线的远场边界条件。

**HF 到 LF 的垂向压力投影（训练标签构造）：**
由于 CFD 表面网格远密于 $30 \times 30$ 的 VLM 面板网格，为减小图神经网络的图规模并使标签与 VLM 数据结构对齐，本文通过垂向 $(x,y)$ 投影将高保真表面压力标准化为与 VLM 同维度的局部载荷系数向量 $\Delta C_p^{HF} \in \mathbb{R}^{30 \times 30}$：

$$
\begin{aligned}
&\Delta C_p^{HF} = C_{p,\text{lower}}^{HF} - C_{p,\text{upper}}^{HF}, \\
&C_{p,\text{side}}^{HF} = \frac{1}{q_{\text{ref}}} \left[ \frac{\sum_{i \in \mathcal{I}} \delta_{\text{side}}(i) P_i A_i}{\sum_{i \in \mathcal{I}} \delta_{\text{side}}(i) A_i} \right]_{\mathcal{I}=1}^{N}, \qquad
\delta_{\text{lower}}(i) = \begin{cases} 1 & \text{if } z_i < 0, \\ 0 & \text{otherwise}. \end{cases}
\end{aligned}
$$

**通俗解释：** 对第 $\mathcal{I}$ 个 VLM 面板（共 $N=900$ 个），集合 $\mathcal{I}$ 收集所有垂向 $(x_i, y_i)$ 坐标落在该面板边界内的 CFD 表面单元 $i$；利用上下表面掩码 $\delta_{\text{side}}(i)$（例如下表面判据为 $z_i < 0$，上表面反之）将单元分离后，按单元面积 $A_i$ 对局部压力 $P_i$ 做面积加权平均，再除以自由来流动压参考值 $q_{\text{ref}}$ 得到该面板上、下表面的等效压力系数（注：原文公式中直接写作 $P_i/q_{\text{ref}}$，工程计算中对应相对远场静压的表压 $P_i - P_\infty$），最后下表面减去上表面即得高保真面板载荷标签 $\Delta C_p^{HF}$。该投影操作在显著压缩图规模的同时，也引入了不可通过神经网络训练消除的离散投影误差。

### 2.3 图神经网络场代理模型（VortexNet）与图特征构造

代理模型 `VortexNet` 将 VLM 的 $30 \times 30$ 面板网格直接转化为图（Graph）数据结构，学习从 $\Delta C_p^{LF}$ 到 $\Delta C_p^{HF}$ 的残差/映射关系，输出每个面板的准高保真预测载荷 $\Delta C_p^{\text{pred}}$：

- **图拓扑结构**：每个 VLM 面板的控制点对应图中的一个**节点（node）**，按结构化面板的 **4-邻域连通模式（4-node connectivity）**建立**边（edge）**。
- **边特征（Edge Features）**：相邻两个面板控制点之间的欧氏距离。
- **节点特征（Node Features）**：由几何特征与流动特征拼接而成：
  - *几何特征*（均在面板控制点处求值）：控制点物理坐标 $x_c, y_c\,[\text{m}]$、局部机翼厚度 $[\text{m}]$（上下翼面垂直距离）、局部上下表面曲率 $[\text{m}^{-1}]$ 及局部表面斜率。
  - *流动特征*：迎角 $\alpha\,[\text{rad}]$、来流马赫数 $Ma$、雷诺数 $Re$，以及该面板的 VLM 低保真局部载荷系数 $\Delta C_p^{LF}$。
- **输出**：每个节点（面板）的预测局部载荷系数 $\Delta C_p^{\text{pred}}$。

### 2.4 端到端离线—在线多保真工作流集成

![[assets/shen-2025-vortexnet-workflow/论文中图1_SUAVE多保真工作流框图.png]]
*图 1：集成到 `SUAVE` 概念设计环境中的多保真气动系数增强工作流框图（原文 Fig. 1）。浅金色模块表示 MDO 在线评估阶段，浅蓝色模块表示代理模型训练的离线数据生成阶段，箭头旁文字标示各步骤调用的软件工具。*

整个工作流在 `SUAVE` 参数化飞行器定义与 `Vortex_Lattice` 分析配置完成后，分叉为**离线训练分支**与**在线推理分支**：

1. **离线阶段（蓝色分支）**：
   - 通过 `SUAVE` 内置的 `OpenVSP` 应用程序接口（Application Programming Interface，API）导出三维几何模型；
   - 使用脚本化的 `Pointwise` 自动生成高质量表面与体网格（T-Rex 边界层网格）；
   - 导出为 `SU2` 网格格式并运行 RANS 求解，获得收敛的表面压力场 $C_p$；
   - 将 CFD 表面压力投影至 VLM 面板网格得到 $\Delta C_p^{HF}$，同时从在线 VLM 分支记录 $\Delta C_p^{LF}$（以及原文提及用于 `VortexNet` 训练的 $AIC$ 矩阵与 $RHS$ 向量），共同训练 `VortexNet`。
2. **在线阶段（金色分支）**：
   - 对任意新几何或新工况运行 `SUAVE` 的 VLM 计算，得到面板几何与 $\Delta C_p^{LF}$；
   - 在菱形决策节点 `Surrogate?` 处，用户可按需开关代理增强：若开启，则调用预训练 `VortexNet` 将 $\Delta C_p^{LF}$ **原位替换（in-place replacement）**为 $\Delta C_p^{\text{pred}}$；
   - **关键工程优势**：原位替换完全不破坏 `SUAVE` 原有的 `Vortex_Lattice` 后处理与优化接口，所有既有气动力/力矩积分模块（$C_L$、$C_D$、$C_M$ 及其他任意气动导数）和一阶优化器均可零改动直接复用，且在线评估耗时与单独运行 VLM 相当。

---

## 3. 实验设置与评估协议

### 3.1 参数化三角翼数据集与几何设计空间

由于整机 SCALOS 构型几何复杂，本文聚焦于决定其低速涡流特性的核心部件——**孤立三角翼（isolated Delta wings）**。几何由两个关键设计参数定义：**翼根翼型（NACA 4 位数系列）**与**前缘后掠角**；所有构型均保持根弦长恒定为 $0.65\,\text{m}$，翼展随后掠角相应变化。

- **训练/测试基准库（15 个三角翼）**：5 种根翼型（NACA 0010、NACA 0016、NACA 0024、NACA 2416、NACA 4416，覆盖厚度比 $10\% \sim 24\%$ 与弯度 $0\% \sim 4\%$）$\times$ 3 种前缘后掠角（$55^\circ$、$65^\circ$、$75^\circ$）。
- **来流工况采样**：对每个几何采用拉丁超立方抽样（Latin Hypercube Sampling，LHS）抽取 **40 组**自由来流工况，边界为 $\alpha \in [0^\circ, 20^\circ]$、$Ma \in [0.35, 0.5]$、$Re \in [6.5 \times 10^6, 1.0 \times 10^7]$。
- **总样本量与划分**：共生成 $15 \times 40 = 600$ 组配对的 LF/HF 样本，随机按 **70%（420 样本）训练 / 30%（180 样本）测试**划分。

### 3.2 误差来源拆解与定量评估指标

本文首次在工作流层面将多保真代理预测的总误差明确拆解为两类来源：
1. **认知离散误差（Epistemic Discretization Error）**：将精细 CFD 表面压力投影至 $30 \times 30$ 零厚度 VLM 面板，并用 VLM 积分器计算气动系数所引入的系统偏差（即由 $\Delta C_p^{HF}$ 积分得到的 Projected CFD 结果与 SU2 直接积分的 CFD Ground Truth 之间的差距）。**该误差是当前工作流精度的理论下界**，无法通过神经网络调参消除，只能通过加密面板或改进投影与阻力集成方式降低。
2. **代理建模误差（Surrogate Modeling Error）**：`VortexNet` 预测的 $\Delta C_p^{\text{pred}}$ 与投影真值 $\Delta C_p^{HF}$ 之间的拟合误差，可通过模型训练与超参数优化降低。

为此定义两项误差指标：单样本表面积分**相对误差（Relative Error）**与跨工况汇总的**归一化均方根误差（NRMSE）**：

$$
\text{Relative Error} = \frac{\int_S \Delta C_p^{\text{pred}}\, dS}{\int_S \Delta C_p^{HF}\, dS} - 1
$$

**通俗解释：** 其中 $\int_S (\cdot)\, dS$ 表示在全部 VLM 面板表面 $S$ 上的积分。该式衡量由代理模型预测载荷积分得到的单个样本气动系数，相对于投影高保真载荷积分参考值的百分比偏差；当小迎角下分母参考值趋近于零时，该指标会出现显著放大的离群值。

$$
\text{NRMSE}(f^{\text{method}}) = \frac{1}{\overline{f^{\text{HF}}}} \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left( f_i^{\text{method}} - f_i^{\text{HF}} \right)^2}
$$

**通俗解释：** $f_i^{\text{method}}$ 是某种评估方法（VLM、VortexNet 或 Projected CFD）在第 $i$ 个工况点算出的气动系数（$C_L$、$C_D$ 或 $C_M$），$f_i^{\text{HF}}$ 是对应的高保真参考值（测试 1 中为 Projected CFD，测试 2 和 3 中为 SU2 直接 CFD），$\overline{f^{\text{HF}}}$ 为该组样本高保真参考值的均值，$N$ 为样本总数。用参考均值归一化后，不同量级的 $C_L$、$C_D$、$C_M$ 误差可以直接在同一百分比标尺下横向比较。

### 3.3 三层渐进式基准评估协议

此外，针对静态纵向稳定性核心指标**俯仰刚度 $\partial C_M / \partial \alpha$**，由于孤立机翼缺乏机身/尾翼/发动机以确定真实重心，本文统一取**机翼顶点（wing apex）**为力矩参考点；鉴于 $2^\circ$ 迎角采样步长直接做有限差分会引入较大截断误差，本文先对各方法离散 $C_M(\alpha)$ 散点拟合**三次连续可微单变量样条（third-order univariate spline）**，再对分段三次多项式解析求导得到 $\partial C_M / \partial \alpha$。

| 测试层级 | 评估目标 | 几何集合 | 工况设置 | 真值参考 |
| --- | --- | --- | --- | --- |
| **Test 1（训练集分布测试集）** | 单独隔离并量化**代理建模误差**（最佳工况表现） | 15 个已知三角翼 | 180 个留出 LHS 样本（$\alpha \in [0^\circ, 20^\circ]$，$Ma \in [0.35, 0.5]$，$Re \in [6.5, 10]\times 10^6$） | Projected CFD（$\Delta C_p^{HF}$ 积分） |
| **Test 2（已知几何 + 未知来流与外推）** | 联合量化**认知离散误差 + 建模误差**，检验迎角外推与 $\partial C_M/\partial \alpha$ | 15 个已知三角翼 | 固定 $Ma = 0.4, Re = 7.0 \times 10^6$，$\alpha \in [5^\circ, 25^\circ]$ 每 $2^\circ$ 一点（11 点/构型，$>20^\circ$ 为外推） | SU2 原始 CFD |
| **Test 3（未见几何 + 未知来流）** | 评估设计空间内的**几何插值泛化能力**与 $\partial C_M/\partial \alpha$ | 4 个未见插值三角翼（$60^\circ/70^\circ \times$ NACA 0013 / NACA 3416） | 同 Test 2（11 点/构型，$\alpha \in [5^\circ, 25^\circ]$，$>20^\circ$ 为外推） | SU2 原始 CFD |

---

## 4. 实验结果与定量分析

### 4.1 测试一：留出测试集上的代理建模误差（约 5 倍误差降幅）

在 180 个测试样本上对比代理模型积分结果与 Projected CFD 参考值：

- **相对误差特征**：$C_L$、$C_D$、$C_M$ 的平均相对误差分别为 **$8.62\%$、$8.93\%$、$7.94\%$**；最大相对误差分别为 $96.3\%$、$96.3\%$、$99.3\%$，全部出现在极小迎角工况（$\alpha = 0.07^\circ, Ma = 0.45, Re = 7.72 \times 10^6$），原因纯粹是参考值接近零导致分母效应。剔除极小迎角离群点后，三者相对误差分别严格落在 **$[-17.83\%, 13.74\%]$、$[-26.22\%, 13.74\%]$ 和 $[-19.95\%, 10.22\%]$** 区间内。统计分析表明，预测误差与 $Ma$ 和 $Re$ 几乎无相关性，主要受迎角 $\alpha$ 影响。

![[assets/shen-2025-vortexnet-workflow/论文中图3_测试集NRMSE热力图对比.png]]
*图 2：测试一中 15 种三角翼构型的 $C_L$、$C_D$、$C_M$ 归一化均方根误差（NRMSE）热力图对比（原文 Fig. 3）。上排为单独 VLM，下排为 VortexNet 增强工作流，参考真值为 Projected CFD（$\Delta C_p^{HF}$）。*

- **几何误差分布规律**：单独使用 VLM 时，误差随**翼型厚度增加而增大**（零厚度面元忽略厚度效应），并随**前缘后掠角增大而减小**（后掠角越大，前缘涡强度及后体受涡影响面积按 Hemsch & Luckring 规律减小，低展弦比机翼非线性效应较弱）。
- **约 5 倍精度提升**：VLM 的平均 NRMSE 分别为 $C_L: 29.1\%$、$C_D: 35.3\%$、$C_M: 32.0\%$（最大达 $47.1\%, 60.8\%, 63.4\%$）；而 `VortexNet` 工作流将平均 NRMSE 大幅降至 **$C_L: 7.2\%$、$C_D: 7.6\%$、$C_M: 6.8\%$**（最大仅 $11.8\%, 13.6\%, 13.7\%$），整体实现约 **5 倍**的误差削减。此外，模型在 16% 相对厚度根翼型（NACA 0016、2416、4416）上表现尤为出色，作者推测源于 5 种训练翼型中有 3 种均为 16% 厚度带来的数据密度优势。

### 4.2 测试二：未知来流、超迎角外推与误差源拆解（约 3 倍误差降幅）

当参考真值切换为 SU2 原始三维 CFD，并将迎角扫掠扩展至含外推区间（$20^\circ \sim 25^\circ$）的 $5^\circ \sim 25^\circ$ 时，各方法表现呈现出清晰的物理误差层次：

![[assets/shen-2025-vortexnet-workflow/论文中图4_未知来流误差分解NRMSE热力图.png]]
*图 3：测试二中 15 种已知几何在 $\alpha \in [5^\circ, 25^\circ]$ 下的 NRMSE 误差拆解热力图（原文 Fig. 4）。从上到下依次为 VLM、VortexNet 增强工作流与 Projected CFD 相对 SU2 原始 CFD 的误差。*

![[assets/shen-2025-vortexnet-workflow/论文中图8_55度后掠NACA0010气动系数极曲线.png]]
*图 4：强非线性代表构型（$55^\circ$ 后掠、NACA 0010 根翼型）在 $Ma=0.4, Re=7.0\times 10^6$ 下的 $C_L$、$C_D$、$C_M$ 随迎角变化极曲线（原文 Fig. 8）。黑色点划线标注训练集迎角上界 $\alpha=20^\circ$。*

1. **认知离散误差定位（Projected CFD vs CFD）**：平均 NRMSE 为 **$16.2\%$**，但分量极度不均——$C_L$ 仅 **$4.6\%$**、$C_M$ 仅 **$3.0\%$**，而 $C_D$ 高达 **$41.1\%$**。论文指出两大机理原因：
   - 表面投影误差主要集中在**机翼顶点与对称面中线附近**：展向余弦分布在翼尖加密，却导致翼根中心区面板偏大，对强压力梯度区产生过度平滑；
   - $C_D$ 误差远大于 $C_L/C_M$，根本原因是 VLM 积分器仅根据零厚度面板载荷计算诱导阻力 $C_{D,i}$，物理上无法对齐包含黏性摩阻与真实厚度压差阻力的三维 CFD 总阻力 $C_D$。
2. **多保真整体增益（VortexNet vs VLM）**：VLM 相对 CFD 的总平均 NRMSE 高达 **$51.1\%$**（$C_L: 28.1\%, C_D: 92.8\%, C_M: 32.3\%$）；`VortexNet` 工作流总平均 NRMSE 降至 **$17.5\%$**（$C_L: 13.4\%, C_D: 28.0\%, C_M: 10.9\%$），即便包含 $20^\circ \sim 25^\circ$ 外推区间，仍实现接近 **3 倍**的误差降低，且总误差已十分逼近投影离散误差下界（$16.2\%$）。值得注意的一个有趣现象是，`VortexNet` 的 $C_D$ 误差（$28.0\%$）反而低于 Projected CFD（$41.1\%$），从图 4 中段曲线可见，这是因为 `VortexNet` 在大迎角下略微低估总载荷，恰好部分抵消了薄面元法向力投影带来的高估阻力偏差。
3. **强非线性与俯仰刚度捕捉**：在涡升力和流动分离最剧烈的 $55^\circ$ 后掠翼上，CFD 明确出现最大升力系数 $C_{L,\max}$（NACA 0010 约 $21^\circ$、NACA 0016 约 $23^\circ$、NACA 2416 约 $19^\circ$，NACA 4416 在 $17^\circ$ 后升力线斜率显著下降）。如图 4 所示，VLM 持续线性外推导致大迎角严重失真，其俯仰刚度 $\partial C_M / \partial \alpha$ 偏差超过 2 倍；而 `VortexNet` 准确捕捉了升力饱和与力矩非线性拐点，在全部 $55^\circ$ 后掠翼上均趋势一致地复现了 $\partial C_M / \partial \alpha$ 演化。
4. **特定构型退化与外推失效**：
   - 在**高后掠 + 薄翼型**构型（$75^\circ$ NACA 0010 全部系数，以及 $65^\circ$ NACA 0010 的俯仰刚度）上，`VortexNet` 精度反而**劣于单独使用 VLM**。原因是此类细长薄翼非线性分离较弱，带 Polhamus 吸力修正的 VLM 本身已相当准确，而代理模型受训练集整体分布偏置影响，反而“过度注入”了非线性修正。
   - 在 $\alpha > 20^\circ$ 外推区，对 $65^\circ$（NACA 0010/2416/4416）与 $75^\circ$（NACA 0010/4416），`VortexNet` 会在预测场 $\Delta C_p^{\text{pred}}$ 中虚假产生后体流动分离，导致 $C_{L,\max}$ 提前出现、$C_L$ 偏低而 $C_M$ 与 $\partial C_M / \partial \alpha$ 偏高。

### 4.3 测试三：未见几何插值泛化能力（2.6 倍误差降幅）

在 4 个从未参与训练的设计空间内插几何（$60^\circ$ NACA 0013、$60^\circ$ NACA 3416、$70^\circ$ NACA 0013、$70^\circ$ NACA 3416）上执行相同的 $\alpha \in [5^\circ, 25^\circ]$ 极曲线与俯仰刚度测试：

![[assets/shen-2025-vortexnet-workflow/论文中图6_未见几何俯仰刚度泛化对比.png]]
*图 5：测试三中 4 个未见插值三角翼构型的俯仰刚度 $dC_M/d\alpha$ 对比（原文 Fig. 6）。列为前缘后掠角 $60^\circ$ 与 $70^\circ$，行为根翼型 NACA 0013 与 NACA 3416；蓝/红/绿/橙曲线分别对应 VLM、Projected CFD、VortexNet 与 SU2 CFD，虚线为 $\alpha=20^\circ$ 外推界。*

- **无显著几何泛化衰减**：4 个未见构型上，Projected CFD 离散误差平均为 **$15.3\%$**（$C_L: 4.1\%, C_D: 40.1\%, C_M: 1.9\%$）；`VortexNet` 工作流平均 NRMSE 为 **$16.9\%$**（$C_L: 13.9\%, C_D: 25.3\%, C_M: 11.3\%$）；单独 VLM 为 **$43.1\%$**（误差是代理工作流的 **2.6 倍**）。`VortexNet` 与 Projected CFD 之间的差距几乎与测试二持平，证明工作流在粗采样数据库支撑的设计空间内插探索中保持稳定泛化。
- **俯仰刚度趋势**：在训练集迎角范围内（$\alpha \le 20^\circ$），如图 5 所示，`VortexNet` 准确跟踪了 CFD 的俯仰刚度大小与变化趋势，远优于系统性偏负（过度稳定假象）的 VLM；但在 $\alpha > 20^\circ$ 外推区仍表现出向上偏离（高估 $dC_M/d\alpha$）的系统趋势。

### 4.4 三项评估核心定量汇总表

| 测试集 | 参考真值 | 方法 | $C_L$ NRMSE | $C_D$ NRMSE | $C_M$ NRMSE | 综合平均 NRMSE | 相对 VLM 误差降幅 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Test 1**（180 留出样本） | Projected CFD | VLM | 29.1%（max 47.1%） | 35.3%（max 60.8%） | 32.0%（max 63.4%） | 32.1% | 基准 |
| **Test 1**（180 留出样本） | Projected CFD | **VortexNet 工作流** | **7.2%**（max 11.8%） | **7.6%**（max 13.6%） | **6.8%**（max 13.7%） | **7.2%** | **约 5×**（~4.5×） |
| **Test 2**（15 已知几何，含外推） | SU2 CFD | VLM | 28.1% | 92.8% | 32.3% | 51.1% | 基准 |
| **Test 2**（15 已知几何，含外推） | SU2 CFD | Projected CFD（误差下界） | 4.6% | 41.1% | 3.0% | 16.2% | — |
| **Test 2**（15 已知几何，含外推） | SU2 CFD | **VortexNet 工作流** | **13.4%** | **28.0%** | **10.9%** | **17.5%** | **约 3×**（2.9×） |
| **Test 3**（4 未见几何，含外推） | SU2 CFD | VLM | — | — | — | 43.1% | 基准 |
| **Test 3**（4 未见几何，含外推） | SU2 CFD | Projected CFD（误差下界） | 4.1% | 40.1% | 1.9% | 15.3% | — |
| **Test 3**（4 未见几何，含外推） | SU2 CFD | **VortexNet 工作流** | **13.9%** | **25.3%** | **11.3%** | **16.9%** | **2.6×** |

---

## 5. 关键贡献

1. **面向概念设计软件的即插即用多保真架构**：打通 `SUAVE`–`OpenVSP`–`Pointwise`–`SU2`–`VortexNet` 自动化离线/在线链路，通过面板局部载荷 $\Delta C_p^{LF} \to \Delta C_p^{\text{pred}}$ 的原位替换，在不改动原有气动后处理与优化接口的前提下，以接近 VLM 的在线开销实现了任意积分气动量（$C_L$、$C_D$、$C_M$ 与 $\partial C_M / \partial \alpha$）的准高保真评估。
2. **首次对场代理积分工作流完成误差源定量拆解**：严格区分了“CFD-to-VLM 投影及薄面元积分引入的认知离散误差”与“GNN 预测引入的代理建模误差”，明确指出 $C_D$ 误差（~41%）主要受限于 VLM 仅积分诱导阻力的物理公式与翼根余弦网格过粗，而非神经网络本身失效。
3. **建立覆盖插值、外推与未见几何的三层基准评估**：系统验证了该工作流在留出测试集（~5×）、未知来流及超迎角外推（~3×）和未见几何插值（2.6×）上的显著增益，同时首次针对低速静稳定性约束评估了样条解析俯仰刚度 $\partial C_M / \partial \alpha$ 的工程可用性。
4. **坦诚揭示失效工况与信任域需求**：明确识别出“大后掠薄翼型（如 $75^\circ$ NACA 0010）负增益”与“超迎角外推虚假后体分离”两类典型退化模式，为后续构建多保真信任域（trust regions）与误差界奠定了实证基础。

---

## 6. 局限性与适用边界

- **阻力积分的物理不完备性**：工作流将 $\Delta C_p^{\text{pred}}$ 送回 VLM 积分器计算 $C_D$，本质上只能得到无黏诱导阻力 $C_{D,i}$，缺失黏性摩阻与真实厚翼压差阻力，导致即便是完美无误差的投影 CFD 载荷也有 ~40%–41% 的 $C_D$ 误差；若用于总阻敏感的航程/起降性能精确优化，仍需额外叠加寄生阻力/摩阻模型或直接预测三维表面剪应力与真实曲面压力。
- **固定结构化面板与翼根投影损失**：展向余弦分布在翼根顶点区生成过大面元，对高梯度涡流压力区造成过度平均；且当前投影严格依赖单一孤立机翼的 $(x, y)$ 垂向投影与 $z_i < 0$ 上下表面分割，直接推广至带机身、垂尾、平尾或弯扭复杂的全机 SCALOS 构型时需重新设计投影与图拓扑机制。
- **构型相关的负增益风险（缺乏不确定性量化）**：在 $65^\circ/75^\circ$ NACA 0010 等强后掠薄翼构型上，代理模型因训练集偏置导致预测反不如 VLM；工作流目前缺少在线不确定性估计或自适应切换准则，无法自动判断在哪些设计点应信任代理模型、哪些点应退回 VLM 或触发高保真补点。
- **外推可靠性受限与 RANS 真值边界**：作为数据驱动回归模型，在 $\alpha > 20^\circ$ 外推区容易错误预测后体分离与提前失速，作者明确不建议在工程概念设计中直接外推，而应将训练集迎角范围覆盖完整目标包线；同时，参考真值本身基于定常 RANS（SA-RC），正如 Seraj & Martins 指出，其在极高迎角深失速/剧烈涡破裂区相对 DES 或风洞试验本身存在偏差。
- **设计空间仍较简化**：仅验证了 2 参数（根翼型 + 前缘后掠角）孤立三角翼家族，尚未覆盖双三角翼（double-delta）、折线前缘、展向扭转、舵面偏转及机身—机翼气动干扰。

---

## 7. 核心相关文献与学术脉络

本文处于“**超音速运输机低速涡流气动建模 $\to$ 面向稳定性约束的概念设计 MDO $\to$ 物理场图神经网络多保真代理**”三条研究脉络的交汇点：

1. **Polhamus (1966)** — *A Concept of the Vortex Lift of Sharp-Edge Delta Wings Based on a Leading-Edge-Suction Analogy*（NASA TN D-3767）：提出经典的前缘吸力类比理论，将尖前缘三角翼势流前缘吸力旋转 $90^\circ$ 等效为前缘分离涡升力。该模型长期被集成在 `VORLAX`/`SUAVE` 等 VLM 工具中作为低速大迎角非线性修正基准，但正如本文所证，其在宽迎角、带厚度/弯度变化及力矩导数预测上误差显著，是本文寻求数据驱动替代方案的直接起点。
2. **Seraj & Martins (2022)** — *Predicting the High-Angle-of-Attack Characteristics of a Delta Wing at Low Speed*（*Journal of Aircraft*, 59(4)）与 *Aerodynamic Shape Optimization of a Supersonic Transport Considering Low-Speed Stability*（AIAA 2022-2177）：系统验证了带旋转曲率修正的 SA RANS 模型在预测低速三角翼大迎角涡流及 SCALOS 类构型俯仰力矩特性（至 $15^\circ$ 迎角）上的精度与高迎角极限，确立了本文高保真数据库（SU2 SA-RC）的数值基准与稳定性约束 MDO 问题背景。
3. **Shen, Needels, & Alonso (2025a)** — *VortexNet: A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions*（AIAA 2025-0494）：本文的直接前序姊妹篇，提出了以 VLM 面板为节点、融合局部几何特征与低保真载荷 $\Delta C_p^{LF}$ 的 GNN 场预测模型 `VortexNet`；本文将其推进至 `SUAVE` 端到端工作流集成与积分气动系数/俯仰刚度评估，并直接启发了后续面向复杂双三角翼数据集与缩放律的系统研究。

---

## 8. 文献关联

- **直接继承与姊妹篇分工**：[[VortexNet A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions|VortexNet (Shen et al., 2025a)]] — 姊妹篇提出并验证了 `VortexNet` 的图网络架构与 $\Delta C_p$ 场预测能力；本文将其嵌入 `SUAVE` 概念设计工作流并系统评估积分气动系数（$C_L, C_D, C_M$）与俯仰刚度 $\partial C_M/\partial \alpha$ 的精度及误差来源。
- **后续拓展与规模化演进**：[[A Multi-Fidelity Double-Delta Wing Dataset and Empirical Scaling Laws for GNN-based Aerodynamic Field Surrogates|MF-VortexNet Scaling Laws (Shen & Alonso, 2026)]] — 针对本文在局限性中指出的“孤立单三角翼设计空间偏窄”与“需更广泛评估构型覆盖与数据规模效应”，后续工作将几何拓展至双三角翼并系统研究 GNN 多保真气动场代理的数据缩放律。
- **方法比较（低保真势流修正路线对比）**：[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] — 与本文在 VLM 求解完成后通过 GNN 在输出载荷场 $\Delta C_p$ 层面做外挂式多保真修正不同，Preston 等人从边界元/势流求解器内部核函数出发嵌入数据驱动修正，二者代表了“后处理场残差增强”与“求解器内核可微修正”两条互补路线。
- **互补模块（信任域与保守约束）**：[[An ensemble weighted average conservative multi-fidelity surrogate modeling method for engineering optimization|Conservative MF Surrogate]] — 本文指出在 $75^\circ$ NACA 0010 与超迎角外推区存在俯仰刚度高估与代理负增益风险，迫切需要信任域与误差界量化；保守多保真代理方法提供的安全裕度与不确定性校准思路与本工作流高度互补。
- **所属主题与交叉专题**：[[势流面元法与可微伴随]]（核心归属：VLM 气动影响系数矩阵、Polhamus 涡升力修正、面元压力投影边界与多保真势流增广工作流）、[[传统飞行器设计与优化]]（概念设计稳定性约束 MDO 交叉应用）。
