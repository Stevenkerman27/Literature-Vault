---
title: "VortexNet: A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions"
authors:
  - Yiren Shen
  - Jacob T. Needels
  - Juan J. Alonso
year: 2025
venue: "AIAA SCITECH 2025 Forum, AIAA 2025-0494"
doi: "10.2514/6.2025-0494"
url: "https://doi.org/10.2514/6.2025-0494"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Shen2025_VortexNet.pdf"
status: read
tags:
  - literature
  - multi-fidelity
  - surrogate-model
  - graph-neural-network
  - vortex-lattice-method
  - delta-wing
  - field-prediction
  - aircraft-design
---

> [!abstract] 摘要译述
> 飞行器设计依赖于精确的气动预测。高保真（High-Fidelity，HF）方法（如 CFD）能提供准确的气动分析，但在早期设计阶段计算代价过于昂贵；相反，低保真（Low-Fidelity，LF）方法（如涡格法，Vortex Lattice Method，VLM）成本低廉，却难以捕捉复杂流动现象，从而限制了预测精度。因此，概念设计阶段面临“保真度—成本”权衡，需要在早期平衡高保真与低保真数据。本文提出 VortexNet——一种基于图神经网络（Graph Neural Network，GNN）的代理模型，旨在弥合低保真与高保真气动预测之间的保真度鸿沟。VortexNet 利用来自高保真 CFD 仿真的知识，学习对低保真逐面元局部载荷系数（local loading coefficient）场的修正，从而在多种三角翼几何构型和自由来流条件下预测压力系数场。模型在跨构型场景下展现出较强的预测精度与泛化能力，能够有效捕捉几何变化下的非线性流动特征。本文还开展了超参数敏感度研究，并基于潜空间消融（latent space ablation）技术对模型预测机理进行了初步解释，以阐明其预测能力并为未来类 VortexNet 代理模型的改进提供指导。结果表明，VortexNet 有潜力成为多学科设计优化（Multidisciplinary Design Optimization，MDO）概念设计阶段的有力工具，同时也指出了进一步验证与完善的方向。

# 一句话定位

VortexNet 将涡格法（VLM）的二维面元网格构造为图结构，通过带 U-Net 跳跃连接的多头图注意力网络（GATv2）与可衰减 VLM 物理残差约束，将廉价的线性势流局部载荷系数场 $\Delta C_p^{LF}$ 映射至高保真雷诺平均纳维—斯托克斯（RANS）表面压力投影场 $\Delta C_p^{HF}$，以接近 VLM 的计算开销实现三角翼大攻角涡升力等非线性气动场的跨几何预测。

## 1. 问题与动机

在飞行器概念设计与多学科设计优化（Multidisciplinary Design Optimization，MDO）中，设计师必须在宽广的几何构型与飞行任务包线内执行海量气动评估。传统工程流程面临三类核心矛盾：

1. **低保真模型物理失真与半经验修正局限**：概念设计平台（如 SUAVE）通常在最低保真层采用涡格法（Vortex Lattice Method，VLM）求解无粘、附着势流下的表面载荷分布。然而，对于大后掠三角翼在大攻角（Angle of Attack，AOA）下的飞行状态，前缘脱体涡引发的涡升力（vortex lift）、涡—边界层相互作用及流动分离等强非线性现象无法被 VLM 捕捉，导致升力与俯仰力矩预测严重失真。传统改进途径是在 VLM 中引入理论或半经验模型（如 Polhamus 前缘吸力类比修正），但修正参数高度依赖特定机翼平面形状和流动机制，在大设计空间探索中难以标定和验证。
2. **传统多保真代理难以兼顾“高维场输出”与“跨几何泛化”**：
   - 基于贝叶斯框架的多保真高斯过程回归（Gaussian Processes Regression，GPR）或多保真深度神经网络（Deep Neural Network，DNN）多面向标量气动关注量（Quantities of Interest，QOI，如全局升阻系数），无法提供空间分布的压力场，因而无法识别局部转捩、分离位置，也难以在未知先验目标下按需积分任意新关注量。
   - 基于本征正交分解（Proper Orthogonal Decomposition，POD）的降阶模型（如 POD-Kriging）采用线性模态截断，捕捉移动相干涡结构等非线性特征需要大量模态，且当几何发生显著变化或高低保真网格拓扑不同时，跨构型泛化能力明显受限。
   - 已有基于全连接或自编码器 DNN 的多保真流场差异学习方法往往局限于固定几何构型。
3. **面元图映射的新思路**：如果把 VLM 离散后的面元及其邻接关系直接抽象为图 $G=(V,E)$，利用图神经网络（Graph Neural Network，GNN）天然具备的离散无关性、非结构拓扑兼容性和多保真信息融合能力，就有望在保留轻量级概念设计计算成本的同时，直接学习逐面元的非线性压力场修正，并泛化至训练中未见过的新机翼构型。

## 2. 核心方法：VortexNet 多保真场代理架构

### 2.1 双保真物理求解器与气动场标准化

VortexNet 融合来自低保真 VLM 与高保真 CFD 两个求解器的表面载荷数据，并在统一的 VLM 面元图上对齐两者维度。

#### 低保真求解器（VLM / VORLAX）

低保真数据由集成在 SUAVE 软件包中的 Python 版 VORLAX 涡格法代码生成。该模型用无限薄的有弯度或无弯度面元离散机翼，适用于带压缩性修正的无粘附着亚声速及超声速流动。求解过程首先通过满足各面元控制点法向无穿透边界条件，建立线性方程组以求解涡丝环量强度向量 $\mathbf{\Gamma}$：

$$
AIC\,\mathbf{\Gamma} = RHS
$$

**通俗解释：** 这是论文式（1）给出的涡格法核心线性方程组。其中 $\mathbf{\Gamma}$ 是待求的各面元附着涡丝环量强度向量（单位 $\text{m}^2/\text{s}$），$AIC$ 是气动影响系数（Aerodynamic Influence Coefficient）矩阵，表示每条单位强度涡丝在各个面元控制点处诱导产生的法向速度，而 $RHS$ 是自由来流在各面元法向的投影分量。方程的物理意义是：所有涡丝产生的诱导速度与自由来流叠加后，穿过机翼表面的法向速度必须为零。

求得环量 $\mathbf{\Gamma}$ 后，借助毕奥—萨伐尔定律（Biot-Savart Law）计算局部诱导速度分量 $u, v$，进而计算局部压力系数（对于无限薄面元，即上下翼面压差形式的局部载荷系数 $\Delta C_p^{LF}$）：

$$
C_p = -\frac{2}{q_\infty^2}(U_\infty u + V_\infty v)
$$

**通俗解释：** 这是论文式（2）给出的线性化压力系数公式。其中 $U_\infty$ 和 $V_\infty$ 是自由来流速度向量（模长为 $q_\infty$）的分量，$u$ 和 $v$ 是由涡格诱导的局部扰动速度分量；压力系数定义为 $C_p = (P - P_\infty)/q_\infty$（注：此处原文在公式（2）中以 $q_\infty$ 表示来流速度模长，并在正文紧邻文字中将无量纲化分母写作 $q_\infty$）。由于本工作采用无限薄面元建模，式（2）算得的 $C_p$ 即直接作为低保真上下翼面压差 $\Delta C_p^{LF}$。

#### 高保真求解器（RANS / SU2）

高保真数据由开源非结构网格偏微分方程（Partial Differential Equation，PDE）求解器 SU2 计算可压缩定常雷诺平均纳维—斯托克斯（Reynolds-Averaged Navier-Stokes，RANS）方程获得。其微分形式控制方程与守恒变量、对流通量、粘性通量及粘性应力张量分别为：

$$
\begin{aligned}
\mathcal{R}(U) &= \frac{\partial U}{\partial t} + \nabla \cdot \bar{F}^c(U) - \nabla \cdot \bar{F}^v(U, \nabla U) - S = 0, \qquad U = [\rho, \rho \bar{v}, \rho E]^{\mathsf{T}}, \\
\bar{F}^c &= \begin{bmatrix} \rho \bar{v} \\ \rho \bar{v} \otimes \bar{v} + \bar{\bar{I}} p \\ \rho E \bar{v} + p \bar{v} \end{bmatrix}, \qquad
\bar{F}^v = \begin{bmatrix} 0 \\ \bar{\bar{\tau}} \\ \bar{\bar{\tau}} \cdot \bar{v} + \kappa \nabla T \end{bmatrix}, \\
\bar{\bar{\tau}} &= \mu \left(\nabla \bar{v} + \nabla \bar{v}^{\mathsf{T}}\right) - \frac{2}{3}\mu \bar{\bar{I}}(\nabla \cdot \bar{v}), \qquad \mu = \mu_d + \mu_t
\end{aligned}
$$

**通俗解释：** 这组公式对应论文式（3）至式（8），完整刻画了高保真可压缩粘性湍流的守恒律：
- 守恒变量向量 $U$ 依次对应质量密度 $\rho$、动量密度 $\rho\bar{v}$（速度 $\bar{v}=[u,v,w]^{\mathsf{T}}$）与单位体积总能量 $\rho E$，$S$ 为外部体积力源项（本问题中为零）。
- 对流通量 $\bar{F}^c$ 描述流体宏观输运与静压 $p$ 作用；粘性通量 $\bar{F}^v$ 的质量方程分量为零（原论文式（6）以点号占位），动量与能量分量分别对应粘性应力张量 $\bar{\bar{\tau}}$ 及其做功加导热项 $\kappa \nabla T$（$\kappa$ 为热导率，$T$ 为温度）。
- 理想气体状态方程由 $p=(\gamma-1)\rho[E - 0.5(\bar{v}\cdot\bar{v})]$ 与 $T=p/(\rho R)$ 闭合，分子粘性 $\mu_d$ 由萨瑟兰定律（Sutherland's law）计算，热导率 $\kappa=\mu c_p/Pr$。
- 在 Boussinesq 涡粘假设下，有效粘性 $\mu$ 等于层流动力粘性 $\mu_d$ 与湍流涡粘性 $\mu_t$ 之和；其中 $\mu_t$ 采用带旋转/曲率修正的单方程 Spalart-Allmaras（SA-RC）湍流模型求解，以在计算成本与三角翼大攻角脱体涡量化精度之间取得平衡。

#### 高保真表面压力场向 VLM 涡格投影（图标准化）

低保真 VLM 场位于固定维度的 $30 \times 30$ 涡格上，而高保真 RANS 表面网格节点数随几何构型剧烈变化（数百万体网格对应庞大的非结构面网格）。为避免直接跨异构大图映射的高训练代价，作者将高保真表面压力场沿竖直方向投影到 VLM 面元网格上，构造与 $\Delta C_p^{LF}$ 同构的高保真标签 $\Delta C_p^{HF} \in \mathbb{R}^{30\times 30}$：

$$
\begin{aligned}
\Delta C_p^{HF} &= C_{p,\text{lower}}^{HF} - C_{p,\text{upper}}^{HF}, \qquad
C_{p,\text{side}}^{HF} = \frac{1}{q_{\text{ref}}} \left[ \frac{\sum_{i \in \mathcal{I}} \delta_{\text{side}}(i) P_i A_i}{\sum_{i \in \mathcal{I}} \delta_{\text{side}}(i) A_i} \right]_{\mathcal{I}=1}^{N}, \\
\delta_{\text{lower}}(i) &= \begin{cases} 1, & \text{if } z_i < 0 \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

**通俗解释：** 这组公式对应论文式（9）至式（11）。对于第 $1,\dots,N$（此处 $N=900$）个 VLM 涡格面元，先找出所有 $(x_i, y_i)$ 竖直投影落在该面元边界内的高保真表面节点集合 $\mathcal{I}$；随后用掩码函数 $\delta_{\text{side}}(i)$ 根据节点竖向坐标 $z_i$ 的正负（适用于本文所使用的根部翼型坐标系）区分下表面与上表面节点；分别按单元面积 $A_i$ 对静压 $P_i$ 做面积加权平均，并除以参考动压 $q_{\text{ref}}$ 得到该面元上的高保真上下表面压力系数 $C_{p,\text{lower}}^{HF}$ 与 $C_{p,\text{upper}}^{HF}$；最后做差得到与 VLM 定义完全一致的局部载荷系数 $\Delta C_p^{HF}$。这一标准化步骤在大幅压缩计算图规模的同时，保留了 CFD 中的涡升力吸力峰等核心非线性流场特征。

### 2.2 面元到图的表示：节点特征与边特征

每个 VLM 涡格面元对应图 $G=(V,E)$ 中的一个节点（共 $N_{\text{nodes}} = 30 \times 30 = 900$ 个节点），节点与其上下左右四个直接相邻面元控制点相连构成边集合 $E$。由于 VLM 本身对雷诺数不敏感，且跨几何泛化需要显式感知三维机翼表面形态，作者为每个节点构造了 11 维融合特征，并为每条边构造了 1 维空间距离特征（汇总自原文 Table 2）：

| 类别 | 特征名称 | 维度 | 物理含义与设计目的 |
| --- | --- | --- | --- |
| 低保真场 | $\Delta C_p^{LF}$ | $[N_{\text{nodes}} \times 1]$ | VLM 计算得到的局部载荷系数 |
| 来流条件 | $\text{AOA}\;[\text{rad}]$ | $[N_{\text{nodes}} \times 1]$ | 自由来流攻角（以弧度广播至节点） |
| 来流条件 | $Ma_\infty$ | $[N_{\text{nodes}} \times 1]$ | 自由来流马赫数 |
| 来流条件 | $Re_\infty$ | $[N_{\text{nodes}} \times 1]$ | 自由来流雷诺数（弥补 VLM 无粘缺陷） |
| 局部几何 | 厚度 $\text{Thickness}\;[\text{m}]$ | $[N_{\text{nodes}} \times 1]$ | 涡格控制点处的机翼局部厚度 |
| 局部几何 | 上表面曲率 $[\text{m}^{-1}]$ | $[N_{\text{nodes}} \times 1]$ | 控制点处机翼上表面曲率 |
| 局部几何 | 下表面曲率 $[\text{m}^{-1}]$ | $[N_{\text{nodes}} \times 1]$ | 控制点处机翼下表面曲率 |
| 局部几何 | 上表面斜率 | $[N_{\text{nodes}} \times 1]$ | 控制点处机翼上表面弦向斜率 |
| 局部几何 | 下表面斜率 | $[N_{\text{nodes}} \times 1]$ | 控制点处机翼下表面弦向斜率 |
| 空间坐标 | $x_c\;[\text{m}]$ | $[N_{\text{nodes}} \times 1]$ | 涡格控制点弦向 $x$ 坐标 |
| 空间坐标 | $y_c\;[\text{m}]$ | $[N_{\text{nodes}} \times 1]$ | 涡格控制点展向 $y$ 坐标 |
| 边特征 | 欧氏距离 $[\text{m}]$ | $[4 N_{\text{nodes}} \times 1]$ | 控制点到其 4 个直接相邻控制点的欧氏距离 |

所有节点特征和边特征组装完成后，逐特征执行双曲正切（Hyperbolic Tangent，Tanh）标准化，将特征值缩放到 $[-1, 1]$ 区间内，随后送入 VortexNet 训练。

### 2.3 VortexNet 图神经网络架构

多保真代理模型的目标是建立从低保真场（含来流与几何特征）$q^{LF}$ 到高保真场 $q^{HF}$ 的参数化映射 $\mathcal{F}$：

$$
q^{HF} \sim \mathcal{F}\left(q^{LF}, \omega_{\mathcal{L}}\right)
$$

**通俗解释：** 这是论文式（12），表示在特定损失函数 $\mathcal{L}$ 驱动下，通过学习网络权重与偏置参数 $\omega_{\mathcal{L}}$，将低保真气动场输入 $q^{LF}$ 近似映射为高保真场输出 $q^{HF}$。作者指出，该映射成立的隐含前提是低保真与高保真场变量之间存在一一对应关系（本文尚未从理论上严格验证这一假设）。

VortexNet 采用类 U-Net 自编码器结构的图神经网络，核心消息传递算子采用第二代图注意力网络（Graph Attention Network v2，GATv2），其完整计算图流转与各模块内部结构如图 1 所示：

![[assets/shen-2025-vortexnet/论文中图1_VortexNet图神经网络架构示意.png]]

*论文中图 1：VortexNet 图神经网络架构示意图。紫色矩形表示节点特征向量，黄色矩形表示边特征向量，黑色箭头为顺序消息传递，蓝色曲线箭头为 U-Net 风格跳跃连接；下方分别展开 Input Encoder、Convolutional Block 与 Output Decoder 的内部层序。*

网络由四个核心组件组成：

1. **输入编码器（Input Encoder）**：包含节点编码器与边编码器，目的是将低维原始输入（11 维节点特征、1 维边距离）升维到更丰富的潜空间：

$$
\mathbf{h}_i' = \mathbf{W}_n \mathbf{h}_i + \mathbf{b}_n
$$

**通俗解释：** 这是论文式（13）的线性升维映射，其中 $\mathbf{h}_i$ 为原始输入特征，$\mathbf{W}_n$ 和 $\mathbf{b}_n$ 为可学习权重和偏置。节点编码器将节点特征映射至维度 $F \times F$（其中 $F$ 为超参数 `hidden_feature`），随后接一层 Dropout 正则化；边编码器则将边特征映射至维度 $F$。

2. **图注意力卷积块（Convolutional Block）**：共堆叠 $(\text{hops} - 1)$ 层（`hops` 为可调超参数），前半部分充当编码器，后半部分充当解码器。每个卷积块依次包含：`GATv2Conv` $\rightarrow$ `BatchNorm`（批归一化）$\rightarrow$ `ELU`（指数线性单元，Exponential Linear Unit）激活 $\rightarrow$ `Dropout`（失活率由超参数 `dropout_rate` 控制）。其中 `GATv2Conv` 层通过动态多头注意力机制聚合一阶邻居 $\mathcal{N}_i$ 的特征：

$$
\begin{aligned}
\mathbf{h}_i' &= \sigma\left( \sum_{j \in \mathcal{N}_i} \alpha_{ij} \mathbf{W} \mathbf{h}_j \right), \\
\alpha_{ij} &= \operatorname{softmax}_j\left( e(\mathbf{h}_i, \mathbf{h}_j) \right) = \operatorname{softmax}_j\left( \mathbf{a}^{\mathsf{T}} \operatorname{LeakyReLU}\left( \mathbf{W} \cdot [\mathbf{h}_i][\mathbf{h}_j] \right) \right)
\end{aligned}
$$

**通俗解释：** 这是论文式（14）和式（15）给出的 GATv2 消息传递与注意力权重计算。节点 $i$ 的新嵌入 $\mathbf{h}_i'$ 是其所有直接邻居 $j \in \mathcal{N}_i$ 变换特征 $\mathbf{W}\mathbf{h}_j$ 的加权和再经非线性激活 $\sigma$ 得到；注意力权重 $\alpha_{ij}$ 通过拼接节点 $i$ 与邻居 $j$ 的特征（原文记为 $[\mathbf{h}_i][\mathbf{h}_j]$）、先线性变换再过 LeakyReLU 激活并与可学习向量 $\mathbf{a}$ 点积、最后在邻域上做 softmax 归一化得出。与初代 GAT 不同，GATv2 在非线性之后施加 $\mathbf{a}^{\mathsf{T}}$，实现了依赖查询节点的“动态注意力”。在多头实现中，共有 `heads` 个独立注意力头并行计算并将输出拼接：除紧接输入编码器的首个卷积块输入维度为 $\mathbb{R}^{F\times F}$ 外，各卷积块将节点特征映射并拼接为 $\mathbb{R}^{F \times \text{heads}}$。值得强调的是，与许多传统图 U-Net 不同，**VortexNet 未引入图池化（pooling）层**，原因在于作者认为池化对流场图的影响尚不明朗且去除池化可缩小超参数搜索空间（后文潜空间消融将揭示该取舍带来的传播速度代价）。

3. **U-Net 风格跳跃连接（Skip Connections）**：第 $i$ 个卷积块的输出通过跳跃连接直接注入第 $(\text{hops} - i - 1)$ 个卷积块的输入（例如首个编码块输出直连输出解码器，第二个编码块直连最后一个解码块），以帮助深层解码器保留浅层低频/全局信息。由于所有编解码隐层维度一致，无需维度对齐，融合比例由超参数 $\mathrm{A}$（`Alpha`）控制：

$$
\mathbf{h}_i = \mathrm{A}\,\mathbf{h}_{i,\text{skip connection}} + (1 - \mathrm{A})\,\mathbf{h}_{i,\text{previous block}}
$$

**通俗解释：** 这是论文式（16）定义的加权凸组合跳跃连接。$\mathrm{A} \in [0, 1]$ 相当于跳跃连接“带宽”：当 $\mathrm{A}$ 较大时，解码器更依赖来自对应浅层编码器的直连特征；当 $\mathrm{A}$ 趋近于 0 时，解码器几乎完全依赖前一层顺次传递的深层特征，整个网络在行为上退化为纯串联编码器。

4. **输出解码器（Output Decoder）**：内部结构与卷积块相同，但其中的 `GATv2Conv` 将节点特征从 $\mathbb{R}^{F \times \text{heads}}$ 压缩至标量 $\mathbb{R}^1$，并丢弃输出后的边特征，从而为每个涡格节点输出预测的局部载荷系数标量 $\Delta C_p^{\text{pred}}$。该模块末尾预留了一层可选全连接层（Fully Connected，FC）以支持输入输出图尺寸不同的任务；由于本文输入图与投影标签图同为 $30\times 30$，实验中未使用该 FC 层。

### 2.4 复合损失函数与物理约束衰减训练机制

为在有限的高保真样本下同时保证数值精度、符号正确性与气动趋势合理性，VortexNet 设计了三项复合损失函数：

$$
\mathcal{L} = \operatorname{SmoothL1Loss}\left(q^{HF}, q^{\text{pred}}\right) + \Lambda\,\operatorname{PhysicalLoss}\left(q^{\text{pred}}\right) + \Omega\,\operatorname{SignLoss}\left(q^{HF}, q^{\text{pred}}\right)
$$

**通俗解释：** 这是论文式（17）的总训练与交叉验证损失。第一项为 PyTorch 标准的平滑 $L_1$ 损失（SmoothL1Loss，也称 Huber 损失，对离群大误差比均方误差更稳健），度量预测载荷场 $q^{\text{pred}} = \Delta C_p^{\text{pred}}$ 与高保真标签 $q^{HF} = \Delta C_p^{HF}$ 的逐节点误差；第二项为基于 VLM 物理方程的轻量级物理残差损失，权重 $\Lambda$ 随训练折数衰减；第三项为符号一致性惩罚项，权重为超参数 $\Omega$（`penalty_weight`）。

符号损失（SignLoss）用于弥补 SmoothL1Loss 无法区分正负偏差方向的不足，对预测与真值符号相反的节点施加显式惩罚：

$$
\operatorname{SignLoss}(q, \hat{q}) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\left(\operatorname{sign}(q_i) \neq \operatorname{sign}(\hat{q}_i)\right)
$$

**通俗解释：** 这是论文式（18）。其中 $q$ 与 $\hat{q}$ 为等长的真值与预测向量（长度为节点数 $N$），$\mathbf{1}(\cdot)$ 为示性函数（括号内条件成立取 1，否则取 0）。它统计所有面元上预测载荷与高保真载荷出现正负号反转的比例。

物理损失（PhysicalLoss）没有采用训练开销极大的纳维—斯托克斯方程残差，而是利用预先存储的 VLM 线性系统构造轻量级物理正则化：

$$
\begin{aligned}
AIC \cdot \mathbf{\Gamma} &= RHS, \\
\operatorname{PhysicalLoss}\left(q^{\text{pred}}\right) &= \left\| AIC \cdot \mathbf{\Gamma}^{\text{pred}}\left(q^{\text{pred}}\right) - RHS \right\|
\end{aligned}
$$

**通俗解释：** 这是论文式（19）与式（20）。当网络预测出表面载荷场 $q^{\text{pred}} = \Delta C_p^{\text{pred}}$ 后，利用预先保存的涡格几何信息反推出对应的等效环量分布 $\mathbf{\Gamma}^{\text{pred}}(q^{\text{pred}})$，再代入 VLM 控制方程计算残差的 $L_2$ 范数。由于 $AIC$ 与 $RHS$ 在数据集组装阶段即已离线存盘，训练时无需实时重算，计算开销极低。该项能够约束模型保持合理的势流整体趋势，降低纯数据驱动的高方差风险。

然而，若物理损失权重 $\Lambda$ 始终保持较大，预测场会被强行拉回线性 VLM 解，背离捕捉 RANS 非线性特征的初衷。因此，作者结合 **4 折参数复用式交叉验证（recycled k-fold cross validation）** 设计了分阶段衰减策略：将 70% 训练集随机分为 $k=4$ 份，每折轮流取 1 份做验证集、3 份做训练集；与标准独立 $k$ 折不同，每一折均从此前各折中验证损失最低的权重热启动继续训练，并随折数 $i \in \{1,\dots,k\}$ 逐步放宽物理约束权重 $\Lambda_i$（原文式（21））：

$$
\Lambda_i = \Lambda^{\max} \exp\left( \frac{\Lambda^{\min} / \Lambda^{\max}}{k - 1} (i - 1) \right), \quad \text{for } i \in \{1, \dots, k\}
$$

**通俗解释：** 这是论文式（21）给出的物理损失权重衰减公式，意图是令 $\Lambda$ 从初始较大值 $\Lambda^{\max}$（`max_phys_loss`）随折数 $i$ 指数衰减至末折较小值 $\Lambda^{\min}$（`min_phys_loss`）：早期强约束让网络先快速学会 VLM 势流趋势，后期大幅松弛约束让网络转由高保真数据主导，专心拟合脱体涡与分离等非线性效应。**待核对说明：** 原论文印刷式（21）的指数括号内写作 $\frac{\Lambda^{\min}/\Lambda^{\max}}{k-1}(i-1)$，缺少对数算子 $\ln(\cdot)$（若严格按字面计算，由于 $\Lambda^{\min}/\Lambda^{\max}>0$，指数项大于 1 反而会递增；标准的指数插值至 $\Lambda^{\min}$ 形式应为 $\Lambda^{\max}\exp\!\left(\frac{\ln(\Lambda^{\min}/\Lambda^{\max})}{k-1}(i-1)\right)$）。此处忠实保留原论文公式并标注该疑似排版笔误。

此外，论文同时诚实指出：复用先前折最优权重会导致后续折的验证集与先前折的训练集存在重叠，从而可能在后期高估交叉验证表现；但之所以仍采用该机制，一是因为训练样本量相对可训练参数有限，标准独立 $k$ 折无法充分利用全部训练数据，二是因为“先 VLM 约束、后数据微调”的课程式权重衰减天然要求跨折延续权重。

### 2.5 气动力系数积分说明

本文核心任务是验证逐面元局部载荷系数场 $\Delta C_p$ 的跨保真映射与跨几何预测能力；总升力系数、阻力系数与俯仰力矩系数均可通过对预测得到的面元 $\Delta C_p^{\text{pred}}$ 场进行空间积分获得，而针对积分后气动力与力矩系数的系统评估已放在配套论文 [[Performance Evaluation of a Graph Neural Network-Augmented Multi-Fidelity Workflow for Predicting Aerodynamic Coefficients on Delta Wings at Low Speed|VortexNet Workflow Evaluation (Shen & Alonso, 2025b)]] 中专门展开，本篇未单独绘制 $C_L, C_D, C_M$ 曲线。

## 3. 实验设置与数据构建

### 3.1 几何参数化与工况采样

- **训练集/测试集几何空间（15 个三维三角翼构型）**：以两个参数构造全因子组合（由 SUAVE 生成），固定根弦长 $c_{\text{root}} = 0.65\;\text{m}$（翼展与参考面积随后掠角变化）：
  - 前缘后掠角（3 档）：$55^\circ$、$65^\circ$、$75^\circ$；
  - 根部美国国家航空咨询委员会（National Advisory Committee for Aeronautics，NACA）4 位翼型（5 档）：NACA 0010、NACA 0016、NACA 0024（覆盖厚度变化）以及 NACA 2416、NACA 4416（覆盖弯度变化）。
- **自由来流工况采样**：每个几何构型采用拉丁超立方采样（Latin Hypercube Sampling，LHS）生成 40 组来流状态，参数边界为：
  - 攻角 $\text{AOA} \in [0^\circ, 20^\circ]$；
  - 马赫数 $Ma \in [0.35, 0.5]$；
  - 雷诺数 $Re \in [6.5 \times 10^6, 1.0 \times 10^7]$（低保真 VLM 忽略 $Re$）。
  - 全数据集共计 $15 \times 40 = 600$ 个配对多保真样本，按 **70% 训练（420 个）/ 30% 测试（180 个）** 随机划分。
- **未见几何泛化测试集（4 个新构型）**：在设计空间内部选取 2 个中间后掠角（$60^\circ, 70^\circ$）与 2 个中间翼型（厚度插值 NACA 0013、弯度插值 NACA 3416）组成 4 个未见构型：$60^\circ\text{ NACA 0013}$、$60^\circ\text{ NACA 3416}$、$70^\circ\text{ NACA 0013}$、$70^\circ\text{ NACA 3416}$。每个新构型在相同来流边界下用 LHS 采样 11 组工况（共 44 个样本）进行跨几何评估。

### 3.2 求解器网格与数值配置

| 项目 | 低保真（SUAVE / VORLAX） | 高保真（SU2 RANS） |
| --- | --- | --- |
| 网格工具与离散 | $30 \times 30$ 涡格（弦向均匀分布、展向余弦分布） | Pointwise 自动非结构体积网格 + T-Rex 边界层增长脚本 |
| 网格规模与贴体度 | 900 面元（每构型固定） | 489 万至 1947 万单元；表面网格与几何最大偏差 $< 1 \times 10^{-5}\;\text{m}$；翼面主体 $y^+ < 1$（仅翼尖后缘附近略高于 1） |
| 物理与数值格式 | 压缩性修正无粘附着势流 | 可压缩定常 RANS + SA-RC 湍流模型；Jameson-Schmidt-Turkel（JST）中心差分对流格式；自适应库朗—弗里德里希斯—列维数（Courant–Friedrichs–Lewy，CFL）隐式时间积分 |
| 边界与收敛准则 | 法向无穿透边界条件 | 机翼无滑移绝热壁面 + 远场特征边界；柯西收敛准则（前 100 迭代步阻力系数 $C_D$ 变化 $< 1 \times 10^{-4}$） |
| 计算平台 | 斯坦福研究计算中心（Stanford Research Computing Center，SRCC）Sherlock 集群（64 核 2.4 GHz 分区） | 同左（数据集生成）；神经网络训练采用单张 NVIDIA A100 图形处理器（Graphics Processing Unit，GPU） |

### 3.3 优化器、正则化与超参数搜索空间

- **训练配置**：采用 Adam 优化器，批大小（batch size）固定为 32；引入动态学习率调度器，当验证损失停止下降时学习率减半；早停（early stopping）耐心值设为 500 个 epoch，每折结束返回验证最优权重；对所有输入节点特征注入 **2% 随机噪声** 以增强模型鲁棒性。
- **Optuna 超参数优化**：使用 Optuna 框架在 10 维超参数空间内共运行 100 组配置，以测试集上 $\Delta C_p^{\text{pred}}$ 与 $\Delta C_p^{HF}$ 的均方误差（Mean Squared Error，MSE）作为优化目标。单组配置平均训练耗时 **2.36 小时**。搜索空间（原文 Table 3）及优化结果（Tables 4–6）如下表汇总：

| 超参数名称 | 含义 | 搜索范围 | 100 组均值 | 最优聚类均值（24 组） | 全局最优单模型 |
| --- | --- | --- | --- | --- | --- |
| `hops` | 卷积块总层数参数 | $\text{int}[3, 20]$ | 6.95 | 4.83 | 4 |
| `hidden_feature` | 隐层特征宽度 $F$ | $\text{int}[3, 64]$ | 42.88 | 38.6 | 33 |
| `heads` | 多头注意力头数 | $\text{int}[2, 8]$ | 5.72 | 6.86 | 7 |
| `dropout_rate` | Dropout 失活率 | $[0.1, 0.5]$ | $1.82 \times 10^{-1}$ | $1.58 \times 10^{-1}$ | $1.36 \times 10^{-1}$ |
| `Alpha` | 跳跃连接权重 $\mathrm{A}$ | $[0.0, 1.0]$ | $2.58 \times 10^{-1}$ | $1.05 \times 10^{-1}$ | $8.02 \times 10^{-3}$ |
| `penalty_weight` | 符号损失权重 $\Omega$ | $[1, 10] \times 10^{-2}$ | $2.23 \times 10^{-2}$ | $1.29 \times 10^{-2}$ | $1.31 \times 10^{-2}$ |
| `max_phys_loss` | 初始物理损失权重 $\Lambda^{\max}$ | $[0, 0.5]$ | $2.89 \times 10^{-1}$ | $4.25 \times 10^{-1}$ | $4.64 \times 10^{-1}$ |
| `min_phys_loss` | 末折物理损失权重 $\Lambda^{\min}$ | $[1, 1000] \times 10^{-5}$ | $1.99 \times 10^{-3}$ | $9.81 \times 10^{-4}$ | $8.07 \times 10^{-4}$ |
| `learning_rate` | Adam 初始学习率 | $[1, 100] \times 10^{-2}$ | $6.35 \times 10^{-2}$ | $1.73 \times 10^{-2}$ | $1.91 \times 10^{-2}$ |
| `decay_rate` | Adam 权重衰减率 | $[1, 1000] \times 10^{-5}$ | $3.56 \times 10^{-4}$ | $1.50 \times 10^{-4}$ | $1.11 \times 10^{-4}$ |

## 4. 实验结果与机理分析

### 4.1 超参数聚类与敏感度分析

在 100 组 Optuna 配置中，测试集 MSE 介于 $3.99 \times 10^{-2}$ 至 $0.246$ 之间，均值为 $9.55 \times 10^{-2} \pm 4.85 \times 10^{-2}$。为避免次优配置扭曲敏感度结论，作者先对 10 维超参数空间执行 K-means 聚类（分为 5 类，借助主成分分析（Principal Component Analysis，PCA）降维可视化），从中筛选出表现一致最优的 **Cluster 3**（包含 24 组配置，平均测试 MSE 降至 **0.059**，且涵盖全局最优模型 MSE = **0.0399**）。对比可知，最优聚类偏好**更浅的网络（更少 `hops`）、更窄的隐层（更小 `hidden_feature`）**，并在训练前期施加**更强的物理约束（更大 `max_phys_loss`）**、后期施加**更彻底的松弛（更小 `min_phys_loss`）**。尤其引人注目的是，全局最优模型的跳跃连接权重 `Alpha` 仅为 $8.02 \times 10^{-3}$，意味着尽管 VortexNet 在形式上是 U-Net 编解码器，最优模型在功能上几乎退化为**纯顺序传递的编码器网络**，较少直接复用浅层跳跃特征。

由于 24 个样本不足以支撑高 $R^2$ 代理模型来计算非线性 Sobol' 方差敏感度指标，作者对最优聚类内标准化后的超参数拟合线性回归模型并定义相对敏感度指标：

$$
\mathcal{L}(X) = \sum_{i=0}^{N} \beta_i X_i, \qquad \operatorname{Sensitivity}(X_i) = \frac{|\beta_i|}{\sum_{j=0}^{N} |\beta_j|}
$$

**通俗解释：** 这是论文式（22）与式（23）。其中 $X_i$ 为标准化后的第 $i$ 个超参数（$X_0 = 1$ 为截距项，$N=10$），$\beta_i$ 为最小二乘线性回归系数；将各回归系数绝对值做归一化即得到相对敏感度指数，用于衡量各超参数在最优局部区域内对测试损失的相对影响权重（但不等同于严格的全方差分解）。

![[assets/shen-2025-vortexnet/论文中图4_超参数敏感度与相关性分析.png]]

*论文中图 4：最优表现聚类（Cluster 3）内超参数相对于测试损失的（a）线性敏感度指数柱状图与（b）两两线性相关系数热力图。*

核心发现如下：
- **架构超参数**：`heads`、`dropout_rate` 与 `hops` 敏感度显著高于 `Alpha` 和 `hidden_feature`。作者在正文中指出，在有限数据与算力下增大 `heads` 会引起高方差误差，而适当增大 `hops` 和 `dropout_rate` 可改善性能；同时需注意图 4(b) 显示 `heads`、`Alpha`、`hops` 之间存在较强的多重共线性（例如 `heads` 与 `Alpha` 相关系数达 $-0.81$，`heads` 与 `test_loss` 的边际相关为 $-0.58$，`hops`、`dropout_rate` 与 `test_loss` 的边际相关分别为 $+0.37, +0.40$），因此单纯边际相关与多元回归方向存在差异，作者亦建议在后续工作中扩大搜索范围并做更系统的超参数寻优。
- **训练超参数**：`learning_rate`、`min_phys_loss` 和 `max_phys_loss` 敏感度最高，而 `decay_rate` 与 `penalty_weight` 影响较弱。`learning_rate` 虽然敏感度第一（$>0.21$），但与测试损失的线性相关几乎为零（$-0.05$），说明其作用与其他超参数强耦合；`max_phys_loss` 过大有损性能；在最优模型的末折验证集上，平均物理损失量级约为 40，乘以 `min_phys_loss` 后数据损失与物理损失的贡献比约为 **2.24 : 1**；`penalty_weight` 影响小是因为训练后期模型已稳定满足符号约束，极少触发符号惩罚。

### 4.2 已知几何测试集的局部载荷系数场 $\Delta C_p$ 预测

全局最优模型在完整数据集上的定量精度如下：
- **训练集**：均方根误差（Root-Mean-Square Error，RMSE）$= 0.194$，决定系数 $R^2 = 0.838$；
- **测试集**：$\text{RMSE} = 0.192$，$R^2 = 0.841$；
- **全数据集**：$\text{RMSE} = 0.193$，$R^2 = 0.839$。

训练集与测试集误差几乎无差距，表明模型未出现明显过拟合，捕捉了数据集中绝大部分方差。以随机选取的大攻角工况（$55^\circ$ 前缘后掠角、NACA 2416 根部翼型、$\text{AOA}=16.4^\circ$、$Ma=0.47$、$Re=9.78\times 10^6$）为例，三类保真度的局部载荷场对比如图 6 所示：

![[assets/shen-2025-vortexnet/论文中图6_测试集载荷系数场预测对比.png]]

*论文中图 6：$55^\circ$ NACA 2416 三角翼在 $\text{AOA}=16.4^\circ, Ma=0.47, Re=9.78\times 10^6$ 下的局部载荷系数场 $\Delta C_p \in [0, 1.5]$ 对比：（a）VLM 低保真输入 $\Delta C_p^{LF}$；（b）VortexNet 预测 $\Delta C_p^{\text{pred}}$；（c）CFD 表面压力投影参考真值 $\Delta C_p^{HF}$。*

从流场结构可见：VLM 遵循线性势流，完全缺失前缘分离涡在外翼段靠近后缘处诱发的涡升力吸力带；投影后的 CFD 参考场保留了清晰的外翼涡升力分布；**VortexNet 预测场在幅值与空间形态上均高度贴近投影 CFD 真值，成功再现了非线性涡升力特征**。不过，在机翼顶点（apex）和翼尖附近仍存在尖锐的高频重构伪影，中弦中机身区域亦存在轻微幅值偏差。

按 15 个构型分组统计测试集 $\Delta C_p$ 的 RMSE（原文 Table 7）如下：

| 前缘后掠角 | NACA 0010 | NACA 0016 | NACA 0024 | NACA 2416 | NACA 4416 |
| --- | ---: | ---: | ---: | ---: | ---: |
| $55^\circ$ | 0.140 | 0.200 | 0.164 | 0.156 | 0.186 |
| $65^\circ$ | 0.164 | 0.253 | **0.117** | 0.170 | 0.201 |
| $75^\circ$ | 0.223 | 0.168 | 0.176 | **0.275** | 0.248 |

所有 15 个构型的测试集 RMSE 范围为 $0.117 \sim 0.275$，均值为 **$0.189 \pm 0.0442$**。虽然 $75^\circ$ 大后掠构型平均误差相对最高，但方差分析（Analysis of Variance，ANOVA）表明误差与后掠角或根部翼型之间均不存在统计学显著偏差。

### 4.3 未见几何构型的跨构型泛化测试

在 4 个从未参与训练与验证的新三角翼构型（每构型 11 组 LHS 来流工况）上，VortexNet 的 $\Delta C_p$ 预测 RMSE（原文 Table 8）如下：

| 前缘后掠角 | NACA 0013（厚度插值） | NACA 3416（弯度插值） |
| --- | ---: | ---: |
| $60^\circ$ | **0.185** | 0.323 |
| $70^\circ$ | 0.257 | **0.389** |

- **定量表现**：未见构型平均 RMSE 为 **0.288**，较已知构型测试集均值（0.189）上升 **52.3%**（约 $2.2\sigma$）。
- **厚度插值 vs 弯度插值差异**：将每个新构型与 Table 7 中相邻的 4 个训练构型对比（例如 $60^\circ\text{ NACA 0013}$ 的 4 个邻域构型均值为 $0.189 \pm 0.0491$），发现两个**厚度插值**构型（$60^\circ/70^\circ\text{ NACA 0013}$）的误差均落在邻域 $\pm 2\sigma$ 区间内，泛化稳定；而两个**弯度插值**构型（$60^\circ/70^\circ\text{ NACA 3416}$）均显著偏离邻域误差水平。作者推测原因包括：训练集中弯度样本覆盖偏少（仅 0%、2%、4% 三档弯度），以及 VLM 当前采用的弦向均匀面元划分不足以精细刻画前后缘表面曲率变化。
- **定性流场对比**：图 7 展示了 4 个未见构型在统一高攻角工况（$\text{AOA}=18^\circ, Ma=0.4, Re=7\times 10^6$）下的预测场。尽管在 $70^\circ$ 大后掠未见构型中，VortexNet 略微低估了最高 $\Delta C_p$ 峰值并在半展长（$y/b = 0.5$）沿弦向出现短波长高低压条纹伪影，但其对非线性流动特征的捕捉仍显著优于 VLM，呈现出介于 VLM 与 CFD 之间的准高保真能力。

![[assets/shen-2025-vortexnet/论文中图7_未见几何泛化载荷系数场对比.png]]

*论文中图 7：四个未见三角翼构型在 $\text{AOA}=18^\circ, Ma=0.4, Re=7\times 10^6$ 下的局部载荷系数场对比（$\Delta C_p \in [0, 1.5]$）。从上至下依次为 $60^\circ\text{ NACA 0013}$、$60^\circ\text{ NACA 3416}$、$70^\circ\text{ NACA 0013}$、$70^\circ\text{ NACA 3416}$；从左至右依次为 VLM 输入、VortexNet 预测与 CFD 投影参考值。*

### 4.4 潜空间消融与预测机理剖析

为打开 GNN 黑箱并诊断架构瓶颈，作者针对最优模型在 $55^\circ\text{ NACA 2416}$（同图 6 工况）下的潜空间开展了特征消融实验：
1. 提取第 1 个卷积块（Layer 0）输出的节点潜特征（$\mathbb{R}^{F \times \text{heads}}$），用 t-分布随机邻域嵌入（t-distributed Stochastic Neighbor Embedding，t-SNE）降至二维并用 K-means 划分为 4 个聚类，记录每个节点所属的聚类编号；
2. 逐层（Layer 0 至 Layer 3）保留单一聚类的节点特征、将其余 3 个聚类的节点特征置零，再向前传播至输出解码器，分离各聚类在各层对最终 $\Delta C_p$ 的贡献（图 8）；
3. 定义单聚类隔离预测 $\Delta C_p^{\text{isolated}}$ 相对于完整预测 $\Delta C_p^{\text{pred}}$ 的逐节点相对误差：

$$
\epsilon\left(\Delta C_p^{\text{isolated}}\right) = \frac{\Delta C_p^{\text{isolated}} - \Delta C_p^{\text{pred}}}{\Delta C_p^{\text{pred}}}
$$

**通俗解释：** 这是论文式（24），用于量化在某一网络层屏蔽掉其余聚类节点特征后，仅靠单个聚类在每个涡格控制点上恢复出的局部载荷与完整网络预测之间的相对偏差；高误差节点的位置暴露了当前层该聚类所无法覆盖、必须依赖其他聚类传递过来的流场信息区域。

![[assets/shen-2025-vortexnet/论文中图8_潜空间聚类消融各层载荷分解.png]]

*论文中图 8：潜空间聚类消融实验结果（$\Delta C_p \in [0, 1.0]$）。列对应 4 个潜空间特征聚类（Cluster 0–3），行对应执行特征置零消融的卷积层（Layer 0–3）；Layer 3 四列叠加可重构完整的 VortexNet 预测场。*

消融实验与 t-SNE 轨迹揭示了三项深刻机理与架构诊断结论：
1. **自动习得物理区域分工与多尺度局域化**：在浅层（Layer 0），4 个聚类清晰对应不同的机翼气动分区——Cluster 0 聚焦**前缘高吸力区**，Cluster 1 与 Cluster 2 分别聚焦**左、右外翼段**，Cluster 3 聚焦**机翼后体**；且浅层对应大波长全局特征，越往深层特征越趋向小波长局域化，符合深度图编解码网络的多尺度抽象规律。
2. **从“物理空间聚类”向“流态相似性聚类”演化**：t-SNE 投影显示，Layer 0 的潜特征簇几乎复刻机翼几何空间布局；到了 Layer 1，由于训练工况无侧滑、左右翼流场对称，左、右外翼两个簇自动合并；到了 Layer 2，物理位置边界几乎消失，潜空间按“相似流动状态”重新组织（但因缺少池化层，流形结构仍显得较嘈杂）。
3. **关键瓶颈诊断——四邻域消息传播过慢**：逐节点相对误差热图（原文 Fig. 10）呈现出随网络层数加深、向高节点索引斜向偏移的高误差“走廊”，在物理上对应信息从机翼外边界向内部缓慢渗透。直到最后一个卷积块，大量边界信息仍未抵达机翼弦向中心（如索引为 15 倍数的控制点）。这说明仅靠四邻域边连接且无池化的浅层图网络（4 hops）存在严重的长程信息传播瓶颈——直接加深网络又会引发难训练与高方差问题，因而明确指向未来的两大改进方向：**引入跨邻域长程边连接**与**设计面向气动场的图池化机制**。

## 5. 关键贡献

1. **面元图化的多保真场代理框架**：提出 VortexNet，将 VLM 面元直接构造为带局部几何与来流属性的气动图，并把高保真 RANS 表面压力通过面积加权垂直投影至同一面元图，实现了以接近 VLM 的推理代价预测包含大攻角脱体涡升力等非线性效应的表面局部载荷系数场 $\Delta C_p$。
2. **轻量级可衰减 VLM 物理约束与复合损失设计**：创新性地利用离线预存的 VLM 矩阵 $AIC, RHS$ 构造极低开销的 `PhysicalLoss`，结合符号一致性损失 `SignLoss` 与参数复用式 $k$ 折衰减策略，在早期用势流物理锚定全局趋势、后期由高保真数据主导非线性细节拟合。
3. **跨几何泛化的系统诊断与边界刻画**：在 15 个三角翼构型（600 工况）上取得测试集 $\text{RMSE}=0.192, R^2=0.841$，并在 4 个未见构型上揭示了“厚度插值泛化稳健、弯度插值误差显著增大”的规律。
4. **超参数敏感度与潜空间可解释性基准**：通过 100 组 Optuna 搜索、K-means/PCA 聚类线性敏感度分析以及 t-SNE + 逐层聚类消融，首次量化揭示了类 VortexNet 架构的超参数敏感排序、跳跃连接退化现象以及四邻域图上的慢传播瓶颈，为后续图拓扑与池化改进提供了直接实证依据。

## 6. 局限与边界

1. **未见构型泛化（尤其弯度变化）与高频伪影**：在未见构型上平均 RMSE 上升 52.3%（从 0.189 增至 0.288），弯度插值构型（NACA 3416）误差显著偏高，且在翼尖、顶点及 $70^\circ$ 大后掠翼半展长处存在尖锐的高频条纹伪影。
2. **图拓扑与无池化带来的长程信息传播瓶颈**：每个节点仅连接 4 个直接邻居且未使用图池化层，导致在最优浅层深度（4 hops）下，信息无法在推理步数内横跨整个 $30\times 30$ 机翼面元图，制约了全局耦合流场（如涡破裂与前后缘互扰）的建模上限。
3. **投影标准化依赖简单几何假设**：上下表面掩码 $\delta_{\text{lower}}(i)$ 仅按 $z_i < 0$ 判定，仅适用于零安装角/无上反角且中弧面近似位于 $z=0$ 的简化三角翼，尚未验证复杂三维翼身融合体、扭转机翼或大弯度高升力构型。
4. **实验验证与统计设计的局限**：
   - 未报告与其他场代理基线（如 POD-Kriging、卷积神经网络（Convolutional Neural Network，CNN）/自编码器、MeshGraphNets 等）的同数据集对比；
   - 参数复用式 4 折交叉验证在后续折中存在验证集与先前折训练集的交叠风险；
   - 未在本篇报告积分后的全局气动力/力矩系数精度（留待配套论文处理）；
   - 高低保真场“一一对应”的映射存在性假设未作理论或实验检验，且所有算例限定在亚声速 $Ma \in [0.35, 0.5]$、无侧滑定常三角翼工况。

## 7. 相关研究与知识图谱关联

### 核心学术脉络（3 篇代表性前序文献）

1. **Pfaff et al. (2021), *MeshGraphNets* (`arXiv:2010.03409`)**：提出了面向非结构网格物理仿真的编码—处理—解码消息传递图网络，证明了在相对空间边特征上学习局部物理算子可实现网格离散无关性，是 VortexNet 面向 MDO 变几何、变网格需求选用图神经网络的核心启发来源。
2. **Gao & Ji (2019), *Graph U-Nets* (ICML 2019) 与 Brody et al. (2022), *GATv2* (`arXiv:2105.14491`)**：前者确立了图编解码器加跳跃连接的多尺度特征融合范式，后者修正了初代图注意力网络的静态注意力局限、提出了动态多头 `GATv2Conv` 算子；VortexNet 的核心骨架正是将两者的跳跃连接思想与 GATv2 消息传递层结合（并暂缓引入图池化层）。
3. **Li et al. (2023), *Multi-fidelity GNN for flow field data fusion of turbomachinery* (*Energy*) 与 Shen et al. (2024), *Multi-Fidelity Transfer Learning with Autoencoders* (AIAA SciTech 2024)**：代表了将深度神经网络与图神经网络从标量多保真校正（如多保真 GPR/DNN）推进至高维流场多保真融合的前沿探索；VortexNet 在此脉络上进一步突破了固定几何限制，面向 VLM—RANS 跨保真三角翼气动场实现了跨几何参数化预测。

### 文献库关联

- **直接后继（气动力系数工作流评估）**：[[Performance Evaluation of a Graph Neural Network-Augmented Multi-Fidelity Workflow for Predicting Aerodynamic Coefficients on Delta Wings at Low Speed|VortexNet Workflow Evaluation (Shen & Alonso, 2025b)]] —— 同作者配套论文，直接基于本文 VortexNet 预测的 $\Delta C_p$ 场进行面元积分，系统评估低速三角翼升力、阻力与俯仰力矩系数的多保真预测性能。
- **直接后继（大规模数据集与缩放律）**：[[A Multi-Fidelity Double-Delta Wing Dataset and Empirical Scaling Laws for GNN-based Aerodynamic Field Surrogates|MF-VortexNet Scaling Laws (Shen & Alonso, 2026)]] —— 将 VortexNet 路线扩展至更复杂的双三角翼构型，构建大规模多保真数据集并系统研究 GNN 气动场代理的经验缩放律。
- **方法比较（势流核函数数据驱动修正 vs 面元载荷场后处理校正）**：[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] —— 与本文在 VLM 输出场 $\Delta C_p$ 层面用 GNN 校正不同，后者直接学习修正边界元/面元法内部的势流核函数，二者分别代表“场级外挂校正”与“算子级内嵌修正”两条互补路线。
- **机制合流（物理模型 + 深度网络残差增强）**：[[Augmenting Physical Models with Deep Networks for Complex Dynamics Forecasting|APHYNITY (Yin et al., 2021)]] —— 同属以不完备物理模型（势流/简化 PDE）提供先验结构、由深度网络学习难以解析建模的非线性物理残差的混合建模范式。
- **方法比较（标量级多保真网络 vs 场级多保真图网络）**：[[Multi-fidelity aerodynamic data analysis by using composite neural network|Composite MF-NN]] —— 后者以全连接复合网络融合 CFD 与试飞标量气动力系数，而 VortexNet 将多保真校正推进至支持跨几何泛化的面元级空间场预测。
- **所属专题与跨专题挂接**：[[势流面元法与可微伴随]]（核心归属：VLM 涡格面元法的数据驱动物理-AI 混合增广）、[[神经网络与物理场算子]]（机制交叉：GNN 图注意力 U-Net 场预测）、[[传统飞行器设计与优化]]（概念设计多保真代理）。
