---
title: "Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models"
authors:
  - "Ben Preston"
  - "Urban Fasel"
  - "Rafael Palacios"
  - "Andrea Castrichini"
year: 2026
venue: "AIAA Journal, Vol. 64, No. 11, pp. 6672-6682"
doi: "10.2514/1.J067349"
url: "https://doi.org/10.2514/1.J067349"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Preston2026_DataDrivenAerodynamicKernelFunctions.pdf"
status: read
tags:
  - boundary-element-method
  - potential-flow
  - neural-kernel
  - discrepancy-modeling
  - compressible-flow
  - automatic-differentiation
  - jax
  - invariance
---

> [!abstract] 摘要译述
> 本文提出了一种在边界元流动模型中利用数据驱动学习核函数来预测气动流场的方法。文章首先给出了基准势流核函数的数学形式，随后阐述了如何从计算流体力学（CFD）数据集中学习核函数。核函数可采用任意可微参数化形式，学习阶段通过基于梯度的优化策略完成，因此仅要求核函数可微。本文先通过从势流数据中重新学习点涡核函数验证了框架可行性，继而使用神经网络核函数学习了厚翼型绕流的二维定常可压缩流场。结果表明，学习得到的核函数在速度场和表面压力分布预测精度上均显著优于基准势流模型。最后，文章研究了在核函数定义中强制施加旋转不变性与平移不变性的影响，发现引入对称性约束能够以一定精度损失为代价换取更强的分布外泛化能力。

# 一句话定位

**本文把神经网络作为“残差修正项”嵌入边界元法（BEM）的点源与点涡基本解核函数中，在保持极少奇点元素与亚秒级求解开销的前提下，通过可微最小二乘求解与自动微分从 Euler CFD 数据中直接学出二维亚声速可压缩流动的物理核函数，并系统揭示了平移/旋转不变性在拟合精度与几何外推泛化之间的权衡。**

## 1. 问题与动机

飞行器设计与气动弹性分析长期面临气动模型**精度与计算代价之间的矛盾**：

- **低保真势流边界元法（Boundary Element Method, BEM）**：例如涡格法（Vortex Lattice Method, VLM）与非定常涡格法（Unsteady Vortex Lattice Method, UVLM），仅需在物面或物面内部布置少量离散元素，求解极小规模线性系统即可快速预测升力，尤其适合涉及大几何变形的气动弹性问题。但势流假设（不可压、无黏、无旋）忽略了**可压缩性与黏性效应**，在较高马赫数或厚翼型绕流中产生显著误差。
- **高保真 CFD 方法**：能够解析可压缩、黏性等复杂物理，但需要对整个流场划分高密度体网格，计算成本远高于势流模型。
- **既有折中方案的不足**：
  1. *表格式气动极曲线/剖面修正*（如将二维翼型极曲线耦合到 UVLM）：耦合通常是单向的，修正无法反向传播到尾涡环量，且难以反映展向三维效应。
  2. *势流耦合边界层求解器*（如 XFOIL 与三维积分边界层方法）：虽然改善了黏性阻力预测，但对可压缩性仅依靠基于来流条件的表面压力系数修正，无法反映物面周围整个流场的可压缩性变化，且需要较密的边界离散。
  3. *解析/经验核函数扩展*（如 Prandtl–Glauert 坐标变换、黏性指数衰减涡核、基于局部迎角的失速修正核）：强依赖经验或线性近似关系，常伴随不同翼型间的参数重标定或非光滑分段行为，难以泛化。
  4. *纯数据驱动代理模型与神经算子*：直接以神经网络端到端预测翼型气动力或瞬态偏微分方程（Partial Differential Equation, PDE）解往往需要海量数据集，且在跨几何外推和通用流场问题上仍受限于泛化瓶颈与基准偏差。

为此，本文提出**保留边界元法（BEM）的物理叠加结构与无体网格离散优势，仅替换底层基本解核函数为数据驱动的可微学习核函数（Learned Aerodynamic Kernel Functions）**：通过端到端自动微分将新物理（如亚声速可压缩性）内生注入核函数本身，同时兼顾物面压力精度与近/远场速度场精度（为未来拓展至尾迹对流模型奠定基础）。

## 2. 基准势流边界元框架

### 2.1 二维势流基本解与核函数性质

低速、高雷诺数、小迎角下的无黏不可压无旋流动满足散度为零（$\nabla \cdot \boldsymbol{v}(\boldsymbol{x}) = 0$）与标量速度势（$\boldsymbol{v}(\boldsymbol{x}) = \nabla \Phi(\boldsymbol{x})$），联立即得 Laplace 方程 $\nabla^2 \Phi = 0$。在二维边界元问题中，基本解采用强度为 $\sigma$ 的点源（point source）和强度为 $\Gamma$ 的点涡（point vortex），其诱导速度核函数分别为：

$$
\boldsymbol{v}_\sigma(\boldsymbol{r}) = \sigma \boldsymbol{K}_\sigma(\boldsymbol{r}) = \sigma \frac{1}{2\pi r}\frac{\boldsymbol{r}}{r}
$$

$$
\boldsymbol{v}_\Gamma(\boldsymbol{r}) = \Gamma \boldsymbol{K}_\Gamma(\boldsymbol{r}) = \Gamma \frac{1}{2\pi r}
\begin{bmatrix}
0 & 1 \\
-1 & 0
\end{bmatrix}
\frac{\boldsymbol{r}}{r}
$$

**通俗解释：** 上述两式是二维 Laplace 方程最基础的“影响函数”。其中 $\boldsymbol{x} \in \mathbb{R}^2$ 为目标观测点，$\boldsymbol{y} \in \mathbb{R}^2$ 为气动元素（奇点）坐标，$\boldsymbol{r} = \boldsymbol{x} - \boldsymbol{y}$ 为相对位置向量，$r = \|\boldsymbol{r}\|$ 为欧氏距离。点源核 $\boldsymbol{K}_\sigma$ 沿径向向外辐射速度（负责模拟翼型厚度排挤效应），点涡核 $\boldsymbol{K}_\Gamma$ 通过 $90^\circ$ 旋转矩阵沿切向诱导环流（负责产生升力），两者幅值均按 $1/(2\pi r)$ 随距离衰减。虽然 $r \to 0$ 处存在奇点，但元素位置本身不计入流体域，其余流场点均严格满足势流方程。

利用线性叠加原理，由 $M$ 个气动元素与自由来流 $\boldsymbol{v}_\infty$ 共同重构空间任意点 $\boldsymbol{x}$ 处的速度场：

$$
\boldsymbol{v}(\boldsymbol{x}) = \boldsymbol{v}_\infty + \sum_{j=1}^{M} \boldsymbol{K}_\mu(\boldsymbol{x} - \boldsymbol{y}_j)\mu_j
$$

**通俗解释：** 整个流场速度等于均匀来流速度加上所有 $M$ 个内部元素（点源或点涡）诱导速度的线性叠加，其中 $\boldsymbol{K}_\mu$ 和 $\mu_j$ 分别代表第 $j$ 个元素的核函数及其待求强度。这种点对点叠加结构使得流场可在任意坐标处解析采样，无需体网格。

经典势流核函数满足三条关键几何与物理性质：
1. **平移不变性（Translational Invariance）**：核函数仅依赖相对位移 $\boldsymbol{x} - \boldsymbol{y}_j$，而非绝对坐标 $(\boldsymbol{x}, \boldsymbol{y}_j)$。
2. **旋转不变性/等变性（Rotational Invariance）**：对向量值影响函数 $\boldsymbol{K}: \mathbb{R}^N \mapsto \mathbb{R}^N$，先旋转输入位移向量或先计算诱导速度再旋转结果完全一致，即 $\boldsymbol{R}\boldsymbol{K}(\boldsymbol{r}) = \boldsymbol{K}(\boldsymbol{R}\boldsymbol{r}),\; \forall \boldsymbol{R} \in SO(N)$（三维涡丝 Biot–Savart 定律可推广到同时旋转所有输入向量）。
3. **远场衰减性（Decaying Influence）**：$\lim_{r \to \infty} \boldsymbol{K}(\boldsymbol{r}) = \boldsymbol{0}$。

### 2.2 Neumann 无穿透边界条件与超定最小二乘求解

为在已知物面几何下求解未知元素强度向量 $\boldsymbol{\mu}$，本文在物面离散配置点 $\boldsymbol{x}_c$ 及其法向量 $\boldsymbol{n}_c$ 上施加 **Neumann 无穿透边界条件**（而非 Dirichlet 势边界条件，因为学习后的非势流核函数不再对应标量势函数）：

$$
\left[\mathcal{A}(\boldsymbol{x}_c, \boldsymbol{y})\boldsymbol{\mu} + \boldsymbol{v}_\infty\right] \cdot \boldsymbol{n}_c = \boldsymbol{0}
$$

**通俗解释：** $\mathcal{A}(\boldsymbol{x}_c, \boldsymbol{y})$ 是气动影响系数（Aerodynamic Influence Coefficient, AIC）矩阵，记录了所有元素 $\boldsymbol{y}$ 对所有物面配置点 $\boldsymbol{x}_c$ 的单位强度诱导速度映射。该式要求每个物面配置点上的总速度（诱导速度加来流速度）在表面法向上的分量为零，即流体不能穿透翼型表面。

- **内部元素布置策略**：相比在物面边界上布置高阶线性面元（如 XFOIL，要求面元与边界离散强绑定、元素数量较多），本文将低阶点奇点元素置于**翼型内部**。这样做只需极少元素即可刻画光滑翼型绕流，但必须同时包含**类源核**（产生厚度排挤）与**类涡核**（产生升力环量），否则单一元素类型会导致涡量与散度隐式耦合。
- **超定最小二乘与法向长度加权**：当物面配置点（边界条件）数量远大于内部元素数量时，方程组超定，采用最小二乘法求解 $\boldsymbol{\mu}$。由于最小二乘解对法向量模长 $\|\boldsymbol{n}_c\|$ 不具有缩放不变性，作者令 $\|\boldsymbol{n}_c\|$ 等于该配置点所代表物面微段的长度，从而最小化边界离散划分引入的数值偏差。

作为解析/经验核扩展的背景对照，论文亦回顾了基于线性化二维不可压 Navier–Stokes 方程的黏性涡核（Yates, 1978；Mesalles Ripoll 等, 2019）：

$$
\boldsymbol{K}_{\mathrm{visc}}(\boldsymbol{r}; Re) = \frac{1}{2\pi}\left[\frac{1}{r} + \varphi e^{\varphi r}\bigl(K_0(\varphi r) - K_1(\varphi r)\bigr)\right]
\begin{bmatrix}
0 & 1 \\
-1 & 0
\end{bmatrix}
\frac{\boldsymbol{r}}{r}, \qquad \varphi = \frac{Re}{4}
$$

**通俗解释：** 其中 $K_0, K_1$ 为修正 Bessel 函数，$Re$ 为雷诺数。该式在经典 $1/r$ 点涡核基础上附加了依赖 $Re$ 的指数衰减项以引入黏性耗散，体现了“修改核函数即可改变底层控制物理”的思路，但这类解析核高度依赖线性化或经验公式，难以推广至一般非线性可压缩流场。

## 3. 数据驱动核函数学习方法

### 3.1 核函数参数化：多项式核与神经残差核

学习核函数分为两步：（1）构造可微的参数化核表达式 $\boldsymbol{K}_\theta(\boldsymbol{x}, \boldsymbol{y}; \boldsymbol{\phi})$；（2）利用梯度优化从 CFD 快照数据中学习内部参数 $\boldsymbol{\theta}$。其中 $\boldsymbol{\phi}$ 是显式物理工况参数向量（如来流马赫数 $\mathrm{Ma}_\infty$ 与来流方向），**特意不包含任何几何形状参数**，以保证核函数可跨不同翼型几何通用。

论文对比了两种参数化形式：

1. **多项式径向衰减核（用于概念验证）**：将二维点涡的线性径向衰减 $1/r$ 推广为关于距离 $r$ 的多项式倒数：

$$
\boldsymbol{K}_\theta(\boldsymbol{r}) = \frac{1}{2\pi \sum_{i=0}^{N_\theta} \theta_i r^i}
\begin{bmatrix}
0 & 1 \\
-1 & 0
\end{bmatrix}
\frac{\boldsymbol{r}}{r}
$$

**通俗解释：** 该式通过可学习系数 $\boldsymbol{\theta} = [\theta_0, \theta_1, \dots, \theta_{N_\theta}]^\top$ 控制诱导速度随径向距离 $r$ 的衰减规律。其优点是易于显式施加远场趋零等硬约束；但人工构造解析核库属于启发式难题，表达复杂物理的能力有限。当 $\boldsymbol{\theta} = [0, 1, 0, \dots, 0]^\top$ 时，该式精确退化为经典二维点涡核。

2. **神经残差核（Neural Discrepancy Kernel，核心方法）**：采用残差建模（discrepancy modeling）思想，将势流解析核作为基准，叠加神经网络修正项 $f_\theta$：

$$
\boldsymbol{K}_\theta(\boldsymbol{x}, \boldsymbol{y}; \boldsymbol{\phi}) = \boldsymbol{K}_\mu(\boldsymbol{x} - \boldsymbol{y}) + f_\theta(\boldsymbol{x}, \boldsymbol{y}; \boldsymbol{\phi})
$$

**通俗解释：** $\boldsymbol{K}_\mu(\boldsymbol{x}-\boldsymbol{y})$ 是已知的经典点源或点涡核，$f_\theta$ 是神经网络输出的二维速度核残差修正。训练开始时将网络权重 $\boldsymbol{\theta}$ 初始化为接近零的小随机数，使模型天然以物理合理的势流解为起点，仅需学习势流与高保真流场之间的物理差异（如亚声速可压缩效应）。这一思路与从数据学习 Green 函数核的 Deep Green 网络相近；训练单张流场快照时，核函数在边界配置与全场采样中被复用数万次，大幅降低了过拟合风险。

![[assets/preston-2026-aerodynamic-kernels/论文中图6_神经核函数结构示意图.png]]

### 3.2 几何特征输入、网络架构与隐式 Kutta 条件

为避免神经网络在内部费力拟合距离和极角等非线性几何量，作者构造了显式扩展几何特征向量 $\boldsymbol{g}(\boldsymbol{x}, \boldsymbol{y})$：

$$
\boldsymbol{g}(\boldsymbol{x}, \boldsymbol{y}) \coloneqq
\begin{bmatrix}
\boldsymbol{x}^\top & \boldsymbol{y}^\top & r & \psi
\end{bmatrix}^\top
$$

**通俗解释：** $\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^2$ 分别为目标点与元素坐标，$r = \|\boldsymbol{x}-\boldsymbol{y}\|$ 为两点间欧氏距离，$\psi$ 为相对位移向量 $\boldsymbol{r}$ 与 $x$ 轴的夹角。拼接维度为 $N_\phi$ 的工况参数向量 $\boldsymbol{\phi}$ 后，神经网络映射为 $f_\theta: \mathbb{R}^{6 + N_\phi} \to \mathbb{R}^2$（此处尚未施加平移或旋转不变性）。

- **双核配置**：系统同时训练两个独立神经网络核——**神经点源（neural source）**与**神经点涡（neural vortex）**。
- **网络结构与激活函数**：采用 4 层隐藏层、每层 32 个神经元的全连接多层感知机（Multi-Layer Perceptron, MLP），继续加深加宽未见显著损失下降。激活函数选用平滑的 Swish 函数 $x / (1 + e^{-x})$，确保速度场除继承自势流基核的中心奇点外处处可微（具有良定义的 $\nabla \boldsymbol{v}$）。作者也测试了修正线性单元（Rectified Linear Unit, ReLU），尽管其梯度不连续，但所得流场形态相似。
- **隐式 Kutta 条件**：由于神经核函数处处光滑且不在后缘处放置奇点元素，后缘平滑流动的 Kutta 条件自动隐式满足，无需额外显式约束。

### 3.3 表面压力近似、端到端可微优化与梯度传播

在神经核诱导的流场中，涡量不再严格集中于点奇点，因此经典的 Joukowski 升力定理不再适用，必须通过表面压力积分获得气动力。本文采用常密度简化的局部表面压力系数公式进行概念验证：

$$
c_p(\boldsymbol{x}) = 1 - \left(\frac{\|\boldsymbol{v}(\boldsymbol{x})\|}{v_\infty}\right)^2
$$

**通俗解释：** 这是不可压定常 Bernoulli 方程给出的压力系数关系。作者明确指出，在可压缩流动中密度并非恒定，强行用该式匹配可压缩 CFD 的 $c_p$ 会导致局部速度预测产生轻微矛盾，因此必须通过损失函数中的权重在**速度场精度**与**表面压力系数精度**之间取得平衡（尽管理论上任意 $c_p \le 1$ 均可由适当速度幅值实现）。

训练目标是最小化由流场速度误差 $\Delta \boldsymbol{v}$ 和物面压力系数误差 $\Delta \boldsymbol{c}_p$ 构成的标量损失函数（实测表明，将总升力、阻力、力矩系数加入损失对结果几乎无影响，密切拟合 $c_p$ 分布已足够）：

$$
\operatorname*{argmin}_{\boldsymbol{\theta}} \mathcal{L}(\Delta\boldsymbol{v}, \Delta \boldsymbol{c}_p; \boldsymbol{\theta})
$$

$$
\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\boldsymbol{\theta}} = \frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}} + \frac{\partial \mathcal{L}}{\partial \Delta\boldsymbol{v}} \frac{\mathrm{d}\Delta\boldsymbol{v}}{\mathrm{d}\boldsymbol{\theta}} + \frac{\partial \mathcal{L}}{\partial \Delta\boldsymbol{c}_p} \frac{\mathrm{d}\Delta\boldsymbol{c}_p}{\mathrm{d}\boldsymbol{\theta}}
$$

**通俗解释：** 上式表示利用链式法则求损失函数对核函数参数 $\boldsymbol{\theta}$ 的全导数。无正则化约束时显式偏导 $\partial \mathcal{L}/\partial \boldsymbol{\theta} = \boldsymbol{0}$，核心在于将梯度反向穿透整个边界元求解流程（核函数评估 $\to$ 组装 AIC 矩阵 $\to$ 最小二乘求解元素强度 $\boldsymbol{\mu}$ $\to$ 重构流场速度与物面 $c_p$）。

- **JAX 自动微分实现**：整个求解器基于 Google JAX 构建，利用自动微分（Automatic Differentiation, AD）与向量化并行计算全导数，并采用自适应矩估计优化器（Adaptive Moment Estimation, ADAM）迭代更新参数。全流程使用 32 位单精度浮点运算（测试表明提升至 64 位双精度无明显精度增益反而降低速度）。
- **为何不采用非线性动力学稀疏辨识（SINDy）等非迭代法**：虽然基于候选函数线性组合的 SINDy 计算代价极低，但真实流体核（如上文黏性涡核）对参数往往呈强非线性依赖，且线性稀疏回归只能构造关于速度的线性损失，无法直接耦合二次型的表面压力系数匹配。

### 3.4 广义翼型内部坐标与对称不变性约束

为同时优化内部元素坐标 $\boldsymbol{y}$ 并使其自动适配不同弯度与厚度的翼型，作者引入**广义翼型内部无量纲坐标** $\hat{\boldsymbol{y}} = [\eta, \tau]^\top$：
- $\eta \in (0, 1)$：沿中弧线方向的无量纲弦向位置；
- $\tau \in (-0.5, 0.5)$：垂直于中弧线方向的局部翼型厚度分数。
采用开区间确保元素严格位于翼型内部而不触及边界；通过改写 NACA 4 位数翼型几何生成公式，即可将同一组 $\hat{\boldsymbol{y}}$ 投影到任意翼型的物理坐标 $\boldsymbol{y}$。初始元素沿中弧线 $\tau = 0$ 在 $\eta \in [0.03, 0.97]$ 均匀分布。

为提升跨几何尺度与空间位置的泛化能力，第 6 节进一步通过修改几何特征输入 $\boldsymbol{g}(\boldsymbol{x}, \boldsymbol{y})$ 强制施加**平移不变性（$T$）**、**旋转不变性（$R$）**或**双重不变性（$TR$）**：

$$
\begin{aligned}
\boldsymbol{g}_T(\boldsymbol{x}, \boldsymbol{y}) &= \begin{bmatrix} \boldsymbol{r}^\top & r & \psi \end{bmatrix}^\top, & f_{\theta,T} &: \mathbb{R}^{4 + N_\phi} \to \mathbb{R}^2 \\
\boldsymbol{g}_R(\boldsymbol{x}, \boldsymbol{y}) &= \begin{bmatrix} \boldsymbol{y}^\top & r \end{bmatrix}^\top, & f_{\theta,R} &: \mathbb{R}^{3 + N_\phi} \to \mathbb{R}^2 \\
\boldsymbol{g}_{TR}(\boldsymbol{x}, \boldsymbol{y}) &= r, & f_{\theta,TR} &: \mathbb{R}^{1 + N_\phi} \to \mathbb{R}^2
\end{aligned}
$$

$$
\boldsymbol{K}_{\theta,R}(\boldsymbol{x}, \boldsymbol{y}; \boldsymbol{\phi}) = \boldsymbol{K}_\mu(\boldsymbol{x} - \boldsymbol{y}) +
\begin{bmatrix}
\cos\psi & -\sin\psi \\
\sin\psi & \cos\psi
\end{bmatrix}
f_{\theta,R}(\boldsymbol{x}, \boldsymbol{y}; \boldsymbol{\phi})
$$

**通俗解释：**
- 去掉绝对坐标 $\boldsymbol{x}, \boldsymbol{y}$、仅保留相对向量 $\boldsymbol{r}$、距离 $r$ 与夹角 $\psi$，即硬性实现**平移不变性**（$\boldsymbol{g}_T$），防止核函数“死记硬背”训练集固定的前缘 $(0,0)$ 或后缘 $(1,0)$ 坐标。
- 去掉夹角 $\psi$、让神经网络仅输出与极角无关的局部**径向分量与切向分量**，再乘以由夹角 $\psi$ 构造的二维正交旋转矩阵还原到笛卡尔坐标系，即硬性实现**旋转等变/不变性**（$\boldsymbol{g}_R$ 与上式第二式）。
- 若两者同时施加（$\boldsymbol{g}_{TR}$），网络的几何输入仅剩单一标量距离 $r$，此时学习到的核函数在结构上最接近经典势流点源/点涡核，但仍保留对来流工况参数 $\boldsymbol{\phi}$ 的依赖。

## 4. 实验设置与结果分析

### 4.1 概念验证：从势流数据重新学习点涡核

- **算例设置**：二维平板绕流，迎角 $\alpha = 17^\circ$，布置 8 个点涡并在相邻点涡中点设置无穿透配置点，令尾缘点涡强度为零以满足定常 Kutta 条件，构成适定线性方程组。
- **学习配置**：采用多项式核（$N_\theta = 6$），损失函数定义为全场速度差欧氏范数：

$$
\mathcal{L} = \|\Delta \boldsymbol{v}\|
$$

**通俗解释：** 直接最小化重建速度场与真实势流速度场在采样点上的欧氏距离误差。由于目标线性衰减项 $\theta_1$ 与未知涡强 $\boldsymbol{\mu}$ 存在反比缩放歧义（任意非零 $\theta_1$ 均可还原同一流场），优化过程中施加归一化约束 $\|\boldsymbol{\theta}\| = 1$，并将 $\boldsymbol{\theta}$ 各分量初始化为 $1/N_\theta$，使用 ADAM（学习率 $10^{-3}$）优化。

- **验证结论**：即使仅在流场中稀疏采样 20 个均匀网格点，框架也能准确反演出唯一的线性衰减系数 $\boldsymbol{\theta} = [0, 1, 0, \dots, 0]^\top$，完整重现二维点涡基本解。唯有当采样网格过粗、平板近壁区完全缺失采样点时，才会因额外非零项导致近场（$r \to 0$）失配。

### 4.2 二维亚声速可压缩翼型数据集与训练配置

- **高保真数据集（SU2 Euler CFD）**：采用开源可压缩 Euler 求解器 SU2 生成 **300 组**二维定常绕流算例，基于拉丁超立方采样（Latin Hypercube Sampling, LHS）覆盖五维有界参数空间 $\Xi \subset \mathbb{R}^5$（见表 1）。所有翼型取单位弦长并固定置于 $(0, 0)$ 与 $(1, 0)$ 之间，通过旋转来流施加迎角；由于椭圆奇点核无法捕捉激波，数据集剔除了流场局部最大马赫数 $\max(\mathrm{Ma}) \ge 1$ 的跨声速算例。

| 参数 | 物理含义 | 采样范围 | 备注 |
| :--- | :--- | :--- | :--- |
| $m$ | 最大弯度（相对弦长） | $[0, 0.06]$ | NACA 4 位数翼型几何参数 |
| $p$ | 最大弯度距前缘位置（相对弦长） | $[0.15, 0.6]$ | 下限 $0.15$ 防止物面几何不连续 |
| $t_{\max}$ | 最大厚度（相对弦长） | $[0.08, 0.3]$ | 覆盖薄翼型至厚翼型 |
| $\alpha$ | 来流迎角（deg） | $[-15, 15]$ | 通过旋转来流实现 |
| $v_\infty$ | 来流速度（$\mathrm{m\cdot s^{-1}}$） | $[1, 200]$ | 剔除 $\max(\mathrm{Ma}) \ge 1$ 算例 |

*表 1：二维可压缩 Euler CFD 翼型数据集的五维参数空间（原文 Table 1）。*

- **流场采样网格与空间加权**：采用环绕翼型并延伸至尾迹区的结构化贴体采样网格 $\boldsymbol{x}_{\mathrm{grid}} \in \mathbb{R}^{N_a \times N_t \times 2}$（$N_a$ 沿翼面方向，$N_t$ 沿法向），严格保证无采样点落入翼型内部。速度误差按各节点代表的四边形单元面积 $a(\boldsymbol{x})$ 加权，并叠加随椭圆坐标线性衰减的空间权重（优先拟合近翼型流场）；表面 $c_p$ 误差按物面微段长度加权。
- **无量纲综合损失函数与超参数**：

$$
\mathcal{L} = \left\|\frac{\Delta\boldsymbol{v}}{v_\infty}\right\| + \lambda_1 \cdot \|\Delta\boldsymbol{c}_p\|
$$

**通俗解释：** 单算例损失等于无量纲速度误差欧氏范数与压力系数误差欧氏范数之和，使用无量纲量避免高来流速度算例主导训练；多算例总损失取所有单算例损失的欧氏范数。权重超参数取 $\lambda_1 = 1$ 取得速度与压力精度的良好折中（测试 $\lambda_1 = 20$ 会导致神经点源过拟合、非训练集速度场预测恶化）。

- **工况输入与训练资源**：工况参数 $\boldsymbol{\phi} = [\mathrm{Ma}_\infty,\; \boldsymbol{v}_\infty^\top / v_\infty]^\top$（$N_\phi = 3$，即来流马赫数与单位来流方向向量）。优化器采用 ADAM，元素离散坐标学习率为 $8 \times 10^{-4}$，核网络参数学习率为 $3 \times 10^{-2}$，统一训练 **8000 个 epoch**。所有训练在 16 核 AMD EPYC 7742 CPU + 128 GB 内存上完成（数据量适中，未使用 GPU）。

### 4.3 消融实验、计算开销与秩亏梯度失效分析

作者系统测试了“元素坐标离散优化 / 神经点涡 / 神经点源”的 8 种组合，以及每类元素个数分别为 $5, 10, 15, 25$ 时的总训练损失与 8000 epoch 的 CPU 核时开销（见表 2）。

| 优化变量：离散坐标 | 优化变量：点涡核 | 优化变量：点源核 | 5 个元素 损失 (CPU h) | 10 个元素 损失 (CPU h) | 15 个元素 损失 (CPU h) | 25 个元素 损失 (CPU h) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No | No | No | 174.8 (0) | 94.5 (0) | 88.6 (0) | 86.8 (0) |
| Yes | No | No | 84.3 (1) | 47.5 (2) | 44.2 (3) | N/A |
| Yes | No | Yes | 20.8 (45) | 14.0 (89) | 10.1 (135) | N/A |
| Yes | Yes | No | 20.2 (48) | 12.8 (98) | N/A | 10.5 (244) |
| No | No | Yes | 29.1 (45) | 19.9 (90) | 16.4 (115) | N/A |
| No | Yes | No | 23.7 (48) | 16.4 (111) | 14.9 (137) | N/A |
| No | Yes | Yes | 14.6 (99) | 11.2 (239) | 9.4 (299) | 9.3 (382) |
| **Yes** | **Yes** | **Yes** | **13.4 (119)** | **8.7 (264)** | **7.2 (306)** | **6.2 (396)** |

*表 2：不同优化变量组合与元素数量下的 8000 epoch 训练集总损失及 CPU 核时（N/A 表示因未定义梯度导致训练失败；原文 Table 2）。*

关键发现如下：
1. **联合优化带来数量级精度跃升**：以 10 元素（10 个点源 + 10 个点涡）为例，基准势流总损失为 $94.5$；仅优化内部坐标可减半至 $47.5$（仅需 2 CPU h）；引入单个神经核即可降至 $12.8 \sim 19.9$；同时优化离散坐标、神经点涡与神经点源将损失降至 **$8.7$**（降幅超 90%），25 元素时进一步降至 $6.2$。
2. **训练时间线性标度与极速推理**：组合优化的 CPU 耗时近似等于各单模块耗时之和，且随元素数量近似线性增长。推理阶段，尽管神经核略慢于经典势流，但在普通台式机上评估 **100 个算例仍耗时不足 1 秒**。
3. **细离散（25 元素）的秩亏梯度失效机制**：表中多组 25 元素配置（及 1 组 15 元素）出现 `N/A`，原因是**最小二乘解关于矩阵和右端项的梯度在矩阵秩发生变化的点处非光滑**。当元素越密集时，同类元素越容易在优化初期发生坐标重叠，导致 AIC 矩阵秩亏、反向传播梯度未定义（NaN）。

![[assets/preston-2026-aerodynamic-kernels/论文中图8_参数空间训练损失对比.png]]

从图 8 可以看出：基准势流模型在薄翼型（低 $t_{\max}$，物面距内部奇点过近）以及较高马赫数下误差显著增大；而学习核函数（10 元素全优化）在整个参数空间 $\Xi$ 上全面压低了所有算例的损失，仅在极薄翼型处略高于厚翼型。同时，图 9 展示了优化得到的最优内部元素坐标：在**未施加任何显式几何边界约束**的情况下，所有元素均自动保持在翼型内部并紧贴中弧线，且自发向前缘与后缘加密聚集以更好解析曲率剧变区。

![[assets/preston-2026-aerodynamic-kernels/论文中图9_翼型内部最优元素坐标分布.png]]

### 4.4 非训练集算例测试与学习核函数的物理形态解析

在参数空间 $\Xi$ 内选取 3 组**未参与训练**的新翼型与来流工况（见表 3），对比 CFD 真值、基准势流与 10 元素学习核模型的预测结果（图 10）。

| 参数 | Case 1（近不可压） | Case 2（中等可压缩） | Case 3（较强可压缩、负迎角） |
| :--- | :---: | :---: | :---: |
| 最大弯度 $m$ | 0.03 | 0.01 | 0.02 |
| 最大弯度位置 $p$ | 0.5 | 0.4 | 0.2 |
| 最大厚度 $t_{\max}$ | 0.25 | 0.25 | 0.15 |
| 迎角 $\alpha$ (deg) | 4 | 4 | $-3$ |
| 来流马赫数 $\mathrm{Ma}_\infty$ | 0.06 | 0.41 | 0.50 |

*表 3：图 10 中三组非训练集测试算例的参数配置（原文 Table 3）。*

![[assets/preston-2026-aerodynamic-kernels/论文中图10_非训练集算例流场误差与压力系数对比.png]]

- **流场与压力分布对比（图 10）**：在近不可压的 Case 1（$\mathrm{Ma}_\infty = 0.06$）中，基准势流与学习核均能较好吻合 CFD；但当来流马赫数升至 $0.41$（Case 2）和 $0.50$（Case 3）时，基准势流因缺失可压缩性在翼型吸力峰附近产生大面积速度误差与明显的 $c_p$ 低估，而学习核准确捕捉了可压缩加速与吸力峰增强效应，非训练集上的最大速度场相对误差仅略高于 **5%**。
- **学习核函数的物理解释（图 11）**：将非平移不变的学习核置于半弦长处 $(0.5, 0)$ 绘制流线（着色为速度倒数 $v^{-1}$ 以规避奇点极值）可见：
  1. **神经点涡**整体形态与经典势流点涡高度相似；
  2. **神经点源**发生了显著重构：近奇点区仍由经典 $1/r$ 点源主导，中远场则在上游生成低速区以更精准捕捉前缘驻点；
  3. **自发习得类 Prandtl–Glauert 压缩效应**：从 Case 2（$\mathrm{Ma}_\infty = 0.41$）到 Case 3（$\mathrm{Ma}_\infty = 0.50$），神经点源流线在垂直来流的 $y$ 方向发生明显“压缩”，在无人工显式编程的情况下自发模拟了亚声速 Prandtl–Glauert 坐标收缩变换；
  4. **流线光滑但存在空间锚定风险**：各算例流线均光滑无振荡，说明未严重过拟合；但因训练集中翼型始终固定在 $(0,0)$ 至 $(1,0)$，无不变性核函数在 $(0,0)$ 和 $(1,0)$ 处形成了空间固定的前后缘特征。

![[assets/preston-2026-aerodynamic-kernels/论文中图11_学习核函数流线对比.png]]

### 4.5 不变性权衡与分布外（OOD）几何泛化

在 10 元素配置下重新训练各类不变性组合（为保证全部组合稳定收敛，调低了优化器学习率，故 `None` 列结果略高于表 2），得到表 4：

| 优化变量：离散 | 优化变量：点涡 | 优化变量：点源 | 无不变性 (None) | 平移不变 (Translational) | 旋转不变 (Rotational) | 双重不变 (Both) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No | No | No | 94.5 | 94.5 | 94.5 | 94.5 |
| Yes | No | No | 47.5 | 47.5 | 47.5 | 47.5 |
| Yes | No | Yes | 18.3 | 23.6 | 24.2 | 29.0 |
| Yes | Yes | No | 18.4 | 22.2 | 24.4 | N/A |
| No | No | Yes | 23.2 | 32.2 | 62.2 | 68.1 |
| No | Yes | No | 23.9 | 31.4 | 55.1 | 64.6 |
| No | Yes | Yes | 17.4 | 22.6 | 50.2 | 51.5 |
| **Yes** | **Yes** | **Yes** | **12.2** | **16.3** | **18.5** | **26.5** |

*表 4：10 元素配置下不同优化变量与核函数不变性组合的训练集总损失（前两行未学习神经核，经典势流核天然满足双重不变性，故四列同值；N/A 表示未定义梯度失败；原文 Table 4）。*

- **精度—不变性权衡**：施加平移或旋转不变性后，训练拟合损失均有所上升（全优化从 $12.2$ 升至平移不变 $16.3$、旋转不变 $18.5$、双重不变 $26.5$），因为不变性禁止核函数利用固定的空间绝对坐标去记忆前/后缘局部流动特征。即便施加最严格的双重不变性，其损失仍较同离散基准势流降低近一半（$26.5$ vs $47.5$；未优化离散时 $51.5$ vs $94.5$）。对双重不变核的径向/切向分量分析（原文 Fig. 12）还表明，学习后的点源与点涡均同时包含非零径向与切向耦合分量，且偏离主要出现在较大距离 $r$ 处。
- **分布外（Out-of-Distribution, OOD）泛化测试（图 13）**：构造一个显著超出训练域的极端翼型算例——最大弯度 $m = 0.1$（训练范围 $[0, 0.06]$）且弦长缩半至 $c = 0.5\ \mathrm{m}$（训练固定 $c = 1\ \mathrm{m}$），其余参数在域内（$p = 0.4, t_{\max} = 0.15, v_\infty = 150\ \mathrm{m\cdot s^{-1}}, \alpha = 5^\circ$）。结果显示：
  - 无平移不变性的核函数由于将后缘特征硬锚定在 $(1,0)$，面对 $c = 0.5\ \mathrm{m}$ 时预测完全不可靠；
  - 采用**平移不变神经核**后，相对 Euler CFD 的综合损失显著低于基准势流：基准离散下从 $\mathcal{L} = 16.0$ 降至 $\mathcal{L} = 12.1$，配合学习得到的无量纲离散坐标后更从 $\mathcal{L} = 15.1$ 骤降至 **$\mathcal{L} = 8.0$**（误差减半），充分验证了几何对称性约束对跨尺度与超域泛化的决定性价值。

![[assets/preston-2026-aerodynamic-kernels/论文中图13_平移不变核函数分布外泛化误差.png]]

## 5. 关键贡献

1. **提出“可微边界元 + 神经残差核”混合范式**：在不破坏边界元法无体网格、极少自由度与亚秒级评估优势的前提下，将神经网络作为底层基本解核函数的残差修正项，通过 JAX 端到端自动微分穿透最小二乘 AIC 求解器直接从 CFD 数据中学习缺失物理。
2. **联合优化核函数与内部广义离散坐标**：提出适配 NACA 翼型族的内部广义坐标 $(\eta, \tau)$，使元素坐标与双神经核（点源 + 点涡）协同优化，用区区 20 个内部奇点（每类 10 个）即可将 300 组二维亚声速可压缩翼型的总损失从 $94.5$ 降至 $8.7$。
3. **揭示了学习核的可解释物理机制与不变性权衡**：可视化证明神经点源在高马赫数下自发演化出类似 Prandtl–Glauert 变换的横向压缩形态；同时通过对比 $g, g_T, g_R, g_{TR}$ 四种配置空间，定量刻画了平移/旋转不变性以可控域内精度代价换取 OOD 几何与弦长缩放泛化的规律。
4. **明确了可微最小二乘 BEM 的数值病态机理**：指出随内部元素加密，同类元素重合触发 AIC 矩阵秩亏与最小二乘梯度非光滑，是大规模离散训练发散的根本原因。

## 6. 局限与适用边界

1. **无法表征局部强非线性与间断物理**：受限于椭圆型奇点核的全局描述特性，本方法**不能捕捉激波（跨/超声速流）、流动分离与薄黏性边界层**；本文训练数据已显式排除 $\max(\mathrm{Ma}) \ge 1$ 的算例，仅适用于亚声速光滑可压缩流或黏性尾涡耗散等全局光滑问题。
2. **常密度压力系数近似的内在矛盾**：当前直接用不可压关系 $c_p = 1 - (\|\boldsymbol{v}\|/v_\infty)^2$ 计算可压缩流表面压力，隐含常密度假设，导致精确匹配压力与精确匹配速度之间存在固有冲突，需依赖损失权重 $\lambda_1$ 折中（未来可引入质量通量守恒的变密度场或独立压力场建模）。
3. **远场外推无渐近衰减保证**：神经核仅在采样网格覆盖范围内受数据监督，在超出采样域的极大径向距离 $r$ 处缺乏零衰减硬约束，可能产生非物理远场速度（工程上可通过距离阈值截断函数强制远场趋零）。
4. **非定常尾迹对流与三维推广尚未解决**：作者在结论中坦言，将该方法推广至非定常流动面临根本挑战——因为经典势流中由翼面到尾迹的环量脱落与对流机制不再直接适用；扩展至三维机翼亦面临元素类型选择（如点/线/面奇点）、高维参数空间以及三维高保真数据集构建成本等开放问题。
5. **无约束内部坐标优化的秩亏风险**：当元素数量增至 25 时，缺乏排斥正则或最小间距约束导致同类元素重叠、AIC 矩阵降秩与反向梯度 NaN，限制了更高分辨率的稳定训练。

## 7. 核心相关脉络

- **VortexNet（[[VortexNet A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions|VortexNet (Shen et al., 2025a)]]）**：在多保真气动建模路线中，采用图神经网络（Graph Neural Network, GNN）学习 VLM 与 CFD 之间的翼面压差残差，实现了对变后掠角和不同翼型机翼的较好泛化；与本文的区别在于，VortexNet 在输出场层面做后验残差修正，而本文直接修改求解器底层的核函数，使修正内生参与流场与物面边界条件的耦合求解。
- **神经算子与函数空间核学习（[[Neural Operator Learning Maps Between Function Spaces|Neural Operator (Kovachki et al., 2021)]]）**：通过将积分核参数化为神经网络学习 PDE 解算子，在一般函数空间映射与瞬态流场重建上表现突出；本文则针对气动外部绕流问题，保留经典 BEM 的奇点叠加结构与显式 Neumann 边界条件求解，避免了全流场网格化算子学习的数据需求与几何外推短板。
- **物理残差建模与核修正先驱（Ebers et al., 2024; Mesalles Ripoll et al., 2019; [[Augmenting Physical Models with Deep Networks for Complex Dynamics Forecasting|APHYNITY (Yin et al., 2021)]]）**：物理加残差（Discrepancy Modeling）框架将已知机理模型作为先验骨架、用神经网络吸收未知物理残差；本文将其具体化到气动边界元基本解层面，替代了以往依赖经验或线性化近似的解析核修正（如 Yates 黏性涡核与 Prandtl–Glauert 变换）。

## 8. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
| :--- | :--- | :--- |
| BEM | Boundary Element Method | 边界元法，利用基本解核函数将控制方程转化为边界或内部奇点线性系统求解 |
| VLM / UVLM | (Unsteady) Vortex Lattice Method | （非定常）涡格法，气动弹性中常用的低保真势流面元/涡环方法 |
| AIC | Aerodynamic Influence Coefficient | 气动影响系数（矩阵），描述单位强度气动元素对各配置点的诱导速度映射 |
| PDE | Partial Differential Equation | 偏微分方程，如 Laplace 方程、Euler 方程与 Navier–Stokes 方程 |
| AD | Automatic Differentiation | 自动微分，利用链式法则精确计算程序（含线性求解器）对内部参数的导数 |
| MLP | Multi-Layer Perceptron | 多层感知机，本文采用 4×32 全连接网络构建神经残差核 |
| Swish / ReLU | Swish / Rectified Linear Unit | 激活函数；Swish 为 $x/(1+e^{-x})$，光滑处处可微；ReLU 为 $\max(0,x)$ |
| ADAM | Adaptive Moment Estimation | 自适应矩估计随机梯度优化算法 |
| LHS | Latin Hypercube Sampling | 拉丁超立方采样，用于高维参数空间的均匀高效试验设计 |
| SINDy | Sparse Identification of Nonlinear Dynamics | 非线性动力学稀疏辨识，通过候选函数稀疏线性组合识别控制方程 |
| OOD | Out-of-Distribution | 分布外，指超出训练参数空间（如更大弯度或缩放弦长）的泛化测试工况 |

## 关联

- [[An analysis of least-squares oversampled collocation methods for compactly perturbed boundary integral equations in two dimensions|Maierhofer & Huybrechs (2022)]]（同属二维边界积分方程的最小二乘超定配置求解体系，前者给出紧扰动算子过采样最小二乘的严格收敛理论，本文则在可微最小二乘框架下将核函数推广为数据驱动神经核）
- [[On the Variational Theory of Lift|Taha & Gonzalez (2026)]]（探讨势流环量闭合与 Kutta 条件的变分物理基础，与本文光滑内部神经核隐式维持后缘平滑流动及非势流气动力提取形成对照）
- [[Augmenting Physical Models with Deep Networks for Complex Dynamics Forecasting|APHYNITY (Yin et al., 2021)]]（同属“已知物理机理 + 神经网络残差补齐”的混合建模范式，APHYNITY 面向动力学 PDE 演化项，本文面向边界元基本解核函数）
- [[VortexNet A Graph Neural Network-Based Multi-Fidelity Surrogate Model for Field Predictions|VortexNet (Shen et al., 2025a)]]（本文直接引用的多保真气动代理对比方法：VortexNet 用 GNN 修正 VLM 表面压差输出，本文直接替换底层气动核函数）
- [[Neural Operator Learning Maps Between Function Spaces|Neural Operator (Kovachki et al., 2021)]]（本文引用的函数空间积分核神经算子理论背景，与本文嵌入式边界元神经核形成方法比较）
- [[势流面元法与可微伴随]]
