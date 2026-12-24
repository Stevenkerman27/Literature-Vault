---
title: "Enhanced Unsteady Vortex Lattice Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation"
authors:
  - "Stefanie Düssler"
  - "Rafael Palacios"
year: 2024
venue: "AIAA Journal, Vol. 62, No. 3, pp. 1179–1194"
doi: "10.2514/1.J063174"
url: "https://doi.org/10.2514/1.J063174"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Dussler2024_EnhancedUVLM_NonlinearFlexible.pdf"
status: read
tags:
  - unsteady-vortex-lattice-method
  - potential-flow
  - panel-method
  - source-panel
  - polar-correction
  - nonuniform-wake
  - nonlinear-aeroelasticity
  - flexible-aircraft
  - sharpy
---

> [!abstract] 摘要译述
> 本文面向大柔性飞行器动力学仿真，系统阐述了针对非定常涡格法（UVLM）的多项物理建模扩展与数值计算改进。具体而言，研究通过线性源面元法引入机身等非升力体气动效应，在可能存在大几何变形的气动弹性耦合框架内嵌入二维翼型极曲线剖面气动修正，并推导了一种新的非均匀尾迹离散与对流格式以加速仿真计算。文章详述了各项方法的理论基础，并在典型基准算例上完成了验证；随后将所构建的建模环境应用于一款柔性验证机（SuperFLEXOP）的飞行动力学与阵风响应研究。结果表明：在机翼大变形工况下，机身气动干扰对机翼气动弹性行为产生显著影响；剖面极曲线修正改善了阻力预估精度，并能捕捉大诱导迎角下的失速起始升力衰减，进而改变阵风峰值载荷；所提出的非均匀尾迹离散格式可在全机动态仿真中降低约 20% 的计算时间，同时将引入的数值误差控制在可忽略水平。

# 一句话定位

**本文围绕开源非线性气动弹性求解器 SHARPy，从“机身气动干扰—剖面黏性极曲线修正—ALE 非均匀尾迹加速”三个维度系统升级了非定常涡格法（UVLM），在保持势流中保真计算效率的同时，使其能够以统一时域流固耦合框架模拟含机身干扰、零升阻力、失速起始与大几何变形的全机柔性动力学及阵风响应。**

## 1. 问题与动机

现代高空长航时（High-Altitude Long-Endurance, HALE）无人飞行器以及下一代大展弦比民用运输机（如采用半气动弹性铰链机翼的 Airbus AlbatrossONE 与 eXtra Performance Wing 验证机）普遍采用轻质细长柔性结构。这类飞行器在大载荷下会产生显著的**几何非线性变形**，导致结构弹性模态与刚体飞行动力学模态频率发生耦合重叠，必须进行时域全机耦合气动弹性—飞行动力学仿真。

在此类多物理场耦合问题中，高保真计算流体力学（Computational Fluid Dynamics, CFD）/计算结构动力学（Computational Structural Dynamics, CSD）全机耦合仿真即使借助大规模并行计算也成本过高；而基于势流薄翼理论的**非定常涡格法（Unsteady Vortex-Lattice Method, UVLM）** 凭借网格随大变形自适应更新、天然捕捉三维诱导阻力与非定常附加质量效应以及较低的计算代价，成为大柔性飞行器动力学仿真的核心中保真气动工具。然而，经典 UVLM 存在三项突出短板：

1. **缺乏非升力体（机身）建模能力**：UVLM 仅适用于薄升力面，无法直接刻画机身等钝体/厚体结构。虽然机身对常规翼身管状布局的总升力贡献较小，但翼身气动干扰会显著改变机翼内段载荷分布，并影响全机中性点位置（引入俯仰静不稳定力矩）以及非对称来流下的滚转静稳定性；在机翼大柔性变形工况下，翼身干扰对结构变形的放大效应更是长期缺乏系统量化。
2. **忽略黏性阻力与高迎角非线性**：经典势流模型无法计算型阻与摩阻（零升阻力），且升力线斜率固定为理论值 $2\pi$、无法反映雷诺数效应、翼型厚度修正以及大迎角失速起始。尽管黏性阻力对短时阵风弯曲变形的直接影响较小，但对飞行动力学长周期模态（如长周期/浮沉模态 phugoid mode）、巡航配平推力预估以及大诱导迎角阵风下的峰值载荷限制至关重要。
3. **长尾迹离散与对流计算代价高昂**：UVLM 需要保留足够长的尾涡网格以保证非定常升力收敛；传统固定库朗-弗里德里希斯-列维数（Courant–Friedrichs–Lewy number, CFL）$\mathrm{CFL}=1$ 的均匀尾迹网格迫使远场尾迹与后缘保持相同的细密流向尺寸，在长时域动态仿真（尤其自由尾迹 $\mathcal{O}(N_w^2)$ 复杂度下）带来沉重计算负担。

为此，本文在帝国理工学院开发的开源非线性气动弹性求解框架 **SHARPy**（Simulation of High-Aspect-Ratio Airplanes in Python, v2.2.0）中提出并集成了三项面向大柔性全机仿真的协同增强方法，并给出了从单元验证到全机静态与阵风动态响应的完整量化评估。

---

## 2. 基准非线性时域气动弹性求解框架

### 2.1 几何精确复合材料梁模型（GEBM）

结构子系统采用定义在随动固连坐标系 $A$ 下的**几何精确复合材料梁模型（Geometrically Exact Composite Beam Model, GEBM）**。该模型保留线性本构关系，但严格包含大位移与大转角下的非线性运动学关系。结构离散采用三节点二次有限元梁单元，坐标系定义包括：

- **惯性全局坐标系 $G$**：静止参考系，用于表征外部来流与全机运动轨迹；
- **机体固连坐标系 $A$**：以瞬时刚体平动与转动速度 $\boldsymbol{\beta}$ 相对 $G$ 运动，其相对 $G$ 的姿态由四元数 $\boldsymbol{\chi}$ 参数化的坐标变换矩阵 $\boldsymbol{C}^{GA}(\boldsymbol{\chi})$ 给出；
- **局部材料坐标系 $B$**：定义在各结构节点处，通过笛卡尔转动矢量与 $A$ 系相互投影。

节点弹性位移与转角记为 $\boldsymbol{\eta}$（表达在 $A$ 系中），则耦合刚体与弹性自由度的非线性结构动力学控制方程写为：

$$
\boldsymbol{\mathcal{M}}(\boldsymbol{\eta})
\begin{Bmatrix}
\dot{\boldsymbol{\beta}} \\
\ddot{\boldsymbol{\eta}}
\end{Bmatrix}
+ \boldsymbol{\mathcal{Q}}_{\mathrm{gyr}}(\boldsymbol{\beta}, \boldsymbol{\eta}, \dot{\boldsymbol{\eta}})
+ \boldsymbol{\mathcal{Q}}_{\mathrm{stiff}}(\boldsymbol{\eta})
= \boldsymbol{\mathcal{Q}}_{\mathrm{ext}}
$$

**通俗解释：** 该式是整架柔性飞机的非线性运动方程（牛顿-欧拉刚体动力学与大变形梁弹性动力学的统一形式）。其中 $\boldsymbol{\mathcal{M}}(\boldsymbol{\eta})$ 是包含刚体自由度 $\boldsymbol{\beta}$ 与弹性自由度 $\boldsymbol{\eta}$ 耦合效应的广义质量矩阵，$\boldsymbol{\mathcal{Q}}_{\mathrm{gyr}}$ 为非线性陀螺/科氏惯性广义力，$\boldsymbol{\mathcal{Q}}_{\mathrm{stiff}}$ 为几何非线性弹性恢复广义力，$\boldsymbol{\mathcal{Q}}_{\mathrm{ext}}$ 为外部气动及重力广义载荷。方程在每个时间步内采用 Newton–Raphson 法迭代求解非线性平衡，并利用显式增量形式的 Newmark-$\beta$ 格式完成时间推进。

### 2.2 非定常涡格法（UVLM）与气动—结构载荷映射

在每个流固耦合（Fluid-Structure Interaction, FSI）时间步中，气动升力面瞬时几何被离散为四边形涡格，角点坐标记为 $\boldsymbol{\zeta}(t)$，其展向离散节点与梁结构节点重合。物面每个面元布置强度为 $\boldsymbol{\Gamma}_b$ 的附着涡环；为满足后缘 Kutta–Joukowsky 条件与 Kelvin 环量守恒定理，后缘每步脱落形成强度为 $\boldsymbol{\Gamma}_w$ 的尾迹涡环格网。

尾迹建模按保真度分为三档：（1）**马蹄涡尾迹**（稳态计算）；（2）**对流给定尾迹（prescribed/convected wake）**，尾涡节点仅随自由来流与大气扰动速度向下游对流；（3）**自由尾迹（free wake）**，额外叠加所有涡环的相互诱导速度以捕捉尾迹卷起，但计算代价显著升高且多数工况下对载荷影响极小。

借助 Biot–Savart 定律，空间任意点 $\boldsymbol{x}$ 处的诱导速度场表示为附着涡与尾迹涡诱导速度的线性叠加：

$$
\boldsymbol{u}(\boldsymbol{x}, t) = \boldsymbol{\mathcal{A}}_b\bigl(\boldsymbol{x}, \boldsymbol{\zeta}(t)\bigr)\boldsymbol{\Gamma}_b(t) + \boldsymbol{\mathcal{A}}_w\bigl(\boldsymbol{x}, \boldsymbol{\zeta}(t)\bigr)\boldsymbol{\Gamma}_w(t)
$$

**通俗解释：** $\boldsymbol{\mathcal{A}}_b$ 与 $\boldsymbol{\mathcal{A}}_w$ 分别是附着涡环与尾迹涡环的气动影响系数（Aerodynamic Influence Coefficient, AIC）矩阵，其中元素记录第 $i$ 个面元的单位强度涡环在第 $j$ 个面元中心配置点处沿法向 $\boldsymbol{n}_j$ 诱导的速度分量。通过在所有升力面配置点上施加无穿透边界条件，得到线性方程组 $\boldsymbol{\mathcal{A}}_l \boldsymbol{\Gamma}_l = -(\boldsymbol{U}_\infty + \boldsymbol{U}_{\mathrm{ext}})\cdot \boldsymbol{n} = -\boldsymbol{B}_l$（下标 $l$ 表示升力面综合系统，$\boldsymbol{U}_\infty$ 为自由来流，$\boldsymbol{U}_{\mathrm{ext}}$ 涵盖阵风与非定常运动等外部速度贡献），求得环量 $\boldsymbol{\Gamma}_l$ 后，利用非定常 Kutta–Joukowsky 定理计算准定常气动力（含前缘吸力与诱导阻力）及非定常附加质量力。

随后，在惯性系 $G$ 中计算出的定常力（位于各涡段中点）与非定常力（位于面元中心）先线性插值至涡环角点 $\boldsymbol{\zeta}_{i,j}$ 得到角点力 $\boldsymbol{f}_{i,j}^G$，再利用展向网格与梁节点一一对应的特性，沿弦向 $N_j$ 个节点求和并投影至第 $i$ 个结构节点的局部材料系 $B$：

$$
\begin{aligned}
\boldsymbol{F}_i^B &= \boldsymbol{C}_i^{BG} \sum_{j=1}^{N_j} \boldsymbol{f}_{i,j}^G \\
\boldsymbol{m}_i^B &= \boldsymbol{C}_i^{BG} \sum_{j=1}^{N_j} \tilde{\boldsymbol{r}}_{i,j}^G \boldsymbol{f}_{i,j}^G
\end{aligned}
$$

**通俗解释：** 上述两式完成了从二维气动网格到一维结构梁节点的力与力矩归算。其中 $N_i, N_j$ 分别为展向与弦向气动节点数，$\boldsymbol{C}_i^{BG}$ 是由惯性系 $G$ 到第 $i$ 个结构节点局部材料系 $B$ 的坐标变换矩阵；$\tilde{\boldsymbol{r}}_{i,j}^G$ 是瞬时力臂向量 $\boldsymbol{r}_{i,j}^G = \boldsymbol{\zeta}_{i,j} - \boldsymbol{\xi}_i$（气动角点相对结构梁节点 $\boldsymbol{\xi}_i$ 的全局位置矢量）对应的反对称叉乘矩阵。两式确保大变形下的气动载荷与偏心扭转力矩都能精确传递至梁轴。

---

## 3. 三项核心气动建模与数值增强

### 3.1 非升力体（机身）建模与翼身耦合

#### 3.1.1 线性常强度源面元法（Hess–Smith）

机身等封闭非升力体无法用薄面涡格表征，本文在势流理论框架下采用基于 Hess 与 Smith 思路的**三维线性源面元法**。将非升力体湿表面离散为四边形面元，每个面元均匀布置常强度点源 $\sigma$。单个源面元在空间任意点 $\boldsymbol{r} = (x, y, z)$ 处产生的速度势为：

$$
\Phi(\boldsymbol{r}) = \frac{\sigma}{4\pi} \int_S \frac{\mathrm{d}S}{\|\boldsymbol{r} - \boldsymbol{r}_0\|}
$$

**通俗解释：** 该式是三维 Laplace 方程单层势的边界积分形式，其中 $S$ 为源面元面积，$\boldsymbol{r}_0$ 为面元上积分点位置。对该四边形积分采用 Hess–Smith 解析公式（见 Katz & Plotkin 第 10.4 章）求梯度 $\boldsymbol{u} = \partial\Phi/\partial\boldsymbol{r}$ 即可得到诱导速度。对所有非升力面元配置点施加法向无穿透边界条件，得到唯一可解的线性方程组 $\boldsymbol{\mathcal{A}}_{nl}\boldsymbol{\sigma}_{nl} = -\boldsymbol{B}_{nl}$（下标 $nl$ 指代 nonlifting bodies）。

求得各面元源强 $\sigma_j$ 后，第 $i$ 个配置点上的总切向/局部速度 $\boldsymbol{U}_i$ 与表面压力系数 $C_{p_i}$ 分别由下两式给出：

$$
\begin{aligned}
\boldsymbol{U}_i &= \sum_{j=1}^{N_j - 1} \boldsymbol{u}_{ij} \sigma_j + \boldsymbol{U}_{\infty, i} \\
C_{p_i} &= 1 - \frac{|\boldsymbol{U}_i|^2}{|\boldsymbol{U}_{\infty, i}|^2}
\end{aligned}
$$

**通俗解释：** 第一式将所有非升力源面元对第 $i$ 个配置点的诱导速度（$\boldsymbol{u}_{ij}$ 为单位强度源面元 $j$ 在配置点 $i$ 诱导的速度向量）与当地来流 $\boldsymbol{U}_{\infty, i}$ 线性叠加得到总表面速度（注：原文求和上界写作 $N_j - 1$，对应非升力体面元总数）。第二式由定常不可压伯努利方程将局部速度转化为无量纲压力系数（注：原文式 (7) 存在轻微排版印刷误植，此处按伯努利物理定义完整还原）。最终第 $i$ 个非升力面元所受无黏压力气动力为 $\boldsymbol{F}_i = -\frac{1}{2}\rho_\infty C_{p_i} S_i U_{\infty, i}^2 \cdot \boldsymbol{n}_i$。

#### 3.1.2 翼身定常耦合与“虚拟面元（Phantom Panels）”根部处理

由于 UVLM 与源面元法均满足线性 Laplace 方程，可通过核函数叠加进行联合求解。然而，在面元法常用的较粗网格下，若升力面涡格在机身表面交界处（翼身结合部）戛然而止，附着环量在此发生突变，会在翼根处产生**非物理的剧烈涡脱落**与边缘奇异性。

为此，作者采用 **虚拟面元（Phantom Panels）** 策略：将左右两侧机翼的升力面（以及对应的尾迹面元）直线延伸穿过机身内部直至对称面相连（虚拟面元几何坐标 $\boldsymbol{\zeta}_p$ 由两侧翼根结合部面板线性插值生成，展向网格尺寸与翼根一致）。虚拟面元具有以下三条规则：
- **不施加无穿透边界条件**，仅作为封闭环量连续性的内部桥接；
- **不产生任何气动力**（物理载荷仅在机身外部的真实机翼和机身表面计算）；
- **环量 $\boldsymbol{\Gamma}_p$ 不通过配置法直接求解，而是由机身左右两侧翼根交界处真实面元的环量线性插值确定**，使翼根非零附着涡量得以被对称分量自然抵消。

由此构成翼身（及多升力面）定常耦合线性系统：

$$
\begin{bmatrix}
\boldsymbol{\mathcal{A}}_l & \boldsymbol{\mathcal{A}}_{nl,l} & \boldsymbol{\mathcal{A}}_{p,l} \\
\boldsymbol{\mathcal{A}}_{l,nl} & \boldsymbol{\mathcal{A}}_{nl} & \boldsymbol{\mathcal{A}}_{p,nl}
\end{bmatrix}
\begin{bmatrix}
\boldsymbol{\Gamma} \\
\boldsymbol{\sigma} \\
\boldsymbol{\Gamma}_p
\end{bmatrix}
= -
\begin{bmatrix}
\boldsymbol{B}_l \\
\boldsymbol{B}_{nl}
\end{bmatrix}
$$

**通俗解释：** 该分块矩阵把升力面涡环环量 $\boldsymbol{\Gamma}$、机身源面元强度 $\boldsymbol{\sigma}$ 以及机身内部虚拟涡环环量 $\boldsymbol{\Gamma}_p$ 之间的相互气动干扰完整耦合在一起（例如 $\boldsymbol{\mathcal{A}}_{nl,l}$ 表示机身源面元对升力面配置点的诱导影响，$\boldsymbol{\mathcal{A}}_{p,nl}$ 表示虚拟面元对机身配置点的影响）。虽然未知数看似多出 $\boldsymbol{\Gamma}_p$，但因为 $\boldsymbol{\Gamma}_p$ 被约束为 $\boldsymbol{\Gamma}$ 中翼根结合部环量的线性插值函数，代入消元后方程组严格适定（well-posed），且所有真实物面配置点的无穿透条件均得到精确满足；同时，计算真实升力面与机身表面气动力所需的当地诱导速度均同时计入涡环与源面元的综合贡献。

#### 3.1.3 非定常准定常耦合扩展

针对非定常柔性全机仿真，鉴于机身结构刚度远高于机翼且不涉及高频局部振动，本文对非升力体采用**准定常假设（忽略非升力体的附加质量效应）**，仅在定常耦合基础上作三项轻量适配：
1. 在计算机身源面元配置点处边界条件与局部速度时，计入源面元随全机刚体/结构运动产生的瞬时速度；
2. 计入源面元与虚拟涡环随时间变化的强度对自由尾迹对流速度场的诱导贡献；
3. 在非定常气动影响系数矩阵和外部来流诱导项中，同时计入真实升力面尾迹以及**虚拟尾迹（phantom wake）** 已脱落涡环的影响。

---

### 3.2 大变形下的二维翼型极曲线剖面气动修正

为了在不破坏 UVLM 几何自适应与三维诱导阻力优势的前提下引入二维黏性效应（零升阻力、雷诺数与翼型厚度引起的升力线斜率偏离 $2\pi$、大迎角静态失速起始升力衰减，以及舵面偏转极曲线叠加），作者在 FSI 循环的“气动向结构传力”环节嵌入了一个低开销**剖面级后处理修正模块**（如图 2 所示）。

核心难题在于：**柔性机翼在大三维变形与复杂刚体/弹性非定常运动下，剖面的局部有效迎角难以直接由几何姿态定义。** 本文巧妙地将 UVLM 算出的三维剖面升力系数本身作为局部有效迎角的“代理量（surrogate）”。具体流程共分五步：

**第一步：计算第 $i$ 个机翼剖面在惯性系 $G$ 中的相对来流速度**

$$
\boldsymbol{u}_{\mathrm{rel}, i}^G = \bar{\boldsymbol{U}}_{\infty, i}^G - \boldsymbol{C}^{GA}(\boldsymbol{\chi})\left(\dot{\boldsymbol{\xi}}_i^A + \boldsymbol{v}^A + \tilde{\boldsymbol{\omega}}^A \boldsymbol{\xi}_i^A\right)
$$

**通俗解释：** 该式将外界风场速度与机翼结构自身运动速度做矢量差，得到流体相对于第 $i$ 个翼段剖面的净来流速度。其中 $\bar{\boldsymbol{U}}_{\infty, i}^G$ 取该剖面所有 UVLM 网格顶点处外部来流（含阵风）的平均值（作者指出相对传统 $1/4$ 或 $3/4$ 弦长点采样，平均取值实现更简洁且误差可忽略）；括号内依次是该节点在机体系 $A$ 中的弹性振动速度 $\dot{\boldsymbol{\xi}}_i^A$、全机刚体平动速度 $\boldsymbol{v}^A$ 以及刚体角速度 $\boldsymbol{\omega}^A$ 在节点位置 $\boldsymbol{\xi}_i^A$ 产生的牵连线速度（$\tilde{\boldsymbol{\omega}}^A$ 为反对称叉乘矩阵），经四元数旋转矩阵 $\boldsymbol{C}^{GA}(\boldsymbol{\chi})$ 转至惯性系 $G$。

**第二步：构造局部气动（稳定）坐标系 $S$ 并投影 UVLM 剖面气动力**

先将相对速度投影至局部材料系 $\boldsymbol{u}_{\mathrm{rel}, i}^B = \boldsymbol{C}^{BG}\boldsymbol{u}_{\mathrm{rel}, i}^G$，随后利用局部来流方向与局部弦线矢量 $\boldsymbol{c}_i^B$ 定义从局部材料系 $B$ 到**局部气动坐标系 $S$** 的转换矩阵 $\boldsymbol{C}^{SB}(\boldsymbol{u}_{\mathrm{rel}, i}^B, \boldsymbol{c}_i^B)$：其中 $x^S$ 轴平行于局部相对来流，$z^S$ 轴垂直于相对来流且位于局部弦线 $\boldsymbol{c}_i^B$ 与来流张成的平面内，$y^S$ 轴按右手定则补全。由此将 UVLM 算出的局部系剖面力 $\boldsymbol{F}_i^B$ 分解为阻力 $F_D$、侧力 $F_Y$ 与升力 $F_L$：

$$
\begin{bmatrix}
F_D & F_Y & F_L
\end{bmatrix}_i^\top
= \boldsymbol{C}^{SB} \boldsymbol{F}_i^B
$$

**通俗解释：** 由于柔性机翼可能产生很大的弯曲上反角与弹性扭转角，必须在每个翼段随动建立与当地来流对齐的气动系 $S$，才能准确分离出平行于来流的阻力 $F_D$ 与垂直于来流的升力 $F_L$，避免大变形几何投影失真。

**第三步：以 UVLM 剖面升力系数反推含三维下洗的局部有效迎角**

$$
\begin{aligned}
C_{l, i} &= \frac{F_L}{0.5 \rho |\boldsymbol{u}_{\mathrm{rel}, i}^G|^2 |\boldsymbol{c}_i^B| |\boldsymbol{b}_i^B|} \\
\alpha_{\mathrm{effective}} &= \frac{C_{l, i}}{2\pi} + \alpha_{0, \mathrm{camber}}
\end{aligned}
$$

**通俗解释：** 第一式利用当地动压 $\frac{1}{2}\rho |\boldsymbol{u}_{\mathrm{rel}, i}^G|^2$ 与局部剖面面积 $|\boldsymbol{c}_i^B||\boldsymbol{b}_i^B|$（$\boldsymbol{b}_i^B$ 为相邻结构节点间的展向段矢量）把 UVLM 三维升力无量纲化为剖面升力系数 $C_{l, i}$。第二式利用势流薄翼理论升力线斜率 $2\pi$ 将三维升力系数反算为等效二维有效迎角 $\alpha_{\mathrm{effective}}$，其中 $\alpha_{0, \mathrm{camber}}$ 为有弯度薄翼型的零升迎角（可由势流理论求得或用户指定；需注意原文在后续 SuperFLEXOP 算例中给出 $\alpha_{0, \mathrm{camber}} = 3.28^\circ$，系以准无限展长弯度线计算并按式 (12) 符号约定代入）。由于 $C_{l, i}$ 来自三维 UVLM，该有效迎角天然计入了有限展长三维下洗、后掠效应以及相邻翼面/机身干扰。

**第四步：查表修正剖面升力、黏性阻力与俯仰力矩**

利用来自风洞实验、XFOIL 或二维/2.5 维 CFD 的翼型极曲线表 $\bigl(\alpha, C_{l,\mathrm{polar}}, C_{d,\mathrm{polar}}, C_{m,\mathrm{polar}}\bigr)$，对各气动力分量按差异化原则修正（加 $\hat{\cdot}$ 表示修正后量）：

$$
\begin{aligned}
\hat{F}_L &= 0.5 \rho |\boldsymbol{u}_{\mathrm{rel}, i}^G|^2 |\boldsymbol{c}_i^B| |\boldsymbol{b}_i^B| C_{l, \mathrm{polar}}(\alpha_{\mathrm{effective}}) \\
\hat{F}_D &= F_D + 0.5 \rho |\boldsymbol{u}_{\mathrm{rel}, i}^G|^2 |\boldsymbol{c}_i^B| |\boldsymbol{b}_i^B| C_{d, \mathrm{polar}} \\
\hat{M} &= M + M_{\mathrm{polar}}(\alpha_{\mathrm{effective}}) + \bigl|\tilde{\boldsymbol{r}}^S F_{D_{\mathrm{polar}}} \boldsymbol{e}_x^S\bigr|
\end{aligned}
$$

**通俗解释：** 三式体现了截然不同的物理保留策略：
- **升力修正（式 13）采用“全量替换”**：用极曲线在 $\alpha_{\mathrm{effective}}$ 处查得的 $C_{l,\mathrm{polar}}$ 完全替代原 UVLM 升力，因为三维有限翼效应已内含在 $\alpha_{\mathrm{effective}}$ 中；
- **阻力修正（式 14）采用“增量叠加”**：**保留** UVLM 原本计算出的三维升致诱导阻力 $F_D$，再按当地 $C_{l,i}$ 从翼型 $C_d\text{–}C_l$ 极曲线插值查出二维黏性型阻/摩阻系数 $C_{d,\mathrm{polar}}$ 并叠加其阻力贡献；
- **俯仰力矩修正（式 15）**：在原 UVLM 力矩 $M$ 基础上，叠加 $1/4$ 弦点处由极曲线给出的黏性气动力矩 $M_{\mathrm{polar}}(\alpha_{\mathrm{effective}})$ 以及黏性阻力 $F_{D_{\mathrm{polar}}}\boldsymbol{e}_x^S$ 相对梁节点 $\boldsymbol{\xi}_i$ 的偏心力臂 $\boldsymbol{r}^S$（节点至 $1/4$ 弦点在 $S$ 系中的向量）所产生的附加力矩；若同时开启升力修正，可将式中的原始 UVLM 力矩 $M$ 替换为极曲线升力产生的偏心力矩 $|\tilde{\boldsymbol{r}}^S F_{L_{\mathrm{polar}}} \boldsymbol{e}_z^S|$。舵面偏转效应也可按叠加原理直接将对应偏角的极曲线增量加到升、阻、力矩上。

**第五步：逆变换回传结构并明确单向耦合性质**

将修正后的气动力与力矩经逆变换矩阵 $\boldsymbol{C}^{BS} = (\boldsymbol{C}^{SB})^{-1}$ 投影回局部材料系 $B$，输入 GEBM 非线性梁求解器。作者明确指出：该修正作为 UVLM 的**单向后处理**执行，**不会反向迭代更新 UVLM 的涡环环量场 $\boldsymbol{\Gamma}$**；将环量反馈视作二阶小量，以此换取近乎零额外计算开销的实时修正能力。

![[assets/dussler-2024-enhanced-uvlm/论文中图2_FSI流固耦合与剖面极曲线修正流程框图.png]]

---

### 3.3 任意拉格朗日—欧拉（ALE）非均匀尾迹重离散与对流算法

在传统拉格朗日（Lagrangian）描述中，尾迹网格上任意涡节点位置 $\boldsymbol{x}(t)$ 随当地流场速度 $\boldsymbol{u}$ 向下游对流并保持环量守恒：

$$
\boldsymbol{x}(t) = \boldsymbol{x}_0 + \int_0^t \boldsymbol{u}\bigl(\boldsymbol{x}(s), s\bigr)\,\mathrm{d}s
$$

**通俗解释：** 其中 $\boldsymbol{x}_0$ 为脱落初始位置，$\boldsymbol{u}$ 在自由尾迹中为来流加所有涡环诱导速度之和，在给定尾迹中简化为参考背景流场速度。每经过时间步 $\Delta t$，机翼后缘运动 $\boldsymbol{u}_s \Delta t$ 而旧尾迹向下游平流 $\boldsymbol{u}\Delta t$，在后缘与首个尾迹节点间天然产生长度为 $u_r \Delta t$ 的新面元。若维持全程拉格朗日直接传递（$\mathrm{CFL} = 1$），尾迹流向网格尺寸全程锁死为细密的 $u_r \Delta t$，导致长尾迹面元总数 $N_w$ 居高不下（自由尾迹复杂度达 $\mathcal{O}(N_w^2)$）。

为此，本文采用随动表面下的**任意拉格朗日—欧拉（Arbitrary Lagrangian–Eulerian, ALE）** 曲线坐标描述（源自同课题组风力机尾迹工作 Muñoz-Simón et al., 2022）：以展向脉线坐标 $\nu$ 与流向曲线坐标 $\zeta$ 参数化任意弯曲尾迹曲面，环量 $\Gamma(\zeta, \nu, t)$ 沿各脉线 $\nu$ 的流向对流满足一维双曲输运方程：

$$
\frac{\partial \Gamma}{\partial t} + u_r \frac{\partial \Gamma}{\partial \zeta} = 0
$$

**通俗解释：** 其中相对流固切向对流速度模量为 $u_r(\zeta, \nu, t) = \boldsymbol{u}(\zeta, \nu, t)\cdot \hat{\boldsymbol{\zeta}}(\zeta, \nu, t) - \boldsymbol{u}_s(0, \nu, t)\cdot \hat{\boldsymbol{\zeta}}(0, \nu, t)$（$\hat{\boldsymbol{\zeta}}$ 为流向曲线单位切向量，$\boldsymbol{u}_s$ 为固体后缘运动速度）。该方程将尾迹几何形状演化（拉格朗日对流保持任意弯曲流线形状）与尾迹网格节点分布/环量重采样（欧拉重离散）解耦，从而允许在远离机翼的远场区域使用更粗的流向涡格 $\Delta\zeta > u_r \Delta t$。

对上述输运方程采用**一阶迎风（first-order upwind）** 有限差分离散，并整理得显式时间推进公式：

$$
\begin{aligned}
\frac{\Gamma_\zeta^{t+1} - \Gamma_\zeta^t}{\Delta t} + u_r \frac{\Gamma_\zeta^t - \Gamma_{\zeta-1}^t}{\Delta \zeta} &= 0 \\
\Gamma_\zeta^{t+1} &= \left(1 - \frac{u_r \Delta t}{\Delta \zeta}\right)\Gamma_\zeta^t + \frac{u_r \Delta t}{\Delta \zeta}\Gamma_{\zeta-1}^t
\end{aligned}
$$

**通俗解释：** 式 (18)–(19) 给出了非均匀尾迹重离散的环量更新律。当局部 $\mathrm{CFL} = u_r \Delta t / \Delta\zeta = 1$（即近场均匀细网格区）时，式 (19) 精确退化为经典 UVLM 的直接移位传递 $\Gamma_\zeta^{t+1} = \Gamma_{\zeta-1}^t$，无任何数值耗散；而在远离机翼的粗化尾迹区，面板流向长度按几何级数增长至 $\Delta\zeta > u_r\Delta t$（$\mathrm{CFL} < 1$），式 (19) 退化为当前格点与上游相邻格点环量的稳定凸线性插值。由于远场涡环对机翼气动载荷的影响随距离迅速衰减，这种沿任意曲线流线执行重离散的格式（图 3）既保留了完整的三维弯曲尾迹几何与长尾迹跨度，又大幅削减了流向尾迹面板总数 $M^*$。

具体工程参数化由四个超参数控制：近场保持初始细密尺寸 $(\Delta x)_0$（与后缘面板弦长一致以精确满足 Kutta–Joukowsky 条件）的面板数 $M^*_{\mathrm{init}}$、超过 $M^*_{\mathrm{init}}$ 后的流向面板几何增长率 $\kappa$（即 $(\Delta x)_i = (\Delta x)_0 \cdot \kappa^{\,i - M^*_{\mathrm{init}}}$，原文公式处记作 $R_*^{\,i - M^*_{\mathrm{init}}}$）、流向最大允许面板尺寸上限 $(\Delta x)_{\max}$，以及最终流向总面板数 $M^*$。

![[assets/dussler-2024-enhanced-uvlm/论文中图3_非均匀尾迹重离散对流机制示意图.png]]

---

## 4. 单元级验证算例与实验设置

作者先在四组由简入繁的基准算例中对 SHARPy 中实现的新模块进行了独立验证（注：非均匀尾迹算法对二维刚性机翼阶跃阵风的基准验证已发表于作者前序会议论文 Düssler et al., AIAA 2022-2455，本文直接进入全机动态评估）：

### 4.1 椭球体无黏绕流验证（源面元解析基准）

- **实验设置**：构造扁率/离心率为 $\sqrt{15}/8$ 的二维椭圆（流向尺寸小于垂向尺寸）并绕流向轴旋转生成三维椭球体，表面离散为 **39 个流向面元 × 12 个径向（周向）面元**。
- **核心结果**：SHARPy 计算的沿流向无量纲坐标 $x/L$ 的表面压力系数 $C_p$ 分布与势流理论解析解（Katz & Plotkin 第 5.1 章）高度吻合，验证了常强度四边形源面元实现即使在较粗网格下亦具有高精度。

### 4.2 矩形机翼—圆柱机身组合体风洞验证（翼身耦合基准）

- **实验设置**：复现 Körner（1969, 1970）低速风洞实验中的**中单翼（Mid-wing）** 与 **下单翼（Low-wing）** 圆柱机身—矩形机翼组合体：
  - 中单翼：$L/R = 15,\; R/c = 0.664,\; z/R = 0.0,\; R/s = 0.222,\; \alpha = 6^\circ$；
  - 下单翼：$L/R = 16,\; R/c = 0.5,\; z/R = -0.5,\; R/s = 0.167,\; \alpha = 2.9^\circ$；
  - 统一网格离散：机翼 **16 弦向 × 41 展向**涡格、尾迹 **80 流向**面板、机身 **36 径向 × 50 轴向**源面元。
- **核心结果与物理机制**（图 6）：
  - **中单翼构型**：机身引入略微的升力提升，SHARPy 翼身耦合曲线与风洞实测整体吻合良好；仅在紧邻机身表面的最内侧涡环处出现局部数值偏高尖峰（源于离散源面元与相邻涡环的近距数值特征，但因力臂极小对机翼弯曲变形几乎无影响）。
  - **下单翼构型**：在翼身交界至 80% 展长区间内，SHARPy 翼身模型准确捕捉到了相对纯机翼显著升高的展向升力分布，与风洞数据高度一致。作者指出其物理机理包含两点：（1）机身实体排挤引起横向流线偏移，在下单翼上表面形成等压线压缩（流动加速）、下表面形成等压线发散（流动减速），直接增加升力；（2）机身占用机翼上方纵向自由通流截面积，迫使气流向下侧绕流进一步放大上洗/升力增益。

![[assets/dussler-2024-enhanced-uvlm/论文中图6_翼身组合体几何与展向升力风洞验证.png]]

### 4.3 柔性机翼—机身静态气动弹性耦合分析

- **实验设置**：基于上述下单翼基准几何（$L/R = 16,\; R/c = 0.5,\; R/s = 0.167$），设定机身总长 $L = 10\text{ m}$、机翼展长 $b = 2s = 5.976\text{ m}$，来流密度 $\rho = 1.225\text{ kg/m}^3$、速度 $U_\infty = 10\text{ m/s}$。机翼结构建模为位于 $30\% c$ 弹性轴处的直梁，基准刚度与质量参数为：$EA = 1.0\times 10^6\text{ N}\cdot\text{m}$（原文单位标注如此，刚度量级对应拉压刚度），$GJ = 1.0\times 10^3\text{ N}\cdot\text{m}^2$，$GA = 1.0\times 10^4\text{ N}\cdot\text{m}^2$，$EI_y = 2.0\times 10^3\text{ N}\cdot\text{m}^2$，$EI_z = 4.0\times 10^5\text{ N}\cdot\text{m}^2$，线密度 $\bar{m} = 0.75\text{ kg/m}$，截面转动惯量 $\bar{J} = 0.1\text{ kg}\cdot\text{m}$；机身由沿对称轴布置的刚性梁表征。通过将机翼全部刚度乘以缩放因子 $\lambda \in \{1.00, 0.33, 0.25\}$（$\lambda$ 越小机翼越柔），对比纯机翼与中单翼（$z/R = 0.0$）、下单翼（$z/R = -0.5$）构型的稳态弯曲变形。
- **核心结果**：刚性较大时（$\lambda = 1.00$），机身对机翼垂向变形几乎无影响；随着柔度增大（$\lambda = 0.33 \to 0.25$），计入机身后的翼尖垂向位移 $z/s$ 显著大于纯机翼结果，且下单翼（$z/R = -0.5$）的变形增幅明显超过中单翼（$z/R = 0.0$），直接证明在大柔性变形下必须考虑翼身气动弹性干扰。

### 4.4 有限展长机翼剖面极曲线修正风洞验证

- **实验设置**：采用 Spedding & McArthur（2010）展弦比 $\mathrm{AR} = 6.0$ 的 Eppler387 矩形机翼低速风洞实验数据，雷诺数涵盖 $Re = 10{,}000,\; 20{,}000,\; 30{,}000$。二维翼型极曲线输入直接来自同一实验中加装端板测得的准二维数据，比较纯 UVLM、UVLM + 极曲线修正与三维风洞实测的 $C_L\text{–}\alpha$ 及 $C_L\text{–}C_D$ 曲线。
- **核心结果与边界揭示**：
  - 在 $Re = 10{,}000$ 与 $Re = 20{,}000$ 下，纯 UVLM 严重高估升力线斜率且缺失型阻，而引入剖面极曲线修正后，三维有限翼的升力曲线与阻力极曲线在全迎角范围内均与风洞实验几乎完全重合；
  - 在 $Re = 30{,}000$ 下，实验在 $\alpha \approx 10^\circ$ 附近因分离流再附着形成**层流分离泡（Laminar Separation Bubble, LSB）**（等效增大翼型弯度并降低阻力），出现升力突增与阻力骤降；而极曲线修正模型将该突增延迟到更高迎角且未能捕捉对应的减阻特征。作者据此明确了方法适用边界：**二维剖面查表修正无法刻画临界雷诺数与大迎角下的三维分离泡效应**；但在民用客机或大尺寸验证机的高雷诺数飞行条件下不会出现 LSB，且该框架还可自然嵌入 Prandtl–Glauert 准定常压缩性修正以拓展 UVLM 的马赫数适用范围。

---

## 5. 代表性大柔性验证机建模与全机非线性气动弹性结果（SuperFLEXOP）

### 5.1 SuperFLEXOP 构型、模型参数与基准验证

为在接近工程实际的复杂全机构型上综合评估三项改进，本文基于欧盟 FLEXOP 无人验证机（Flutter Free Flight Envelope Expansion for Economical Performance Improvement, Unmanned Aerial Vehicle, UAV）构建了全机 SHARPy 模型（含后掠梯形机翼、变截面椭圆机身及 V 型尾翼）。由于原版 FLEXOP 机翼较刚（巡航翼尖变形仅 $2.27\%$ 半展长，远小于波音 787 巡航 $10\%$、大载荷 $26\%$ 的柔性水平），作者在保持质量与惯性分布不变的前提下，将**机翼全部结构刚度常数乘以 0.3**，构造出大柔性衍生构型 **SuperFLEXOP**；机翼所有模态频率随之缩放 $\sqrt{0.3}$ 倍，前 8 阶频率依次为 `3.16, 9.00, 12.40, 19.41, 29.83, 37.45, 51.45, 56.94 Hz`。

| 部件 | 几何/结构参数 | 数值 |
| --- | --- | --- |
| **机翼（Wing）** | 展长 $b$ / 后掠角 | $7.07\text{ m}$ / $20^\circ$ |
| | 翼根弦长 / 翼尖弦长 | $0.471\text{ m}$ / $0.236\text{ m}$ |
| | 翼型 / 根—尖相对厚度 | 定制非对称翼型（Sodja et al., 2021）/ $10\% \to 8\%$ |
| | 机翼总质量（结构质量） | $24.1\text{ kg}$（$11\text{ kg}$） |
| **V 型尾翼（Tail）** | 展长 / 后掠角 / 张开角 | $1.32\text{ m}$ / $18^\circ$ / $35^\circ$ |
| | 根弦长 / 尖弦长 / 翼型 | $0.217\text{ m}$ / $0.180\text{ m}$ / NACA0012 |
| | 分布线质量 / 截面惯量 | $\bar{m} = 1.2\text{ kg/m}$，$J = 0.1\text{ kg}\cdot\text{m}$ |
| **机身（Fuselage）** | 长度 / 最大半径 | $3.44\text{ m}$ / $0.15\text{ m}$（$R/s = 4.0\%$） |
| | 机头—机翼 / 机头—尾翼偏移 | $0.884\text{ m}$ / $2.86\text{ m}$ |
| | 分布线质量 / 有效载荷与起飞总重 | $\bar{m} = 3.0\text{ kg/m}$；机头后 $1.36\text{ m}$ 处加 $31.2\text{ kg}$ 载荷，总重 $65.4\text{ kg}$ |

- **网格收敛与基准验证（附录 + Section IV.B）**：
  - *定常收敛研究*（相对误差 $<1\%$ 准则）：每侧机翼展向取 36 单元（72 节点，相对 360 节点模态频率误差 $<1\%$），弦向 16 涡格，尾迹流向 160 涡环面元（动态示例网格：机翼/尾翼 8 弦向、71 展向机翼、35 展向尾翼、机身 24 径向 × 59 轴向）。
  - *与原版 FLEXOP 文献基准对比*（Sodja et al., 2021 的 VLM + 共旋 Timoshenko 梁模型，巡航 $U_\infty = 45\text{ m/s}$，海拔 $800\text{ m}$，$\rho_\infty = 1.1336\text{ kg/m}^3$）：在 $1g$ 与 $5g$ 载荷系数下，展向升力分布几乎完全重合；$1g$ 面外（Out-of-Plane, OOP）弯曲变形偏差极小，扭转角 $\Theta_i = \arctan\bigl((z_{i,\mathrm{TE}} - z_{i,\mathrm{LE}})/(x_{i,\mathrm{TE}} - x_{i,\mathrm{LE}})\bigr)$ 在翼尖最大偏差仅 $\Delta\Theta = 0.065^\circ$（$5g$ 下最大偏差 $-0.077^\circ$）；但在 $5g$ 大载荷下 OOP 弯曲变形出现 $22.60\%$ 的未解相对差异；100 Hz 以下前 7 阶无风模态频率吻合良好（最大小幅偏差出现在第 3 阶第一面内弯曲模态与第 5 阶第四弯曲模态）。

### 5.2 定常全机极曲线修正与机身尺度参数研究

- **二维极曲线生成**：使用 XFOIL 黏性求解器在巡航条件（$U_\infty = 45\text{ m/s}$，$h = 800\text{ m}$，$Re = 1.3\times 10^6$，假设全湍流边界层）下分别计算 SuperFLEXOP 定制非对称机翼翼型与 NACA0012 尾翼的二维升、阻、力矩极曲线；通过准无限展长弯度线计算得到机翼零升迎角参数 $\alpha_{0,\mathrm{camber}} = 3.28^\circ$，全机迎角扫描范围 $\alpha \in [-5^\circ, 30^\circ]$。
- **全机升、阻与俯仰力矩特性（图 13）**：
  1. **升力曲线**：小迎角段因高雷诺数下二维升力线斜率接近 $2\pi$，极曲线修正仅带来轻微升力提升；大迎角段成功捕捉到约 $\alpha \approx 18^\circ$ 处的全机失速分离起始（显著晚于二维翼型极曲线约 $10^\circ$ 的失速角，原因是 $20^\circ$ 后掠机翼降低了内段中央区的诱导迎角，从而推迟整机分离起始）。
  2. **阻力极曲线**：变化最为显著——引入翼型二维黏性零升阻力后，全机阻力极曲线整体右移，最小阻力系数从接近 0 提升至 $C_{D,\min} \approx 0.01$（位于 $\alpha \in [-3^\circ, -2^\circ]$）。无黏源面元机身在低迎角下仅在小数点后第四位增加微小压差阻力，高迎角下阻力增幅更明显。作者特别指出，机身大湿面积的**表面摩擦阻力**需额外计入：按湍流平板平均摩阻公式 $C_F = 0.0315 / Re_x^{1/7}$ 结合 Torenbeek 形状因子估算，机身摩阻贡献约为 $C_{D,f,\mathrm{nl}} = 7.478 \times 10^{-3}$（注：原文正文中此处误印刷为 $7.478 \cdot 10^3$，漏印负号）。
  3. **俯仰力矩曲线**：绕参考节点 $A$（翼身梁交点）计算的俯仰力矩由升力主导；关闭极曲线修正时机身影响极弱，开启极曲线修正后机身在高迎角下与升力略降对应，表现出更明显的俯仰力矩衰减。

![[assets/dussler-2024-enhanced-uvlm/论文中图13_SuperFLEXOP整机升阻与俯仰力矩特性对比.png]]

- **机身半径—半展长比 $R/s$ 敏感性研究（表 2）**：由于原始 SuperFLEXOP 机身非常细长（$R/s = 4.0\%$），远小于典型民机（A350 为 $9.21\%$、A380 为 $10.54\%$、空客 A300-600ST Beluga 为 $16.3\%$），作者在保持外露机翼平面形状和面积不变的条件下，将机身半径按 $R/R_0 \in \{1, 2, 4, 8\}$ 放大，分别剥离“机翼根部几何外扩本身造成的位移变化 $(\Delta z_{\mathrm{tip}})_{ll, R_0}$”与“同等几何下引入机身气动干扰的净翼尖位移增幅 $(\Delta z_{\mathrm{tip}})_{lf, R}$”：

| 机身缩放倍数 $R/R_0$ | 对应机身—半展长比 $R/s$（参考类比） | 纯升力面几何外扩误差 $(\Delta z_{\mathrm{tip}})_{ll, R_0}$ | 机身气动干扰净增幅 $(\Delta z_{\mathrm{tip}})_{lf, R}$ |
| --- | --- | --- | --- |
| $1$ | $4.0\%$（原 SuperFLEXOP） | $0.00\%$ | $0.08\%$ |
| $2$ | $\sim 7.7\%$ | $-0.28\%$ | $1.15\%$ |
| $4$ | $14.2\%$（类比 Beluga） | $1.01\%$ | $3.53\%$ |
| $8$ | $24.8\%$ | $5.06\%$ | $9.02\%$ |

随着机身变粗，翼根结合部附近展向升力大幅跃升；当 $R/s = 14.2\%$ 时机身气动干扰引起的翼尖垂向位移增幅已超过 $3.5\%$，当 $R/s = 24.8\%$ 时干扰范围甚至波及翼尖区，导致翼尖位移净增 **$9.02\%$**。

### 5.3 动态离散阵风响应：非均匀尾迹加速与极曲线失速载荷缓解

#### 5.3.1 非均匀尾迹离散加速与精度评估

- **动态仿真设置**：动态收敛分析表明弦向仅需 **8 个附着涡格**即可将最大翼尖位移与翼根弯/扭矩误差控制在 $0.05\%$ 以内（此时配平状态微调为 $\alpha = 0.39^\circ$、升降舵偏角 $\delta_{\mathrm{elev}} = 0.10^\circ$、推力 $T = 2.29\text{ N}$，因机翼自带初始安装扭转仍能产生足够升力）。统一时间步长 $\Delta t = 1.30833 \times 10^{-3}\text{ s}$，采用给定对流尾迹（避免自由尾迹与 V 尾直接碰撞引发数值失稳）。施加开环离散 $1-\cos$ 垂向阵风：

$$
u_{g, z} = U_{ds}\left[1 - \cos\!\left(\frac{\pi x_G}{H}\right)\right]
$$

**通俗解释：** 其中 $u_{g,z}$ 为垂向阵风速度，$x_G$ 为沿初始飞行方向的全局空间坐标，$H \in \{5, 10, 20, 40, 80, 100\}\text{ m}$ 为阵风半波长（从阵风起始到峰值速度的距离），$U_{ds}$ 为设计阵风峰值速度（原文写作 $U_{ds}/U_\infty = 10$，结合巡航 $U_\infty = 45\text{ m/s}$ 及图 15 中约 $15\%$ 翼尖位移与 $\pm 4^\circ$ 俯仰角响应量级，实际物理值为 $10\%$ 即 $U_{ds}/U_\infty = 0.10$）。

- **计算效率与误差对比（表 3 & 表 4）**：在 AMD EPYC 7742（2.25 GHz，50 GB 内存，8 核并行）平台上，将流向尾迹面板从均匀 80 个压缩为非均匀 35 个（保持总尾迹长度不变）：

| 尾迹离散方案 | 总面板数 $M^*$ | 初始尺寸 $(\Delta x)_0 / c(y)$ | 初始等距段 $M^*_{\mathrm{init}}$ | 增长率 $\kappa$ | 最大尺寸 $(\Delta x)_{\max} / c(y)$ | 最大中央处理器（CPU）耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| 均匀尾迹（Uniform） | 80 | $1/8$ | 80 | $1$ | $1/8$ | $6.73\text{ h}$ |
| 非均匀尾迹（Variable） | 35 | $1/8$ | 23 | $1.6$ | $5$ | $5.60\text{ h}$（降幅 $16.8\%$，正文综述约 $20\%$） |

全阵风波长谱下的极值归一化相对误差汇总如下：

| 阵风长度 $H$ (m) | 翼尖位移 $\Delta z_{\mathrm{tip}}$ | 翼根面外弯矩 $\Delta M_{\mathrm{OOP}}$ | 翼根扭矩 $\Delta M_T$ | 刚体垂向速度 $\Delta v_z^A$ | 俯仰角 $\Delta \theta$ |
| --- | --- | --- | --- | --- | --- |
| 5 | $-2.34\%$ | $-2.54\%$ | $-2.21\%$ | $-3.43\%$ | $-4.98\%$ |
| 10 | $-1.80\%$ | $-1.89\%$ | $-2.10\%$ | $-1.97\%$ | $-3.73\%$ |
| 20 | $-1.31\%$ | $-1.38\%$ | $1.63\%$ | $-1.53\%$ | $-2.94\%$ |
| 40 | $1.32\%$ | $1.23\%$ | $1.27\%$ | $0.46\%$ | $1.42\%$ |
| 80 | $2.07\%$ | $2.02\%$ | $1.98\%$ | $-0.19\%$ | $7.50\%$ |
| 100 | $1.89\%$ | $1.83\%$ | $2.17\%$ | $-3.5\%$ | $-2.23\%$ |

- **调参敏感性规律**：
  1. **最敏感参数为近场初始细密面板数 $M^*_{\mathrm{init}}$**：近机翼尾涡对升力影响最大，若在 $H = 5\text{ m}$ 工况下将 $M^*_{\mathrm{init}}$ 由 23 降至 20 或 15，翼尖位移误差会迅速从 $-2.34\%$ 恶化至 $-3.3\%$ 与 $-6.08\%$；
  2. **增长率 $\kappa$ 敏感性较低**：过小会削弱加速效果，过大（本算例 $\kappa > 4$）则会引入明显截断误差；最大面板尺寸 $(\Delta x)_{\max}$ 同样不敏感，适度放宽可在更少面板下维持足够尾迹长度。
  3. 全部结构位移与翼根载荷极值误差均控制在 **$2.54\%$ 以内**；刚体俯仰角在个别工况（$H=5\text{ m}$ 时 $-4.98\%$、$H=80\text{ m}$ 时 $7.50\%$）相对百分比偏大，主因是该工况下俯仰角信号本身幅值很小导致相对误差被放大。

#### 5.3.2 动态阵风中的极曲线失速修正

- **低速大迎角工况设置**：在 $U_\infty = 45\text{ m/s}$ 巡航下，阵风诱导迎角未触及 $18^\circ$ 失速起始角，极曲线修正对动态弯曲响应几乎无差异。因此作者将飞速降至 $U_\infty = 20\text{ m/s}$ 以提高巡航配平迎角，对比关闭/开启极曲线修正的配平与阵风响应（$H = 5\text{–}100\text{ m}$）：
  - **配平状态变化**：迎角由 $10.28^\circ$ 微降至 $9.57^\circ$，升降舵偏角由 $10.58^\circ$ 增至 $11.10^\circ$，**配平所需推力因计入二维黏性阻力由 $14.80\text{ N}$ 显著跃升至 $20.82\text{ N}$（+40.7%）**。
- **动态响应物理特征**：
  1. **稳态基准偏移**：开启极曲线修正后，翼尖稳态变形及翼根弯/扭矩幅值均出现恒定基准偏高——因为内翼段靠近机身处局部迎角大、率先触发失速起始升力衰减，为维持整机配平升力，翼尖外段承担了相对更高比例的载荷，更长的力臂放大了翼根弯矩与翼尖位移；
  2. **短波长阵风峰值载荷缓解**：在长阵风（$H = 80, 100\text{ m}$）下该偏移保持恒定；而在短波长强阵风（$H = 5\text{–}20\text{ m}$）下，极大诱导迎角触发沿展向的失速升力衰减，使得开启极曲线修正后的**第一峰值翼尖位移与翼根弯/扭矩显著低于纯势流预测**（原有的恒定偏高被削平甚至抵消），在峰值过后又恢复恒定偏移；
  3. **几何大变形导致的低频模态漂移**：在最短阵风 $H = 5\text{ m}$ 下出现巡航 $45\text{ m/s}$ 工况未见的非典型低频波动，作者归因于大静态变形引起的机翼固有模态频率偏移。

---

## 6. 关键贡献

1. **构建了带虚拟面元根部正则化的“源面元—UVLM”非升力体气动弹性耦合方法**：通过将升力面及尾迹延拓为机身内部无受力、无穿透约束、环量线性插值的虚拟面元（phantom panels），在粗网格下有效消除翼身交界非物理涡脱落与边缘奇异性，并首次在非线性大柔性机翼框架下量化了翼身气动干扰对大变形静/动态响应的放大效应（明确给出 $R/s \gtrsim 14\%$ 时干扰不可忽略的工程判据）。
2. **提出了适配三维大几何变形与非定常运动的非迭代剖面极曲线修正方案**：以局部气动系 $S$ 下的三维 UVLM 剖面升力系数作为有效迎角代理量，实现“升力全量替换 + 黏性阻力叠加保留三维诱导阻力 + 偏心阻力/气动力矩修正”的轻量级 FSI 耦合，无需重构网格或迭代环量即可引入零升阻力（配平推力与长周期飞行力学关键项）与静态失速起始载荷缓解效应。
3. **验证了基于 ALE 一阶迎风格式的任意曲线流线非均匀尾迹重离散方案在全机柔性阵风仿真中的有效性**：突破传统 $\mathrm{CFL} = 1$ 均匀尾迹限制，在保留全机非定常气动弹性精度的同时（载荷误差 $<2.54\%$）将尾迹流向面板数削减 $56\%$（$80 \to 35$），全机动态仿真 CPU 耗时减少约 $17\%\text{–}20\%$，并总结了 $M^*_{\mathrm{init}}$ 与 $\kappa$ 的清晰参数整定准则。
4. **开源可复现基准**：全部 SuperFLEXOP 模型、仿真与后处理脚本基于 SHARPy v2.2.0 在 Zenodo 公开归档（BSD 3-Clause），为大柔性全机非线性气动弹性研究提供了高质量开源基准。

---

## 7. 局限性与适用边界

1. **单向极曲线修正缺乏环量与尾迹反馈**：剖面极曲线修正仅作为力/力矩后处理施加于结构端，UVLM 附着环量与脱落尾涡强度未同步迭代修正。因此在出现显著流动分离或大迎角深度失速时，机翼下洗场及其对下游平尾/V 尾的气动干扰仍停留在附着势流假设，无法处理失速后多值迟滞与强尾流相互作用；同时仅涵盖**静态**失速极曲线，未考虑动态失速（dynamic stall）的迟滞与非定常涡脱落。
2. **对三维复杂黏性现象及低雷诺数分离泡失效**：如 Eppler387 在 $Re = 30{,}000$ 算例所示，二维查表模型无法捕捉层流分离泡（LSB）再附着、展向横流分离及三维激波—边界层干扰。此外，机身源面元本身为无黏势流模型，**不包含机身湿表面摩阻与尾部流动分离**，全机精确配平推力与长周期模态分析仍需额外叠加经验摩阻/形状因子估算项。
3. **机身非定常附加质量与尾迹—尾翼碰撞约束**：非升力体采用准定常假设，不适用于机身剧烈弹性振动或极高减缩频率机动；同时全机动态阵风仿真中为防止自由尾迹与 V 尾直接碰撞引发数值失稳，退回使用了给定对流尾迹，尚未验证非均匀尾迹与自由尾迹耦合下的翼—尾强干扰稳定性。
4. **ALE 非均匀尾迹的一阶迎风数值耗散**：在 $\mathrm{CFL} < 1$ 的远场粗化区，一阶迎风格式必然引入数值耗散，对极短波长高频阵风或强尾迹—尾翼近距干扰（如尾翼位于粗化区下游时）会削弱高频涡量幅值，因此必须保证足够的近场细密区长度 $M^*_{\mathrm{init}}$。
5. **基准结构校验中的未解高载荷偏差**：在与原版 FLEXOP 文献基准对比时，$5g$ 大载荷下 OOP 弯曲变形存在 $22.60\%$ 的未解释相对差异，说明不同非线性梁公式与随动载荷处理在极大载荷下仍需谨慎标定。

---

## 8. 核心相关工作与知识图谱关联

本文位于“中保真势流面元/涡格法向黏性、复杂部件与高效非定常拓展”的经典脉络中，与文献库内以下核心工作构成紧密的继承、对比与演进关系（所属专题：[[势流面元法与可微伴随]]）：

- **[[VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design|Parenteau, Sermeus & Laurendeau (2018)]]**（直接机制启发与方法比较）：本文剖面极曲线修正思想直接借鉴了 Parenteau 等人（本文引文 [24, 40]）将 2.5D 雷诺平均纳维—斯托克斯（Reynolds-Averaged Navier–Stokes, RANS）剖面数据耦合进涡格法的思路。关键差异在于：Parenteau 等面向定常多段增升装置构造了**双向非线性迭代 VLM（NL-VLM）**，通过迭代更新附着环量并引入人工耗散实现失速后稳定收敛；而本文面向**时域几何非线性大变形 FSI 动态仿真**，采用无须迭代的单向剖面后处理修正，以牺牲环量反馈为代价换取极低的每时间步计算开销及大变形局部气动系 $S$ 映射能力。
- **[[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]**（替代耦合范式对比）：针对在势流涡格法中融入二维黏性翼型数据，Mukherjee 与 Gopalarathnam 提出迭代**去弯度（decambering）** 方法——通过迭代修改各剖面等效弯度使 VLM 环量自身匹配二维黏性 $C_l, C_m$，从而将主翼失速后的真实尾流下洗传递给下游尾翼，并能预测多升力面失速后迟滞现象；与之相比，本文方案不修改涡格环量，仅覆盖附着流与静态失速起始边界，但在耦合大柔性非定常时域动力学时更简单稳定、无多值收敛发散风险。
- **[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]**（同课题组方法演进）：同样出自帝国理工学院 Rafael Palacios 课题组。Preston 等人明确指出了本文这类表格极曲线剖面修正的结构性局限——单向后处理无法反向修正尾涡环量与全场速度分布，也难以推广至复杂三维/可压缩流场；为此提出在可微边界元法（Boundary Element Method, BEM）中直接以神经网络残差替换底层点源/点涡基本解核函数，从底层物理算子而非表层载荷后处理突破势流假设。
- **[[VortexAD A Graph-Based Linear Potential Flow Analysis Framework for Large-Scale MDO|VortexAD (Scotzniovsky & Hwang, 2026)]]**（互补求解器架构对比）：两者均致力于整合面元法（厚体/非升力体）、涡格法与非定常尾迹建模以服务全机工程仿真，但技术侧重点互补——VortexAD 依托计算图框架实现全自动伴随灵敏度求导、分区向量化与本征正交分解（Proper Orthogonal Decomposition, POD）加速，面向大规模多学科设计优化（Multidisciplinary Design Optimization, MDO）；而本文立足 SHARPy 聚焦几何精确非线性梁 FSI 耦合、翼身虚拟面元结合部处理、剖面黏性查表修正以及 ALE 非均匀尾迹对流加速。
