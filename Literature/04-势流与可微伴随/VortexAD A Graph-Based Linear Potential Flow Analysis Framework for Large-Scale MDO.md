---
title: "VortexAD: A Graph-Based Linear Potential Flow Analysis Framework for Large-Scale MDO"
authors:
  - "Luca Scotzniovsky"
  - "John T. Hwang"
year: 2026
venue: "AIAA AVIATION 2026 Forum, San Diego, CA (AIAA 2026-4642)"
doi: "10.2514/6.2026-4642"
url: "https://doi.org/10.2514/6.2026-4642"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Scotzniovsky2026_VortexAD.pdf"
status: read
tags:
  - potential-flow
  - panel-method
  - vortex-lattice-method
  - free-wake
  - unsteady-aerodynamics
  - computational-graph
  - adjoint-method
  - csdl
  - ozone
  - partitioned-vectorization
  - mdo
  - vortexad
---

> [!abstract] 摘要译述
> 近年来，基于计算图建模的自动伴随敏感度分析取得显著进展，使面向飞行器设计的全面、大规模多学科设计优化（MDO）成为可能。然而，现有的大规模 MDO 示范研究仍局限于采用低保真模型来表征关键学科。空气动力学是概念设计阶段捕捉新构型核心设计权衡的最重要学科之一，但当前 MDO 中的气动分析方法呈两极分化：要么过于轻量化的低保真方法，要么计算极其昂贵的高保真方法。为填补这一空白，本文开发了面向大规模 MDO 的基于计算图的线性势流分析框架 **VortexAD**。VortexAD 采用面元法建模任意三维厚体表面，并采用涡格法（VLM）建模二维薄中弧面；对于非定常势流问题，引入含涡耗散的自由尾迹模型。基于伴随法的敏感度分析通过计算图建模框架 CSDL 自动实现。此外，本文提出了一种面向非定常尾迹脱落问题的新型常微分方程（ODE）表述方式，并引入分区向量化技术以限制瞬态流动仿真中的内存开销。在此基础上，本文在定常与非定常流动工况下开展了一系列验证与确认（V&V）研究，数值结果与解析解及实验数据吻合良好；同时通过分区向量化数值实验评估了非定常自由尾迹求解器的计算代价，在保持可接受运行时间的前提下实现了显著的内存缩减。这些研究表明，VortexAD 能够高效刻画飞行器概念设计阶段的关键气动效应。

# 一句话定位

**本文构建了基于计算系统设计语言（CSDL）与可微常微分方程（ODE）求解器 Ozone 的开源线性势流分析框架 VortexAD，将任意三维厚体源—偶极子面元法、薄面涡格法（VLM/UVLM）、带涡核扩散与环量耗散的拉格朗日激活数组自由尾迹 ODE 表述以及分区向量化内存缩减策略统一于自动伴随可微计算图之中，填补了大规模飞行器多学科设计优化（MDO）中低保真薄翼模型与高保真 CFD 之间的中保真可微气动空白。**

---

## 1. 问题与动机

航空工业的可持续发展压力（航空燃油占全球石油消耗近 7%，贡献约 3% 的全球碳排放与自 20 世纪中叶以来约 4% 的全球升温，按当前增速到 2050 年可能占全球碳排放约 25%）正推动分布式推进与电推进/混合电推进等新概念飞行器蓬勃发展，典型代表包括 X-57 Maxwell 验证机、并行电—气协同推进架构概念机（Parallel Electric-Gas Architecture with Synergistic Utilization Scheme, PEGASUS）以及电动力推进飞行验证机（Electrified Powertrain Flight Demonstrator, EPFD）。此类面向短途区域航线的低速亚声速螺旋桨构型兼具**高维设计空间**与**强非定常气动/推进干扰**特征，在概念设计阶段极难仅靠经验权衡。

大规模多学科设计优化（Multidisciplinary Design Optimization, MDO）虽已在全机概念设计中展露潜力——例如 Sarojini 等人（2023）对美国国家航空航天局（National Aeronautics and Space Administration, NASA）升力加巡航构型开展了超 100 个设计变量的 MDO，Ruh 等人（2024）进一步扩展至全任务剖面、400 个设计变量与逾 200 个约束——但现有 MDO 气动学科面临严重的**保真度双峰分布（bimodal distribution of fidelity）**：

1. **零/低保真方法（失真于厚度与复杂构型）**：二次阻力极曲线、经验模型以及升力线法（Lifting-Line Method, LLM）和涡格法（Vortex Lattice Method, VLM）仅建模薄翼中弧面，无法刻画机身、短舱或厚翼型的厚度排挤效应与复杂三维气动干扰，难以泛化至新型构型。
2. **高保真方法（难以适配概念设计大规模 MDO）**：CFD（Computational Fluid Dynamics）与涡粒子法（Vortex Particle Method, VPM）——以及与叶素动量理论（Blade Element Momentum Theory, BEMT）或浸入涡量法耦合的混合方法——虽能精确解析气动弹性、气动声学、气动推进与尾涡干扰，但依赖概念设计早期尚未定型的精细几何模型，前处理复杂且时间与内存开销巨大；即便借助消息传递接口（Message Passing Interface, MPI）、图形处理器（Graphics Processing Unit, GPU）或高性能计算（High-Performance Computing, HPC）并行加速，依然伴随高门槛配置成本。
3. **经典面元法缺乏自动伴随敏感度**：自 Hess 与 Smith（1967）提出三维厚体面元法以来，面元法（含高阶分布、自由尾迹及面元—VPM 耦合）凭借“仅离散物面、显著压缩状态维度”的优势成为经典的工业中保真气动工具（如 VSAERO 与美国国家航空航天局艾姆斯研究中心面板程序 Panel Method Ames Research Center, PMARC 等）。然而，既有面元程序普遍缺乏面向大规模梯度优化所需的**自动伴随敏感度（adjoint-based sensitivity analysis）**，因而难以直接嵌入全机大规模 MDO 工作流。

为此，作者在开源框架 **VortexAD**（`https://github.com/LSDOlab/VortexAD`）中，基于计算图建模语言 **CSDL**（Computational System Design Language）与可微常微分方程（Ordinary Differential Equation, ODE）求解库 **Ozone**，将前期发展的定常内存高效计算图面元法推广为同时支持**任意三维厚体面元法**、**二维薄面 VLM/UVLM**、**含黏性涡扩散与耗散的自由尾迹非定常 ODE 求解**以及**分区向量化（Partitioned Vectorization, PV）**的统一可微势流分析框架。

---

## 2. 线性势流控制理论与气动力/尾迹物理模型

### 2.1 三维厚体源—偶极子面元法（Dirichlet / Neumann 边界条件）

在线性化不可压、无黏、无旋且小扰动的势流假设下，速度场满足 $\vec{U} = \nabla \Phi$，连续性方程化简为全空间 Laplace 方程：

$$
\nabla^2 \Phi = 0
$$

**通俗解释：** 该式表明流体不可压缩且无旋，标量速度势 $\Phi$ 的拉普拉斯算子处处为零。将总速度势分解为均匀自由来流势 $\Phi_\infty$ 与物体引起的扰动势 $\Phi^*$（且远场处 $\Phi^* \to 0$），便可把三维体域内的偏微分方程转化为仅分布在物体表面与尾迹面上的边界积分方程。

对 Laplace 方程应用格林恒等式（Green's identity），得到空间任意点 $(x, y, z)$ 处的速度势一般解（原文式 2）：

$$
\Phi(x, y, z) = \frac{1}{4\pi} \int_{\text{body} + \text{wake}} \mu\,\mathbf{n}\cdot \nabla\!\left(\frac{1}{r}\right) \mathrm{d}S - \frac{1}{4\pi} \int_{\text{body}} \sigma \left(\frac{1}{r}\right) \mathrm{d}S + \Phi_\infty = \Phi^* + \Phi_\infty
$$

**通俗解释：** 这是三维源—偶极子面元法（source-doublet panel method）的边界积分基础。其中 $r$ 为空间观测点到表面积分微元 $\mathrm{d}S$ 的距离，$\mathbf{n}$ 为表面外法向量；$\sigma$ 为分布在物面上的源强（表征跨边界的速度跳跃，主要负责模拟三维物体的厚度排挤效应），$\mu$ 为分布在物面及尾迹面上的偶极子强度（表征跨边界的势函数跳跃，负责产生环量与升力）。

采用低阶常强度离散假设（每个离散面元上 $\sigma$ 与 $\mu$ 均为常数），并在各面元中心配置点（collocation points）施加边界条件，上述边界积分方程离散为线性方程组（原文式 3–5）：

$$
\begin{gathered}
A\mu + B\sigma + C\mu_w = V_{BC} \\[4pt]
V_{BC} =
\begin{cases}
0, & \text{Dirichlet} \\
-\vec{U}_c \cdot \mathbf{n}, & \text{Neumann}
\end{cases}
, \qquad
\vec{U}_c = \vec{U}_\infty + \vec{U}_r + \vec{\omega} \times \vec{r}
\end{gathered}
$$

**通俗解释：** 上述方程组将连续积分方程转化为可直接求解的线性代数系统。$\mu$、$\sigma$ 和 $\mu_w$ 分别是物面偶极子、物面源和尾迹偶极子强度向量；气动影响系数（Aerodynamic Influence Coefficient, AIC）矩阵 $A, B, C$ 分别度量单位强度物面偶极子、物面源和尾迹偶极子在所有配置点上诱导的势（Dirichlet 条件下）或法向速度（Neumann 条件下）。Dirichlet 条件强制物面内部及边界上的扰动势为零（$\Phi^*|_S = 0$，即总势在物面内部恒为来流势）；Neumann 条件则显式强制无穿透（$\nabla\Phi\cdot\mathbf{n} = 0$）。配置点当地运动速度 $\vec{U}_c$ 统一包含了自由来流 $\vec{U}_\infty$、非定常平动速度 $\vec{U}_r$ 与绕轴转动诱导速度 $\vec{\omega} \times \vec{r}$（定常流动仅保留 $\vec{U}_\infty$）。

为使源—偶极子组合解唯一并满足后缘光滑流动，框架显式给定源强与尾迹偶极子强度（原文式 6–7）：

$$
\sigma = -(\vec{U}_c + \vec{U}_m)\cdot \vec{n}, \qquad \mu_w = \mu_u - \mu_l
$$

**通俗解释：** 第一式将各物面面元的源强直接设为相对法向速度的负值（在内部零扰动势 Dirichlet 条件下可严格满足物面无穿透），其中附加杂项速度 $\vec{U}_m$ 为多物理场扩展预留了统一接口——例如可注入积分边界层吹吸速度（transpiration velocity，源自 VSAERO）或涡粒子尾迹诱导速度。第二式是厚体后缘的库塔条件（Kutta condition）：强制最靠近后缘的尾迹面元偶极子强度 $\mu_w$ 等于上下表面后缘面元偶极子强度之差 $\mu_u - \mu_l$，从而确保后缘净环量为零。代入这两式后，线性系统 $A\mu + B\sigma + C\mu_w = V_{BC}$ 中唯一的未知量便只剩物面偶极子强度向量 $\mu$。

在具体影响系数实现上，VortexAD 采用经典三维面元程序 **VSAERO**（Vortex Separation Aerodynamics; Maskew, 1987）的公式直接在**全局坐标系**下计算源与偶极子的诱导势及源的诱导速度，避免了传统 Hess–Smith 方法在每个面元局部坐标系间反复坐标变换的繁琐；而偶极子面元诱导速度则利用“常强度偶极子面元等价于沿面元四条边闭合的涡环”的数学等价性，逐边套用 Biot–Savart 定律累加求得。

---

### 2.2 二维薄面涡格法（VLM / UVLM）与 Biot–Savart 诱导速度

对于忽略厚度的薄升力面（如机翼中弧面或细长螺旋桨桨叶），VortexAD 将其离散为平面涡格，仅在配置点施加纯 Neumann 无穿透边界条件（原文式 8–10）：

$$
(\vec{U}_c + \vec{u}_i)\cdot \mathbf{n} = 0
\;\Longrightarrow\;
A\Gamma + B\Gamma_w = -V_n, \qquad V_n = \vec{U}_c \cdot \mathbf{n}
$$

**通俗解释：** 几何布置遵循经典涡格法（VLM）的“1/4–3/4 弦长准则”：附着涡环（bound vortex rings）布置在每个网格面元向后平移 1/4 弦长的位置，配置点位于面元 3/4 弦长处（即附着涡环几何中心）。矩阵 $A$ 与 $B$ 分别表示单位强度附着涡环与尾迹涡环在配置点处诱导速度沿法向 $\mathbf{n}$ 的投影，$\Gamma$ 与 $\Gamma_w$ 为对应环量强度，$V_n$ 为来流与刚体运动引起的法向穿透速度。

将每个涡环分解为若干直涡线段后，单根强度为 $\Gamma$ 的涡线段 $ab$ 在空间任意点 $P$ 处诱导的速度 $\vec{q}_{ab}$ 由 Biot–Savart 定律给出（对应原文式 11）：

$$
\vec{q}_{ab} = \frac{\Gamma}{4\pi} \frac{\boldsymbol{r}_a \times \boldsymbol{r}_b}{\|\boldsymbol{r}_a \times \boldsymbol{r}_b\|^2}\, \boldsymbol{r}_0 \cdot \left(\frac{\boldsymbol{r}_a}{\|\boldsymbol{r}_a\|} - \frac{\boldsymbol{r}_b}{\|\boldsymbol{r}_b\|}\right)
$$

**通俗解释：** 其中 $\boldsymbol{r}_a$、$\boldsymbol{r}_b$ 分别为涡线段起点与终点指向目标点 $P$ 的位移矢量，$\boldsymbol{r}_0$ 为涡线段方向矢量（$\boldsymbol{r}_0 = \boldsymbol{r}_a - \boldsymbol{r}_b$），分母中的叉乘模长平方刻画点到涡线垂直距离的平方衰减特性。组装矩阵 $A, B$ 时取 $\Gamma = 1$ 并对涡环各边求和。（注：原文式 11 排版存在一处轻微印刷误植，将括号内第一项分母印作了 $\|\boldsymbol{r}_b\|$，此处按物理正确的 Biot–Savart 表达式还原并予标注。）

薄面的后缘库塔条件将最新脱落的尾迹涡环环量直接设为后缘附着涡环环量（原文式 12）：

$$
\Gamma_w = \Gamma_{TE}
$$

**通俗解释：** 该式要求紧邻后缘的尾迹涡环强度 $\Gamma_w$ 等于后缘面元附着涡环强度 $\Gamma_{TE}$，使得后缘重合边上的反向涡丝环量恰好相互抵消，从而消除后缘速度奇性并封闭线性系统以求解 $\Gamma$。

---

### 2.3 气动力后处理与 Prandtl–Glauert 亚声速压缩性修正

VortexAD 针对厚体面元与薄面涡格分别采用**表面压力积分**与**库塔—茹科夫斯基（Kutta–Joukowski）定理**计算气动力：

#### （1）三维厚体面元后处理（原文式 13–17）

$$
\begin{gathered}
\vec{Q} = \vec{U}_c + \nabla\mu + \sigma \mathbf{n} \\[4pt]
C_p = 1 - \frac{Q^2}{U_\infty^2} + C_{p_{\mathrm{uns}}}, \qquad C_{p_{\mathrm{uns}}} = -\frac{2}{U_\infty^2}\frac{\mathrm{d}\Phi}{\mathrm{d}t}
\end{gathered}
$$

**通俗解释：** 第一式重构每个面元外表面上的总速度 $\vec{Q}$，它等于当地运动/来流速度 $\vec{U}_c$、沿面元切向的偶极子表面梯度 $\nabla\mu$（见第 3.2 节数值微分）与沿法向的源强跳跃 $\sigma\mathbf{n}$ 之和。第二式基于非定常不可压伯努利方程求得压力系数 $C_p$，其中非定常附加项 $C_{p_{\mathrm{uns}}}$ 刻画物面速度势随时间的变化率（在内部零扰动势 Dirichlet 边界条件下，物面扰动势直接等于局部偶极子强度 $\Phi = \mu$；定常情形下 $C_{p_{\mathrm{uns}}} = 0$）。

$$
C_{p_c} = \frac{C_p}{\sqrt{1 - M_\infty^2}}, \qquad \vec{F}_k = -\frac{1}{2}(C_{p_c})_k \rho U_\infty^2 S_k \mathbf{n}_k
$$

**通俗解释：** 上式先利用普朗特—格劳厄特（Prandtl–Glauert）因子 $1/\sqrt{1 - M_\infty^2}$（$M_\infty$ 为来流马赫数）引入线性亚声速可压缩性修正，再乘以动压 $\frac{1}{2}\rho U_\infty^2$、面元面积 $S_k$ 和内法向 $-\mathbf{n}_k$ 得到第 $k$ 个面元所受压力向量 $\vec{F}_k$，进而投影至平行与垂直来流方向获得阻力与升力。

#### （2）二维薄面涡格后处理（原文式 18–21）

$$
\begin{gathered}
\vec{F}_k = \rho \Gamma_k (\vec{l}_k \times \vec{V}_k) + \vec{F}_{\mathrm{uns}}, \qquad \vec{V}_k = \vec{U}_c + \vec{v}_i, \qquad \vec{v}_i = A\Gamma_b + B\Gamma_w \\[4pt]
\vec{F}_{\mathrm{uns}} = \rho S_k \mathbf{n}_k \frac{\mathrm{d}\Gamma_{b_k}}{\mathrm{d}t}, \qquad \vec{F}_{k_c} = \frac{\vec{F}_k}{\sqrt{1 - M_\infty^2}}
\end{gathered}
$$

**通俗解释：** 对于薄面涡格，第 $k$ 个面元的定常/准定常气动力由 Kutta–Joukowski 定理给出，其中 $\Gamma_k$ 为附着涡段上的净环量，$\vec{l}_k$ 为有量纲附着涡段矢量，$\vec{V}_k$ 为该涡段处的总速度（由当地运动速度 $\vec{U}_c$ 与所有附着涡 $\Gamma_b$、尾迹涡 $\Gamma_w$ 经 Biot–Savart 定律诱导的总速度 $\vec{v}_i$ 叠加而成）。非定常附加力 $\vec{F}_{\mathrm{uns}}$ 正比于附着涡环量对时间的变化率 $\mathrm{d}\Gamma_{b_k}/\mathrm{d}t$，捕捉附加质量（added mass）与瞬态升力响应。最后同样对薄面气动力直接施加 Prandtl–Glauert 因子 $1/\sqrt{1 - M_\infty^2}$ 做亚声速可压缩性缩放。

---

### 2.4 自由尾迹对流、涡核扩散与环量耗散模型

在非定常流动中，尾迹面元并非沿预设直线刚性后移，而是采用**自由尾迹（free-wake）**方法随当地总速度演化，从而自然捕捉翼尖涡卷起（wing-tip vortex roll-up）与螺旋桨滑流收缩等强非线性效应（原文式 22–23）：

$$
\vec{V}_w = \vec{V}_\infty + \vec{v}_{wi}, \qquad \vec{v}_{wi} = A\mu + B\sigma + C\mu_w
$$

**通俗解释：** 尾迹节点总对流速度 $\vec{V}_w$ 等于自由来流 $\vec{V}_\infty$ 加上物面偶极子 $\mu$、物面源 $\sigma$ 以及全部已脱落尾迹偶极子 $\mu_w$ 在尾迹节点上共同诱导的速度 $\vec{v}_{wi}$。其中物面偶极子与尾迹偶极子的诱导速度均分解为面板边线上的涡丝按 Biot–Savart 定律计算，物面源的诱导速度采用 VSAERO 全局坐标系解析式计算。

由于纯无黏势流既无法消除涡丝奇点、也无法反映真实湍流尾迹中的黏性扩散与能量衰减，VortexAD 借鉴文献中已验证的经验物理模型（De Gregorio 等, 2021；Ingraham, 2023），在自由尾迹中嵌入了**有限涡核扩散（vortex diffusion）**与**环量指数耗散（vortex dissipation）**机制（原文式 24–26）：

$$
r_c = \sqrt{r_{c0}^2 + 4\alpha\,\delta\nu\,t}, \qquad \delta\nu = \nu + a_1 \Gamma
$$

**通俗解释：** 上述涡核扩散方程刻画黏性引起的有限涡核半径 $r_c$ 随尾迹微元龄期（age）$t$ 的展宽增长（避免尾迹相互逼近时 Biot–Savart 分母奇异并表征黏性扩散）：$r_{c0}$ 为刚从后缘脱落时的初始涡核半径，$\nu$ 为运动黏度，$\delta\nu$ 为有效平均湍流黏度，$\alpha$ 为 Oseen 系数（本文取 $1.25643$），$a_1$ 为 Squire 系数（本文令 $a_1 = 0$，即暂忽略环量强度对涡核生长的贡献）。

$$
\Gamma(t) = \Gamma_0 \exp\!\left(-\frac{bq}{s}t\right)
$$

**通俗解释：** 该指数耗散模型刻画环境湍流引起的尾迹涡环量随时间衰减：$\Gamma_0$ 为后缘初脱时的环量强度，$\frac{bq}{s}$ 为表征环境湍流度影响的经验衰减常数（本文依据 De Gregorio 等人 2021 年旋翼实验观测取 $\frac{bq}{s} = 2.5$）。

---

## 3. VortexAD 计算图实现架构与核心数值算法

### 3.1 CSDL 计算图、自动伴随敏感度与多网格/自动后缘检测

VortexAD 完全基于计算图建模语言 **CSDL**（Gandarillas 等, 2024）构建。所有气动分析步骤——从几何网格处理、AIC 矩阵组装、线性方程组求解、非定常自由尾迹时间推进到气动力积分——均被表达为可组合的有向无环/循环计算图（原文图 1 展示了非定常自由尾迹求解器的完整计算图）。这种范式带来两项核心收益：
1. **自动伴随敏感度分析（Automated Adjoint Sensitivity Analysis）**：CSDL 自动对整个计算图执行反向模式微分与隐式/伴随求导，使任意数量的设计变量（如机翼外形、扭转分布、桨叶几何参数）都能以与设计变量维数几乎无关的代价获得精确梯度，无缝对接大规模梯度 MDO。
2. **向量化与图级变换优化**：编译器可在计算图层面对算子序列执行向量化与图优化以提升执行效率。

在几何离散层面，VortexAD 同时支持四类网格：三维非结构三角形网格、三维四边形网格、混合三角—四边形网格以及结构化二维中弧面薄网格（原文图 2）。作者指出，**以四边形为主（quad-dominant）的网格通常更优**，因为四边形的两个面内正交主方向更易与表面流动属性变化方向对齐；而在机翼—机身交界处或锐边等复杂区域，三角形单元可避免单元塌缩并改善边界贴合度。

对于非结构三维面网格，求解升力流动必须自动识别后缘（trailing edge）以施加库塔条件（式 7）。VortexAD 继承其前期工作（Scotzniovsky & Hwang, 2025）提出的**双判据自动后缘检测算法**：相邻两个面元共享的边被标记为后缘，当且仅当（1）两个面元的外法向量 $\vec{n}_1, \vec{n}_2$ 均指向下游方向，且（2）两面元在共享边处形成足够尖锐的夹角，满足阈值角 $\theta_{TE}$ 条件（原文式 27）：

$$
\vec{n}_1 \cdot \vec{n}_2 < \cos(\theta_{TE})
$$

**通俗解释：** 该式通过比较相邻面元外法向量的点积（即法向夹角余弦值）与阈值 $\cos(\theta_{TE})$ 来判定几何尖锐度——法向夹角越大（说明上下表面在该边处急剧转折形成尖后缘），$\vec{n}_1 \cdot \vec{n}_2$ 越小，从而自动锁定所有后缘边及对应上下表面面元。对于结构化薄面网格，后缘单元则直接由数组索引确定。

---

### 3.2 表面偶极子梯度的向量化最小二乘微分

计算三维厚体表面总速度（式 13）需要求解面元表面上的切向偶极子梯度 $\nabla\mu = [\partial\mu/\partial l,\, \partial\mu/\partial m]^T$（$l, m$ 为第 $i$ 个面元的两个正交面内单位基矢量）。为兼容任意多边形（本文聚焦三角形与四边形）非结构网格，VortexAD 对第 $i$ 个面元的全部 $N$ 个邻接面元 $j = 1, \dots, N$ 进行一阶泰勒展开（原文式 28–29）：

$$
\mu_j = \mu_i + \frac{\partial\mu}{\partial l}\Delta l + \frac{\partial\mu}{\partial m}\Delta m
\;\Longleftrightarrow\;
(\nabla\mu_i)\cdot \boldsymbol{r}_{ij} = \mu_j - \mu_i
$$

**通俗解释：** 该式将邻接面元 $j$ 与当前面元 $i$ 的偶极子势差 $\mu_j - \mu_i$ 表示为面元 $i$ 表面切向梯度 $\nabla\mu_i$ 与局部切平面位移矢量 $\boldsymbol{r}_{ij} = (\Delta l_{ij}, \Delta m_{ij})$ 的内积，为在非结构多边形网格上数值重构表面切向速度提供了局部线性关系。

将面元 $i$ 与全部 $N$ 个邻接面元的展开式联立，构成如下 $N \times 2$ 最小二乘线性方程组（原文式 30）：

$$
\begin{bmatrix}
\Delta l_{i1} & \Delta m_{i1} \\
\Delta l_{i2} & \Delta m_{i2} \\
\vdots & \vdots \\
\Delta l_{iN} & \Delta m_{iN}
\end{bmatrix}
\begin{bmatrix}
\frac{\partial\mu}{\partial l} \\[4pt]
\frac{\partial\mu}{\partial m}
\end{bmatrix}_i
=
\begin{bmatrix}
\mu_1 - \mu_i \\
\mu_2 - \mu_i \\
\vdots \\
\mu_N - \mu_i
\end{bmatrix}
$$

**通俗解释：** 上式将所有邻接面元的势差与位移约束堆叠为超定线性系统。若对网格上成千上万个面元逐个循环组装并调用通用线性求解器会十分缓慢；VortexAD 采用**正规方程向量化解析求解**：对上式左乘系数矩阵转置，将所有面元的梯度求解转化为可一次性全网格并行向量化的 $2 \times 2$ 矩阵闭式逆运算，兼顾了非结构多边形通用性与极高计算吞吐率。

---

### 3.3 分区向量化（Partitioned Vectorization, PV）内存缩减机制

势流面元法的核心计算与内存瓶颈在于**全耦合 $n \times n$ 气动影响矩阵的组装**（本文聚焦直接线性求解器，需显式构造完整线性系统矩阵）。在计算图框架下，**全向量化（Full Vectorization, FV）** 虽能规避循环、实现最快计算，但由于单个矩阵元素的 VSAERO/Biot–Savart 计算包含高达 $C \gtrsim 100$ 个顺序中间操作，同时计算全部 $n^2$ 个矩阵元素需在内存中同时驻留 $C n^2$ 量级的中间张量，导致中大规模网格即刻面临内存爆炸。

为此，VortexAD 将前期针对定常面元法提出的**分区向量化（Partitioned Vectorization, PV）** 推广至非定常自由尾迹框架。PV 将大规模向量化矩阵计算切分为尺寸为 $a \times b$（行分块大小 $a$、列分块大小 $b$）的若干子块按序计算，支持**按行（row）、按列（column）、先行后列（row-column）、先列后行（column-row）**四种分块遍历策略（如图 3 所示）。

![[assets/scotzniovsky-2026-vortexad/论文中图3_分区向量化显式矩阵组装策略.png]]

*论文中图 3：显式矩阵组装的四种分区向量化策略对比，从左至右依次为按行、按列、先行后列、先列后行；$a, b$ 分别为行、列分块尺寸，左上角编号指示各分块的执行顺序。*

采用分区向量化后，显式组装 $n \times n$ 矩阵的峰值内存开销从 $C n^2$ 降至：

$$
M_{\mathrm{PV}} = n^2 + C a b
$$

**通俗解释：** 其中 $n^2$ 是最终必须存放的显式线性系统矩阵本身，$C a b$ 是单个 $a \times b$ 分块在计算过程中所需的中间变量缓存（计算完当前块即可覆盖复用内存）。当选取较小的分块尺寸 $a, b$（例如极端情况取 1）时，中间缓存项 $C a b$ 相对 $n^2$ 几乎可以忽略，从而大幅削减内存占用。然而作者明确指出：**当面元总数 $n \ge 10^4$ 时，仅靠显式矩阵本身的 $n^2$ 存储仍会主导内存并变得难以承受**，此时必须转向无需显式存储稠密矩阵的迭代线性求解器。

更进一步，VortexAD 还将分区向量化推广至框架中大量的**矩阵—向量乘积与张量—向量乘积**（如式 3、9 的右端项组装以及式 23 的自由尾迹诱导速度 $A\mu + B\sigma + C\mu_w$）：通过按行分块在组装每个子块的同时直接与对应强度向量完成缩并累加，**彻底避免显式生成完整的 $n^2$ 影响矩阵或张量**，在非定常运行时节省了巨量内存。

---

### 3.4 基于激活数组的拉格朗日尾迹脱落 ODE 表述（Ozone 集成）

本文最具原创性的算法贡献，是将离散时间步推进的非定常自由尾迹脱落问题重构为一个**可复用静态计算图的拉格朗日常微分方程（ODE）系统**，以实现与基于 CSDL 的开源可微 ODE 求解库 **Ozone**（`https://github.com/LSDOlab/ozone`；Sperry & Hwang, 2025）的深度融合。

#### 为何必须引入“预分配 + 拉格朗日视角 + 激活数组”？
在计算图建模范式下，若要在每个时间步复用同一个计算图（避免展开为随时间步数线性膨胀的巨型静态图），所有 ODE 状态数组和动态参数都必须在全仿真总步数 $nt$ 上**预先静态分配固定形状**——这意味着在任意中间时刻，数组中必然同时包含“已从后缘脱落的活跃尾迹行”与“尚未脱落的休眠占位行”。

作者对比了两种状态追踪视角：
- **欧拉视角（Eulerian perspective）**：每推进一个时间步，将尾迹状态整体沿数组向下游平移一格。但作者在数值实验中发现，这种方式引入的有限差分误差会不断累积，最终引发严重的**尾迹数值失稳**。
- **拉格朗日视角（Lagrangian perspective，本文采用）**：将固定数组槽位绑定到每一批物理尾迹节点与尾迹面元上并随流追踪，同时引入类 Python 零基索引（zero-based indexing）的**连续开关激活数组（activation arrays）**，仅对当前已脱落或刚脱落的尾迹行开启时间导数。

记总时间步数为 $nt$、当前时间步索引为 $n$，ODE 的两组核心状态变量为尾迹节点坐标 $x_w$ 和尾迹偶极子/涡环强度 $\mu_w$（由于偶极子面元与涡环诱导速度完全等价，该表述同时适用于厚体面元尾迹 $\mu_w$ 与薄面涡格尾迹 $\Gamma_w$）。

#### （1）尾迹节点对流运动方程（原文式 31–32）

$$
\begin{gathered}
\frac{\mathrm{d}x_w}{\mathrm{d}t}[n, :] = \dot{x}_w[n, :] = V_w[n, :]\, A_x[n, :] \\[4pt]
A_x[n, i, :] =
\begin{cases}
1, & i \in [nt - n - 1,\; nt - 1] \\
0, & \text{else}
\end{cases}
\end{gathered}
$$

**通俗解释：** 第一式将每个尾迹节点的速度导数 $\dot{x}_w$ 设为当地总对流速度 $V_w = V_\infty + V_i$（按式 23 计算）与速度激活数组 $A_x$ 的逐元素乘积。第二式定义了倒序填充的激活掩码：在第 $n$ 步时，只有位于数组尾部 $[nt - n - 1,\; nt - 1]$ 区间内、已经脱落进入流场的 $n + 1$ 行尾迹节点被激活（$A_x = 1$）并随流场自由对流；其余尚未脱落的预分配节点导数为零、保持静止。

#### （2）尾迹偶极子/环量演化方程（原文式 33–37）

$$
\begin{gathered}
\frac{\mathrm{d}\mu_w}{\mathrm{d}t}[n, :] = \dot{\mu}_w[n, :] = \frac{\mu_{TE}[n, :]}{\Delta t} A_\mu[n, :] + \beta[n, :] \\[4pt]
A_\Gamma[n, i] =
\begin{cases}
1, & i = nt - n - 2 \\
0, & \text{else}
\end{cases}
\end{gathered}
$$

**通俗解释：** 上述两式定义了非定常尾迹环量的时间导数及后缘新生（库塔条件）开关：第一项利用时间步长 $\Delta t$ 的有限差分斜率，在单个时间步内将最新脱落的那一行尾迹面元强度从 0 精确注入为后缘期望强度 $\mu_{TE}$（由式 7 或式 12 给出）；稀疏激活数组 $A_\Gamma$（注：原文式 33 中记作 $A_\mu$、式 34 定义为 $A_\Gamma$，均指代同一库塔条件稀疏激活数组）仅在最新脱落行 $i = nt - n - 2$ 处取 1，其余全为 0。若关闭耗散（$\beta = 0$），已脱落的尾迹强度在此后保持守恒不变。

$$
\begin{gathered}
\beta[n, :] =
\begin{cases}
\dot{\mu}_{\mathrm{diss}}[n, :]\, B_\mu[n, :], & \text{开启涡耗散} \\
0, & \text{关闭涡耗散}
\end{cases}
, \qquad
\dot{\mu}_{\mathrm{diss}}[n, :] = -\frac{bq}{s}\mu_w[n, :] \\[4pt]
B_\mu[n, i] =
\begin{cases}
1, & i \in [nt - n - 2,\; nt - 2] \\
0, & \text{else}
\end{cases}
\end{gathered}
$$

**通俗解释：** 上述两式刻画下游尾迹环量的涡耗散衰减项 $\beta[n,:]$：$\dot{\mu}_{\mathrm{diss}} = -\frac{bq}{s}\mu_w$ 正是指数耗散律（式 26）对时间的精确解析导数，通过耗散激活数组 $B_\mu$ 仅施加于索引区间 $[nt - n - 2,\; nt - 2]$ 内已经脱落的尾迹行，确保尚未脱落的预分配休眠单元不发生虚假衰减。

除库塔条件注入项采用有限差分斜率外，该 ODE 系统的其余状态导数均为解析表达。交由基于 CSDL 的 **Ozone** 求解（支持时间推进 time-marching 与配置法 collocation，并内置**检查点（checkpointing）**机制控制反向传播内存；本文采用前向欧拉时间推进）后，伴随敏感度能够**自动穿透整个非定常 ODE 时间积分过程**反向传播至设计变量。

---

## 4. 验证、确认（V&V）与非定常计算开销实验

本文共开展了 5 项涵盖定常厚体、非定常启动、非定常振荡、尾迹耗散数值精度与旋转螺旋桨实验数据的验证与确认（Verification and Validation, V&V）研究，以及 1 项针对非定常自由尾迹分区向量化的内存/耗时基准实验。

### 4.1 定常三维厚体面元法确认：NACA0012 矩形机翼

- **实验设置**：采用美国国家航空咨询委员会（National Advisory Committee for Aeronautics, NACA）0012 翼型的三维矩形机翼，展长 $b = 10\ \mathrm{m}$、展弦比（Aspect Ratio, AR）$\mathrm{AR} = 10$，在定常流动下将 VortexAD 面元求解结果与 Ladson 等人（1987）、Gregory 与 O'Reilly（1970）以及 Abbott 的经典风洞实验数据进行对比（该定常确认算例亦见于作者前期工作 Scotzniovsky & Hwang, 2025；对应原文图 4）。
- **主要结果**：在迎角 $\alpha = 0^\circ$ 与 $\alpha = 10^\circ$ 下，VortexAD 预测的翼面压力系数 $C_p$ 分布均与风洞实验数据高度一致；在 $\alpha \in [-10^\circ, 15^\circ]$ 线性升力段内，升力系数 $C_L$ 曲线与实验值吻合良好，最大升力系数误差约为 **5%**。

### 4.2 非定常自由尾迹启动验证：静止突加速机翼

- **实验设置**：经典瓦格纳（Wagner）类突加速非定常自由尾迹收敛验证算例。在迎角 $\alpha = 5^\circ$ 下，分别模拟展弦比 $\mathrm{AR} \in \{4, 8, 12, 20, 1000\}$ 的矩形平板薄翼（VLM 自由尾迹）与 $\mathrm{AR} = 10$ 的 NACA0012 矩形厚翼（三维面元法自由尾迹），从静止突然加速并推进至无量纲时间 $U_\infty t / c \approx 15$（$c$ 为弦长），监测升力系数 $C_L$ 与诱导阻力系数 $C_{Di}$ 的瞬态收敛轨迹（如图 5 所示）。

![[assets/scotzniovsky-2026-vortexad/论文中图5_静止突加速机翼升力与诱导阻力瞬态演化.png]]

*论文中图 5：静止突加速机翼在 $\alpha = 5^\circ$ 下 $C_L$（上）与 $C_{Di}$（下）随无量纲时间 $U_\infty t / c$ 的演化趋势，涵盖不同展弦比平板机翼（$\mathrm{AR} = 4$–$1000$）、NACA0012 厚翼（$\mathrm{AR} = 10$）及二维理论定常升力极限（虚线）。*

- **主要结果与物理诊断**：
  1. **升力向二维理论极限收敛**：随展弦比增大，平板机翼的稳态 $C_L$ 单调逼近二维平板理论值 **$0.548$**（$\alpha = 5^\circ$ 对应 $2\pi \sin 5^\circ \approx 0.548$）；有限展弦比下因翼尖涡下洗（downwash）降低有效迎角，故始终略低于二维极限。
  2. **诱导阻力单调递减**：随着 $\mathrm{AR}$ 增大，翼尖涡下洗减弱，$C_{Di}$ 单调降低并在 $\mathrm{AR} = 1000$ 时趋近于 0，符合无限展长无诱导阻力的理论预期。
  3. **初期负压差阻力的数值缺陷**：对于厚体 NACA0012 机翼，在最初若干时间步（$U_\infty t / c \lesssim 1.4$）内出现了**非物理的负诱导阻力（$C_{Di} < 0$）**。作者指出，这是由于在尾迹尚未充分发展时直接通过表面压力积分求阻力所致，后续计划引入**特雷夫茨平面（Trefftz-plane）积分法**计算诱导阻力以消除这一非物理现象。

### 4.3 非定常振荡响应验证：Theodorsen 沉浮机翼

- **实验设置**：为检验求解器对**附加质量效应**与**尾迹相位滞后（phase lag）**的捕捉能力，对薄翼施加正弦变化的等效迎角输入 $\alpha(t) = \alpha_0 + \alpha_a \sin(\omega t)$（由图 6a 可见 $\alpha$ 在 $[0^\circ, 10^\circ]$ 区间振荡，即 $\alpha_0 = 5^\circ, \alpha_a = 5^\circ$），推进足够长的尾迹使振荡完成 4 个完整周期；考察缩减频率（reduced frequency）$k = \frac{\omega c}{2V_\infty} = 0.1$ 与 $k = 0.2$（并附定常基准 $k = 0$），与 Theodorsen（1949）经典解析解对比（如图 6 所示）。

![[assets/scotzniovsky-2026-vortexad/论文中图6_Theodorsen沉浮机翼非定常升力与自由尾迹.png]]

*论文中图 6：Theodorsen 沉浮机翼验证结果。（a）不同缩减频率（$k = 0, 0.1, 0.2$）下 VortexAD 与解析解的瞬态升力系数迟滞环对比；（b）沉浮机翼后方三维无力自由尾迹的波状变形可视化。*

- **主要结果**：VortexAD 清晰捕捉到了沉浮振荡引发的椭圆升力迟滞环及后方波状自由尾迹结构。在较低频率 $k = 0.1$ 时，数值结果与解析迟滞环吻合良好；当频率翻倍至 $k = 0.2$ 时，相位滞后偏差明显增大。作者分析其根源在于固定总仿真时长与固定时间步长：当振荡频率翻倍时，每个振荡周期内的采样点数减半（从图 6a 红色星号稀疏度可见），尾迹流向分辨率不足低估了尾迹诱导效应，未来可通过随频率自适应调整时间步长并加密网格予以改善。

### 4.4 尾迹涡耗散 ODE 时间积分精度验证

- **实验设置**：为验证第 3.4 节激活数组 ODE 耗散导数（式 36–37）相对闭式指数衰减公式（式 26）的数值积分误差，模拟前飞机翼并将尾迹向下游推进近 5 倍弦长（$U_\infty t / c \le 5$），测试三档时间步长 $\Delta t \in \{0.0125,\; 0.025,\; 0.05\}\ \mathrm{s}$，以相对尾迹强度 $\bar{\mu} = \mu_w(t) / \mu_{w0}$ 及其相对误差百分比作为度量（对应原文图 7）。
- **主要结果**：ODE 耗散曲线定性上与解析指数衰减高度一致；时间积分累积误差随尾迹龄期增长，并严格与时间步长呈一阶线性比例——**步长减半，误差恰好减半**（例如推进至 $U_\infty t / c \approx 4.0$–$4.5$ 时，三档步长对应的相对强度误差分别约为 $6.5\%$、$3.6\%$ 与 $1.8\%$），这完全符合当前所采用的一阶前向欧拉法（forward Euler）的理论阶数。作者指出，更换高阶时间积分格式即可进一步压低误差；此外，由于势和速度分别按 $1/r$ 与 $1/r^2$ 随距离衰减，远场老龄尾迹的环量累积误差对物面近场气动载荷的实际影响较小。

### 4.5 旋转螺旋桨实验确认：NASA Langley LSAWT C24ND 旋翼/螺旋桨

- **实验设置**：采用 NASA 兰利研究中心低速声学风洞（Low Speed Acoustics Wind Tunnel, LSAWT）开展的 C24ND 旋翼/螺旋桨实验数据（Zawodny 等, 2023）对 VortexAD 的非定常涡格法（Unsteady Vortex Lattice Method, UVLM）自由尾迹求解器进行实验确认。C24ND 几何参数如表 1 所示（采用螺旋几何扭转分布，其中 $P$ 为螺距、$D$ 为直径、$r/R$ 为无量纲径向展位）。数值网格参考 Ingraham（2023）设置：**每片桨叶布置 20 个展向面元 × 6 个弦向面元**，共模拟 **4 个完整旋转周期**。

| 参数 | 取值 |
| :--- | :---: |
| 桨叶片数（Blades） | 3 |
| 直径 $D$（inch） | 24 |
| 桨毂直径（Hub diameter, inch） | 4.8 |
| 弦长（Chord, inch） | 1.5 |
| 螺距 $P$（inch） | 16 |
| 几何扭转角 Twist（rad） | $\arctan\!\left(\dfrac{P}{\pi D \,(r/R)}\right)$ |

*表 1：NASA Langley LSAWT 实验中 C24ND 螺旋桨几何设计参数（原文 Table 1）。*

![[assets/scotzniovsky-2026-vortexad/论文中图8_C24ND螺旋桨推力系数实验验证.png]]

*论文中图 8：VortexAD UVLM 预测的 C24ND 螺旋桨推力系数 $C_T$ 与 NASA LSAWT 风洞实验数据在不同前进比（advance ratio）$J \in [0.2, 0.7]$ 下的定量对比。*

![[assets/scotzniovsky-2026-vortexad/论文中图9_C24ND螺旋桨不同推力工况自由尾迹收缩对比.png]]

*论文中图 9：两种不同工况下 C24ND 螺旋桨三维自由尾迹结构（颜色表征涡强）。（a）低推力工况（$\mathrm{RPM} = 7487, J = 0.647, C_T = 0.009$）；（b）高推力工况（$\mathrm{RPM} = 7199, J = 0.523, C_T = 0.042$），可见明显更强的滑流收缩效应。*

- **主要结果**：
  1. **宽前进比推力系数确认（图 8）**：在前进比 $J \in [0.2, 0.7]$ 范围内，VortexAD UVLM 的推力系数 $C_T$ 预测与 LSAWT 实验数据吻合良好，尤其在**高前进比工况**下精度更高——原因是更高来流速度使尾涡迅速向下游输运，减少了桨叶附近的尾迹掺混与强干扰。
  2. **自由尾迹滑流收缩物理复现（图 9）**：对比每分钟转速（Revolutions Per Minute, RPM）相近但推力差异显著的两个工况——图 9a 低推力（$\mathrm{RPM} = 7487, J = 0.647, C_T = 0.009$）与图 9b 高推力（$\mathrm{RPM} = 7199, J = 0.523, C_T = 0.042$）——高推力工况的螺旋尾迹管呈现显著更强的**滑流收缩（slipstream contraction）**，与动量理论“产生推力加速流体必然伴随流管收缩”的物理规律高度一致。
  3. **扭矩系数尚未纳入确认**：作者明确说明本文暂未与实验扭矩系数对比，因为准确预测螺旋桨扭矩必须计入剖面黏性阻力，而纯势流模型尚无法捕捉黏性效应，未来需耦合二维翼型模型或边界层模型。

### 4.6 非定常自由尾迹分区向量化计算开销基准

- **实验设置**：为量化分区向量化（PV）在非定常自由尾迹求解中的内存与耗时权衡，作者在两组不同面元规模的网格（**808 面元**与 **2649 面元**）上运行 **30 个时间步**使自由尾迹演化至稳态，对比全向量化（FV）与分块尺寸为 1 的分区向量化（PV）的前向评估（forward evaluation）峰值内存与运行时间（表 2）。

| 面元数（Panels） | 全向量化内存 (GB) | 全向量化耗时 (s) | 分区向量化内存 (GB) | 分区向量化耗时 (s) | 内存比 (PV/FV) | 耗时比 (PV/FV) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 808 | 0.2887 | 12.59 | 0.0253 | 23.74 | **0.088** | 1.886 |
| 2649 | 2.0258 | 71.15 | 0.3491 | 133.04 | **0.172** | 1.870 |

*表 2：30 步非定常自由尾迹仿真中全向量化（FV）与分区向量化（PV，分块尺寸为 1）的前向评估峰值内存与耗时对比（原文 Table 2）。*

- **定量规律与标度分析**：
  1. **显著内存缩减与稳定耗时倍率**：在 808 面元网格上，PV 将峰值内存从 $0.2887\ \mathrm{GB}$ 压低至 $0.0253\ \mathrm{GB}$，降幅达 **91.2%**（逾一个数量级）；在 2649 面元网格上，内存从 $2.0258\ \mathrm{GB}$ 降至 $0.3491\ \mathrm{GB}$，降幅 **82.8%**（近 5.8 倍缩减）。两种网格下，PV 前向运行时间均稳定在 FV 的约 **1.87–1.89 倍**，与前期定常面元法实验规律一致。
  2. **随网格增大的内存比衰减机理**：PV/FV 内存比从 808 面元时的 $0.088$ 上升至 2649 面元时的 $0.172$，直接印证了 $n^2 + Cab$ 标度公式——PV 消除了线性系统组装中间操作带来的大系数 $C$，但最终显式矩阵的 $n^2$ 固有开销随 $n$ 增大逐渐占据主导。
  3. **非定常时间步的双重标度挑战**：相较定常求解器，非定常自由尾迹还引入两项额外代价：（1）每个时间步均需组装并求解线性系统，共执行 $nt$ 次，导致运行时间随 $nt$ 线性增长；（2）自由尾迹需计算物面源/偶极子及全部已脱落尾迹偶极子对所有尾迹节点的相互诱导速度，引入了关于时间步数的**二次标度 $\mathcal{O}(nt^2)$**。对于需要极长尾迹的充分发展非定常流动，该 $\mathcal{O}(nt^2)$ 自由尾迹诱导速度计算将主导内存瓶颈，亟需进一步探索不同分块尺寸下的内存—耗时帕累托前沿（Pareto front）。

---

## 5. 关键贡献

1. **构建统一且自动伴随可微的线性势流分析框架 VortexAD**：在 CSDL 计算图范式下同时统一了三维任意厚体源—偶极子面元法（支持三角、四边形及混合非结构网格与自动后缘检测）与二维薄面 VLM/UVLM，使中保真三维与非定常势流求解器首次原生具备面向大规模 MDO 的端到端自动伴随敏感度能力。
2. **提出面向计算图复用的拉格朗日激活数组尾迹脱落 ODE 表述**：通过在预分配固定形状状态数组上构造连续开关激活数组（$A_x, A_\Gamma/A_\mu, B_\mu$），规避了欧拉数组平移法引发的有限差分尾迹失稳，在拉格朗日视角下同时统一了自由尾迹对流、后缘库塔条件注入与经验涡核扩散/环量指数耗散，并依托 Ozone 实现可带检查点与自动伴随传播的 ODE 时间积分。
3. **验证了分区向量化在非定常自由尾迹中的内存压缩效能**：将矩阵组装与矩阵/张量—向量乘积的分区向量化策略推广至非定常自由尾迹，仅以约 $1.87\times$–$1.89\times$ 的运行时间代价换取 $82.8\%$–$91.2\%$ 的峰值内存缩减，并定量剖析了面元数 $n^2$ 与时间步数 $nt^2$ 两类二次内存瓶颈。
4. **完成从定常翼面到非定常旋转螺旋桨的系统 V&V 验证**：在 NACA0012 定常翼面、静止突加速多展弦比机翼、Theodorsen 沉浮振荡机翼、ODE 尾迹耗散精度以及 NASA LSAWT C24ND 螺旋桨风洞推力与滑流收缩等 5 组基准上验证了框架物理保真度与数值行为。

---

## 6. 局限与适用边界

1. **无黏势流假设与黏性阻力缺失**：框架目前忽略黏性边界层与流动分离，无法捕捉摩擦阻力、压差黏性阻力及失速效应；在螺旋桨验证中因此无法准确预估扭矩系数 $C_Q$，也无法处理跨声速激波。作者已将耦合**积分边界层（Integral Boundary Layer, IBL）**模型和剖面翼型模型列为下一阶段重点。
2. **显式直接求解与长尾迹的二次内存上限**：尽管分区向量化极大压低了中间张量内存，但直接线性求解固有的显式矩阵存储使 $n \ge 10^4$ 的超大规模网格依然受限于 $\mathcal{O}(n^2)$ 内存；同时，长时域非定常自由尾迹的相互诱导速度计算存在 $\mathcal{O}(nt^2)$ 标度瓶颈，亟待引入迭代求解器（如无矩阵 Krylov 方法）、快速多极子/树加速或分块尺寸帕累托调优。
3. **本文尚未实测伴随梯度计算开销与完整 MDO 算例**：虽然框架围绕 CSDL/Ozone 实现了自动伴随架构设计，但本文的数值实验仅报告了前向评估的内存与耗时（表 2）及单学科气动 V&V，尚未展示非定常伴随梯度精度/耗时基准、强表面—尾迹干扰验证（如螺旋桨—机翼耦合）或端到端非定常飞行器 MDO 优化示范（均作为未来工作提出）。
4. **表面压力积分初期负阻力与低阶时间积分误差**：三维厚体在突加速初期因尾迹未充分发展，直接表面压力积分会产生非物理的负诱导阻力（需改用 Trefftz 平面阻力计算）；此外，当前 ODE 推进采用一阶前向欧拉格式，在较大时间步或较高缩减频率（$k = 0.2$）下会引入一阶耗散累积误差与尾迹相位滞后误差，需改用高阶积分器与频率自适应步长。
5. **经验涡核与耗散参数依赖性**：涡核扩散与环量耗散沿用固定经验常数（$\alpha = 1.25643, bq/s = 2.5$）且令 $a_1 = 0$（忽略环量对湍流黏度的贡献），在不同雷诺数、环境湍流度或强旋翼干扰工况下的普适性仍需实验标定。

---

## 7. 核心相关脉络

- **加利福尼亚大学圣迭戈分校（University of California San Diego, UCSD）大规模设计优化实验室（Large-Scale Design Optimization, LSDO）计算图自动伴随与多保真 MDO 生态（Scotzniovsky & Hwang, 2025；Gandarillas 等, 2024；Sperry & Hwang, 2025；[[Multifidelity Graph Neural Networks for 3D Flow Prediction in Aircraft Design Optimization|Sperry, Bryson & Hwang (2026)]]）**：本文直接继承 Scotzniovsky & Hwang（2025, AIAA 2025-3021）在 CSDL 中构建的定常分区向量化面元法，并与同课题组开发的 Ozone 可微 ODE 求解器深度集成，扩展为定常/非定常一体化框架 VortexAD；其定常面元模块已被同课题组的 [[Multifidelity Graph Neural Networks for 3D Flow Prediction in Aircraft Design Optimization|Sperry, Bryson & Hwang (2026)]] 直接嵌入 CSDL 与高性能自动微分框架 JAX 级联的端到端可微多保真图神经网络（Graph Neural Network, GNN）工作流，为 152 变量翼身融合体（Blended-Wing-Body, BWB）跨声速 MDO 提供低保真物理先验。
- **经典与现代非定常势流/面元/UVLM 求解器（Hess & Smith, 1967；Maskew, 1987 VSAERO；Ingraham, 2023；[[Enhanced Unsteady Vortex Lattice Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation|Düssler & Palacios (2024)]]）**：VortexAD 的源—偶极子全局坐标系影响系数沿袭 VSAERO 理论文档，螺旋桨自由尾迹验证设置借鉴 Ingraham（2023）的可微低噪声螺旋桨 VLM 基准；与大柔性气动弹性开源框架 SHARPy（Simulation of High-Aspect-Ratio Airplanes in Python; [[Enhanced Unsteady Vortex Lattice Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation|Düssler & Palacios (2024)]]）通过“UVLM + 源面元机身 + 剖面极曲线修正 + 非均匀尾迹加速”追求高保真时域流固耦合不同，VortexAD 侧重于通过**计算图原语、拉格朗日激活数组 ODE 与分区向量化**，优先打通全机大规模梯度 MDO 所需的自动伴随微分链路。
- **气动伴随优化理论与可微边界元学习扩展（[[Aerodynamic Design via Control Theory|Jameson (1988)]]；[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]）**：[[Aerodynamic Design via Control Theory|Jameson (1988)]] 奠定了以伴随方法实现梯度计算代价与设计变量维数无关的理论基石，而 VortexAD 借助 CSDL 计算图将伴随推导从手工偏微分方程伴随自动化为编译器级图微分；另一方面，[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] 在 JAX 自动微分边界元法（Boundary Element Method, BEM）中直接用神经网络学习替代经典势流核函数以吸收亚声速可压缩性，与 VortexAD 保留经典解析势流核并依托 CSDL 面向大规模三维非定常自由尾迹 MDO 的路线形成互补。

---

## 8. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
| :--- | :--- | :--- |
| MDO | Multidisciplinary Design Optimization | 多学科设计优化，通过数值优化综合权衡气动、结构、推进等多学科耦合设计 |
| VLM / UVLM | (Unsteady) Vortex Lattice Method | （非定常）涡格法，用附着涡环与脱落尾迹涡格模拟薄升力面势流的数值方法 |
| LLM | Lifting-Line Method | 升力线法，基于普朗特升力线理论的低保真细长机翼气动模型 |
| CSDL | Computational System Design Language | 计算系统设计语言，基于计算图并自动生成伴随敏感度的建模框架 |
| ODE | Ordinary Differential Equation | 常微分方程，本文用于统一表述非定常自由尾迹节点对流与环量演化 |
| V&V | Verification and Validation | 验证与确认，分别检验数值解与理论解/数学模型的一致性及与物理实验的符合度 |
| AIC | Aerodynamic Influence Coefficient | 气动影响系数，单位强度奇点元素对目标配置点诱导势或速度的线性映射矩阵 |
| FV / PV | Full Vectorization / Partitioned Vectorization | 全向量化 / 分区向量化，后者通过分块组装以小幅时间代价大幅削减 $n^2$ 中间内存 |
| VPM | Vortex Particle Method | 涡粒子法，基于拉格朗日涡元模拟强涡主导非定常尾迹的中高保真方法 |
| BEMT | Blade Element Momentum Theory | 叶素动量理论，结合动量守恒与二维叶素气动特性估算螺旋桨/旋翼性能的方法 |
| VSAERO | Vortex Separation Aerodynamics (Panel Code) | 经典三维低阶源—偶极子面元程序，本文采用其全局坐标系影响系数公式 |
| IBL | Integral Boundary Layer | 积分边界层（方法），用于向无黏势流面元法耦合黏性阻力与边界层位移厚度效应 |
| LSAWT | Low Speed Acoustics Wind Tunnel | NASA 兰利研究中心低速声学风洞，提供本文 C24ND 螺旋桨实验确认数据 |
| AR | Aspect Ratio | 展弦比，机翼展长平方与机翼参考面积之比（矩形翼为展长/弦长） |
| RPM | Revolutions Per Minute | 每分钟转速，衡量螺旋桨或旋翼旋转角速度的工程指标 |
| PEGASUS | Parallel Electric-Gas Architecture with Synergistic Utilization Scheme | NASA 并行电—气协同推进概念支线客机 |
| EPFD | Electrified Powertrain Flight Demonstrator | NASA 电动力推进飞行验证机项目 |
| MPI / GPU / HPC | Message Passing Interface / Graphics Processing Unit / High-Performance Computing | 消息传递接口 / 图形处理器 / 高性能计算，高保真 CFD/VPM 常用的并行计算基础设施 |

---

## 关联

- [[Multifidelity Graph Neural Networks for 3D Flow Prediction in Aircraft Design Optimization|Sperry, Bryson & Hwang (2026)]]（直接继承与下游应用：同属 UCSD LSDO 课题组 CSDL 生态，该文将 VortexAD 的可微面元求解器直接嵌入三维多保真图神经网络工作流，为 152 变量 BWB 构型跨声速 MDO 提供低保真物理先验与端到端自动微分）
- [[Aerodynamic Design via Control Theory|Jameson (1988)]]（理论渊源与机制对偶：奠定了气动外形优化伴随敏感度理论，VortexAD 通过 CSDL 计算图与 Ozone 自动实现稳态及非定常势流 ODE 的伴随求导）
- [[Enhanced Unsteady Vortex Lattice Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation|Düssler & Palacios (2024)]]（方法比较：同为融合三维源面元与非定常涡格法的中保真气动框架，SHARPy 聚焦大柔性全机流固耦合、剖面极曲线黏性修正与非均匀尾迹加速，VortexAD 聚焦计算图自动伴随微分、拉格朗日激活数组自由尾迹 ODE 与分区向量化内存缩减）
- [[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]（互补模块：在可微边界元框架下用神经残差核函数替代经典势流核以端到端学习可压缩物理，与 VortexAD 保留经典解析源—偶极子/Biot–Savart 核面向大规模三维非定常 MDO 的路线形成互补）
- [[势流面元法与可微伴随]]
