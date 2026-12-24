---
title: "Lift Prediction Including Stall, Using Vortex Lattice Method with Kirchhoff-Based Correction"
authors:
  - "Carlos R. dos Santos"
  - "Flávio D. Marques"
year: 2018
venue: "Journal of Aircraft, Vol. 55, No. 2, March–April 2018, pp. 887–891 (Engineering Notes; published online 28 August 2017)"
doi: "10.2514/1.C034451"
url: "https://doi.org/10.2514/1.C034451"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/dosSantos2017_VLM_KirchhoffStall.pdf"
status: read
tags:
  - vortex-lattice-method
  - potential-flow
  - stall-prediction
  - post-stall
  - kirchhoff-flow
  - leishman-beddoes
  - aerodynamic-influence-coefficient
  - wing-aerodynamics
---

> [!abstract] 摘要译述
> *注：Journal of Aircraft 的 Engineering Notes 栏目不在正文中单列独立摘要段，以下内容严格依据原文引言主旨、模型构造与结论提炼。*
>
> 本文提出了一种面向三维机翼失速前与失速后（pre- and poststall）升力预测的快速半经验方法——基于基尔霍夫（Kirchhoff）流动修正的涡格法（Vortex Lattice Method with Kirchhoff-Based Correction, VLM-K）。该方法在传统线性涡环涡格法（Vortex Lattice Method, VLM）的基础上引入基尔霍夫非线性升力折减因子，并采用 Leishman–Beddoes 经验分离点函数描述翼型上表面附着流弦长比例 $f(\alpha)$。与依赖三维计算流体力学（CFD）或反复改变翼面弯度的迭代减弯（iterative decambering）方法不同，VLM-K 仅需依据目标工况下的二维翼型升力曲线 $C_l(\alpha)$ 标定三个半经验参数 $(\alpha_1, s_1, s_2)$，随后在迭代求解中直接利用各面元局部附着流比例 $f_k$ 修正气动影响系数（Aerodynamic Influence Coefficient, AIC）矩阵，使三维下洗耦合与非线性环量衰减在线性方程组内部同步完成。在 6 型不同展弦比、梢根比、平面形状（梯形、椭圆、矩形）与翼型组合的三维机翼上，VLM-K 与经典风洞实验及高保真 CFD 结果在线性段斜率、最大升力系数 $C_{L,\max}$、失速迎角 $\alpha_{\text{stall}}$ 及失速后趋势上均取得良好吻合，且单次完整迎角扫描仅需约 $0.45\ \mathrm{s}$；进一步的参数化研究表明，该方法能够直观揭示展弦比、后掠角与梢根比对三维失速特性的影响规律，适用于飞行器概念设计阶段的快速气动分析。

# 一句话定位

**本文提出 VLM-K 半经验失速修正框架：仅从二维翼型 $C_l(\alpha)$ 曲线标定 Leishman–Beddoes 分离点函数 $f(\alpha)$，通过在不动点迭代中将涡格法（VLM）气动影响系数矩阵按基尔霍夫折减因子的倒数 $4/(1+\sqrt{f_k})^2$ 逐行缩放，以亚秒级计算开销实现了三维机翼线性段、失速点及失速后升力曲线的耦合预测。**

## 1. 问题与动机

准确掌握飞行器的失速与失速后气动特性，对飞行动力学建模、操纵品质评估及安全包线划定至关重要。然而，预测失速前后的非线性气动载荷一直面临**数据稀缺性、物理保真度与计算成本**三者之间的尖锐矛盾：

- **三维失速研究相对匮乏，而二维数据极为丰富**：文献中关于三维有限翼（尤其是后掠翼）失速与失速后特性的公开数据远不如二维翼型失速数据完备（如美国国家航空咨询委员会（National Advisory Committee for Aeronautics, NACA）翼型数据库）。
- **风洞实验与高保真 CFD 代价高昂**：既有三维失速模型大多高度依赖风洞试验数据；尽管 CFD 可用于失速前后分析，但计算开销巨大且结果受湍流模型选取影响显著，难以嵌入高频迭代的飞行器概念设计流程。
- **传统低阶方法向失速区拓展的瓶颈**：
  1. *非线性升力线理论（Lifting-Line Theory, LLT）与 Weissinger 方法*：虽可通过嵌入二维非线性剖面数据计入失速，但单条附着涡线的几何表达能力受限于三维弦向载荷分布与复杂平面形状。
  2. *涡格法（Vortex Lattice Method, VLM）结合迭代减弯法（Iterative Decambering）*（如 [[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]] 等）：虽然保留了 VLM 的低计算成本，但在三维机翼上因流线展向偏折与三维流动变化，单纯迭代减弯的预测精度常出现明显偏差。
  3. *减弯法耦合 CFD 分离点提取*（如 Hosangadi 等人 2015 年的工作）：在多个机翼展向剖面利用三维 CFD 评估分离点位置并与 VLM 减弯结合，虽改善了失速预测精度，但重新引入了高昂的三维 CFD 计算成本。

针对上述痛点，本文旨在提出一种**完全不依赖三维 CFD、仅利用二维翼型升力曲线 $C_l(\alpha)$** 即可在 VLM 框架内高效预测三维机翼全迎角升力特性的实用方法（VLM-K）。

## 2. 方法论：VLM-K 模型构建与迭代求解

### 2.1 基准涡环涡格法（VLM）

遵循 Katz & Plotkin 的经典涡环涡格法离散，将机翼中弧面（mean camber surface）划分为有限个平面网格面元：沿弦向划分 $i = 1, 2, \dots, N$ 个面元，沿展向划分 $j = 1, 2, \dots, M$ 个面元，总面元数 $K = M \times N$。（注：原文 Nomenclature 中将 $M, N$ 顺序误记为弦向、展向，正文第二节与式 (4) 实际以 $i=1,\dots,N$ 为弦向、$j=1,\dots,M$ 为展向，本文按正文与方程定义统一表述。）

- **涡环与尾迹布置**：每个面元关联一个闭合涡环，其前缘附着涡段置于该面元距自身前缘 $1/4$ 弦长处，后缘涡段延伸至下一弦向面元的 $1/4$ 弦长处；在每个展向条带的后缘面元之后附加一个尾涡环，并令其环量强度与对应后缘面元涡环相等，以满足后缘光滑流出的 Kutta 条件（后缘净涡强为零）。
- **Neumann 无穿透边界条件**：在每个面元距前缘 $3/4$ 弦长处设置控制点（collocation point）并定义单位法向量 $\mathbf{n}_k$（$k = 1, 2, \dots, K$），要求所有控制点上的总法向速度为零，由此组装线性方程组（原文 Eq. (1)）：

$$
\begin{pmatrix}
a_{1,1} & a_{1,2} & \cdots & a_{1,K} \\
a_{2,1} & a_{2,2} & \cdots & a_{2,K} \\
\vdots & \vdots & \ddots & \vdots \\
a_{K,1} & a_{K,2} & \cdots & a_{K,K}
\end{pmatrix}
\begin{Bmatrix}
\Gamma_1 \\
\Gamma_2 \\
\vdots \\
\Gamma_K
\end{Bmatrix}
= -
\begin{Bmatrix}
\mathbf{V} \cdot \mathbf{n}_1 \\
\mathbf{V} \cdot \mathbf{n}_2 \\
\vdots \\
\mathbf{V} \cdot \mathbf{n}_K
\end{Bmatrix}
$$

**通俗解释：** 这是标准 VLM 的核心线性方程组。其中 $\mathbf{V}$ 为三维自由来流速度向量，$\mathbf{n}_k$ 为第 $k$ 个面元控制点处的法向量，$\Gamma_k$ 为第 $k$ 个涡环的未知环量强度，$a_{k,l}$ 为气动影响系数（Aerodynamic Influence Coefficient, AIC），表示单位强度的第 $l$ 个涡环在第 $k$ 个控制点上沿 $\mathbf{n}_k$ 方向诱导的法向速度分量。矩阵左乘环量向量得到所有涡环诱导的法向速度，必须与自由来流法向分量 $\mathbf{V}\cdot\mathbf{n}_k$ 精确抵消，保证气流不穿透翼面。

求得全部涡环环量 $\Gamma_{i,j}$ 后，依据 Kutta–Joukowski 定理计算单个面元的升力贡献（原文 Eq. (2)）：

$$
\Delta L_{i,j} =
\begin{cases}
\rho |\mathbf{V}| \Gamma_{1,j} \Delta b_{1,j}, & i = 1 \\
\rho |\mathbf{V}| (\Gamma_{i,j} - \Gamma_{i-1,j}) \Delta b_{i,j}, & i > 1
\end{cases}
$$

**通俗解释：** 该式计算第 $(i,j)$ 个面元产生的局部升力 $\Delta L_{i,j}$，其中 $\rho$ 为空气密度，$|\mathbf{V}|$ 为来流速度大小，$\Delta b_{i,j}$ 为该面元的展向宽度。最前缘面元（$i=1$）的 $1/4$ 弦线上只有自身涡环的前缘涡段，故净附着环量为 $\Gamma_{1,j}$；而后续面元（$i>1$）的 $1/4$ 弦线同时与前一个面元（$i-1$）的反向后缘涡段重合，两者抵消后的净附着环量为 $\Gamma_{i,j} - \Gamma_{i-1,j}$。

将全机翼所有面元的升力贡献求和并无量纲化，即可得到整个三维机翼的总升力系数（原文 Eq. (4)）：

$$
C_L = \frac{2 \sum_{i=1}^{N} \sum_{j=1}^{M} \Delta L_{i,j}}{\rho |\mathbf{V}|^2 S}
$$

**通俗解释：** 上式将全机翼 $N \times M$ 个面元的局部升力 $\Delta L_{i,j}$ 累加得到总升力，再除以动压 $\frac{1}{2}\rho|\mathbf{V}|^2$ 与机翼参考面积 $S$ 的乘积，转换为无量纲的三维机翼升力系数 $C_L$。

### 2.2 基尔霍夫（Kirchhoff）非线性升力模型

经典线性 VLM 假设流动处处附着，无法预测大迎角下的流动分离与失速。为此，本文引入源自基尔霍夫自由流线理论（Kirchhoff, 1869；Thwaites, 1960）的二维分离流非线性升力公式（原文 Eq. (3)）：

$$
C_l = 2\pi \alpha \frac{(1 + \sqrt{f})^2}{4}
$$

**通俗解释：** 该式描述存在后缘流动分离的二维翼型升力系数 $C_l$ 与迎角 $\alpha$ 及附着流比例 $f \in [0, 1]$ 之间的解析关系。其中 $f$ 表示从前缘起算、翼型上表面气流仍保持附着的无量纲弦长比例（即分离点相对弦向位置）：当 $f=1$ 时全翼面附着，$\frac{(1+\sqrt{1})^2}{4}=1$，精确退化为经典薄翼势流线性升力 $C_l = 2\pi\alpha$；随着迎角增大、分离点前移，$f$ 减小，折减因子 $0.25(1+\sqrt{f})^2$ 平滑压低升力斜率直至越过峰值形成失速；极端完全前缘分离（$f=0$）时折减因子趋近 $0.25$（对应经典基尔霍夫分离平板极限 $C_l = \frac{\pi}{2}\alpha$）。需说明的是，原文 Eq. (3) 按对称薄翼形式书写，对于有弯度翼型（如表 1 中的 NACA 230xx 与 44xx），零升迎角平移隐含于 VLM 弯度面元法向及二维翼型参数拟合中。

### 2.3 基于局部附着流比例的 AIC 矩阵修正

若直接把二维折减因子 $0.25(1+\sqrt{f})^2$ 事后乘到线性 VLM 算出的面元环量 $\Gamma_{i,j}$ 上，会破坏三维机翼各面元之间的诱导下洗一致性——因为一旦某展向区段发生失速、环量下降，它对相邻未失速区段产生的诱导下洗也会同步改变，进而重塑邻近剖面的有效迎角。

为保留完整的三维诱导耦合，本文不直接事后缩放 $\Gamma_{i,j}$，而是利用各面元的局部附着流比例 $f_k$ 直接修正线性方程组中的气动影响系数（原文 Eq. (5)）：

$$
a^*_{k,l} = a_{k,l} \frac{4}{(1 + \sqrt{f_k})^2}
$$

**通俗解释：** 将影响系数矩阵 $A$ 的第 $k$ 行所有元素 $a_{k,l}$（$l=1,\dots,K$）同乘以基尔霍夫折减因子的倒数 $4/(1+\sqrt{f_k})^2$，得到修正影响矩阵 $A^*$ 并代入式 (1) 重新求解环量向量 $\boldsymbol{\Gamma}$。由于 $f_k \in (0, 1]$，分离越严重（$f_k$ 越小），放缩因子 $4/(1+\sqrt{f_k})^2$ 越大（范围在 $[1, 4]$ 之间）。为便于理解这一操作的代数与物理实质（下式为基于原文 Eq. (1) 与 Eq. (5) 的等价改写示意，非原文直接列出）：

$$
\sum_{l=1}^{K} a_{k,l} \frac{4}{(1 + \sqrt{f_k})^2} \Gamma_l = -\mathbf{V}\cdot\mathbf{n}_k \iff \sum_{l=1}^{K} a_{k,l} \Gamma_l = -\frac{(1 + \sqrt{f_k})^2}{4}(\mathbf{V}\cdot\mathbf{n}_k)
$$

**通俗解释：** 因为系数 $4/(1+\sqrt{f_k})^2$ 仅依赖行号 $k$，把矩阵第 $k$ 行乘以该系数在代数上完全等价于把第 $k$ 个面元的无穿透右端项 $-\mathbf{V}\cdot\mathbf{n}_k$ 乘以衰减因子 $(1+\sqrt{f_k})^2/4$。若全机翼所有面元的 $f_k \equiv f$ 相同，解得的环量 $\boldsymbol{\Gamma}^*$ 恰好等于线性解的 $(1+\sqrt{f})^2/4$ 倍，严格还原二维基尔霍夫公式；而当机翼局部（如翼根或翼梢）率先分离、$f_k$ 沿展向不均匀分布时，分离面元的等效法向边界条件被削弱，其载荷下降会通过完整 AIC 矩阵 $a_{k,l}$ 自然地将下洗变化传递给全机翼所有其他面元。

### 2.4 Leishman–Beddoes 经验分离点函数与参数标定

为将迎角映射为附着流比例 $f$，本文采用 Leishman & Beddoes (1986) 提出的分段指数经验公式（原文 Eq. (6)）：

$$
f(\alpha) =
\begin{cases}
1 - 0.3 e^{(|\alpha| - \alpha_1)/s_1}, & |\alpha| \le \alpha_1 \\
0.04 + 0.66 e^{(\alpha_1 - |\alpha|)/s_2}, & |\alpha| > \alpha_1
\end{cases}
$$

**通俗解释：** 该函数仅由三个依赖具体翼型（及对应雷诺数工况）的半经验常数 $(\alpha_1, s_1, s_2)$ 唯一确定，且在分界迎角 $|\alpha| = \alpha_1$ 处连续衔接，恰好满足 $f(\alpha_1) = 0.7$。其中：
- $\alpha_1$ 为附着流比例降至 $0.7$ 时的特征迎角，主要控制静态失速拐点位置；
- $s_1$ 控制失速前（$|\alpha| \le \alpha_1$）后缘分离点向前移动的快慢，$s_1$ 越大，升力曲线在接近峰值前的非线性弯曲越平缓（典型如厚/大弯度翼型）；
- $s_2$ 控制失速后（$|\alpha| > \alpha_1$）分离急剧扩展的速率，$s_2$ 越小，失速后的升力跌落越陡峭；当 $|\alpha| \to \infty$ 时 $f \to 0.04$，避免数值奇异。

在工程应用中，针对目标机翼翼根与翼梢所用的二维翼型，只需将其试验升力曲线（如 Abbott & Von Doenhoff 翼型手册数据）与式 (3)、式 (6) 组合曲线对比，通过试凑法（trial and error）即可确定各自的 $[\alpha_1, s_1, s_2]$；对于翼根与翼梢翼型不同的变截面机翼，这三个参数沿展向从翼根至翼梢作**线性插值**。

### 2.5 完整迭代求解流程

由于局部附着流比例 $f_k$ 决定修正矩阵 $a^*_{k,l}$，从而改变环量 $\Gamma_k$；而 $\Gamma_k$ 又决定每个面元的诱导下洗与有效迎角，进而反过来改变 $f_k$，因此 VLM-K 通过如下不动点迭代求解自洽解：

1. **初始化**：对全部 $K$ 个面元赋初始附着流比例 $f_k^{(0)} = 1.0$（对应全附着线性势流）。
2. **组装与修正系统**：计算基准气动影响系数 $a_{k,l}$ 与右端项 $-\mathbf{V}\cdot\mathbf{n}_k$，并按式 (5) 用当前 $f_k^{(m)}$ 构造修正矩阵 $a^*_{k,l}$。
3. **求解线性系统**：求解式 (1) 得到当前迭代步的涡环环量向量 $\boldsymbol{\Gamma}^{(m)}$。
4. **评估下洗与有效迎角**：利用 $\boldsymbol{\Gamma}^{(m)}$ 计算各面元处的诱导下洗速度，进而求得每个面元的有效迎角 $\alpha_{\text{eff},k}^{(m)}$。
5. **更新分离点比例**：将 $\alpha_{\text{eff},k}^{(m)}$ 代入 Leishman–Beddoes 式 (6)，计算各面元新的附着流比例 $f_k^{(m+1)}$。
6. **收敛判据**：重复步骤 2–5，直至全部面元的 $f_k$ 迭代变化量均小于给定容差 $10^{-10}$，随后用收敛环量按式 (2) 和式 (4) 计算总升力系数 $C_L$。

## 3. 实验设置与定量结果分析

### 3.1 网格收敛性、计算效率与六型机翼基准验证

作者首先进行了网格收敛性分析，确认采用 **$10 \times 50$（弦向 $10$ 格 $\times$ 展向 $50$ 格，共 $500$ 个面元）** 的 VLM 网格即可满足三维失速升力计算精度要求。在计算效率方面，在一台配备 **2.9 GHz Intel Core i7 处理器**的 MacBook Pro 上，完成一整条包含失速前后的迎角扫描升力曲线平均仅需约 **0.45 s**，展现出面向飞行器概念设计的极高计算效率。

为验证方法准确性，论文选取了 6 型涵盖不同展弦比（$AR \in [6, 12]$）、梢根比（$\lambda \in [0.2, 1.0]$ 及椭圆翼）、雷诺数（$3.0 \times 10^6 \sim 6.71 \times 10^6$）以及对称/弯度翼型组合的三维直机翼开展对比：其中 **Wing 1–5** 对比 Anderson (1938) NACA-TR-627 的风洞试验数据，**Wing 6** 对比 Petrilli 等人 (2013) 的高保真 CFD 数值结果。全部翼型参数均通过试凑法拟合自 Abbott & Von Doenhoff 二维翼型实验数据，具体配置见表 1。

| 机翼编号 | 展弦比 $AR$ | 梢根比 $\lambda$ | 雷诺数 $Re$ | 展长 $b$ ($\mathrm{m}$) | 翼根翼型 $[\alpha_1, s_1, s_2]$ ($\mathrm{deg}$) | 翼梢翼型 $[\alpha_1, s_1, s_2]$ ($\mathrm{deg}$) | 平面形状 / 对照基准 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Wing 1 | 6 | 0.5 | $3.60 \times 10^6$ | 0.762 | NACA 0018 $[15.0, 2.5, 1.0]$ | NACA 0009 $[14.0, 2.0, 3.0]$ | 梯形直翼（根弦 $4S/(3b)$）/ NACA 风洞实验 |
| Wing 2 | 12 | 0.2 | $6.18 \times 10^6$ | 1.078 | NACA 23020 $[15.5, 2.5, 2.0]$ | NACA 23009 $[14.3, 3.0, 3.0]$ | 高展弦比强尖削梯形翼（根弦 $1.671 S/b$）/ NACA 风洞实验 |
| Wing 3 | 10 | 0.2 | $6.63 \times 10^6$ | 0.984 | NACA 23018 $[16.3, 1.5, 1.0]$ | NACA 23009 $[14.3, 3.0, 3.0]$ | 尖削梯形翼（根弦 $1.672 S/b$）/ NACA 风洞实验 |
| Wing 4 | 10 | 0.33 | $6.71 \times 10^6$ | 0.984 | NACA 23018 $[16.3, 1.5, 1.0]$ | NACA 23009 $[14.3, 3.0, 3.0]$ | 梯形翼（根弦 $1.512 S/b$）/ NACA 风洞实验 |
| Wing 5 | 6 | — | $3.73 \times 10^6$ | 0.762 | NACA 4412 $[14.5, 5.0, 2.5]$ | NACA 4412 $[14.5, 5.0, 2.5]$ | 椭圆平面形状（根弦 $4S/(\pi b)$）/ NACA 风洞实验 |
| Wing 6 | 12 | 1.0 | $3.00 \times 10^6$ | 1.0 | NACA 4415 $[15.2, 5.0, 4.0]$ | NACA 4415 $[15.2, 5.0, 4.0]$ | 矩形平直翼（弦长 $S/b$）/ Petrilli 等 CFD |

*表 1：6 型验证机翼的几何特征、雷诺数及根/梢翼型基尔霍夫参数配置（整理自原文 Table 1 与 Fig. 1）。*

![[assets/dossantos-2017-kirchhoff-vlm/论文中图1_六型机翼VLM-K与实验及CFD升力曲线对比.png]]

从论文中图 1 的六组升力曲线对比可以观察到以下关键结果：

1. **线性段与失速拐点精度高**：在 Wing 1–5 上，VLM-K 准确复现了线性段升力线斜率、失速迎角 $\alpha_{\text{stall}}$ 及最大升力系数 $C_{L,\max}$（例如 Wing 2 峰值 $C_{L,\max}\approx 1.41$ 位于 $\alpha\approx 17^\circ$，Wing 3/4 峰值 $C_{L,\max}\approx 1.46\sim 1.47$ 位于 $\alpha\approx 18^\circ$，与实验点高度贴合；仅 Wing 1 在峰值处略有小幅高估，$C_{L,\max}\approx 1.28$ 对比实验约 $1.23$）。
2. **椭圆翼与深失速边界表现**：在 Wing 5（NACA 4412 椭圆翼）上，VLM-K 从 $\alpha=-5^\circ$ 直至峰值 $C_{L,\max}\approx 1.60$（$\alpha\approx 21^\circ$）均精准吻合实验数据；当迎角深入失速后区（$\alpha > 24^\circ$）时，预测值较实验略偏低，这与深失速阶段强非定常三维脱落涡效应凸显有关。
3. **与高保真 CFD 对照（Wing 6）**：针对 NACA 4415 高展弦比矩形翼（$AR=12$），VLM-K 准确捕捉了峰值 $C_{L,\max}\approx 1.63$（$\alpha\approx 18^\circ$）及直至 $\alpha=25^\circ$ 的平缓失速后下降路径；在线性段中段（$\alpha \approx 5^\circ \sim 13^\circ$），VLM-K 略低于 CFD 约 $0.05$，反映出薄中弧面涡格模型忽略翼型有限厚度（15% 相对厚度）带来的轻微固有偏差。

### 3.2 机翼几何参数对三维失速特性的影响分析

为展示 VLM-K 在机翼构型设计中的实用价值，作者构建了一组标准化参数扫掠算例：基准机翼采用矩形平面形状、基本展长 $b = 1.0\ \mathrm{m}$、全展向统一为 **NACA 0012** 翼型，来流速度 $|\mathbf{V}| = 40\ \mathrm{m/s}$；其二维基尔霍夫参数直接取自 Leishman & Crouse (1989) 的公开值：$\alpha_1 = 14^\circ$，$s_1 = 2.75^\circ$，$s_2 = 1.4^\circ$。在此基础上，分别对展弦比、后掠角与梢根比开展单因素扫掠：

#### 1. 展弦比 $AR \in [1, 20]$ 扫掠（图 2）

![[assets/dossantos-2017-kirchhoff-vlm/论文中图2_展弦比对失速特性影响.png]]

- **定量趋势**：当矩形翼展弦比 $AR$ 从 $1$ 递增至 $20$（测试点 $AR = 1, 2, 3, 6, 12, 20$）时，翼梢三维下洗逐渐减弱，导致线性升力斜率增大，最大升力系数 $C_{L,\max}$ 单调上升（从 $AR=1$ 时的约 $0.91$ 迅速增至 $AR=2$ 时的约 $1.13$，并渐近收敛至 $AR=20$ 时的约 $1.24$）；与此同时，失速迎角 $\alpha_{\text{stall}}$ 显著下降（从 $AR=1$ 时的约 $41^\circ$ 骤降至 $AR=6$ 时的约 $18^\circ$，并在 $AR=20$ 时逼近二维翼型失速迎角约 $14.5^\circ\sim 15^\circ$）。该趋势与有限翼下洗理论及经典工程规律高度一致。

#### 2. 后掠角 $\Lambda \in [-10^\circ, 10^\circ]$ 扫掠（图 3）

![[assets/dossantos-2017-kirchhoff-vlm/论文中图3_后掠角对失速特性影响.png]]

- **定量趋势**：在小至中等后掠范围 $\Lambda \in [-10^\circ, 10^\circ]$（步长 $5^\circ$，以 $\Lambda > 0$ 为后掠、$\Lambda < 0$ 为前掠；基准 $\Lambda = 0^\circ$ 处 $C_{L,\max}\approx 1.17$、$\alpha_{\text{stall}}\approx 17.8^\circ$，对应图 2 中 $AR=6$ 构型）内，**后掠（sweptback）同时降低 $C_{L,\max}$ 与 $\alpha_{\text{stall}}$**（至 $\Lambda = 10^\circ$ 时分别降至约 $1.09$ 与 $16.9^\circ$），作者指出这一趋势与 Petrilli 等人 (2013) 的 CFD 观察相符；而**前掠（sweptforward）在所测区间内随 $|\Lambda|$ 增大反而提高 $C_{L,\max}$ 与 $\alpha_{\text{stall}}$**（至 $\Lambda = -10^\circ$ 时分别升至约 $1.20$ 与 $18.5^\circ$）。

#### 3. 梢根比 $\lambda \in [0.1, 1.5]$ 扫掠（图 4）

![[assets/dossantos-2017-kirchhoff-vlm/论文中图4_梢根比对失速特性影响.png]]

- **定量趋势**：在 $\lambda \in [0.1, 1.5]$（测试点 $\lambda = 0.1, 0.4, 0.7, 1.0, 1.5$）范围内，三维失速性能呈现显著的非单调极值特征：**$C_{L,\max}$ 在 $\lambda \approx 0.4$ 附近取得全局最大值（约 $1.24$）**，显著高于极端尖削（$\lambda = 0.1$ 时约 $1.14$）、矩形翼（$\lambda = 1.0$ 时约 $1.17$）和倒梯形翼（$\lambda = 1.5$ 时约 $1.08$）；失速迎角 $\alpha_{\text{stall}}$ 整体变化幅度较温和，但同样在 $\lambda \approx 0.4$ 处达到最大值约 **$18.5^\circ$**。其物理原因在于 $\lambda \approx 0.4$ 的梯形翼最接近理想椭圆环量分布，展向各剖面有效迎角趋于均匀，可更同步地发挥最大升力潜力，避免了小梢根比下翼梢过早失速或大梢根比下翼根过早失速导致的整翼 $C_{L,\max}$ 折损。

## 4. 关键贡献

1. **提出无需三维 CFD 的极简 VLM-K 失速修正机制**：将基尔霍夫非线性分离升力公式与 Leishman–Beddoes 经验分离点模型直接嵌入 VLM 气动影响系数矩阵，完全规避了三维 CFD 抽样成本及几何网格反复变形（如迭代减弯）的繁琐操作，仅依赖二维翼型 $C_l(\alpha)$ 曲线即可完成三维失速前/后升力建模。
2. **以 AIC 逐行缩放保持三维下洗自洽耦合**：不同于对二维环量作事后静态折减的开环修正，式 (5) 将局部非线性分离折减内生纳入线性系统求解与有效迎角不动点迭代中，自然捕获了展向非均匀失速引发的诱导下洗重分布。
3. **验证了多构型实用精度与亚秒级工程速度**：在 6 型涵盖梯形、椭圆、矩形及多翼型组合的机翼基准上匹配了风洞实验与 CFD 曲线，单次完整迎角扫掠仅耗时约 $0.45\ \mathrm{s}$（$10\times 50$ 网格），并展示了对 $AR$、$\Lambda$、$\lambda$ 失速敏感性的快速设计洞察能力。

## 5. 局限与适用边界

1. **仅输出升力系数，未涵盖阻力与俯仰力矩预测**：全文模型构建与验证均严格局限于三维总升力系数 $C_L(\alpha)$；分离流导致的压差阻力激增以及失速引起的压力中心移动和俯仰力矩突变（对后掠翼上仰失速特性尤为关键）均未在 VLM-K 中建模。
2. **缺乏后掠翼直接实验/CFD 验证与三维附面层展向流物理**：表 1 与图 1 中的全部 6 个验证算例均为无后掠直翼；图 3 虽对小后掠角 $\Lambda \in [-10^\circ, 10^\circ]$ 进行了定性参数扫掠，但 VLM-K 本质上仅通过无黏诱导下洗重分布反映后掠影响，**未包含真实后掠翼失速中起决定性作用的附面层展向横流（spanwise crossflow）与边界层抽吸/堆积效应**，因此不能直接外推至大后掠翼或强三维分离构型。
3. **强依赖二维经验参数标定与雷诺数一致性**：Leishman–Beddoes 参数 $[\alpha_1, s_1, s_2]$ 需针对特定翼型与雷诺数通过人工试凑法拟合二维实验曲线，跨雷诺数外推能力有限；同时翼根至翼梢的线性参数插值在多段变翼型或复杂增升构型上仅属近似。
4. **定常准静态假设与深失速失效边界**：如作者在第三节中明确指出的，VLM-K 属于定常模型，无法刻画深失速区域剧烈的非定常旋涡脱落、迟滞效应（static stall hysteresis）及三维大尺度死水区（在 Wing 5 超过 $24^\circ$ 后已可见偏离）；此外薄中弧面 VLM 忽略翼型厚度效应，在较厚翼型（如 Wing 6 的 NACA 4415）上会导致线性段出现轻微系统偏差。
5. **短文实现细节存在若干未明示项**：受限于 Engineering Notes 篇幅，原文未显式给出由 $\boldsymbol{\Gamma}$ 提取各面元下洗速度及有效迎角 $\alpha_{\text{eff},k}$ 的精确计算公式（例如是否剔除本面元自诱导、是逐面元还是逐展向条带计算 $\alpha_{\text{eff}}$），也未明确说明深失速迭代是否需要松弛阻尼以保证容差 $10^{-10}$ 的稳定收敛，以及有弯度翼型的零升迎角 $\alpha_0$ 如何具体代入式 (3) 与式 (6)，复现时需依据 VLM 惯例补充定义。

## 6. 核心相关脉络

- **迭代减弯 VLM 路线（[[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]；Paul & Gopalarathnam, 2014）**：通过在 VLM 的每个展向剖面迭代引入附加等效弯度与迎角偏置（decambering），迫使局部三维升力与俯仰力矩匹配二维黏性翼型极曲线，是多翼面失速后预测的经典代表。本文将其作为直接对比基线，指出迭代减弯在三维流线偏折强烈时精度下降，而 VLM-K 选择直接按基尔霍夫分离因子缩放 AIC 矩阵，实现更简洁的单参数 $f_k$ 修正。
- **基于分离点的低阶失速预测路线（Hosangadi et al., 2015；[[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]）**：原文引用的 Hosangadi 等人 (2015) 在 VLM 减弯中引入三维 CFD 评估的剖面分离点以改善后掠翼失速预测，但受制于三维 CFD 开销；后续 [[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]] 进一步发展了摆脱三维 CFD 依赖的低阶分离与失速预测方法，与本文“以低阶分离点变量驱动势流面元失速修正”的物理直觉形成直接呼应与方法比较。
- **面向边界元/势流核函数的广义物理修正脉络（Kirchhoff, 1869；Leishman & Beddoes, 1986；[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]）**：经典解析核/影响系数修正依赖 Kirchhoff 自由流线与 Leishman–Beddoes 经验分离律，将缺失的黏性分离物理封装为标量因子直接改写 AIC 矩阵；而现代可微物理-数据混合范式（如 [[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]）则进一步将这种“修正底层边界元核/影响矩阵以注入势流外物理”的思想推广为端到端自动微分学习的神经网络核函数。

## 7. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
| :--- | :--- | :--- |
| VLM | Vortex Lattice Method | 涡格法，在升力面中弧面布置平面涡环并施加无穿透条件求解势流升力的低阶面元法 |
| VLM-K | Vortex Lattice Method with Kirchhoff-Based Correction | 本文提出的基于基尔霍夫流动修正的涡格法，用于三维机翼失速前/后升力预测 |
| AIC | Aerodynamic Influence Coefficient | 气动影响系数，表示单位强度涡环在给定控制点处诱导的法向速度分量 $a_{k,l}$ |
| LLT | Lifting-Line Theory | 升力线理论，将机翼简化为单条附着涡线与尾涡面的经典低阶气动理论 |
| NACA | National Advisory Committee for Aeronautics | 美国国家航空咨询委员会，文中 6 型验证机翼与参数扫掠均采用 NACA 系列标准翼型 |
| $f(\alpha)$ | Attached-Flow Chord Fraction / Separation Point Function | 翼型上表面附着流所占相对弦长比例，由 Leishman–Beddoes 经验公式经 $(\alpha_1, s_1, s_2)$ 参数化 |

## 关联

- [[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]（本文直接引用的对比基准方法：通过迭代减弯修正 VLM 的右端法向/等效弯度以预测多翼面失速后载荷，与本文直接修正 AIC 矩阵的 VLM-K 构成同源方法比较）
- [[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]（同属以流动分离点驱动低阶势流求解器预测三维机翼失速的研究脉络，与本文引用的其 2015 年前置工作及 VLM-K 形成直接方法对照）
- [[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]（同样立足于改写势流边界元底层影响核/影响矩阵来补全势流缺失物理：本文采用解析基尔霍夫因子与半经验分离点标定修正 VLM 影响系数，Preston 等人则通过可微神经网络从高保真数据中学习通用核函数修正）
- [[势流面元法与可微伴随]]
