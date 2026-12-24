---
title: "VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design"
authors:
  - "Matthieu Parenteau"
  - "Kurt Sermeus"
  - "Éric Laurendeau"
year: 2018
venue: "2018 AIAA Aerospace Sciences Meeting, AIAA 2018-1049"
doi: "10.2514/6.2018-1049"
url: "https://doi.org/10.2514/6.2018-1049"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Parenteau2018_VLM_25DRANS_HighLift.pdf"
status: read
tags:
  - vortex-lattice-method
  - nonlinear-vlm
  - viscous-coupling
  - infinite-swept-wing
  - 2.5d-rans
  - high-lift
  - artificial-dissipation
  - aerodynamic-design
---

> [!abstract] 摘要译述
> 本文提出一种耦合准三维（2.5D）雷诺平均 Navier–Stokes（Reynolds-Averaged Navier–Stokes, RANS）剖面数据的非线性涡格法（Non-Linear Vortex Lattice Method, NL-VLM），用于高升力系统的气动分析。文章首先建立了一套适用于任意升力面（如翼梢小翼或存在显著气动弹性弯曲变形的机翼）的通用黏性耦合算法；进而改进该耦合算法，引入在无限后掠翼（Infinite Swept Wing, ISW）条件下计算的 2.5D RANS 黏性剖面数据以纳入横流效应。引入横流效应显著提升了最大升力系数、前缘驻点位置及襟翼展向载荷的预测精度。同时，算法加入人工耗散项以确保失速后解的唯一性。本文在低速工况、四种襟翼偏角下，以孤立庞巴迪研究机翼（Bombardier Research Wing, BRW）为对象，将 NL-VLM 与三维 RANS 求解器进行了保真度对比。结果表明，对于复杂多拓扑高升力构型，NL-VLM 能以极低的计算开销获得与三维 RANS 相当的预测精度。

# 一句话定位

**本文将三维涡格法（Vortex Lattice Method, VLM）的局地坐标系推广至任意上反角与翼梢小翼表面，并基于无限后掠翼理论重构有效迎角修正量 $\Delta\alpha$ 以直接耦合 2.5D RANS 黏性剖面数据库与人工耗散项，从而仅用单层平均翼面网格即可在极低开销下复现复杂多偏角高升力后掠翼的失速特性、表面压力/摩阻分离泡及缝道设计敏感度。**

## 1. 问题与动机

民用运输机高升力（High-Lift, HL）系统的气动设计兼具高成本权重与强非线性物理挑战：

- **经济与总体性能权重极高**：高升力机构占民用运输机整机制造成本的 **6%–11%** 且后续维护费用高昂；因此原始设备制造商（Original Equipment Manufacturer, OEM）普遍致力于在给定最大升力系数 $C_{L_{\max}}$ 指标下尽量降低机构复杂度与结构重量。同时，高升力气动性能对整机总体尺寸影响巨大：在固定进近速度下，$C_{L_{\max}}$ 每提升 **1.0%** 可增加 **22 名乘客**的商载；在固定航程下，起飞升阻比每提升 **1.0%** 可增加 **14 名乘客**的商载。
- **概念设计阶段的保真度缺口**：传统串行流程将高升力设计置于研发后期，但飞机全寿命周期成本中近 **80%** 在概念设计阶段即已锁定。高升力定型受控于 $C_{L_{\max}}$、边界层分离与展向横流等强非线性黏性现象，早期设计阶段直接大规模调用三维 RANS CFD 不仅计算耗时过高，多段翼网格生成的人工与前处理代价亦难以承受。
- **既有黏性耦合势流方法的局限**：
  1. **传统二维耦合缺乏横流效应**：van Dam（2002）将 Weissinger 有限步长升力线法与二维黏性翼型数据通过迭代修改局地迎角（$\alpha$-method）耦合起来；[[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]] 进一步将更新步长中的黏性升力线斜率替换为薄翼无黏斜率 $2\pi$，并借鉴 Chattot（2004）引入人工耗散以改善失速后收敛性与解唯一性。但纯二维剖面数据忽略后掠翼强横流效应，会高估 $C_{L_{\max}}$、偏离前缘驻点并高估襟翼展向载荷。
  2. **升力线框架难以处理复杂空间构型**：既有的广义升力线耦合难以直接适用于具有大上反角的翼梢小翼、垂尾或大弹性弯曲机翼；同时若直接将 2.5D 无限后掠翼 RANS 数据接入传统二维耦合公式，会因后掠升力线斜率折减被重复计入而导致错误的三维升力线斜率。

为此，本文确立两项核心目标：（1）将黏性耦合升级至通用三维 VLM 并在每个展向剖面的**局地参考系**中重新推导，同时依据无限后掠翼理论重定义有效迎角偏移量 $\Delta\alpha$ 以正确耦合 2.5D RANS 剖面数据；（2）在孤立庞巴迪研究机翼（BRW）上，与同源三维非结构 RANS 求解器开展洁净翼与多偏角襟翼构型、多条后掠参考线、部分展长襟翼人工耗散以及襟翼缝道设计敏感度的系统验证。

## 2. 方法论

### 2.1 三维涡格法（VLM）基础离散

机翼被抽象为由涡环（vortex ring）铺覆的薄升力面：每个面元的附着涡置于该面元的 $1/4$ 弦长处，不可穿透（Neumann）边界条件施加在 $3/4$ 弦长处的配置点上。这一经典的 **Pistolesi $1/4\text{–}3/4$ 准则**保证了在二维单面元极限下，升力线斜率精确等于薄翼理论值 $2\pi$。对所有 $m$ 个面元组装线性影响系统：

$$
\begin{aligned}
\begin{pmatrix}
A_{1,1} & A_{1,2} & \cdots & A_{1,m} \\
A_{2,1} & A_{2,2} & \cdots & A_{2,m} \\
\vdots & \vdots & \ddots & \vdots \\
A_{m,1} & A_{m,2} & \cdots & A_{m,m}
\end{pmatrix}
\begin{pmatrix}
\Gamma_1 \\
\Gamma_2 \\
\vdots \\
\Gamma_m
\end{pmatrix}
+ \vec{V} \cdot \vec{n} &= 0 \\[6pt]
\vec{V}_i \cdot \vec{n}_i &= (U_\infty, V_\infty, W_\infty)_i \cdot \vec{n}_i
\end{aligned}
$$

**通俗解释：** 上述两式（原文 Eq. 1–2）是三维 VLM 的法向无穿透线性方程组。其中 $\Gamma_j$ 为第 $j$ 个涡环的待求环量，$A_{i,j}$ 为第 $j$ 个单位环量涡环在第 $i$ 个面元 $3/4$ 弦长配置点处诱导速度的法向分量；右端项（Right-Hand Side, RHS）给出自由来流速度 $\vec{V}_i=(U_\infty, V_\infty, W_\infty)_i$ 在第 $i$ 个面元单位法向 $\vec{n}_i$ 上的投影。后续的非线性黏性耦合不改变左端几何影响矩阵 $\mathbf{A}$，而是通过迭代修正右端项中的局地来流方向来注入黏性物理。

影响矩阵元素 $A_{i,j}$ 由每个涡环的直线涡段按 Biot–Savart 定律叠加计算（原文 Eq. 3）：

$$
\boldsymbol{q}_{1,2} = \frac{\Gamma}{4\pi} \frac{\boldsymbol{r}_1 \times \boldsymbol{r}_2}{|\boldsymbol{r}_1 \times \boldsymbol{r}_2|^2} \, \boldsymbol{r}_0 \cdot \left( \frac{\boldsymbol{r}_1}{r_1} - \frac{\boldsymbol{r}_2}{r_2} \right)
$$

**通俗解释：** 该式计算端点为 $P_1, P_2$、方向向量为 $\boldsymbol{r}_0$、环量强度为 $\Gamma$ 的直线涡段在空间观测点 $P(x,y,z)$ 处诱导出的速度向量 $\boldsymbol{q}_{1,2}$，其中 $\boldsymbol{r}_1, \boldsymbol{r}_2$ 分别为 $P_1, P_2$ 指向 $P$ 的位置向量，$r_1=|\boldsymbol{r}_1|, r_2=|\boldsymbol{r}_2|$。将所有面元涡环的四条涡段（及沿来流对齐的尾迹涡段）诱导速度投影到配置点法向，即完成矩阵 $\mathbf{A}$ 的组装。

### 2.2 任意上反角与局地坐标系下的通用黏性耦合

回顾 [[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]] 的基础二维 $\alpha$-method 迭代流程：每次求解 VLM 获得各展向剖面的无黏升力系数 $C_{l,\mathrm{inviscid}}$ 后，计算有效迎角（Angle of Attack, AoA）$\alpha_e$，据此从二维黏性数据库插值 $C_{l,\mathrm{visc}}(\alpha_e)$，再更新 VLM 右端项所用的局地迎角 $\alpha_{\mathrm{local}}$，循环直至收敛：

$$
\begin{aligned}
\alpha_e &= \frac{C_{l,\mathrm{inviscid}}}{2\pi} - \alpha_{\mathrm{local}} + \alpha_{3D} \\[4pt]
\alpha_{\mathrm{local}} &= \alpha_{\mathrm{local}} + \frac{C_{l,\mathrm{inviscid}} - C_{l,\mathrm{visc}}}{2\pi} \qquad \text{（注：原文回顾式 Eq. 5，符号见下文核对说明）}
\end{aligned}
$$

**通俗解释：** $\alpha_{3D}$ 为三维几何迎角，$\alpha_{\mathrm{local}}$ 为施加在 VLM 右端项的局地等效迎角（初始时通常与几何迎角一致，随黏性分离修正而变化），$C_{l,\mathrm{inviscid}}/(2\pi)$ 表示 VLM 算出的无黏有效攻角；第一式（Eq. 4）通过扣除已施加的局地迎角修正量 $\alpha_{\mathrm{local}} - \alpha_{3D}$，反推出该剖面实际感受到的诱导下洗后有效迎角 $\alpha_e$。需要特别指出的是，原文第 IV 节回顾式 Eq. (5) 分子写作 $C_{l,\mathrm{inviscid}} - C_{l,\mathrm{visc}}$，而在下文完整算法（Algorithm 1 的 Eq. 17 与人工耗散式 Eq. 19）中分子统一写作 $C'_{l,\mathrm{visc}} - C'_{l,\mathrm{inviscid}}$；结合后文定义 $\Delta\alpha = \alpha_{3D} - \alpha_{\mathrm{local}}$，当黏性升力低于无黏升力时应**减小** $\alpha_{\mathrm{local}}$ 以降低 VLM 环量，因此 Algorithm 1 中的 $C'_{l,\mathrm{visc}} - C'_{l,\mathrm{inviscid}}$ 才是物理自洽的负反馈更新符号，原文 Eq. (5) 疑似排印符号颠倒。

然而，上述基于全局迎角的公式仅适用于近平面机翼，无法处理**翼梢小翼、垂尾或大弹性弯曲变形机翼**。为此，本文引入**剖面局地参考系**推广：

1. 为每个展向剖面建立与其局部翼面和法向对齐的局地坐标系 $(x', y')$，并在该局地坐标系下计算无黏升力 $C'_{l,\mathrm{inviscid}}$、局地有效迎角 $\alpha'_e$ 与局地修正角 $\alpha'_{\mathrm{local}}$。
2. 由于 VLM 线性系统在全局惯性系下求解，计算完 $\alpha'_{\mathrm{local}}$ 后需将其旋转变换回惯性系，分解为**局地迎角 $\alpha_{\mathrm{local}}$** 与**局地侧滑角 $\beta_{\mathrm{local}}$**，并据此更新该流向条带内所有面元的右端项来流分量。对于垂直尾翼（$90^\circ$ 上反角），其局地有效迎角在惯性系下完全转化为侧滑角 $\beta_{\mathrm{local}}$。

为验证该局地坐标系耦合的旋转对称一致性，作者构造了一个**上反角为 $45^\circ$ 的机翼**算例，使用同一黏性数据库分别在 $\alpha = 5.0^\circ$ 与 $\beta = 5.0^\circ$ 工况下求解总气动力（原文 Table 1）：

| 工况 | $F_x$ | $F_y$ | $F_z$ |
| :--- | :---: | :---: | :---: |
| $\alpha = 5^\circ$ | $-0.203320$ | $-2.323960$ | $2.323960$ |
| $\beta = 5^\circ$ | $-0.203017$ | $-2.320490$ | $2.320490$ |

两种对称工况算得的力分量相对差异仅约 **0.15%**；作者指出残余微小差异源于 VLM 自由尾迹默认沿自由来流方向延伸，两种工况下尾迹与机翼相对夹角略有不同，从而证实局地坐标系耦合推导无误。

### 2.3 无限后掠翼（2.5D RANS）耦合修正与多拓扑框架

当黏性剖面数据库从纯二维（2D RANS）切换为包含后掠角 $\phi$ 的无限后掠翼数据（2.5D RANS）时，剖面升力线斜率本身已随 $\phi$ 下降；若直接套用二维 $\Delta\alpha$ 定义，三维 VLM 的后掠降斜率效应会被重复扣除，导致耦合后的三维升力线斜率严重失真。

在任一展向剖面上，无黏 VLM 升力系数、有效迎角 $\alpha_e$、诱导迎角 $\alpha_i$ 与黏性迎角偏移量 $\Delta\alpha$ 满足如下几何关系（原文 Eq. 6–10）：

$$
\begin{aligned}
C_{l,\mathrm{inviscid}} &= 2\pi(\alpha - \alpha_i - \Delta\alpha), \qquad \alpha_e = \alpha - \alpha_i \\[4pt]
C_l(\alpha_{\mathrm{local}}) &= C_l(\alpha_{3D} - \Delta\alpha) \implies \alpha_{\mathrm{local}} = \alpha_{3D} - \Delta\alpha \implies \Delta\alpha = \alpha_{3D} - \alpha_{\mathrm{local}}
\end{aligned}
$$

**通俗解释：** 上述两式刻画了二维黏性耦合的几何本质：VLM 中每个剖面因三维尾涡下洗产生诱导迎角 $\alpha_i$，从而实际感受到的有效迎角为 $\alpha_e = \alpha - \alpha_i$；为使无黏 VLM 算出的升力恰好等于黏性数据库在 $\alpha_e$ 处的值，需将 VLM 局地边界条件额外偏转一个黏性等效偏移量 $\Delta\alpha$（相当于在 $\alpha$ 轴上平移无黏升力线）。对于纯二维数据库，由于无黏斜率同为 $2\pi$，偏移量直接为 $\Delta\alpha = \alpha_{3D} - \alpha_{\mathrm{local}}$。

针对后掠翼，本文引入 **Küchemann（1956）基于升力线势流理论推导的后掠翼剖面升力线斜率公式**（原文 Eq. 11–12）：

$$
\begin{aligned}
a &= 2\pi \frac{\cos\phi}{\sin(\pi n_o)} \frac{2n}{1 - \pi n(\cot\pi n - \cot\pi n_o)} \\[6pt]
a &= 2\pi \cos\phi \qquad \left(\text{无限后掠翼极限：} n = n_o = \frac{1}{2}\right)
\end{aligned}
$$

**通俗解释：** 其中 $\phi$ 为当地后掠角，$n$ 与 $n_o$ 为依赖于机翼后掠角、展弦比与展向位置的弦向载荷分布指数参数（反映翼根/翼梢三维效应对弦向载荷形态的影响）。在无限后掠翼（展弦比趋于无穷、无根梢干扰）极限下，有 $n = n_o = 1/2$，此时 $\sin(\pi/2)=1$、$2n=1$ 且 $\cot\pi n - \cot\pi n_o = 0$，公式精确退化为经典余弦律 $a = 2\pi\cos\phi$（因为只有垂直于后掠线的来流分量 $U_\infty\cos\phi$ 参与产生翼型环量，同时法向弦长 $c_\perp = c\cos\phi$、法向迎角 $\alpha_\perp = \alpha/\cos\phi$）。

为使 2.5D RANS 数据库接入三维 VLM 后仍保持正确的三维线性升力线斜率，本文要求局地无黏 2.5D 无限后掠翼升力系数与局地二维无黏升力系数相等，从而重定义 $\Delta\alpha$（原文 Eq. 13–15）：

$$
\begin{aligned}
C_{l,2.5\mathrm{D}}(\alpha_{\mathrm{local}}) &= C_l(\alpha_{3D} - \Delta\alpha) \\[4pt]
2\pi \cos\phi \, (\alpha_{\mathrm{local}}) &= 2\pi(\alpha_{3D} - \Delta\alpha) \implies \Delta\alpha = \alpha_{3D} - \alpha_{\mathrm{local}}\cos\phi
\end{aligned}
$$

**通俗解释：** 通过在 $\alpha_{\mathrm{local}}$ 上乘以 $\cos\phi$，抵消了 2.5D 剖面数据自身已携带的 $\cos\phi$ 斜率折减，防止 VLM 三维后掠几何效应与 2.5D 数据库后掠效应“双重折减”。当数据库后掠角 $\phi = 0$ 时，$\cos\phi = 1$，公式无缝退回标准二维耦合算法。

将重定义的 $\Delta\alpha$ 与局地坐标系变换合并，即得到本文核心的 **Algorithm 1（通用 VLM–2.5D RANS 黏性耦合算法）**：

1. 求解三维 VLM 线性系统，在各展向剖面的局地坐标系下计算无黏剖面升力系数 $C'_{l,\mathrm{inviscid}}(i)$；
2. 对每个展向剖面 $i$，按 Eq. (16) 计算局地有效迎角 $\alpha'_e(i)$，并在对应剖面的 2.5D RANS 数据库中插值黏性升力 $C'_{l,\mathrm{visc}}(\alpha'_e(i))$；
3. 按 Eq. (17) 使用无黏薄翼斜率 $2\pi$ 更新局地迎角修正量 $\alpha'_{\mathrm{local}}(i)$；
4. 将 $\alpha'_{\mathrm{local}}(i)$ 从剖面局地系旋转回惯性系，分解为 $\alpha_{\mathrm{local}}$ 与 $\beta_{\mathrm{local}}$，更新该流向条带内全部面元的 VLM 右端项；
5. 重复步骤 1–4，直至所有展向剖面满足收敛判据 $|C'_{l,\mathrm{visc}} - C'_{l,\mathrm{inviscid}}| < \epsilon$。

其中核心耦合更新公式（原文 Eq. 16–17）为：

$$
\begin{aligned}
\alpha'_e(i) &= \frac{C'_{l,\mathrm{inviscid}}(i)}{2\pi} - \alpha'_{\mathrm{local}}(i)\cos(\phi) + \alpha'_{3D} \\[6pt]
\alpha'_{\mathrm{local}}(i) &\leftarrow \alpha'_{\mathrm{local}}(i) + \frac{C'_{l,\mathrm{visc}}(\alpha'_e(i)) - C'_{l,\mathrm{inviscid}}(i)}{2\pi}
\end{aligned}
$$

**通俗解释：** 第一式（Eq. 16）将 $\Delta\alpha' = \alpha'_{3D} - \alpha'_{\mathrm{local}}\cos\phi$ 代入 $\alpha'_e = C'_{l,\mathrm{inviscid}}/(2\pi) + \Delta\alpha'$，把三维下洗效应与 2.5D 后掠斜率校正统一进单个显式表达式；第二式（Eq. 17）采用固定正斜率 $2\pi$ 作为缩放因子，而非真实黏性曲线的局部斜率 $\mathrm{d}C_{l,\mathrm{visc}}/\mathrm{d}\alpha$——这样即便剖面越过失速点进入负斜率区（$\mathrm{d}C_{l,\mathrm{visc}}/\mathrm{d}\alpha < 0$），分母也不会变号或趋近于零，大幅增强了失速后迭代的数值稳健性。

在几何建模上，因为复杂多段翼（前缘缝翼、后缘襟翼缝道等）的黏性流动物理已全部封装于 2.5D RANS 数据库中，**三维 VLM 仅需网格化机翼的单一平均中弧面**。更换襟翼展向跨度或偏角时，只需切换对应展向条带所绑定的 2.5D RANS 数据库，即可极速完成多拓扑构型（multi-topology configuration）气动分析（见图 5）。

![[assets/parenteau-2018-vlm-25drans/论文中图5_多拓扑NL-VLM与2.5D数据库耦合示意图.png]]

### 2.4 人工耗散机制

Sears（1956）与 Chattot（2004）指出，当局部翼型处于失速后负升力线斜率区时，非线性升力线/势流黏性耦合方程存在解的非唯一性（可收敛至多个非对称或振荡解）。Chattot 在基于环量 $\Gamma$ 的耦合格式中引入了二阶展向人工耗散项（原文 Eq. 18）：

$$
\left( 1 - \frac{1}{2} c_j \frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha} \frac{a_j}{1 + w_{\mathrm{ind}_j}^2 + 2\mu} \right) \frac{\Delta\Gamma}{\omega} = \frac{1}{2} c_j C_{l_j} - \Gamma_j + \mu(\Gamma_{j+1} - 2\Gamma_j + \Gamma_{j-1})
$$

**通俗解释：** 式中 $c_j$ 为当地弦长，$a_j$ 为自诱导系数，$w_{\mathrm{ind}_j}$ 为诱导下洗速度，$\omega$ 为松弛因子，$\mu$ 为人工耗散系数。通过选择 $\mu$ 确保左端项（Left-Hand Side, LHS）矩阵满足对角占优（diagonal dominance），右端二阶中心差分项 $\mu(\Gamma_{j+1} - 2\Gamma_j + \Gamma_{j-1})$ 起到类似物理黏性扩散的平滑作用，抑制相邻展向剖面间的剧烈环量锯齿振荡，迫使迭代收敛至唯一的稳定失速后解。

借鉴 [[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]] 将该耗散思想迁移至 $\alpha$-method，本文在 Eq. (17) 的局地迎角更新步中直接附加二阶展向人工耗散项（原文 Eq. 19）：

$$
\alpha'_{\mathrm{local}}(i) = \alpha'_{\mathrm{local}}(i) + \frac{C'_{l,\mathrm{visc}}(\alpha'_e(i)) - C'_{l,\mathrm{inviscid}}(i)}{2\pi} + \mu_i \left( \Delta\alpha'_{i-1} - 2\Delta\alpha'_i + \Delta\alpha'_{i+1} \right)
$$

**通俗解释：** 式中 $\Delta\alpha'_i$ 为第 $i$ 个展向剖面对应的迎角修正量，$\mu_i$ 为该剖面处的人工耗散系数。除了保证失速后解的唯一性外，本文在第 VII 节进一步揭示了该项在**部分展长襟翼构型**中的另一关键作用：襟翼端面处环量突变会向尾迹释放强离散自由涡，在邻近无襟翼外翼段诱发过强的非物理上洗并导致虚假提前失速；二阶人工耗散有效平滑了该展向阶跃，恢复了真实的展向载荷分布。

### 2.5 气动力、俯仰力矩与三维表面物理场重建

收敛求得各面元环量 $\Gamma_i$ 后，总气动力、阻力与力矩按以下分工合成（原文 Eq. 20–26）：

1. **三维升力**直接由 VLM 面元附着涡通过 Kutta–Joukowski 定理求和得到：

$$
\boldsymbol{F} = \sum_{i=1}^{N} \rho_\infty \Gamma_i (\boldsymbol{U}_\infty \times \mathrm{d}\boldsymbol{l})
$$

**通俗解释：** $\rho_\infty$ 为来流密度，$\boldsymbol{U}_\infty$ 为自由来流速度矢量，$\mathrm{d}\boldsymbol{l}$ 为第 $i$ 个面元的附着涡段矢量，$N$ 为总面元数。因迭代收敛后 VLM 无黏升力已与 2.5D RANS 黏性升力匹配，此式直接给出包含黏性与三维下洗耦合效应的总升力。

2. **总阻力**拆分为三维诱导阻力与剖面黏性阻力（含摩擦阻力与黏性压差阻力）之和（原文 Eq. 21–23）：

$$
\begin{aligned}
D_{\mathrm{total}} &= D_{\mathrm{induced}} + D_{\mathrm{viscous}} \\[4pt]
D_{\mathrm{induced}} &= -\frac{\rho_\infty}{2} \int_{-b/2}^{b/2} \Gamma(y) w \, \mathrm{d}y, \qquad D_{\mathrm{viscous}} = \frac{1}{2} \rho_\infty U_\infty^2 \int_{-b/2}^{b/2} C_{D,\mathrm{viscous}} c \, \mathrm{d}y
\end{aligned}
$$

**通俗解释：** 诱导阻力 $D_{\mathrm{induced}}$ 通过在机翼远下游垂直于来流的 **Trefftz 平面**上对自由尾涡系动能作展向线积分求得（$b$ 为翼展，$w$ 为尾涡系在 Trefftz 平面诱导的法向速度）；黏性阻力 $D_{\mathrm{viscous}}$ 则先在各展向剖面收敛后的有效迎角 $\alpha_e$ 处从 2.5D RANS 数据库插值得到剖面黏性阻力系数 $C_{D,\mathrm{viscous}}$，再乘以局部弦长 $c$ 沿翼展积分。

3. **三维俯仰力矩**由各展向剖面的黏性压力中心与气动力沿翼展积分获得（原文 Eq. 24–26）：

$$
\begin{aligned}
x_{cp} &= \frac{(C_{m_{c/4}})_{\mathrm{visc}}}{C_{l,\mathrm{visc}}} \\[6pt]
C_{m_{x_{\mathrm{ref}}}} &= \left[ C_{l,\mathrm{visc}} \cos(\alpha_e) + C_{d,\mathrm{visc}} \sin(\alpha_e) \right] \frac{x_{\mathrm{ref}} + x_{cp}}{c} \\[6pt]
M_{x_{\mathrm{ref}}} &= \frac{1}{2} \rho_\infty U_\infty^2 \int_{-b/2}^{b/2} C_{m_{x_{\mathrm{ref}}}} c^2 \, \mathrm{d}y
\end{aligned}
$$

**通俗解释：** 第一式由 2.5D RANS 在 $\alpha_e$ 处插值得到的四分之一弦点俯仰力矩系数 $(C_{m_{c/4}})_{\mathrm{visc}}$ 与黏性升力系数 $C_{l,\mathrm{visc}}$ 之比估算剖面压心偏移 $x_{cp}$；第二式将剖面升力与黏性阻力投影为法向力分量 $C_{l,\mathrm{visc}}\cos\alpha_e + C_{d,\mathrm{visc}}\sin\alpha_e$，再乘以至三维参考点 $x_{\mathrm{ref}}$ 的力臂因子得到剖面对三维参考点的力矩系数 $C_{m_{x_{\mathrm{ref}}}}$；第三式沿全翼展按局部弦长平方 $c^2$ 加权积分得到整翼俯仰力矩 $M_{x_{\mathrm{ref}}}$。（注：原文 Eq. 24 未显式乘以局部弦长 $c$，按无量纲一致性理解，实际计算中 $x_{cp}$ 对应压心相对 $1/4$ 弦点的物理位移或与 $x_{\mathrm{ref}}/c$ 同量纲相加，需在工程实现中统一量纲基准。）

4. **三维表面压力系数 $C_p$ 与表面摩阻系数 $C_f$ 重建**：在各展向剖面按收敛后的 $\alpha_e$ 从 2D/2.5D RANS 数据库插值出完整的弦向表面 $C_p$ 与 $C_f$ 分布，再沿展向通过**超限插值（Transfinite Interpolation, TFI）**生成连续的三维机翼表面压力与摩阻云图，从而支持可视化三维分离泡与驻点追踪。

## 3. 实验设置与结果分析

### 3.1 实验配置与基准求解器设置

为消除求解器数值格式与湍流模型差异带来的干扰，本文采用高度受控的同源验证方案：

- **研究对象**：
  1. 概念演示剖面：**Lovell 机翼**（1977）二维剖面，测试后掠角 $0^\circ, 15^\circ, 30^\circ, 45^\circ$ 对剖面升力曲线的影响（原文 Fig. 7）。
  2. 主验证构型：孤立**庞巴迪研究机翼（BRW）**——带翼梢小翼的后掠民机机翼，配备部分展长后缘襟翼（襟翼展向范围约为无量纲展向坐标 $\eta = 2y/b \in [0.2, 0.8]$）。验证涵盖 **4 种构型**：洁净机翼（襟翼收起 $0^\circ$）及 **$10^\circ$、$20^\circ$、$30^\circ$** 三种襟翼偏角。
- **来流工况**：低速高升力状态，马赫数 $\mathrm{Ma} = 0.2$，雷诺数 $Re = 1.0 \times 10^6$（生成各展向 2D/2.5D 剖面数据时按当地弦长缩放局部雷诺数）。
- **基准 CFD 与 2.5D 数据库构建**：所有基准三维 RANS 算例与 2D/2.5D 剖面数据库均采用庞巴迪公司非结构 Navier–Stokes 求解器 **DRAGON**，统一使用 **Wilcox $k\text{–}\omega$** 湍流模型。沿翼展选取 **8 个展向截面**计算黏性数据库；2.5D 无限后掠翼条件通过将二维网格沿展向**拉伸 1 层网格单元**并在两侧施加**周期边界条件（periodic boundary conditions）**、按后掠角 $\phi$ 偏置来流实现（原文 Fig. 6；作者同时指出亦可用在法向坐标系下求解的纯二维 2.5D RANS 求解器替代，如 Bourgault-Côté 等 2017）。
- **后掠参考线对比**：由于梯形后掠机翼不同弦向特征线的后掠角互不相同（$\phi_{\mathrm{LE}} > \phi_{1/4c} > \phi_{1/2c} > 0^\circ$），本文系统对比了 **零后掠（2D）**、**前缘（Leading Edge, LE）后掠**、**四分之一弦线（$1/4c$）后掠**与**二分之一弦线（$1/2c$）后掠**四套数据库。
- **工业数据坐标说明**：鉴于 BRW 为庞巴迪专有研究机翼，原文部分总气动极曲线图（Figs. 8–12、14–15）隐去了绝对坐标刻度值，仅标注标尺刻度条（如 $C_L$ 标尺 $0.1$ 或 $0.2$、迎角标尺 $1.0^\circ$ 或 $2.0^\circ$、$C_p$ 标尺 $0.5$ 或 $0.2$）；而展向载荷（Figs. 16、17、20）、双段翼 $C_p$（Fig. 19）及设计敏感度增量（Fig. 21）给出了完整数值坐标。

### 3.2 洁净构型气动极曲线、驻点、翼梢小翼与摩阻分离泡验证

1. **Lovell 剖面后掠效应验证（原文 Fig. 7）**：随无限后掠角由 $0^\circ$ 增至 $45^\circ$，2.5D RANS 剖面升力线斜率单调下降，且最大剖面升力系数 $C_{l,\max}$ 由 $0^\circ$ 时的约 $1.56$ 显著降至 $45^\circ$ 时的约 $1.04$，直观反映了横流加速后缘分离的物理规律。
2. **BRW 洁净构型升力、力矩与阻力极曲线（原文 Figs. 8–10）**：
   - **线性段斜率严格一致（Fig. 8）**：无论采用 2D、$1/2c$、$1/4c$ 还是 LE 后掠数据库，耦合后的三维升力线在线性段完全重合且紧贴 3D RANS，直接证明了 Eq. (15)–(16) 中针对无限后掠翼重定义的 $\Delta\alpha$ 有效避免了“双重后掠折减”。
   - **最大升力系数 $C_{L_{\max}}$（Fig. 8）**：高升力段横流黏性导致后缘提前分离，预测的 $C_{L_{\max}}$ 随后掠角增大而递减（2D 显著高估、LE 偏低估），其中 **$1/4c$ 后掠数据库**在失速前全段及 $C_{L_{\max}}$ 处与 3D RANS 吻合最佳。
   - **俯仰力矩与阻力（Figs. 9–10）**：低升力线性段的 $C_M\text{–}C_L$ 斜率由纯 2D 数据库略更贴近 3D RANS，但高升力区的非线性抬头转折由 2.5D 后掠数据库预测更准；中低升力段所有后掠线的阻力极曲线均与 3D RANS 贴合良好，而在近失速高升力段，由于强横流分离造成黏性压差阻力激增，LE 后掠数据库的阻力最接近 3D RANS。
3. **前缘驻点与全翼/翼梢小翼表面压力分布（原文 Figs. 11–12）**：
   - 在 $\eta = 0.73$ 截面（Fig. 11），2.5D（$1/4c$）相比 2D（Sweep 0）显著改善了前缘**驻点位置与局部 $C_p$ 峰谷形态**的预测精度；作者指出驻点精确预测对飞行器结冰（ice accretion）准三维仿真极具潜力。
   - 在 $C_L = 0.63$ 下的全翼三维重构压力分布对比中（见图 12）：中翼段（$\eta = 0.40$）与外翼段（$\eta = 0.73$）的 $C_p$ 曲线与 3D RANS 几乎完全重合；高度三维流动的**翼梢小翼（$\eta = 1.01$）**压力形态亦被局地坐标系耦合算法合理再现（仅上表面吸力峰值略低于 3D RANS）；唯有贴近对称面的翼根截面 **$\eta = 0.08$** 出现吸力峰偏高，原因在于对称面附近的**去后掠效应（unsweeping effect）**超出了无限后掠假设的物理范围。

![[assets/parenteau-2018-vlm-25drans/论文中图12_洁净构型与翼梢小翼表面压力分布对比.png]]

4. **高升力三维表面摩阻与外翼段分离泡（原文 Fig. 13，$C_L = 1.4$）**：基于 TFI 重建的整翼表面摩阻云图与表面极限流线表明，纯 2D 数据库（无横流）完全丢失了外翼段的后缘流动分离；而 2.5D（$1/4c$）耦合重建结果准确捕捉到了与 3D RANS 位置及尺度高度一致的外翼段后缘分离泡。

### 3.3 多偏角部分展长襟翼验证与人工耗散作用

在洁净构型基础上，作者进一步对 $10^\circ$、$20^\circ$、$30^\circ$ 三种部分展长后缘襟翼偏角进行了全面对比（原文 Figs. 14–20）：

![[assets/parenteau-2018-vlm-25drans/论文中图14_不同后掠参考线襟翼增升曲线对比.png]]

| 数据库后掠参考线 | 洁净构型 $C_{L_{\max}}$ | 襟翼 $10^\circ\text{–}20^\circ$ 增升 | 襟翼 $30^\circ$ 增升与力矩 | 襟翼展向载荷与分离 |
| :--- | :---: | :---: | :---: | :--- |
| 零后掠（2D） | 明显高估 | 线性段吻合良好 | 明显**高估**升力与低头力矩 | 系统性高估襟翼载荷，漏捕外翼/襟翼分离 |
| $1/4c$ 后掠（2.5D） | **与 3D RANS 最佳吻合** | 线性段吻合良好 | **低估** $30^\circ$ 偏角升力增量 | 过强横流导致大偏角襟翼载荷偏低 |
| $1/2c$ 后掠（2.5D） | 略高于 3D RANS | 线性段吻合良好 | **全偏角（含 $30^\circ$）吻合最佳** | **精确匹配襟翼载荷并捕捉 $30^\circ$ 襟翼分离** |
| LE 后掠（2.5D） | 偏低估（高 $C_L$ 阻力最贴近） | 未列入多偏角主图对比 | — | 横流最强、分离最早 |

*表 1：不同后掠参考线 2.5D RANS 剖面数据库在 BRW 洁净与多偏角襟翼构型中的性能对比汇总。*

核心实验发现包括：

- **大偏角襟翼下 $1/2c$ 后掠线的优势（Figs. 14–16, 19–20）**：在襟翼偏角达到 $20^\circ$ 之前，三种数据库均可准确预测线性增升量；但在 $30^\circ$ 大偏角下，2D 数据高估、$1/4c$ 数据低估，唯有 **$1/2c$ 后掠数据库**同时准确捕捉了 $C_L$ 与 $C_M$ 增量（Figs. 14–15）。拆解展向载荷 $C_N c / c_{\mathrm{avg}}$（Fig. 16，$20^\circ$ 偏角 $C_L = 1.49$）可见，$1/2c$ 数据库准确命中了襟翼段（$\eta \in [0.2, 0.8]$）的独立载荷（约 $0.2\text{–}0.35$），而 2D 数据持续高估；在 $30^\circ$ 偏角高升力工况（Fig. 20，$C_L = 1.68$），$1/2c$ 数据库甚至成功捕捉到襟翼 $\eta \approx 0.5\text{–}0.6$ 处因**局部分离引起的载荷跌落**。在 $\eta = 0.40$ 与 $\eta = 0.65$ 两个双段翼剖面上（Fig. 19），$1/2c$ 数据库对主翼前缘吸力峰、驻点及襟翼上表面压力分布的预测均优于 2D 数据。
- **部分展长襟翼对人工耗散的刚性需求（Fig. 17，$20^\circ$ 偏角 $C_L = 1.49$）**：在单层 VLM 模型中，部分展长襟翼内/外端（$\eta \approx 0.2$ 与 $\eta \approx 0.8$）处的剧烈环量跳变会向尾迹泄出强自由涡，一方面使内翼段（$\eta < 0.2$）展向载荷被高估（约 $1.68$ vs 3D RANS 约 $1.59$），另一方面在襟翼外端紧邻的无襟翼翼段（$\eta \approx 0.82$）诱发强烈上洗，若**不加人工耗散**会触发非物理的局部提前失速凹坑（$C_N c/c_{\mathrm{avg}}$ 骤降至约 $0.72$）。加入 Eq. (19) 的二阶人工耗散后，该非物理失速凹坑被完全消除，展向载荷平滑恢复并紧贴 3D RANS 趋势。

### 3.4 面向设计优化的襟翼缝道高度敏感度验证

为评估 NL-VLM 用于高升力**初步多学科设计优化（Preliminary Multidisciplinary Design Optimization, PMDO）**的可靠性，第 VIII 节以 BRW $20^\circ$ 襟翼构型为基准，将襟翼相对名义位置的**垂向平移（改变襟翼缝道高度）**作为设计变量，测试了 **$+1.0\%$、$+0.5\%$、$-0.5\%$、$-1.0\%$ 平均气动弦长（Mean Aerodynamic Chord, MAC）** 四组几何扰动。每个扰动构型均重新生成 2.5D 与 3D 网格求解 RANS，并在迎角 $\alpha \in [0^\circ, 15^\circ]$ 区间对比三维升力增量 $\Delta C_L$ 与阻力增量 $\Delta C_D$（见图 21）。

![[assets/parenteau-2018-vlm-25drans/论文中图21_襟翼缝道高度设计敏感度验证.png]]

定量对比结果显示：

- **附着流与常用设计迎角段（$\alpha \in [0^\circ, 10^\circ]$）**：NL-VLM 准确再现了四组缝道高度变化对应的 $\Delta C_L$ 排序与幅值（例如在 $\alpha = 4^\circ\text{–}8^\circ$ 时，$V+0.5\%$ MAC 对应 $\Delta C_L \approx +0.006$，$V+1.0\%$ 约 $+0.002\text{–}+0.005$，$V-0.5\%$ 约 $-0.008$，$V-1.0\%$ 约 $-0.016\text{–}-0.018$），以及 $\Delta C_D$ 的符号与量级（约 $-0.0018$ 至 $+0.0006$）。特别是对于基于梯度的优化最关注的小步长扰动（**$\pm 0.5\%$ MAC**），NL-VLM 与 3D RANS 几乎完全重合。
- **近失速与失速转折区（$\alpha \ge 12^\circ\text{–}14^\circ$）**：当 3D RANS 在 $\alpha \approx 14^\circ$ 附近发生剧烈失速跳变时，NL-VLM 对大扰动（$V+1.0\%$ MAC）的 $\Delta C_D$ 与深失速尖峰存在一定幅值与迎角相位偏差，但在整体变化趋势上仍保持较高一致性，验证了该方法用于高升力初步优化的工程可行性。

## 4. 关键贡献

1. **任意空间升力面局地坐标系黏性耦合推广**：将非线性势流-黏性 $\alpha$-method 升级至三维 VLM 并在剖面局地参考系下重构，通过惯性系 $(\alpha_{\mathrm{local}}, \beta_{\mathrm{local}})$ 分解天然支持翼梢小翼、垂尾与大弹性弯曲机翼，并在 $45^\circ$ 上反角对称算例及 BRW 翼梢小翼 $\eta = 1.01$ 处得到验证。
2. **基于无限后掠翼理论的 2.5D RANS 精确耦合修正**：依托 Küchemann 无限后掠翼斜率关系重定义 $\Delta\alpha = \alpha_{3D} - \alpha_{\mathrm{local}}\cos\phi$，在不破坏三维线性升力线斜率的前提下注入强横流黏性物理，同步改善了 $C_{L_{\max}}$、前缘驻点、外翼段表面摩阻分离泡及多偏角襟翼展向载荷预测。
3. **单层平均面多拓扑高升力架构与部分展长襟翼耗散机理**：提出仅在三维 VLM 中保留单层平均翼面、通过展向切换 2.5D 数据库实现多段高升力构型快速分析的范式，并首次在工业后掠翼验证中明确揭示：部分展长襟翼端面环量跳变诱发的虚假外翼失速必须依靠二阶展向人工耗散项予以消除。
4. **系统性后掠参考线选型规律与 PMDO 设计敏感度验证**：明确了洁净翼（$1/4c$ 后掠线最优）与大偏角襟翼（$1/2c$ 后掠线最优至 $30^\circ$）的参考线差异，并定量证明了 NL-VLM 对襟翼缝道垂向微调（$\pm 0.5\%$、$\pm 1.0\%$ MAC）的 $\Delta C_L$ 与 $\Delta C_D$ 敏感度与 3D RANS 高度一致。

## 5. 局限与边界

1. **对称面/翼根去后掠效应与内翼段偏差**：无限后掠翼假设忽略了机身/对称面附近的镜像去后掠三维效应，导致洁净翼根（$\eta = 0.08$）吸力峰预测偏高，且带襟翼时内翼无襟翼段（$\eta < 0.2$）的展向载荷系统性高于 3D RANS。
2. **等效后掠参考线依赖构型且缺乏自适应判据**：洁净构型下 $1/4c$ 后掠线最优，而 $30^\circ$ 襟翼大偏角下需改用 $1/2c$ 后掠线（高升力阻力则更接近 LE 后掠线），表明单条固定几何后掠线难以普遍适配弦向载荷重心剧烈后移的多段高升力构型。
3. **失速后强非线性与端面局部三维流场近似**：图 14 与图 21 表明，进入深失速区（$\alpha \ge 13^\circ\text{–}14^\circ$）后，NL-VLM 的失速后升力骤降形态与大缝道扰动敏感度与 3D RANS 仍有差距；同时，部分展长襟翼端面处的非物理涡量集中需要依赖人工耗散系数 $\mu_i$ 进行数值平滑，无法真实解析襟翼侧缘涡、短舱挂架及翼身干扰。
4. **验证工况局限与 2.5D 数据库重构开销**：所有算例均限定于低速不可压近似范围（$\mathrm{Ma} = 0.2, Re = 1.0 \times 10^6$）下的孤立机翼，文中未涉及跨声速可压缩变换与全机部件干扰；此外，尽管显著省去了三维体网格与三维 RANS 迭代，但在开展几何形状/缝道优化时，每个新剖面仍需重新生成并求解 8 个展向截面的 2.5D RANS 网格，且原文未报告具体的中央处理器（Central Processing Unit, CPU）耗时对比数据。
5. **原文公式排印细节**：正文回顾式 Eq. (5) 与算法 1 式 Eq. (17)/Eq. (19) 的残差更新符号相反，且俯仰力矩压心式 Eq. (24)–(25) 存在隐含弦长无量纲化简写，复现实现时应以 Algorithm 1 的负反馈符号及严格量纲一致形式为准。

## 6. 核心相关文献与学术脉络

本文处于“三维低阶势流求解器 + 剖面非线性黏性修正”中保真气动分析谱系的关键节点，其演进脉络可概括为：

1. **van Dam (2002) & Chattot (2004)**（奠基先驱）：van Dam 将 Weissinger 有限步长升力线与二维黏性翼型数据通过 $\alpha$-method 迭代耦合，实现了复杂多段高升力构型的 $C_{L_{\max}}$ 估算；Chattot 针对失速后负斜率区的多解非唯一性问题，在环量耦合格式中首次系统引入二阶展向人工耗散项。
2. **[[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]]**（直接继承）：与本文同属 Éric Laurendeau 课题组的前序核心工作，将 van Dam 迭代步中的黏性升力线斜率替换为薄翼无黏斜率 $2\pi$ 以增强失速后收敛性，并将 Chattot 人工耗散迁移至 $\alpha$-method。本文直接继承其耦合核心与耗散机制，将其从广义升力线升级为任意上反角局地坐标系三维 VLM，并补齐了面向 2.5D 无限后掠翼 RANS 数据库的 $\Delta\alpha$ 理论修正。
3. **[[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]**（方法比较）：同属“三维 VLM + 非线性剖面数据迭代耦合”路线，但采用两参数去弯度修正（decambering，$\delta_1, \delta_2$）配合多维 Newton–Raphson 同时匹配二维剖面的升力与俯仰力矩，并刻意保留失速后多解滞回特性；相比之下，本文采用单参数局地迎角修正并引入人工耗散以强制唯一稳定解，同时通过 2.5D 无限后掠翼数据库与单层平均面多拓扑切换，重点突破了后掠翼横流分离、翼梢小翼及多偏角高升力襟翼设计难题。
4. **[[Rapid Aerodynamic Prediction of Swept Wings via Physics-Embedded Transfer Learning|Yang et al. (2024)]]**（机制合流）：在现代科学机器学习语境下延续了本文的核心物理思想——同样借助后掠翼理论建立二维剖面与三维后掠翼的物理映射，并结合 VLM 等低保真模型提供的展向载荷分布来重建三维表面压力与摩阻分布；不同之处在于本文依赖离线 2.5D RANS 数据库与数值迭代耦合，而后者将后掠理论嵌入二维至三维深度迁移学习网络，以少量三维样本微调实现秒级跨声速三维表面流场预测。
5. **[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]**（方法比较）：同样瞄准“保留势流边界元法（Boundary Element Method, BEM）/VLM 无体网格、低自由度优势并注入高保真 CFD 物理”的目标，但修正发生的物理层级截然不同——本文保持底层 Biot–Savart 势流核不变，仅在外部通过迭代修正物面右端项边界条件耦合 2.5D RANS 黏性效应；而 Preston 等则通过端到端自动微分直接学习神经网络残差核函数替换底层奇点基本解，将可压缩性等新物理内生植入影响核本身。

- **所属专题页**：[[势流面元法与可微伴随]]
