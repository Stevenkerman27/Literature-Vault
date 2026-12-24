---
title: "Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach"
authors:
  - "Rinku Mukherjee"
  - "Ashok Gopalarathnam"
year: 2006
venue: "Journal of Aircraft, Vol. 43, No. 3, pp. 660–668"
doi: "10.2514/1.15149"
url: "https://doi.org/10.2514/1.15149"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Mukherjee2006_PoststallDecambering.pdf"
status: read
tags:
  - vortex-lattice-method
  - lifting-line-theory
  - decambering
  - poststall-aerodynamics
  - multiple-lifting-surfaces
  - newton-iteration
  - non-unique-solutions
  - stall-hysteresis
  - longitudinal-stability
---

> [!abstract] 摘要译述
> 本文提出了一种基于迭代减弯（iterative decambering）方法的新型计算方案，以已知剖面气动数据为输入来预测机翼的失速后气动特性。该方案适用于升力线理论（Lifting-Line Theory, LLT）与涡格法（Vortex-Lattice Method, VLM）等低阶气动求解框架。与早期方法相比，新方案的核心区别在于牛顿迭代中残差的计算方式。在早期方法中，失速后工况下机翼存在多解的现象只能通过“最终收敛解依赖于迭代初值”这一事后现象被动察觉；而在本文新方案中，失速后多解性在牛顿迭代计算残差的过程中即被直接揭示。总体而言，新方案在实现数值收敛方面表现出更强的鲁棒性。文章通过与文献中的风洞实验数据对比，以及展示对典型失速规律趋势的预测能力，对该方法进行了验证，并表明该模型在预测飞行器失速后稳定与操纵特性方面具有显著的应用潜力。

# 一句话定位

**本文提出了一种嵌入三维涡格法（VLM）的双参数剖面减弯（$\delta_1, \delta_2$）与多维牛顿耦合迭代框架，通过构造基于微小减弯扰动的“倾斜轨迹线（trajectory line）”与二维黏性升力曲线求交来定义残差（Scheme 2），不仅同时匹配剖面升力与俯仰力矩、显著抑制传统失速后计算中的展向锯齿振荡与发散，而且首次在迭代残差求解内部直接揭示了失速后多解分支与迟滞机理，成功拓展至翼尾组合体等多升力面失速后气动与纵向稳定性快速分析。**

## 1. 问题与动机

经典线性势流气动方法——包括升力线理论（Lifting-Line Theory, LLT）、Weissinger 离散涡方法以及涡格法（Vortex-Lattice Method, VLM）——在中等至大展弦比（Aspect Ratio, AR）机翼附着流阶段的升力与诱导阻力预测上已极为成熟。然而，这类方法通常假定各展向翼型剖面服从斜率约为 $2\pi\text{ rad}^{-1}$ 的线性升力曲线，无法刻画边界层增厚与流动分离主导的失速及失速后非线性特性。

尽管失速后有限翼展机翼表面流动呈现高度三维特征，采用准二维剖面数据近似势必带来物理简化误差，但在飞行器概念与初步设计阶段，以及失速后飞行动力学仿真与稳定操纵（Stability and Control）分析中，工程师仍迫切需要能够在数秒级完成计算的快速近似预测工具——即便高阶计算流体力学（Computational Fluid Dynamics, CFD）方法（如雷诺平均 Navier–Stokes 方程，Reynolds-Averaged Navier–Stokes, RANS）逐步具备大迎角分析能力，其单迎角算例仍需庞大的计算资源与漫长的机时开销。

为将线性气动方法拓展至非线性与失速后翼型升力曲线，学界此前主要发展了两条技术路线：

1. **迭代环量分布法（Iterative $\Gamma$-Distribution Approach）**：始于 Tani（1934）并经 Sivells & Neely（1947）在 NACA（National Advisory Committee for Aeronautics，美国国家航空咨询委员会）报告中推广。其流程是先假设展向附着涡环量分布 $\Gamma(y)$，算出各剖面诱导迎角 $\alpha_i$ 与有效迎角 $\alpha_{\mathrm{eff}}$，查二维非线性 $C_l\text{-}\alpha$ 曲线得到新 $C_l$ 再反算新 $\Gamma$ 直至收敛。该方法在失速前表现良好，但一旦进入存在负升力线斜率的失速后区，经典逐次逼近便趋于失效。后续研究（Schairer, 1939；Sears, 1956；Piszkin & Levinsky, 1976；Levinsky, 1976）证实了失速后即使在完全对称几何与零侧滑（$\beta = 0$）条件下亦存在非唯一解、非对称升力分布、迟滞（hysteresis）以及难以消除的展向“锯齿振荡（sawtooth oscillations）”；Anderson 等（1980）与 McCormick（1989）则将非线性升力线推广至近 $50^\circ$ 大迎角但未观察到对称工况下的非对称解。根本局限在于该方法显式依赖升力线上的 $\alpha_i$ 与 $\alpha_{\mathrm{eff}}$，**只能用于 LLT 类方法**，难以推广到后掠翼、小展弦比翼及多升力面系统。
2. **迎角修正法（$\alpha$-Correction Approach）**：由 Tseng & Lan（1988）提出并经 van Dam 等（2001）结合二维 RANS 剖面数据用于机翼最大升力系数 $C_{L\max}$ 及部分展长襟翼快速估算。其核心思想是依据黏性非线性升力与势流线性升力之差，在各展向剖面迭代施加局部等效迎角折减。该方法摆脱了对升力线 $\alpha_i$ 显式公式的绑定，可兼容 LLT、Weissinger 与 VLM，适用于后掠翼、低展弦比机翼与多翼组合体。但其早期形态仅利用 $C_l$ 单一信息（忽略俯仰力矩 $C_m$），且各剖面修正未通过全耦合雅可比矩阵计及展向及翼面间的交叉诱导效应。

针对上述痛点，本文发展了**双参数迭代减弯方法（Iterative Decambering Approach）**：将边界层位移厚度与流动分离造成的黏性升力与力矩偏离等效为剖面弦向弯度减小，通过 $2N$ 维耦合牛顿迭代统一求解多升力面全部 $N$ 个展向剖面，并提出基于**倾斜轨迹线求交的新残差定义（Scheme 2）**，以克服早期垂直投影残差（Scheme 1）在失速后区的鲁棒性缺陷与锯齿伪解问题。

## 2. 二维减弯物理模型与薄翼解析映射

### 2.1 等效减弯的物理含义与双参数构造

随着迎角 $\alpha$ 增大，翼型上表面边界层逐渐增厚并最终分离，导致真实黏性升力系数 $C_l$ 与绕 $1/4$ 弦点的俯仰力矩系数 $C_m$ 显著偏离势流理论预测。这一黏性偏离在物理上对应于边界层位移厚度及分离区引发的翼型有效弦向弯度减小（effective decambering）。若在势流计算中对原翼型施加等效减弯，则减弯翼型的势流预测即可精确复现原翼型的黏性 $C_l$ 与 $C_m$。

然而，风洞实验通常仅给出翼型的宏观 $C_l\text{-}\alpha$ 与 $C_m\text{-}\alpha$ 曲线，而非详细的边界层位移厚度分布。为此，本文不追求还原真实黏性位移形状，而是构造由两个分段线性角度变量 $\delta_1$ 与 $\delta_2$ 叠加而成的**等效减弯函数**：

- **第一减弯函数 $\delta_1(x)$**：覆盖全弦长 $x/c \in [0, 1]$ 的线性弯度偏转，等效于改变整个剖面的局部有效迎角（负 $\delta_1$ 表示后缘向上抬升、减小弯度与迎角）；
- **第二减弯函数 $\delta_2(x)$**：自弦向位置 $x/c = x_2$ 延伸至后缘 $x/c = 1$ 的后缘襟翼式线性偏转（负 $\delta_2$ 表示后缘段向上偏折，在减升的同时改变气动中心力矩，从而独立调节 $C_m$）。

![[assets/mukherjee-2006-decambering/论文中图1_双参数减弯函数示意图.png]]

### 2.2 基于薄翼理论的 $\delta_1, \delta_2$ 闭式解析关系

定义任意给定迎角 $\alpha$ 下黏性流动与势流预测之间的升力与力矩偏差 $\Delta C_l$、$\Delta C_m$：

$$
\begin{aligned}
\Delta C_l &= (C_l)_{\mathrm{viscous}} - (C_l)_{\mathrm{potential}} \\
\Delta C_m &= (C_m)_{\mathrm{viscous}} - (C_m)_{\mathrm{potential}}
\end{aligned}
$$

**通俗解释：** 上式对应论文式 (1)–(2)，定义了二维翼型在给定迎角 $\alpha$ 下的黏性修正目标。$(C_l)_{\mathrm{viscous}}$ 与 $(C_m)_{\mathrm{viscous}}$ 来自已知二维风洞实验或黏性计算数据（如 XFOIL 或 RANS），$(C_l)_{\mathrm{potential}}$ 与 $(C_m)_{\mathrm{potential}}$ 为原翼型中弧线的势流解；当迎角增大、上表面边界层分离加剧时，通常出现 $\Delta C_l < 0$（升力损失）与非零 $\Delta C_m$（压力中心移动）。

利用经典薄翼理论及带襟翼平板的三项傅里叶级数近似（Katz & Plotkin, 2001），由已知 $\Delta C_l$ 与 $\Delta C_m$ 可直接反解出弧度制等效减弯角 $\delta_2$ 与 $\delta_1$（对应论文式 (3)–(5)）：

$$
\delta_2 = \frac{\Delta C_m}{\frac{1}{4}\sin 2\theta_2 - \frac{1}{2}\sin\theta_2}
$$

**通俗解释：** 上式对应论文式 (3)，用于由俯仰力矩偏差 $\Delta C_m$ 独立确定后缘段减弯角 $\delta_2$。由于全弦旋转 $\delta_1$ 在薄翼理论中不改变绕 $1/4$ 弦点的俯仰力矩 $C_m$，因此 $\Delta C_m$ 完全由起点位于角度坐标 $\theta_2$ 处的后缘折转 $\delta_2$ 承担。对于 $\theta_2 \in (0,\pi)$，分母 $\frac{1}{4}\sin 2\theta_2 - \frac{1}{2}\sin\theta_2$ 恒负（在 $x_2=0.8$ 时约为 $-0.64$），故后缘向上减弯（$\delta_2 < 0$）产生抬头正力矩增量 $\Delta C_m > 0$。

$$
\delta_1 = \frac{\Delta C_l - \left[2(\pi - \theta_2) + 2\sin\theta_2\right]\delta_2}{2\pi}
$$

**通俗解释：** 上式对应论文式 (4)，用于求解全弦等效减弯角 $\delta_1$。方括号项 $2(\pi - \theta_2) + 2\sin\theta_2$ 是薄翼理论给出的后缘襟翼偏转 $\delta_2$ 所贡献的升力系数增量斜率；将总升力偏差 $\Delta C_l$ 扣除 $\delta_2$ 已产生的升力变化后，除以理想薄翼升力线斜率 $2\pi$，即得剩余所需的全弦减弯量 $\delta_1$。

其中，第二减弯函数起始弦向位置 $x_2$ 与薄翼角坐标 $\theta_2$（弧度）的映射关系为：

$$
\theta_2 = \cos^{-1}(1 - 2x_2), \qquad x_2 = 0.8
$$

**通俗解释：** 上式对应论文式 (5)，利用经典薄翼坐标变换 $x/c = \frac{1}{2}(1 - \cos\theta)$ 将无量纲弦长坐标 $x_2$ 映射为角坐标 $\theta_2$（当 $x_2 = 0.8$ 时，$\theta_2 = \arccos(-0.6) \approx 2.2143\text{ rad} \approx 126.87^\circ$）。论文指出 $x_2 = 0.8$ 为经验选取，实际上 $x_2 \in [0.5, 0.9]$ 范围内通常均能取得良好效果。

### 2.3 二维 NACA 0012 概念验证

为验证双参数减弯近似的有效性，作者以对称翼型 NACA 0012 在 $\alpha \in [-5^\circ, 20^\circ]$ 区间开展了二维校验（原文 Fig. 2）：

- **黏性真值**：采用 Drela 开发的黏性-无黏耦合翼型分析程序 XFOIL 计算 $C_l(\alpha)$ 与 $C_m(\alpha)$；
- **势流求解器**：采用薄中弧线集总涡法（lumped-vortex method, Katz & Plotkin, 2001），并对计算所得的势流 $C_l$ 乘以经验厚度修正因子 $[1 + 0.77(t/c)_{\max}]$（其中 $(t/c)_{\max}$ 为翼型最大相对厚度）。

结果显示，施加上述 $\delta_1, \delta_2$ 减弯后的势流预测曲线在全迎角范围（包括 $15^\circ\text{–}20^\circ$ 失速峰及失速后下降段，以及 $C_m$ 在 $\alpha > 10^\circ$ 后由 $-0.004$ 急升至 $+0.035$ 再骤降的强非线性区）均与 XFOIL 黏性数据高度重合，证实二变量减弯足以在势流框架内精确再现剖面升力与俯仰力矩。

## 3. 三维多升力面迭代减弯与牛顿残差新方案

### 3.1 VLM3D 法向旋转离散与 $2N$ 维耦合牛顿迭代

在三维有限翼展及多升力面构型（如主翼-平尾）中，作者将上述方法集成于自研三维涡格程序 **VLM3D**（亦在离散涡 Weissinger 程序 **WINGS** 中实现，但论文结果全部来自 VLM3D）。全部升力面沿展向共划分为 $N$ 个剖面（每个展向剖面 $j$ 由一排弦向网格构成，每个网格布置一个马蹄涡），每个剖面配备两个未知减弯量 $(\delta_{1j}, \delta_{2j})$。

在 VLM3D 中，**减弯几何并不通过移动空间涡格节点坐标实现，而是通过相应旋转每个涡格面元的单位法向量（unit normal vector）来计入**（即改变无穿透边界条件的局部法向倾角）。由于三维流场中任意剖面 $j$ 的减弯扰动都会通过三维下洗/上洗显著影响相邻展向剖面乃至下游平尾剖面的气动力，本文采用 **$2N$ 维全耦合牛顿迭代**同步更新所有升力面全部 $N$ 个剖面的 $(\delta_1, \delta_2)$，以使各剖面的残差 $(\Delta C_l, \Delta C_m)$ 趋于零（对应论文式 (6)–(7)）：

$$
\boldsymbol{J} \cdot \delta\boldsymbol{x} = -\boldsymbol{F}, \qquad \boldsymbol{J} = \begin{pmatrix} J_{l1} & J_{l2} \\ J_{m1} & J_{m2} \end{pmatrix}
$$

**通俗解释：** 上式对应论文式 (6)–(7)。$\boldsymbol{F} \in \mathbb{R}^{2N}$ 是由全部 $N$ 个剖面的升力残差 $\Delta C_{li}$ 与力矩残差 $\Delta C_{mi}$ 拼成的残差向量；$\delta\boldsymbol{x} \in \mathbb{R}^{2N}$ 是待求的减弯量牛顿修正步长向量；$\boldsymbol{J} \in \mathbb{R}^{2N \times 2N}$ 是全耦合雅可比矩阵，按升力/力矩残差对第一/第二减弯变量的敏感度划分为四个 $N \times N$ 子块 $J_{l1}, J_{l2}, J_{m1}, J_{m2}$。这种全矩阵求解显式计入了同一机翼不同展向站位之间、以及前翼与后尾翼之间的跨剖面气动交叉耦合。

四个雅可比子块的每一个元素均通过对单个剖面 $j$ 的减弯变量施加微小扰动 $p$ 并调用 VLM3D 进行前向有限差分构造（对应论文式 (8)–(11)）：

$$
\begin{aligned}
(J_{l1})_{i,j} &= \frac{\partial \Delta C_{li}}{\partial \delta_{1,j}} = \frac{(C_{lp})_i - (C_{ls})_i}{\left[(\delta_{1s})_j + p\right] - (\delta_{1s})_j}, &
(J_{l2})_{i,j} &= \frac{\partial \Delta C_{li}}{\partial \delta_{2,j}} = \frac{(C_{lp})_i - (C_{ls})_i}{\left[(\delta_{2s})_j + p\right] - (\delta_{2s})_j} \\
(J_{m1})_{i,j} &= \frac{\partial \Delta C_{mi}}{\partial \delta_{1,j}} = \frac{(C_{mp})_i - (C_{ms})_i}{\left[(\delta_{1s})_j + p\right] - (\delta_{1s})_j}, &
(J_{m2})_{i,j} &= \frac{\partial \Delta C_{mi}}{\partial \delta_{2,j}} = \frac{(C_{mp})_i - (C_{ms})_i}{\left[(\delta_{2s})_j + p\right] - (\delta_{2s})_j}
\end{aligned}
$$

**通俗解释：** 上式对应论文式 (8)–(11)。下标 $s$ 代表当前迭代步的基准状态，下标 $p$ 代表仅对第 $j$ 剖面的 $\delta_1$ 或 $\delta_2$ 叠加微小扰动 $p$ 后由 VLM3D 重新求得的第 $i$ 剖面气动系数。其物理含义是“扰动第 $j$ 剖面单位减弯量所引起的全机所有剖面 $i$ 上势流升力系数与力矩系数的变化率”（注意式 (8)–(11) 右端以势流差分近似总残差导数，未计入目标值随扰动的显式偏导）。每次迭代需依次扰动全部 $N$ 个剖面的 $\delta_1$ 与 $\delta_2$，因此每步雅可比组装对应 $2N$ 次 VLM 求解。

### 3.2 剖面有效迎角反算与两种残差计算方案（Scheme 1 vs. Scheme 2）

在三维涡格法输出各剖面当前的势流升力系数 $(C_l)_{\mathrm{sec}}$ 后，需将其映射回二维翼型极曲线上的**等效有效迎角 $\alpha_{\mathrm{eff}}$**。对于势流升力线斜率为 $a_0$（通常取 $2\pi\text{ rad}^{-1}$）、未减弯原始零升迎角为 $\alpha_{0l}$、且施加了减弯 $(\delta_1, \delta_2)$ 的剖面，其势流有效迎角由论文式 (12) 给出：

$$
\alpha_{\mathrm{eff}} = \frac{(C_l)_{\mathrm{sec}}}{a_0} - \delta_1 - \delta_2\left(1 - \frac{\theta_2}{\pi} + \frac{\sin\theta_2}{\pi}\right) + \alpha_{0l}
$$

**通俗解释：** 上式对应论文式 (12)。等号右端后三项 $-\delta_1 - \delta_2(1 - \theta_2/\pi + \sin\theta_2/\pi) + \alpha_{0l}$ 合在一起正是该减弯剖面在薄翼理论下的新零升迎角（负值 $\delta_1, \delta_2$ 使零升迎角增大、势流升力线向右平移）；将其与升力对应的有效增量 $(C_l)_{\mathrm{sec}}/a_0$ 相加，即可唯一反推出该三维剖面当前等效工作在二维极曲线上的有效迎角 $\alpha_{\mathrm{eff}}$。

本文最核心的算法创新在于对比了两种残差定义方式——早期垂直投影方案 **Scheme 1**（Mukherjee et al., 2003, 美国航空航天学会 American Institute of Aeronautics and Astronautics, AIAA Paper 2003-1097）与本文新提出的倾斜轨迹线方案 **Scheme 2**，如图 3 所示：

![[assets/mukherjee-2006-decambering/论文中图3_方案1与方案2残差计算及轨迹线多交点机制.png]]

两种方案对第 $j$ 剖面升力与力矩残差的定义分别为：

$$
(\Delta C_{l,1})_j = (C_{ls})_j - (C_{lt,1})_j, \qquad (\Delta C_{m,1})_j = (C_{ms})_j - (C_{mt,1})_j
$$

**通俗解释：** 上式为 **Scheme 1（垂直投影残差）**。其中 $(C_{ls})_j, (C_{ms})_j$ 是当前迭代步基准减弯状态下的三维势流剖面升力与俯仰力矩系数，$(C_{lt,1})_j, (C_{mt,1})_j$ 则是直接按当前有效迎角 $(\alpha_s)_j$ 沿图 3a 竖直线 $\alpha = \alpha_s$ 在二维翼型曲线上查得的目标值。该方法隐含假定修正 $\delta_1$ 时剖面有效迎角保持不变，忽略了三维流场中“减弯降升 $\rightarrow$ 诱导下洗减弱 $\rightarrow$ 有效迎角增大”的反馈机制，因而显著高估真实残差（图 3a 中 $|\Delta C_{l,1}| \gg |\Delta C_{l,2}|$），在失速后负斜率段极易诱发剧烈超调、锯齿振荡与发散。

$$
(\Delta C_{l,2})_j = (C_{ls})_j - (C_{lt,2})_j, \qquad (\Delta C_{m,2})_j = (C_{ms})_j - (C_{mt,2})_j
$$

**通俗解释：** 上式为 **Scheme 2（倾斜轨迹线求交残差）**。该方法复用构造雅可比矩阵时对 $\delta_1$ 施加微扰 $p$ 所得的扰动点 $[\alpha_p, C_{lp}]$，连接 $[\alpha_s, C_{ls}]$ 与 $[\alpha_p, C_{lp}]$ 形成右下倾斜（负斜率）的**轨迹线（trajectory line）**，并取该轨迹线与二维翼型 $C_l\text{-}\alpha$ 曲线的交点作为目标值 $[(\alpha_{t,2})_j, (C_{lt,2})_j]$，再于 $(\alpha_{t,2})_j$ 处查取目标力矩 $(C_{mt,2})_j$。由于几乎不增加额外 VLM 计算量即纳入了三维诱导下洗反馈，残差 $|\Delta C_{l,2}|$ 更贴近物理真实距离，收敛鲁棒性显著提升。（注：原论文第 663 页右栏步骤 7 末尾正文将力矩残差印刷为 $(\Delta C_{m,2})_j = (C_{ms})_j - (C_{mt,1})_j$，结合前一句已明确定义 $(C_{mt,2})_j$ 为 $(\alpha_{t,2})_j$ 处的目标俯仰力矩，此处原印刷下标 `1` 疑似排版笔误，应对应 $(C_{mt,2})_j$，特此保留说明待核。）

完整迭代流程共 11 步（涵盖 Scheme 1 与 Scheme 2 的对比实现）：

1. **初始化**：为所有升力面的每个剖面 $j$ 设定初始减弯变量 $(\delta_{1s})_j, (\delta_{2s})_j$。
2. **基准 VLM 求解**：在 VLM3D 中按 $(\delta_{1s}, \delta_{2s})$ 旋转各涡格单位法向量并求解，得到各剖面基准系数 $(C_{ls})_j, (C_{ms})_j$。
3. **基准有效迎角计算**：将 $(C_l)_{\mathrm{sec}} = (C_{ls})_j$ 代入式 (12)，算出各剖面起始有效迎角 $(\alpha_s)_j$。
4. **Scheme 1 残差计算**：在二维翼型 $C_l\text{-}\alpha$ 与 $C_m\text{-}\alpha$ 曲线上直接查取 $(\alpha_s)_j$ 对应的 $(C_{lt,1})_j$ 与 $(C_{mt,1})_j$，按上式算出 Scheme 1 残差 $(\Delta C_{l,1})_j$ 与 $(\Delta C_{m,1})_j$。
5. **扰动 $\delta_1$**：对第 $j$ 剖面的 $\delta_1$ 施加微小扰动 $p$（其余剖面保持基准值）。
6. **扰动 VLM 求解与雅可比列组装**：调用 VLM3D 计算扰动后的全机气动力 $(C_{lp})_i, (C_{mp})_i$，按式 (8)–(9) 计算子矩阵 $J_{l1}$ 与 $J_{m1}$ 的第 $j$ 列。
7. **Scheme 2 残差计算**：将扰动后的 $(C_{lp})_j$ 及扰动减弯量代入式 (12) 算出 $(\alpha_p)_j$；在 $C_l\text{-}\alpha$ 平面连接 $[\alpha_s, C_{ls}]$ 与 $[\alpha_p, C_{lp}]$ 构成轨迹线并与二维翼型升力曲线求交，得到目标点 $[(\alpha_{t,2})_j, (C_{lt,2})_j]$ 及对应 $(C_{mt,2})_j$，按上式算出 Scheme 2 残差 $(\Delta C_{l,2})_j$ 与 $(\Delta C_{m,2})_j$。
8. **重置 $\delta_1$**：将第 $j$ 剖面 $\delta_1$ 恢复为 $(\delta_{1s})_j$。
9. **遍历全部剖面**：对所有 $j = 1, \dots, N$ 循环执行步骤 5–8，完成 $J_{l1}, J_{m1}$ 及全部 Scheme 2 残差计算。
10. **扰动 $\delta_2$ 组装剩余雅可比**：重复步骤 5–9 但改为扰动 $\delta_2$，计算 $J_{l2}$ 与 $J_{m2}$（跳过步骤 7，因残差已算完）。
11. **阻尼牛顿更新与收敛判定**：求解式 (6) 得到 $\delta\boldsymbol{x}$，乘以用户设定的阻尼（欠松弛）因子 $D$ 后更新基准减弯量 $\boldsymbol{x} \leftarrow \boldsymbol{x} + D\,\delta\boldsymbol{x}$，返回步骤 2，直至全部残差满足收敛容差。**本文全部算例均统一采用阻尼因子 $D = 0.1$ 与收敛容差 $0.001$。**

> **单变量退化形式（无 $C_m$ 数据或 LLT/Weissinger 场景）**：当二维翼型实验/计算数据缺少 $C_m$ 曲线，或所耦合的低阶气动求解器本身无法计算剖面俯仰力矩（如 LLT 或 Weissinger 法）时，令 $\delta_2 \equiv 0$，模型自然退化为仅含 $\delta_1$ 的单变量减弯方法。此时概念上近似于 $\alpha$-修正法，但 **Scheme 2 的倾斜轨迹线残差求交机制仍然完全适用**，构成与既有 $\alpha$-修正法的本质区别。

### 3.3 倾斜轨迹线的多交点现象与 `lpoststall` 分支选择逻辑

倾斜轨迹线带来了一项极为深刻的理论发现（图 3b）：由于轨迹线与失速后翼型 $C_l\text{-}\alpha$ 下降段同具负斜率，轨迹线与翼型升力曲线存在三种相交拓扑：

1. **单交点失速前（直线 `L1`，交点 `A`）**：无歧义，剖面处于失速前附着状态；
2. **三交点多解区（直线 `L2`，交点 `1`、`2`、`3`）**：一条轨迹线同时穿过失速前分支（点 `1`）、负斜率下降段（点 `2`）与失速后分支（点 `3`）；
3. **单交点失速后（直线 `L3`，交点 `B`）**：无歧义，剖面处于深度失速后状态。

此前包括 Scheme 1 在内的所有迭代法只能通过更换不同初值、事后观察得到不同收敛解来间接推测失速后多解的存在；而 **Scheme 2 在迭代计算残差的当下直接从几何上暴露了多解的物理来源**。

为在多交点（如 `L2`）处自动择优并抑制非物理锯齿解，作者在代码中引入了面向每个剖面的逻辑状态开关 `lpoststall`（取值 `unstalled` 或 `stalled`），并制定了四条状态机规则：

1. **单交点定标**：每步迭代首先扫描所有升力面的单交点剖面，根据交点迎角小于或大于 $C_{l\max}$ 对应迎角，分别将 `lpoststall` 明确标记为 `unstalled`（如点 `A`）或 `stalled`（如点 `B`）；
2. **多交点选支**：对存在多交点的剖面（如 `L2`），若其当前 `lpoststall` 为 `unstalled` 则选择点 `1`，若为 `stalled` 则选择点 `3`（跳过不稳定的中间交点 `2`）；
3. **展向夹心层消除逻辑**：扫描各翼面所有剖面，寻找“连续若干个均具有多交点且均被标记为 `unstalled` 的剖面段”；若该连续段**左右两侧均被标记为 `stalled` 的剖面夹持**，则强制将该段全部切换为 `stalled`。该逻辑极大清除了“两个失速区之间夹着未失速多交点孤岛”的锯齿振荡；
4. **跨迭代与跨迎角状态记忆**：各剖面的 `lpoststall` 标记不仅在同迎角迭代步间延续，也在连续变迎角扫描时从上一迎角延续至下一迎角——一旦某剖面进入 `stalled` 状态，便保持失速标记，直至其轨迹线退回到失速前单交点构型 `L1` 才切回 `unstalled`。

## 4. 实验设置与定量验证结果

本文所有算例均基于 **VLM3D**（阻尼因子 $D = 0.1$，残差收敛容差 $0.001$）开展，涵盖三组递进测试案例：

| 算例编号 | 构型与几何参数 | 输入二维剖面数据 | 初值与扫描设置 | 核心考察目标 |
| :--- | :--- | :--- | :--- | :--- |
| **算例 1（实验验证）** | 无后掠矩形翼，$AR = 12, 9, 6$ | NACA 4415 风洞实测 $C_l\text{-}\alpha$（Ostowari & Naik, 1984，$\mathrm{Re} = 0.5\times 10^6$，$C_{l\max}=1.39$） | $\alpha \in [-5^\circ, 60^\circ]$；常规扫描取前迎角收敛解热启动（首个 $\alpha$ 取 $\delta_1=-40^\circ, \delta_2=0^\circ$）；初值敏感性测试对比每迎角固定 $\delta_1=-40^\circ$ 与 $0^\circ$ | 对比 Scheme 1/2 精度与锯齿抑制；揭示初值依赖迟滞与极限环振荡；验证不同展弦比实验趋势 |
| **算例 2（失速形态）** | 无后掠机翼，$AR = 10$，梢根比 $\lambda = 1.0$（矩形翼）与 $\lambda = 0.3$（大梯形翼） | 理想化失速翼型曲线（仿 Sears, 1956 与 Levinsky, 1976；线性升至 $\alpha=15^\circ, C_{l\max}=1.5$ 后突降至 $\approx 1.2$） | 仅使用 Scheme 2；考察 $\alpha = 10^\circ, 17^\circ, 18^\circ, 24^\circ$ 展向 $C_l$ 演变 | 验证梢根比对翼根温和失速与翼尖急剧失速趋势的复现能力 |
| **算例 3（多升力面）** | 常规布局翼尾组合体：主翼 $AR=10$ 矩形翼 + 后置平尾（平尾安装角 $-5^\circ$，重心置于 $10\%$ 平均气动弦长静裕度处） | 主翼与平尾采用与算例 2 相同的理想化翼型 $C_l\text{-}\alpha$ 曲线 | Scheme 2；每个 $\alpha$ 均以全剖面 $\delta_1 = -25^\circ$ 启动；在 $\alpha = 13^\circ$ 实现配平（$C_{M,\mathrm{cg}} \approx 0$） | 演示多升力面相互诱导耦合，捕捉主翼失速诱发的平尾升力突变与全机低头力矩 |

### 4.1 算例 1：NACA 4415 矩形翼风洞对比、锯齿机理与迟滞多解

本算例采用 Ostowari & Naik（1984）在同一座风洞、相同雷诺数 $\mathrm{Re} = 0.5 \times 10^6$ 下测得的 NACA 4415 二维翼型及 $AR = 12, 9, 6$ 有限翼展等弦长矩形翼的升力数据，确保了输入与验证基准的高度同源性。

![[assets/mukherjee-2006-decambering/论文中图5_展弦比12矩形翼升力曲线实验验证.png]]

1. **Scheme 1 与 Scheme 2 整体精度与展向分布对比（$AR = 12$，图 5 及原文 Figs. 6–7）**：
   - **失速前（$\alpha \le 18^\circ$）**：两方案预测完全一致，与三维风洞实验高度吻合；$C_{L\max}$ 出现在 $\alpha \approx 18^\circ$，此时全翼仍处于未失速态（所有剖面 $C_l < C_{l\max} = 1.39$），内翼段临近失速。
   - **失速后（$\alpha > 18^\circ$）**：Scheme 1 在 $\alpha \in [20^\circ, 35^\circ]$ 区间明显高估升力（停留在 $C_L \approx 1.25$ 附近），收敛失败迎角多，且展向 $C_l$ 分布在 $\alpha = 21^\circ, 32^\circ, 36^\circ$ 均出现剧烈的全局**锯齿振荡**（未失速剖面与失速剖面交替夹杂，原文 Fig. 6）。相比之下，Scheme 2 在 $\alpha \in [18^\circ, 33^\circ]$ 显著更贴近三维实验的失速跌落轨迹（内翼自 $18^\circ\text{–}21^\circ$ 起失速，随迎角增至 $32^\circ$ 失速区向翼尖扩展，全机 $C_L$ 跌至谷底约 $0.96$），且在绝大多数迎角下获得了光滑无锯齿的展向升力分布（原文 Fig. 7）。
   - **深度失速段偏差（$\alpha > 33^\circ$）**：由于二维 NACA 4415 曲线在 $32^\circ\text{–}44^\circ$ 区间存在二次升力回升（升至约 $1.2$），Scheme 2 预测的三维机翼 $C_L$ 也随之回升并在 $\alpha > 44^\circ$ 稳定在约 $1.2$；而真实三维风洞实验在 $35^\circ\text{–}60^\circ$ 仅微弱平台后单调降至约 $0.75$，直观暴露了准二维模型在深度三维大分离区的物理上限。

2. **残余数值病态诊断：局部锯齿与周期极限环（原文 Figs. 8–9）**：
   - **局部锯齿残留（$\alpha = 21^\circ$）**：尽管 Scheme 2 消除了大多数锯齿，在 $\alpha = 21^\circ$ 的内翼失速区（$y/(b/2) \lesssim 0.35$）仍观察到已完全收敛至 $0.001$ 容差的局部锯齿解。作者通过将锯齿波峰（`*`）与波谷（`o`）映射回二维 $C_l\text{-}\alpha$ 曲线发现（原文 Fig. 8b）：波峰剖面收敛在失速前分支、波谷剖面收敛在失速后分支，而**波峰剖面的倾斜轨迹线仅与翼型曲线存在唯一单交点**，因此专为多交点设计的“展向夹心层切换逻辑”无法触发，从而遗留该局部锯齿。
   - **无阻尼周期振荡不收敛（$\alpha = 27^\circ$）**：在 $-5^\circ$ 至 $60^\circ$ 扫描序列中，极少数迎角未能达到 $0.001$ 容差。以 $\alpha = 27^\circ$ 为例（原文 Fig. 9），全机 $C_L$ 在 $1.13$ 附近陷入振幅约为 $0.001$ 的无阻尼等幅周期振荡，持续 $1000$ 步仍无法收敛到定点。

3. **初值依赖性与失速迟滞复现（原文 Fig. 10）**：
   - 在每个迎角均不继承上一迎角解，而是分别以全翼 $\delta_1 = -40^\circ$（第 1 步即处于完全未失速态，`lpoststall` 置为 `unstalled`）与 $\delta_1 = 0^\circ$（第 1 步即处于大迎角失速态，`lpoststall` 置为 `stalled`）启动 Scheme 2 迭代。
   - 在 $\alpha \in [14^\circ, 30^\circ]$ 区间，两种初值稳定收敛到两条截然不同的 $C_L\text{-}\alpha$ 分支，精确重现了风洞增迎角/减迎角扫描中常见的**升力迟滞环（lift hysteresis）**；例如在 $\alpha = 18^\circ$，前者给出光滑未失速展向载荷，后者给出较低的失速振荡载荷。

4. **展弦比影响趋势验证（$AR = 12, 9, 6$，原文 Fig. 11）**：
   - VLM3D（Scheme 2）准确捕捉了展弦比由 $12$ 降至 $6$ 时的关键实验规律：失速前升力线斜率降低、失速起始迎角推迟、最大升力系数略微下降；但在 $\alpha > 35^\circ$ 深度失速区，实测三维效应使低展弦比机翼升力跌幅更显著，而准二维 VLM3D 三条曲线均向二维曲线靠拢。

### 4.2 算例 2：梢根比对机翼失速展向演变规律的影响

采用与 Sears（1956）及 Levinsky（1976）相似的陡降型理想化二维翼型曲线（$\alpha = 15^\circ$ 处 $C_{l\max} = 1.5$，随后急跌至约 $1.2$），对 $AR = 10$ 的矩形翼（梢根比 $\lambda = 1.0$）与大梯形翼（$\lambda = 0.3$）开展 Scheme 2 计算（原文 Figs. 12–14）：

- **$\alpha = 10^\circ$（失速前）**：矩形翼内侧剖面 $C_l$ 高于梯形翼，梯形翼载荷峰值向外翼偏移；
- **$\alpha = 17^\circ$**：矩形翼率先在翼根发生局部失速，但其余展向绝大部分区域仍远离失速边界；而大梯形翼在 $\alpha = 17^\circ$ 时尚未失速，但其外翼大范围剖面已紧贴 $C_{l\max} = 1.5$；
- **$\alpha = 18^\circ$**：梯形翼爆发大范围**翼尖失速（tip stall）**，失速区迅速向翼尖蔓延，导致全机 $C_L$ 出现陡峭跌落；而矩形翼在 $17^\circ$ 到 $18^\circ$ 间失速展向范围几乎不变，展现出经典的**翼根温和失速（gentle root stall）**特性。该结果与长期风洞及试飞工程经验完全一致。

### 4.3 算例 3：翼尾组合体失速后气动耦合与纵向低头力矩机制

为验证多升力面构型的三维气动干扰预测能力，作者构建了常规布局翼尾组合体（原文 Fig. 15）：主翼为 $AR = 10$ 等弦长直翼，配置后置水平尾翼（平尾半展长约为 $0.25\,b/2$），主翼与平尾共用算例 2 的理想化翼型数据。重心（Center of Gravity, c.g.）按主翼平均气动弦长（Mean Aerodynamic Chord, MAC）的 $10\%$ 静裕度布置，平尾安装角取 $-5^\circ$ 使全机在 $\alpha = 13^\circ$ 附近实现纵向配平（$C_{M,\mathrm{cg}} \approx 0$）。每个迎角均从 $\delta_1 = -25^\circ$ 启动 Scheme 2 迭代。

![[assets/mukherjee-2006-decambering/论文中图16_翼尾组合体全机与翼面升力曲线.png]]

图 16（及原文 Figs. 17–18）揭示了多升力面耦合下极具工程价值的失速后稳定操纵物理现象：

1. **平尾升力在主翼失速瞬间的突变跃升**：主翼在刚超过 $\alpha = 17^\circ$ 时自翼根开始失速，而平尾在 $8^\circ\text{–}25^\circ$ 全迎角范围内始终保持未失速。然而就在主翼失速起始点 $\alpha = 17^\circ$，以平尾面积无量纲化的平尾升力系数 $C_{L,t}$ 出现了明显的拐点上跳（图 16 底部曲线在 $17^\circ \to 18^\circ$ 斜率剧增）；
2. **全机稳定低头力矩突增**：受此驱动，全机绕重心的俯仰力矩系数 $C_{M,\mathrm{cg}}$ 在 $\alpha = 17^\circ$ 处发生剧烈折转，低头力矩（负 $C_{M,\mathrm{cg}}$）显著加深（由 $\alpha = 17^\circ$ 处的约 $-0.04$ 迅速跌至 $\alpha = 25^\circ$ 处的约 $-0.38$，原文 Fig. 18）；
3. **三维尾涡诱导物理解释**：展向载荷分布（原文 Fig. 17）表明主翼在 $\alpha = 17^\circ\text{–}18^\circ$ 于翼根区（$|y/(b/2)| \lesssim 0.25$）失速。内翼升力剧减一方面直接**削弱了主翼作用在平尾处的下洗（downwash）**，另一方面在失速区外边界（$y/(b/2) \approx \pm 0.25$）拖出一对强**自由尾涡（trailing vortices）**，恰在位于其内侧的水平尾翼处诱导出显著**上洗（upwash）**。双重机制叠加导致平尾局部有效迎角骤增、$C_{L,t}$ 突升并产生强烈的恢复性低头力矩。

## 5. 关键贡献

1. **构建兼顾升力与俯仰力矩的双参数三维减弯 VLM 框架**：利用薄翼理论与后缘折转近似将二维黏性 $(\Delta C_l, \Delta C_m)$ 映射为 $(\delta_1, \delta_2)$，并通过旋转涡格面元单位法向量与 $2N$ 维全耦合牛顿迭代无缝嵌入三维涡格法，打破了传统迭代 $\Gamma$ 法局限于单一升力线的限制，同时支持多升力面跨翼耦合分析。
2. **提出基于倾斜轨迹线求交的牛顿残差方案（Scheme 2）**：复用雅可比有限差分扰动步，构造计入三维诱导下洗反馈的剖面工作点移动轨迹线并与二维非线性升力曲线求交，大幅改善了失速后牛顿迭代的收敛鲁棒性，并显著消除了早期垂直投影方案（Scheme 1）严重的全局展向锯齿伪解。
3. **在迭代残差层面首次直接揭示失速后多解机制**：将过往只能靠更换初值“事后发现”的失速后非唯一解问题，转化为轨迹线与失速后翼型曲线多交点（`L2` 三交点）的直观几何机制，并据此设计了融合 `lpoststall` 状态记忆与展向夹心层翻转的分支选择策略，成功复现失速迟滞现象。
4. **验证多升力面失速后纵向稳定性分析潜力**：通过矩形翼实验对比、梢根比失速形态对比及常规翼尾组合体算例，证实该快速低阶模型能够捕捉翼根失速脱涡诱导平尾上洗、进而引发稳定低头力矩突变等关键三维气动耦合机理。

## 6. 局限与适用边界

1. **强三维失速后流动的准二维本质局限**：模型仍以二维剖面极曲线作为输入，忽略了大迎角分离后真实机翼表面强烈的展向流动（spanwise flow）、三维涡系卷起与翼尖卸荷效应；这直接导致在 $\alpha > 35^\circ$ 深度失速区，预测升力随二维曲线回升而明显偏高于风洞实测（尤其对低展弦比机翼 $AR=6$）。
2. **数值收敛与非物理锯齿仍未绝对根除**：作者在结论中明确指出，即便采用更鲁棒的 Scheme 2，该方法仍不保证对任意几何与翼型组合都能收敛到物理可实现解——在个别迎角下仍会出现（a）牛顿迭代陷入振幅约 $0.001$ 的无阻尼周期极限环（如 $\alpha = 27^\circ$），以及（b）因局部波峰剖面轨迹线退化为单交点而无法被多交点夹心层逻辑清除的残余锯齿振荡（如 $\alpha = 21^\circ$）。
3. **未计入自由尾迹变形与尾迹动压损失**：在翼尾组合体等多升力面算例中，VLM3D 采用固定未变形尾迹且假设下游平尾处于均匀来流动压下。作者明确指出，若要进一步提升失速后纵横向稳定操纵预测精度，还需引入**尾迹卷起变形（wake deformation）**与**主翼分离尾迹内的动压损失（dynamic-pressure loss in the wing wake）**模型。
4. **未覆盖后掠翼展向流动与非定常迟滞动力学**：本文算例全部为无后掠定常直翼（含矩形翼、梯形翼与直翼-平尾组合体），虽通过改变初值复现了静态多分支迟滞，但尚未建立真实俯仰角速率驱动的非定常动态失速（dynamic stall）模型，且对于强后掠翼横流修正与高升力多段翼型应用亦未展开验证。
5. **雅可比矩阵构造开销与公式细节**：每步牛顿迭代需通过 $2N$ 次显式有限差分扰动调用 VLM 求解器组装完整 $2N \times 2N$ 雅可比矩阵，当展向剖面总数 $N$ 较大时计算量随 $N$ 线性放大（求解线性方程组随 $N^3$ 放大）；此外原文式 (8)–(11) 在构造雅可比时省略了目标值随扰动的隐式导数项，且需要较小欠松弛因子（$D = 0.1$）维持迭代稳定。

## 7. 核心相关脉络

- **直接后续演进：从分段线性减弯到分离点铰链抛物减弯（[[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]）**：同一研究团队（Gopalarathnam 课题组）在 15 年后继承本文减弯 VLM 思想，将固定的分段线性二参数减弯（$x_2 = 0.8$）进一步物理化为**以各剖面实际分离点为铰链的抛物线减弯襟翼**，使其不仅能预测宏观升力与力矩，还能更精确地刻画不同展弦比、梢根比及小滚转率下平直翼表面的展向分离模式与剖面分离轮廓。
- **算法稳定性深化：非线性广义升力线的强耦合求解与人工耗散（[[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]]）**：针对本文及早期非线性升力线/减弯 VLM 在失速后区暴露出的多解性、极限环与展向锯齿振荡顽疾，Gallay & Laurendeau 系统比较了 $\Gamma$-法与 $\alpha$-法耦合机制，引入 Legendre 多项式强耦合以在失速前获得二次收敛，并提出在 $\alpha$-法框架下显式施加**人工耗散（artificial dissipation）**来抑制失速后锯齿振荡与稳定求解过程。
- **高升力工程拓展：三维 VLM 耦合 2.5D RANS 剖面数据（[[VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design|Parenteau, Sermeus & Laurendeau (2018)]]）**：延续本文将二维黏性数据注入三维 VLM 的准三维耦合范式，Parenteau 等进一步针对带前缘缝翼与后缘襟翼的复杂后掠高升力构型，将无限展长后掠翼（2.5D）RANS 剖面极曲线通过减弯/准线性耦合接入非线性 VLM，在保留秒级概念设计效率的同时把适用范围推广至现代运输机高升力增升装置优化。

## 8. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
| :--- | :--- | :--- |
| LLT | Lifting-Line Theory | 升力线理论，基于 Prandtl 单附着涡线与诱导下洗的经典大展弦比直翼气动理论 |
| VLM / VLM3D | Vortex-Lattice Method | 涡格法，将升力面离散为弦向与展向马蹄涡网格的势流数值方法；VLM3D 为本文自研三维涡格程序 |
| WINGS | Discrete-Vortex Weissinger Code | 本文团队同时实现减弯算法的离散涡 Weissinger 方法程序（文中算例结果均出自 VLM3D） |
| XFOIL | Subsonic Airfoil Development System | Drela 开发的黏性-无黏耦合亚声速二维翼型分析与设计程序，用于本文二维概念验证 |
| CFD / RANS | Computational Fluid Dynamics / Reynolds-Averaged Navier–Stokes | 计算流体力学 / 雷诺平均 Navier–Stokes 方程，高保真黏性流动数值模拟控制方程 |
| AIAA | American Institute of Aeronautics and Astronautics | 美国航空航天学会 |
| AR | Aspect Ratio | 展弦比，$b^2/S$，衡量机翼细长程度的无量纲几何参数 |
| MAC | Mean Aerodynamic Chord | 平均气动弦长，用于定义纵向静裕度与全机俯仰力矩参考弦长 |
| c.g. | Center of Gravity | 飞行器重心，算例 3 中全机俯仰力矩系数 $C_{M,\mathrm{cg}}$ 的参考力矩中心 |
| NACA | National Advisory Committee for Aeronautics | 美国国家航空咨询委员会（算例采用 NACA 0012 与 NACA 4415 翼型） |
| Decambering | Iterative Decambering | 迭代减弯法，以等效弦向弯度折减量 $(\delta_1, \delta_2)$ 在势流模型中模拟黏性边界层增厚与分离效应 |
| Trajectory Line | Inclined Trajectory Line | 倾斜轨迹线，本文 Scheme 2 中连接当前点 $[\alpha_s, C_{ls}]$ 与 $\delta_1$ 微扰点 $[\alpha_p, C_{lp}]$ 的直线，反映三维诱导反馈下的工作点演化方向 |
| `lpoststall` | Poststall Logical Switch | 本文代码中的剖面失速逻辑状态开关（`unstalled`/`stalled`），用于多交点分支选择、展向夹心层消除及跨迎角迟滞记忆 |
| Sawtooth Oscillations | Spanwise Sawtooth Oscillations | 展向锯齿振荡，失速后非线性升力面迭代中相邻剖面交替收敛至未失速/失速分支形成的非物理锯齿状 $C_l(y)$ 分布 |

## 关联

- [[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]（**直接继承**：同课题组对本文双参数分段线性减弯 VLM 的直接升级，以基于实际分离位置的抛物减弯替代固定 $x_2=0.8$ 线性折转，拓展至平直翼三维分离形态与小滚转率失速预测）
- [[Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre and Poststall Flows|Gallay & Laurendeau (2015)]]（**方法比较与机理深化**：同样直面失速后多解与展向锯齿振荡问题，对比 $\Gamma$-法与 $\alpha$-法耦合迭代，并以 Legendre 多项式强耦合与人工耗散为失速后数值稳定化提供与本文 `lpoststall` 状态机互补的求解思路）
- [[VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design|Parenteau, Sermeus & Laurendeau (2018)]]（**机制合流与工程拓展**：沿袭本文“三维 VLM + 低维黏性剖面数据耦合减弯”的准三维路线，将输入升级为计及后掠效应的 2.5D RANS 剖面极曲线，推动该方法走向多段翼高升力设计）
- [[NeuralFoil An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning|NeuralFoil (Sharpe & Hansman, 2025)]]（**互补模块**：本文依赖高质量二维黏性 $C_l(\alpha), C_m(\alpha)$ 剖面极曲线驱动三维失速后预测，而 NeuralFoil 提供了涵盖 $360^\circ$ 全迎角与失速后区间的 $C^\infty$ 光滑高速可微翼型代理模型，天然构成三维减弯耦合框架的剖面数据源）
- [[势流面元法与可微伴随]]
