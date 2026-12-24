---
title: "Three-Dimensional Integral Boundary Layer Formulation for General Configurations"
authors:
  - "Mark Drela"
year: 2013
venue: "21st AIAA Computational Fluid Dynamics Conference, AIAA 2013-2437"
doi: "10.2514/6.2013-2437"
url: "https://doi.org/10.2514/6.2013-2437"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Drela2013_3DIBL_GeneralConfigurations.pdf"
status: read
tags:
  - integral-boundary-layer
  - viscous-inviscid-interaction
  - potential-flow
  - panel-method
  - finite-element-method
  - transition-prediction
  - flow-separation
  - rotation-invariance
---

> [!abstract] 摘要译述
> 本文提出了一种面向通用三维气动构型的三维积分边界层公式（Three-Dimensional Integral Boundary Layer formulation, IBL3），旨在通过强耦合黏性/无黏求解方法实现三维黏性气动流动的快速分析。该公式包含四个主控制方程，能够表征流动分离以及交叉横流剖面（crossover profiles）；同时引入另外两个方程来建模雷诺剪应力输运，从而捕捉湍流滞后效应。在层流区域，这两个剪应力输运方程自动退化为描述不稳定波包络增长的形式，使转捩预测成为整体方程体系的内生组成部分。全部六个方程均具备严格的面内旋转不变性（rotation-invariant form），因此可在任意表面网格上通过基于每个残差模板局部笛卡尔基的有限元法（Finite Element Method, FEM）进行离散求解。这一设计彻底消除了传统三维边界层方法对表面曲线坐标系的依赖，从而规避了曲面光滑性限制。文中完整阐述了积分方程推导、有限元求解格式、多组验证算例（用以检验方法的正确性与精度），以及将 IBL3 与多种无黏流求解器进行强耦合的方法论。

# 一句话定位

**本文建立了严格面内旋转不变的六方程三维积分边界层框架（IBL3），通过局部笛卡尔基表面有限元、四参数交叉/逆流剖面族、统一的层流包络 $e^N$ 转捩/湍流剪应力滞后方程，以及与势流面元法或全势流有限元的强双向耦合，在无需表面曲线坐标与人工追踪附着线/分离线/转捩线的前提下，实现了任意三维构型上带闭合分离与自然转捩的快速黏性气动分析。**

## 1. 问题与动机

在二维气动分析领域，将外区势流与内区积分边界层联立的**分区黏性-无黏强耦合方法（Strongly-Coupled Viscous/Inviscid Zonal Method）**已取得巨大成功。以二维跨声速/低雷诺数翼型程序 MSES（Drela & Giles, 1987）与 XFOIL（Drela, 1989）为例，它们通过全局牛顿法（global Newton method）同步求解黏性与无黏方程，在数秒内即可完成包含失速在内的 20–30 个迎角的整条黏性翼型极曲线计算，使大范围气动优化成为可能。

然而，将这种“高鲁棒、极快速、可越过有限分离”的强耦合范式推广至**通用三维飞行器构型**时，既有方法面临四重根本瓶颈：

1. **大规模线性系统与准二维近似的局限**：三维强耦合牛顿系统规模庞大，无法沿用二维中的直接求解器，必须转向带不完全 LU 分解（Incomplete LU factorization, ILU）预处理的广义最小残差法（Generalized Minimal Residual method, GMRES）等迭代求解器。作为过渡方案，如三维全势流程序 TRANAIR（Bieterman 等, 1994）将二维积分边界层扩展至包含后掠与横向发散效应的准二维形式，但该方法仅适用于大展弦比后掠/削尖机翼或近轴对称机身，在翼根、翼尖、大迎角机身/短舱以及翼身/尾身交接处等**强三维区域**完全失效。
2. **三维有限差分边界层自由度过高**：传统三维有限差分边界层求解器（如 Bradshaw & Ferriss, 1970；McLean & Randall, 1979）在单向耦合（给定外流速度）下效率尚可，但每个表面网格点需超过 100 个法向未知量；一旦与外区无黏流组成双向强耦合牛顿系统，其计算开销将变得难以承受。
3. **传统三维积分边界层（Integral Boundary Layer, IBL）对表面曲线坐标系的强依赖**：早期三维 IBL 方法（Myring, 1970；Bradshaw, 1971；Smith, 1972；Ashill & Smith, 1985；Swafford & Whitfield, 1985）均建立在贴体曲线坐标系上。一旦物面出现斜率间断，曲面曲率与度量张量将产生奇异性；若为覆盖复杂通用几何而采用非正交曲线坐标，变换后的方程将极其冗长复杂，且通常需要预先定位驻点（stagnation point）或附着线（attachment line）才能启动空间推进（space marching）。
4. **既有局部笛卡尔有限元三维 IBL 的两大核心缺陷**：前期工作 Mughal（1993, 1998）与 Nishida（1995）率先提出了在局部笛卡尔基下用有限元离散三维 IBL 的思路，摆脱了曲线坐标与驻点追踪，但仍遗留两大未解难题：
   - **交叉横流剖面与旋转不变性冲突**：Nishida 的三方程体系仅含 2 个流向模态和 1 个横流模态，无法表达三维边界层中普遍存在的**交叉横流剖面（crossover profile，即横向速度沿法向变号呈 S 形）**；Stock（1977）的动量矩方程与 Mughal（1998）的动能分段拆分虽通过增补第四个方程缓解了该问题，但均为启发式构造，**破坏了方程组在物面切平面内的旋转不变性**，导致数值解依赖于人为选取的局部切向坐标轴朝向。
   - **缺乏强耦合三维转捩预测**：既有三维 IBL 多采用人工指定转捩线，或沿条带/流线松耦合二维经验公式或 $e^N$ 方法。在低雷诺数（Reynolds number, $Re$）流动中，一旦转捩由层流分离泡触发，松耦合转捩策略极易发散或失效。

为此，本文提出 **IBL3** 体系：构造严格面内旋转不变的六方程三维缺陷积分方程组，把交叉横流表征、三维雷诺剪应力滞后、层流-湍流无缝转捩以及强双向黏性-无黏干扰统一纳入局部笛卡尔基有限元框架。

## 2. 旋转不变的三维缺陷积分控制方程（IBL3 理论框架）

### 2.1 等效无黏流（EIF）与缺陷控制体分解

本文沿用 Le Balleur（1981）的**缺陷公式（Defect Formulation）**，引入**等效无黏流（Equivalent Inviscid Flow, EIF）**——一个向下延拓至壁面处的虚构无旋流场（下标 $\mathrm{i}$ 表示），它在剪切层外与真实黏性流场完全重合，而在剪切层内与真实流场存在“缺陷”（速度、动量与动能亏缺）。对于全域控制体（Control Volume, CV）内任意场量 $f(\mathbf{r})$ 或散度通量 $f = \nabla\cdot\mathbf{f}$ 的积分，可精确拆分为全域 EIF 积分与仅限于紧致黏性区**缺陷控制体（Defect Control Volume, DCV）**上的缺陷积分：

$$
\begin{aligned}
\iiint_{\mathrm{CV}} f\,\mathrm{d}\mathcal{V} &= \iiint_{\mathrm{CV}} f_{\mathrm{i}}\,\mathrm{d}\mathcal{V} - \iiint_{\mathrm{DCV}} (f_{\mathrm{i}} - f)\,\mathrm{d}\mathcal{V} \\
\iint_{\mathrm{CV}} \mathbf{f}\cdot\hat{\mathbf{n}}\,\mathrm{d}A &= \iint_{\mathrm{CV}} \mathbf{f}_{\mathrm{i}}\cdot\hat{\mathbf{n}}\,\mathrm{d}A - \iint_{\mathrm{DCV}} (\mathbf{f}_{\mathrm{i}} - \mathbf{f})\cdot\hat{\mathbf{n}}\,\mathrm{d}A
\end{aligned}
$$

**通俗解释：** 上式把整个流场的守恒方程或气动性能积分（如阻力、耗散）一分为二：第一项是覆盖全空间的势流（EIF）贡献 $f_{\mathrm{i}}$，可用低成本无黏求解器计算；第二项是缺陷量 $f_{\mathrm{i}} - f$ 的贡献，由于剪切层外 $f_{\mathrm{i}} \equiv f$，该项仅需在紧贴物面与尾迹的极薄缺陷控制体（DCV）上积分。需要强调的是，这一分区分解本身是精确的，并不依赖薄剪切层近似；薄层近似仅在后续简化黏性缺陷求解时才引入。

进一步将 DCV 沿壁面法向切分为无数个跨越剪切层厚度（从壁面 $y_{\mathrm{w}}(x,z)$ 至外缘 $y_e(x,z)$）的**微分缺陷控制体（Differential Defect Control Volume, DDCV）**。计算中所有向量统一存储在全局笛卡尔基 $XYZ$ 中，但每个节点残差都在该残差模板共享的一个**局部笛卡尔基** $xyz$（单位基向量 $\hat{\mathbf{x}}, \hat{\mathbf{y}}, \hat{\mathbf{z}}$，其中 $\hat{\mathbf{y}}$ 近似沿壁面法向）下构造：

$$
\begin{aligned}
x &= (\mathbf{r} - \mathbf{r}_o)\cdot\hat{\mathbf{x}}, \quad y = (\mathbf{r} - \mathbf{r}_o)\cdot\hat{\mathbf{y}}, \quad z = (\mathbf{r} - \mathbf{r}_o)\cdot\hat{\mathbf{z}} \\
u &= \mathbf{q}\cdot\hat{\mathbf{x}}, \qquad\quad\; v = \mathbf{q}\cdot\hat{\mathbf{y}}, \qquad\quad\; w = \mathbf{q}\cdot\hat{\mathbf{z}}
\end{aligned}
$$

**通俗解释：** 这里 $\mathbf{r}$ 是空间位置向量，$\mathbf{r}_o$ 是选定的局部原点（如节点或单元质心），$\mathbf{q}$ 是三维速度向量。通过在单个残差模板内将周围所有节点的位置和速度投影到同一个局部平面笛卡尔坐标系 $(x,y,z)$ 中，方程无需任何全局表面曲线坐标度量项，从而天然兼容任意曲面网格与几何折角。

定义切平面内流动角 $\psi \equiv \arctan(w/u)$，在忽略垂向速度二阶小量时其微分满足旋转不变的向量叉积恒等式：

$$
-\mathbf{q}\times\mathrm{d}\mathbf{q}\cdot\hat{\mathbf{y}} = u\,\mathrm{d}w - w\,\mathrm{d}u = (u^2 + w^2)\,\mathrm{d}\psi \simeq q^2\,\mathrm{d}\psi
$$

**通俗解释：** 虽然流向角 $\psi$ 的绝对数值取决于切向基轴 $(\hat{\mathbf{x}}, \hat{\mathbf{z}})$ 绕法轴 $\hat{\mathbf{y}}$ 的取向（旋转坐标系会使 $\psi$ 整体平移一个常数），但流向角的微分 $\mathrm{d}\psi$ 与叉积 $-\mathbf{q}\times\mathrm{d}\mathbf{q}\cdot\hat{\mathbf{y}}$ 严格独立于坐标系朝向。这一恒等式是下文构造第四个旋转不变“横向曲率方程”的数学钥匙。

将缺陷散度在 DDCV 上做体积积分，并记切平面梯度为 $\widetilde{\nabla}(\cdot) = \frac{\partial(\cdot)}{\partial x}\hat{\mathbf{x}} + \frac{\partial(\cdot)}{\partial z}\hat{\mathbf{z}}$、切平面通量为 $\tilde{\mathbf{f}} = f_x\hat{\mathbf{x}} + f_z\hat{\mathbf{z}}$，因剪切层外缘缺陷恒为零，外缘通量自然消去，得到核心降维恒等式：

$$
\iiint_{\mathrm{DDCV}} \nabla\cdot(\mathbf{f}_{\mathrm{i}} - \mathbf{f})\,\mathrm{d}\mathcal{V} = \iint \widetilde{\nabla}\cdot\left[\int_{y_{\mathrm{w}}}^{y_e} (\tilde{\mathbf{f}}_{\mathrm{i}} - \tilde{\mathbf{f}})\,\mathrm{d}y\right]\mathrm{d}x\,\mathrm{d}z - \iint (\mathbf{f}_{\mathrm{i}} - \mathbf{f})_{\mathrm{w}}\cdot\hat{\mathbf{n}}_{\mathrm{w}}\,\mathrm{d}A_{\mathrm{w}} = 0
$$

**通俗解释：** 该式把三维控制体散度积分精确转化为两项二维壁面积分：第一项是缺陷通量沿法向积分后的切平面散度，第二项是壁面处的缺陷法向通量（$\hat{\mathbf{n}}_{\mathrm{w}}$ 为壁面法向单位向量）。正是通过这一恒等式，三维边界层偏微分方程（Partial Differential Equation, PDE）被压缩为仅定义在二维物面网格上的面内积分方程。

### 2.2 薄剪切层近似与基本守恒方程构造

利用 EIF 无旋条件 $\nabla\times\mathbf{q}_{\mathrm{i}} = \mathbf{0}$ 与无黏动量方程，可得 EIF 压力梯度关系 $\nabla p_{\mathrm{i}} = -\rho_{\mathrm{i}}\frac{\partial\mathbf{q}_{\mathrm{i}}}{\partial t} - \frac{1}{2}\rho_{\mathrm{i}}\nabla|\mathbf{q}_{\mathrm{i}}|^2$。在标准薄剪切层近似 $\mathcal{O}\{v/q_{\mathrm{i}},\,\kappa(y_e - y_{\mathrm{w}})\} \ll 1$（其中 $\kappa$ 为壁面曲率，忽略高阶曲率引起的线性法向变化）下，EIF 物理量沿层厚近似常值 $()_{\mathrm{i}} \simeq ()_e \simeq ()_{\mathrm{iw}}$，压力沿法向近似常值 $\nabla p \simeq \nabla p_{\mathrm{i}} \simeq \widetilde{\nabla}p_{\mathrm{i}}$，黏性应力张量 $\overline{\overline{\boldsymbol{\tau}}}$ 仅保留占主导的切平面剪应力分量 $\tau_x \equiv \tau_{xy}$ 与 $\tau_z \equiv \tau_{zy}$，即 $\nabla\cdot\overline{\overline{\boldsymbol{\tau}}} \simeq \frac{\partial\boldsymbol{\tau}}{\partial y} = \frac{\partial\tau_x}{\partial y}\hat{\mathbf{x}} + \frac{\partial\tau_z}{\partial y}\hat{\mathbf{z}}$。

从连续性方程 $\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\mathbf{q}) = 0$ 与动量方程 $\rho\frac{\partial\mathbf{q}}{\partial t} + \rho\mathbf{q}\cdot\nabla\mathbf{q} + \nabla p - \nabla\cdot\overline{\overline{\boldsymbol{\tau}}} = \mathbf{0}$ 出发，本文组合构造出四组原始散度型方程：
- **动量守恒**：$[\text{动量}] + \mathbf{q}[\text{质量}]$ 投影到 $(\hat{\mathbf{x}}, \hat{\mathbf{y}}, \hat{\mathbf{z}})$；
- **动能守恒**：$2\mathbf{q}\cdot[\text{动量}] + q^2[\text{质量}]$，得 $\frac{\partial(\rho q^2)}{\partial t} + \nabla\cdot(\rho\mathbf{q}q^2) + 2\mathbf{q}\cdot\nabla p - 2\mathbf{q}\cdot(\nabla\cdot\overline{\overline{\boldsymbol{\tau}}}) = 0$；
- **横向曲率守恒（Lateral-Curvature Equation，本文关键创新）**：由 $-\mathbf{q}\times[\text{动量}]\cdot\hat{\mathbf{y}} + \psi[\text{动能}]$ 组合而成：

$$
\frac{\partial(\rho q^2 \psi)}{\partial t} + \nabla\cdot(\rho\mathbf{q}q^2\psi) - \mathbf{q}\times\nabla p\cdot\hat{\mathbf{y}} + \mathbf{q}\times(\nabla\cdot\overline{\overline{\boldsymbol{\tau}}})\cdot\hat{\mathbf{y}} + 2\psi\mathbf{q}\cdot\nabla p - 2\psi\mathbf{q}\cdot(\nabla\cdot\overline{\overline{\boldsymbol{\tau}}}) = 0
$$

**通俗解释：** 相比仅有流向动能的三方程模型，该式描述了由横向压力梯度（$-\mathbf{q}\times\nabla p\cdot\hat{\mathbf{y}}$）与剪切力矩驱动的**流体微团切平面偏转角动量（以 $\rho q^2\psi$ 加权）的输运规律**。它天然提供了第四个独立的标量控制方程，用来求解表征三维交叉横流剖面的扭转自由度 $\Psi$，而无需引入破坏旋转不变性的人为切分。

### 2.3 积分缺陷定义与六大旋转不变积分控制方程

将上述方程写成 EIF 减真实流的缺陷形式并沿法向 $y \in [y_{\mathrm{w}}, y_e]$ 积分，引入如下十个基本**积分缺陷量**与三个**黏性耗散/做功积分**：

$$
\begin{aligned}
m &= \int (\rho_{\mathrm{i}} - \rho)\,\mathrm{d}y, &
e &= \int (\rho_{\mathrm{i}}q_{\mathrm{i}}^2 - \rho q^2)\,\mathrm{d}y, &
k^\circ &\equiv \int (\psi_{\mathrm{i}} - \psi)\rho q^2\,\mathrm{d}y \\
\mathbf{M} &= \int (\rho_{\mathrm{i}}\tilde{\mathbf{q}}_{\mathrm{i}} - \rho\tilde{\mathbf{q}})\,\mathrm{d}y, &
\overline{\overline{\mathbf{J}}} &= \int (\rho_{\mathrm{i}}\tilde{\mathbf{q}}_{\mathrm{i}}\mathbf{q}_{\mathrm{i}}^T - \rho\tilde{\mathbf{q}}\mathbf{q}^T)\,\mathrm{d}y, &
\mathbf{E} &= \int (\rho_{\mathrm{i}}\tilde{\mathbf{q}}_{\mathrm{i}}q_{\mathrm{i}}^2 - \rho\tilde{\mathbf{q}}q^2)\,\mathrm{d}y \\
\mathbf{Q} &= \int (\tilde{\mathbf{q}}_{\mathrm{i}} - \tilde{\mathbf{q}})\,\mathrm{d}y, &
\mathbf{K}^\circ &\equiv \int (\psi_{\mathrm{i}} - \psi)q^2\rho\tilde{\mathbf{q}}\,\mathrm{d}y, &
\mathbf{Q}^\circ &\equiv \int (\psi_{\mathrm{i}} - \psi)\tilde{\mathbf{q}}\,\mathrm{d}y \\
\mathcal{D} &\simeq \int \boldsymbol{\tau}\cdot\frac{\partial\tilde{\mathbf{q}}}{\partial y}\,\mathrm{d}y, &
\mathcal{D}^\times &\simeq \int \boldsymbol{\tau}\times\frac{\partial\tilde{\mathbf{q}}}{\partial y}\cdot\hat{\mathbf{y}}\,\mathrm{d}y, &
\mathcal{D}^\circ &\simeq \int \boldsymbol{\tau}\cdot\frac{\partial[(\psi - \psi_{\mathrm{i}})\tilde{\mathbf{q}}]}{\partial y}\,\mathrm{d}y
\end{aligned}
$$

**通俗解释：** 第一组标量（$m, e, k^\circ$）分别是单位壁面积上的质量缺陷、动能缺陷与流动偏角加权的曲率缺陷（另可定义压力缺陷 $\Pi = \int (p_{\mathrm{i}} - p)\,\mathrm{d}y$，在薄层近似下略去）。第二与第三组向量/张量依次对应质量通量缺陷 $\mathbf{M}$、二阶动量通量缺陷张量 $\overline{\overline{\mathbf{J}}}$（其沿 $x,z$ 方向的分量向量记为 $\mathbf{J}^{\mathrm{x}}, \mathbf{J}^{\mathrm{z}}$）、动能通量缺陷 $\mathbf{E}$、体积通量缺陷 $\mathbf{Q}$，以及带角偏置 $(\psi_{\mathrm{i}}-\psi)$ 的曲率缺陷通量 $\mathbf{K}^\circ$ 与曲率体积通量 $\mathbf{Q}^\circ$。最后三个耗散积分分别衡量边界层内总黏性耗散 $\mathcal{D}$、剪应力与速度梯度夹角引发的各向异性剪切做功 $\mathcal{D}^\times$，以及横向偏转引起的侧向耗散做功 $\mathcal{D}^\circ$。

对固壁无滑移条件（$\mathbf{q}_{\mathrm{w}} = \mathbf{0}$）应用降维恒等式并消去壁面 EIF 动量/动能通量项，得到 IBL3 的完整控制方程组：

#### （1）积分质量方程（黏性-无黏耦合核心接口）

$$
\frac{\partial m}{\partial t} + \widetilde{\nabla}\cdot\mathbf{M} - (\rho_{\mathrm{i}}\mathbf{q}_{\mathrm{i}})_{\mathrm{w}}\cdot\hat{\mathbf{n}}_{\mathrm{w}} = 0
$$

**通俗解释：** 该式直接决定了等效无黏流在固壁上必须满足的**壁面蒸腾质量通量（wall transpiration mass flux）** $(\rho_{\mathrm{i}}\mathbf{q}_{\mathrm{i}})_{\mathrm{w}}\cdot\hat{\mathbf{n}}_{\mathrm{w}}$。物理上，边界层内流体因减速造成的“质量亏缺散度” $\widetilde{\nabla}\cdot\mathbf{M}$ 与非定常堆积 $\partial m/\partial t$ 必须等效为物面以一定法向速度向外吹气，从而将外区无黏流线向外排挤。若存在壁面吹吸气控制，只需在式中保留真实壁面质量通量 $(\rho\mathbf{q})_{\mathrm{w}}\cdot\hat{\mathbf{n}}_{\mathrm{w}}$ 即可。

#### （2）切平面 $x, z$ 积分动量缺陷方程（方程 1、2）

$$
\begin{aligned}
\frac{\partial M_x}{\partial t} + \widetilde{\nabla}\cdot\mathbf{J}^{\mathrm{x}} - u_{\mathrm{iw}}\left(\frac{\partial m}{\partial t} + \widetilde{\nabla}\cdot\mathbf{M}\right) - \tau_{x_{\mathrm{w}}} &= 0 \\
\frac{\partial M_z}{\partial t} + \widetilde{\nabla}\cdot\mathbf{J}^{\mathrm{z}} - w_{\mathrm{iw}}\left(\frac{\partial m}{\partial t} + \widetilde{\nabla}\cdot\mathbf{M}\right) - \tau_{z_{\mathrm{w}}} &= 0
\end{aligned}
$$

**通俗解释：** 这两个方程由原始动量缺陷方程分别减去 $u_{\mathrm{iw}}$ 倍和 $w_{\mathrm{iw}}$ 倍积分质量方程导出，将壁面 EIF 法向输运项完全消去，直接把动量通量缺陷张量散度 $\widetilde{\nabla}\cdot\mathbf{J}^{\mathrm{x,z}}$、外流加速引起的排挤修正项以及壁面切应力 $(\tau_{x_{\mathrm{w}}}, \tau_{z_{\mathrm{w}}})$ 联系起来。在定常二维极限下，$x$ 动量方程可化为 $\frac{\mathrm{d}(J - u_{\mathrm{i}}M)}{\mathrm{d}x} + M\frac{\mathrm{d}u_{\mathrm{i}}}{\mathrm{d}x} - \tau_{\mathrm{w}} = 0$，严格恢复经典 von Kármán 积分动量方程 $\frac{\mathrm{d}(\rho_{\mathrm{i}}u_{\mathrm{i}}^2\theta)}{\mathrm{d}x} + \rho_{\mathrm{i}}u_{\mathrm{i}}\delta^*\frac{\mathrm{d}u_{\mathrm{i}}}{\mathrm{d}x} - \tau_{\mathrm{w}} = 0$。法向 $y$ 动量缺陷方程 $\frac{\partial M_y}{\partial t} + \widetilde{\nabla}\cdot\mathbf{J}^{\mathrm{y}} - v_{\mathrm{iw}}\left(\frac{\partial m}{\partial t}+\widetilde{\nabla}\cdot\mathbf{M}\right) + (p - p_{\mathrm{i}})_{\mathrm{w}} = 0$ 实质给出了壁面法向压力缺陷 $(p-p_{\mathrm{i}})_{\mathrm{w}}$，留待未来高阶曲率边界层理论，IBL3 当前仅求解切平面 $x, z$ 两个动量方程。

#### （3）积分动能缺陷方程（方程 3）

$$
\frac{\partial e}{\partial t} + \widetilde{\nabla}\cdot\mathbf{E} - q_{\mathrm{iw}}^2\left(\frac{\partial m}{\partial t} + \widetilde{\nabla}\cdot\mathbf{M}\right) - 2\rho_{\mathrm{i}}\mathbf{Q}\cdot\frac{\partial\mathbf{q}_{\mathrm{i}}}{\partial t} - \rho_{\mathrm{i}}\mathbf{Q}\cdot\widetilde{\nabla}q_{\mathrm{i}}^2 - 2\mathcal{D} = 0
$$

**通俗解释：** 动能缺陷方程通过将原始动能方程减去 $q_{\mathrm{iw}}^2$ 倍质量方程并对剪应力做功项分部积分得到。其中 $2\mathcal{D}$ 代表整层黏性耗散率，$\rho_{\mathrm{i}}\mathbf{Q}\cdot\widetilde{\nabla}q_{\mathrm{i}}^2$ 和 $2\rho_{\mathrm{i}}\mathbf{Q}\cdot\frac{\partial\mathbf{q}_{\mathrm{i}}}{\partial t}$ 分别刻画定常压差梯度与非定常加速对速度剖面形状（如接近分离时剖面饱满度下降）的驱动作用。

#### （4）积分横向曲率缺陷方程（方程 4）

$$
\frac{\partial k^\circ}{\partial t} + e\frac{\partial\psi_{\mathrm{i}}}{\partial t} + \widetilde{\nabla}\cdot\mathbf{K}^\circ + \mathbf{E}\cdot\widetilde{\nabla}\psi_{\mathrm{i}} + \frac{1}{2}\rho_{\mathrm{i}}\mathbf{Q}\times\widetilde{\nabla}q_{\mathrm{i}}^2\cdot\hat{\mathbf{y}} - 2\rho_{\mathrm{i}}\mathbf{Q}^\circ\cdot\frac{\partial\mathbf{q}_{\mathrm{i}}}{\partial t} + \rho_{\mathrm{i}}\mathbf{Q}\times\frac{\partial\mathbf{q}_{\mathrm{i}}}{\partial t}\cdot\hat{\mathbf{y}} - \rho_{\mathrm{i}}\mathbf{Q}^\circ\cdot\widetilde{\nabla}q_{\mathrm{i}}^2 + \mathcal{D}^\times - 2\mathcal{D}^\circ = 0
$$

**通俗解释：** 这是本文最具理论特色的控制方程，由横向曲率 PDE 积分后结合动能缺陷方程消去非不变项得出。注意式中流向角 $\psi$ **仅以两类形式出现**：一是外流角 $\psi_{\mathrm{i}}$ 的时空导数（$\frac{\partial\psi_{\mathrm{i}}}{\partial t}$ 与 $\widetilde{\nabla}\psi_{\mathrm{i}}$），二是积分量 $k^\circ, \mathbf{K}^\circ, \mathbf{Q}^\circ, \mathcal{D}^\circ$ 内部的相对偏角差 $\psi - \psi_{\mathrm{i}}$；其余叉积项仅依赖向量间相对夹角。因此，绕法轴 $\hat{\mathbf{y}}$ 任意旋转局部切向基 $(\hat{\mathbf{x}}, \hat{\mathbf{z}})$ 带来的常数角偏置对该方程毫无影响，从数学上彻底保证了整套四方程体系的**严格面内旋转不变性**。

#### （5）湍流雷诺剪应力输运与层流转捩统一方程（方程 5、6）

为捕捉三维非平衡湍流的剪应力滞后效应，同时允许外层等效涡黏性呈**非各向同性**（即外层剪应力方向不必与平均速度梯度 $\partial\mathbf{q}/\partial y$ 共线），本文采用 Bradshaw（1971）的外层运动学雷诺剪应力 $\boldsymbol{\tau}' = \boldsymbol{\tau}/\rho = -\overline{\mathbf{q}'v'}$ 输运模型：

$$
\frac{\partial\boldsymbol{\tau}'}{\partial t} + \mathbf{q}\cdot\nabla\boldsymbol{\tau}' - 2a_1\left(|\boldsymbol{\tau}'|\frac{\partial\mathbf{q}}{\partial y} - \frac{|\boldsymbol{\tau}'|^{1/2}}{L}\boldsymbol{\tau}'\right) - \frac{\partial\mathbf{f}'_\tau}{\partial y} = \mathbf{0}
$$

**通俗解释：** 这里 $a_1 \equiv |\boldsymbol{\tau}'|/q'^2 = 0.15$ 是假设为常数的雷诺剪应力结构参数（各向异性比），$L$ 是外层耗散长度尺度（按 Clauser 的 $G\text{–}\beta$ 平衡湍流轨迹标定），$\mathbf{f}'_\tau$ 是湍流剪应力扩散通量。将 $\int\{\rho[\text{上式}] + \boldsymbol{\tau}'[\text{质量方程}]\}\,\mathrm{d}y$ 沿层厚积分，得到二维切平面向量形式的积分剪应力输运方程（构成第 5、6 个控制方程）：

$$
\begin{aligned}
\frac{\partial\mathbf{k}^\tau}{\partial t} + \widetilde{\nabla}\cdot\overline{\overline{\mathbf{K}}}^\tau - \mathbf{S}^\tau &= \mathbf{0} \\
\mathbf{k}^\tau = \int \rho\boldsymbol{\tau}'\,\mathrm{d}y, \quad
\overline{\overline{\mathbf{K}}}^\tau = \int \rho\boldsymbol{\tau}'\mathbf{q}\,\mathrm{d}y, \quad
\boldsymbol{\mathcal{P}}^\tau &= \int \rho|\boldsymbol{\tau}'|\frac{\partial\mathbf{q}}{\partial y}\,\mathrm{d}y, \quad
\boldsymbol{\mathcal{D}}^\tau = \int \frac{1}{L}\rho|\boldsymbol{\tau}'|^{1/2}\boldsymbol{\tau}'\,\mathrm{d}y
\end{aligned}
$$

**通俗解释：** $\mathbf{k}^\tau$ 与 $\overline{\overline{\mathbf{K}}}^\tau$ 分别是边界层内积分后的雷诺剪应力向量及其对流通量张量，$\boldsymbol{\mathcal{P}}^\tau$ 与 $\boldsymbol{\mathcal{D}}^\tau$ 是产生项与耗散项。该向量方程在二维退化时等价于 MSES、XFOIL 及 Green 滞后卷吸法（lag-entrainment method）中的剪应力滞后方程。

本文的另一大巧妙构思在于**层流转捩与湍流输运的无缝统一**：在层流区，$\mathbf{k}^\tau$ 被赋予新的物理含义——最不稳定 Tollmien–Schlichting（TS）波与横流（Cross-Flow, CF）波扰动产生的等效雷诺剪应力幅值。源项 $\mathbf{S}^\tau$ 依据无量纲外层剪应力系数 $(C_{\tau_1}, C_{\tau_2})$ 的模长自动在层流增长律与湍流平衡律之间切换：

$$
\mathbf{S}^\tau =
\begin{cases}
\dfrac{q_{\mathrm{i}}|\mathbf{k}^\tau|}{\theta_{11}}\,\mathbf{f}_N(H_1, Re_\theta), & \left(C_{\tau_1}^2 + C_{\tau_2}^2\right)^{1/2} < C_{\tau_{\mathrm{crit}}} \quad (\text{层流区}) \\[10pt]
2a_1\left(\boldsymbol{\mathcal{P}}^\tau - \boldsymbol{\mathcal{D}}^\tau\right), & \left(C_{\tau_1}^2 + C_{\tau_2}^2\right)^{1/2} > C_{\tau_{\mathrm{crit}}} \quad (\text{湍流区})
\end{cases}
$$

**通俗解释：** 在层流区，$\mathbf{f}_N(H_1, Re_\theta)$ 的流向分量即 XFOIL/MSES 的包络 $e^N$（envelope $e^N$）放大率函数，取决于局部流向形状因子 $H_1 = \delta_1^*/\theta_{11}$ 与动量厚度雷诺数 $Re_\theta = \rho_{\mathrm{i}}q_{\mathrm{i}}\theta_{11}/\mu_{\mathrm{i}}$。在入口边界或驻点单元施加极小的背景扰动初值：

$$
\mathbf{k}^\tau = \rho_{\mathrm{i}}q_{\mathrm{i}}^2\theta_{11}\,\frac{\exp(-2N_{\mathrm{crit}})}{C_{\tau_{\mathrm{crit}}}}
$$

**通俗解释：** 其中 $N_{\mathrm{crit}}$ 是经典 $e^N$ 转捩临界放大指数，$C_{\tau_{\mathrm{crit}}} \simeq 10^{-4}$ 表征触发非线性破碎所需的临界脉动应力阈值。随着流体流经不稳定区，$C_{\tau_1}, C_{\tau_2}$ 呈指数增长，一旦模长越过 $C_{\tau_{\mathrm{crit}}}$ 即自动切换为湍流源项与湍流剖面族。由于初值公式中含 $1/C_{\tau_{\mathrm{crit}}}$，该阈值的精确取值并不敏感：将其翻倍仅等效于将 $N_{\mathrm{crit}}$ 从 $9$ 改为 $9 + \ln 2 \approx 9.69$，完全位于转捩预测固有不确定度之内。这一机制使**三维转捩线作为非线性方程组的解被自动捕捉**，彻底免除了显式追踪转捩线，并天然支持低雷诺数层流分离泡诱发的转捩。

## 3. 本构闭合、参数化速度剖面族与热力学关系

### 3.1 六个节点主未知量与流向-横流局部标架

表面网格每个节点维护 **6 个主黏性未知量** $\upsilon_1\dots\upsilon_6$（而外流速度 $\mathbf{q}_{\mathrm{i}}$ 的三个笛卡尔分量由外区无黏求解器控制，对 IBL3 而言相当于外部耦合参数）：

| 节点未知量 | 符号 | 主要物理功能 |
|---|---|---|
| $\upsilon_1$ | $\delta$ | 边界层总厚度尺度 |
| $\upsilon_2$ | $\mathcal{A}$ | 流向速度剖面形状参数（层流壁面斜率 / 湍流流向壁面摩擦尺度） |
| $\upsilon_3$ | $\mathcal{B}$ | 横流速度剖面形状参数（层流横流斜率 / 湍流横向壁面摩擦尺度） |
| $\upsilon_4$ | $\Psi$ | 速度剖面扭转参数（控制交叉横流剖面） |
| $\upsilon_5$ | $C_{\tau_1}$ | 流向方向外层雷诺剪应力尺度系数 |
| $\upsilon_6$ | $C_{\tau_2}$ | 横流方向外层雷诺剪应力尺度系数 |

在任意节点处，以**局部 EIF 速度 $\mathbf{q}_{\mathrm{i}}$ 的方向**定义流向单位基 $\hat{\mathbf{s}}_1$，再与壁面法向 $\hat{\mathbf{n}}_{\mathrm{w}}$ 叉乘得到横流基 $\hat{\mathbf{s}}_2$ 与修正法向 $\hat{\mathbf{n}}$：

$$
\begin{aligned}
\hat{\mathbf{s}}_1 &= \frac{\mathbf{q}_{\mathrm{i}}}{q_{\mathrm{i}}}, \qquad
\hat{\mathbf{s}}_2 = \frac{\hat{\mathbf{s}}_1\times\hat{\mathbf{n}}_{\mathrm{w}}}{|\hat{\mathbf{s}}_1\times\hat{\mathbf{n}}_{\mathrm{w}}|}, \qquad
\hat{\mathbf{n}} = \hat{\mathbf{s}}_2\times\hat{\mathbf{s}}_1 \\
\mathbf{q}_1 &= q_{\mathrm{i}}\hat{\mathbf{s}}_1 = \mathbf{q}_{\mathrm{i}}, \quad
\mathbf{q}_2 = q_{\mathrm{i}}\hat{\mathbf{s}}_2 = \mathbf{q}_{\mathrm{i}}\times\hat{\mathbf{n}}, \quad
\mathbf{q}(y) = U\mathbf{q}_1 + W\mathbf{q}_2, \quad
\boldsymbol{\tau}(y) = \rho_{\mathrm{i}}q_{\mathrm{i}}(S\mathbf{q}_1 + T\mathbf{q}_2)
\end{aligned}
$$

**通俗解释：** 将流向基向量 $\hat{\mathbf{s}}_1$ 对齐于外缘 EIF 速度 $\mathbf{q}_{\mathrm{i}}$（而非强行贴合壁面切线）具有关键物理优势：即便在发生分离、流线明显抬离物面时，沿 $\hat{\mathbf{n}}$ 方向的残余垂向速度分量依然很小，使二维剖面分解 $\mathbf{q}(y) = q_{\mathrm{i}}(U\hat{\mathbf{s}}_1 + W\hat{\mathbf{s}}_2)$ 仍然成立。由此无量纲流向与横流速度剖面 $U(\eta), W(\eta)$ 唯一决定剖面偏转角 $\Delta\psi(\eta) = \psi - \psi_e = \arctan(W/U)$；外层运动学雷诺剪应力类似地写作 $\boldsymbol{\tau}'(y) = q_{\mathrm{i}}(S_o\mathbf{q}_1 + T_o\mathbf{q}_2)$。

### 3.2 四参数层流与湍流速度剖面族

定义归一化法向坐标 $\eta = y/\delta \in [0, 1]$。

#### （1）层流剖面族（修正 Bernstein 多项式）

$$
\begin{aligned}
U(y; \mathcal{A}) &= \mathcal{A}\left(1 - 0.6(\mathcal{A} - 3)\eta^3\right)f_1(\eta) + f_0(\eta) \\
W(y; \delta, \mathcal{B}, \Psi) &= \mathcal{B}f_2(\eta) + \Psi f_3(\eta) \\
S &= \frac{1}{Re_\delta}\frac{\mu}{\mu_{\mathrm{i}}}\frac{\mathrm{d}U}{\mathrm{d}\eta}, \qquad T = \frac{1}{Re_\delta}\frac{\mu}{\mu_{\mathrm{i}}}\frac{\mathrm{d}W}{\mathrm{d}\eta}
\end{aligned}
$$

**通俗解释：** 式中四个修正 Bernstein 基函数为 $f_0(\eta) = 6\eta^2 - 8\eta^3 + 3\eta^4$、$f_1(\eta) = \eta - 3\eta^2 + 3\eta^3 - \eta^4$、$f_2(\eta) = (\eta - 4\eta^2 + 6\eta^3 - 4\eta^4 + \eta^5)(1-\eta)^2$、$f_3(\eta) = (\eta^2 - 3\eta^3 + 3\eta^4 - \eta^5)(1-\eta)^2$。在壁面 $\eta = 0$ 处有 $(U', W')_{\eta=0} = (\mathcal{A}, \mathcal{B})$，直接确定了壁面摩阻流线方向；当扭转参数 $\Psi$ 与 $\mathcal{B}$ 异号且量级相当时，$f_2$（近壁峰）与 $f_3$（外侧峰）的线性叠加即可自然构造出横流变号的**交叉剖面**。相比经典单方程 Pohlhausen 多项式法，IBL3 在二维退化时也是动量+动能两方程体系，无需将参数 $\mathcal{A}$ 与局部压力梯度强行绑定，避开了 Pohlhausen 法在逆压梯度下精度崩溃的最大弱点。

#### （2）湍流剖面族（三维 Spalding 壁面律 + Coles 尾迹律 + 非单调扭转）

本文将 Spalding 壁面律 $u_S^+(y^+)$（由其反函数 $y_S^+(u^+) = u^+ + e^{-\kappa B}[e^{\kappa u^+} - 1 - \kappa u^+ - \frac{1}{2}(\kappa u^+)^2 - \frac{1}{6}(\kappa u^+)^3]$ 隐式定义）与 Coles 外层尾迹函数 $g_o(\eta) = 3\eta^2 - 2\eta^3$ 推广为四参数三维湍流剖面族：

$$
\begin{aligned}
U(\eta; \delta, \mathcal{A}, \mathcal{B}, \Psi, q_{\mathrm{i}}) &= U_\tau u_S^+(y^+) + K\cos\left(\Upsilon - \Psi(1-\eta)^2\right) g_o(\eta) \\
W(\eta; \delta, \mathcal{A}, \mathcal{B}, \Psi, q_{\mathrm{i}}) &= W_\tau u_S^+(y^+) - K\sin\left(\Upsilon - \Psi(1-\eta)^2\right) g_o(\eta) \\
S &= R U_\tau\left(U_\tau^2 + W_\tau^2\right)^{1/2}(1 - g_o) + R C_{\tau_1} K\cos\left(\Upsilon - \Psi(1-\eta)^2\right) g_o' \\
T &= R W_\tau\left(U_\tau^2 + W_\tau^2\right)^{1/2}(1 - g_o) - R C_{\tau_1} K\sin\left(\Upsilon - \Psi(1-\eta)^2\right) g_o'
\end{aligned}
$$

**通俗解释：** 该四参数三维湍流剖面把速度拆分为近壁区（沿壁面切应力方向 $(U_\tau, W_\tau)$ 按 Spalding 对数律增长）与外层尾迹区（按 Coles 函数 $g_o(\eta)$ 平滑过渡至外缘边界条件 $(U,W)_{\eta=1} = (1,0)$），其中尾迹幅值 $K = \left[(W_\tau u_S^+(\delta^+))^2 + (1 - U_\tau u_S^+(\delta^+))^2\right]^{1/2}$、外缘偏转角 $\Upsilon = \arctan\frac{W_\tau u_S^+(\delta^+)}{1 - U_\tau u_S^+(\delta^+)}$。相位中的 $-\Psi(1-\eta)^2$ 项在边界层内部引入非单调扭转而在 $\eta=1$ 处自动归零，从而在严格满足外缘条件的同时表征交叉横流与强逆流。注：原文印刷版在剪应力公式 $S$（式 49）与 $T$（式 50）的外层项均写为 $C_{\tau_1}$，而正文中说明外层湍流剪应力剖面同时取决于两个主未知量 $C_{\tau_1}, C_{\tau_2}$（此处保留原文形式并特此标注，待具体实现核对）。

按 Bradshaw（1971）三维壁面律，上述壁面坐标 $y^+$、总摩擦速度 $q_\tau$ 与壁面剪应力速度分量 $(U_\tau, W_\tau)$ 由主未知量 $(\mathcal{A}, \mathcal{B})$ 及厚度雷诺数 $Re_\delta$ 给出：

$$
y^+ = \eta\delta^+, \quad
\delta^+ = Re_\delta^{1/2}\frac{\nu_{\mathrm{i}}}{\nu_{\mathrm{w}}}(\mathcal{A}^2 + \mathcal{B}^2)^{1/4}, \quad
q_\tau = q_{\mathrm{i}}\left(\frac{\nu_{\mathrm{w}}}{\nu_{\mathrm{i}}}\right)^{1/2}\frac{(\mathcal{A}^2 + \mathcal{B}^2)^{1/4}}{Re_\delta^{1/2}}, \quad
(U_\tau, W_\tau) = \frac{(\mathcal{A}, \mathcal{B})}{(\mathcal{A}^2 + \mathcal{B}^2)^{1/4}Re_\delta^{1/2}}
$$

**通俗解释：** 这组变换把主未知量 $(\mathcal{A}, \mathcal{B})$ 映射到无量纲壁面摩擦速度分量 $(U_\tau, W_\tau)$ 与外缘壁面坐标 $\delta^+$，其中 $\nu_{\mathrm{i}}, \nu_{\mathrm{w}}$ 分别为外缘与壁面运动黏度。它保证了壁面切应力向量 $\boldsymbol{\tau}_{\mathrm{w}}$ 的方向由 $(\mathcal{A}, \mathcal{B})$ 唯一决定，从而在层流与湍流两种状态下保持一致的主未知量物理语义与平滑切换。

作者用二维分离湍流实验（Simpson 等, 1981，论文中图 7）与三维颈涡（necklace-vortex）实验（Hornung & Joubert, 1963，论文中图 8）检验了该四参数湍流剖面族的表达能力。如图 8 所示，在中等横流站位（左）以及深入颈涡内部、出现强流向逆流 $U < 0$ 与超大横流 $W > 1.1$ 的 17 号站位（右），四参数剖面族均能准确拟合 $W(U)$ 三维速度极图。

![[assets/drela-2013-3dibl/论文中图8_三维湍流颈涡速度极图剖面拟合.png]]
*图：论文中图 8。四参数三维湍流速度剖面族（实线）对 Hornung & Joubert 颈涡实验数据（品红十字）在 $W(U)$ 极图上的拟合；右图 17 号站位深入颈涡内部，存在显著流向逆流（$U < 0$）与强横流，四参数剖面仍能有效刻画。*

### 3.3 密度、黏度剖面与实时高斯积分

在沿层厚常压假设下，借助非单位 Prandtl 数（$Pr \neq 1$）下的 **Crocco–Busemann 静焓关系**与 **Sutherland 黏性律**构造归一化密度剖面 $R = \rho/\rho_{\mathrm{i}}$ 与层流黏度剖面 $\mathcal{M} = \mu/\mu_{\mathrm{i}}$：

$$
\frac{h}{h_{\mathrm{i}}} = \frac{\rho_{\mathrm{i}}}{\rho} \equiv \frac{1}{R} = 1 + \Delta\mathcal{H}_{\mathrm{w}}(1 - U) + \mathcal{E}'\left(1 - U^2 - W^2\right), \qquad
\mathcal{M} = \frac{\mu}{\mu_{\mathrm{i}}} = \left(\frac{h}{h_{\mathrm{i}}}\right)^{3/2}\frac{1 + h_S/h_{\mathrm{i}}}{h/h_{\mathrm{i}} + h_S/h_{\mathrm{i}}}
$$

**通俗解释：** 其中 $\mathcal{E}' = r\frac{\gamma - 1}{2}M_{\mathrm{i}}^2$ 是修正 Eckert 数（$M_{\mathrm{i}}$ 为外缘马赫数，$r \simeq Pr^{1/2}$ 为温度恢复因子），$\Delta\mathcal{H}_{\mathrm{w}} = (h_{\mathrm{w}} - h_{\mathrm{aw}})/h_{\mathrm{i}}$ 是壁面过热比（绝热壁时为 $0$），$h_S$ 为 Sutherland 常数对应的参考焓。该关系对 $Pr = 1$、零压梯度流动严格成立，其余工况下提供足够准确的可压缩密度修正；若需更通用的传热建模，则需增解一条积分热缺陷方程。

不同于二维积分方法预先将积分厚度拟合为解析关联式，三维剖面参数空间维度高，预计算关联式不切实际。因此 IBL3 改为在每个表面节点处**在线使用高斯数值求积（on-the-fly Gaussian quadrature）**直接沿 $\eta \in [0, 1]$ 积分出 16 个无量纲积分厚度（如位移厚度 $\delta_1^* = \delta\int(1 - RU)\,\mathrm{d}\eta$、$\delta_2^* = \delta\int(-RW)\,\mathrm{d}\eta$，动量厚度 $\phi_{11} = \delta\int(1 - RU^2)\,\mathrm{d}\eta$、$\phi_{12} = \phi_{21} = \delta\int(-RUW)\,\mathrm{d}\eta$、$\phi_{22} = \delta\int(-RW^2)\,\mathrm{d}\eta$，动能厚度 $\phi_1^*, \phi_2^*$ 以及带偏转角权重的 $\delta_q^\circ, \theta_1^\circ, \theta_2^\circ, \delta_1^\circ, \delta_2^\circ$）与 5 个摩阻/耗散系数（$C_{f_1} = 2S(0)$、$C_{f_2} = 2T(0)$ 及 $C_{\mathcal{D}}, C_{\mathcal{D}}^\times, C_{\mathcal{D}}^\circ$），随后直接与全局 $XYZ$ 基下的 $\mathbf{q}_1, \mathbf{q}_2$ 组装出全部积分缺陷张量与向量（例如 $\mathbf{M} = \rho(\delta_1^*\mathbf{q}_1 + \delta_2^*\mathbf{q}_2)$、$\overline{\overline{\mathbf{J}}} = \rho(\phi_{11}\mathbf{q}_1\mathbf{q}_1 + \phi_{12}\mathbf{q}_1\mathbf{q}_2 + \phi_{21}\mathbf{q}_2\mathbf{q}_1 + \phi_{22}\mathbf{q}_2\mathbf{q}_2)$、$\boldsymbol{\tau}_{\mathrm{w}} = \frac{1}{2}\rho q(C_{f_1}\mathbf{q}_1 + C_{f_2}\mathbf{q}_2)$）。注：原文式 (60)–(61) 在 $\delta_q^\circ, \theta_{1,2}^\circ, \delta_{1,2}^\circ, C_{\mathcal{D}}^\circ$ 的被积函数中将相对流动偏角 $\Delta\psi = \psi - \psi_{\mathrm{i}} = \arctan(W/U)$ 简写为了 $\Psi$，对照式 (19)–(20) 与式 (40) 可确认其物理含义为角偏置 $\Delta\psi$，并非剖面扭转未知量 $\Psi$。

## 4. 局部笛卡尔基有限元离散与强耦合黏性-无黏求解

### 4.1 公共局部基、双线性等参插值与保守数值扩散

构造节点 $i$ 的六条方程残差 $\mathcal{R}_i$ 时，将包含节点 $i$ 的所有相邻四边形表面单元的角点 $j$ 全部投影至节点 $i$ 关联的**同一组局部笛卡尔基** $(\hat{\mathbf{x}}_i, \hat{\mathbf{y}}_i, \hat{\mathbf{z}}_i)$ 中（点积均在全局 $XYZ$ 基下计算，式 64）。随后在标准参考单元 $(\xi, \zeta) \in [-1, 1]^2$ 上使用四个双线性形函数 $N_j(\xi, \zeta) = \frac{1}{4}(1\pm\zeta)(1\pm\xi)$ 对坐标 $(x,z)$、速度分量 $(q_{1x}, q_{2x}, \dots)$ 与全部积分厚度进行等参插值，由几何雅可比 $J = x_\xi z_\zeta - x_\zeta z_\xi$ 与逆导数 $(\xi_x, \zeta_x, \xi_z, \zeta_z)$ 通过链式法则求得任意高斯点上的切平面梯度 $\widetilde{\nabla}u, \widetilde{\nabla}\delta_1^*$ 等。对于非定常项，采用一阶向后欧拉（Backward Euler，在 $\Delta t \to \infty$ 时退化为稳态牛顿法）或二阶三点向后差分隐式离散。

由于积分边界层方程在物理上呈**双曲性**，在分离线等特征线汇聚处会产生陡峭梯度。为在粗细不均的表面网格上稳定捕捉分离线与强梯度，同时不破坏动量与动能的全局守恒性（即不扭曲总阻力与总耗散），IBL3 向每条方程引入**保守型各向异性数值扩散项**：

$$
\begin{aligned}
\frac{\partial M_x}{\partial t} - u\frac{\partial m}{\partial t} + \widetilde{\nabla}\cdot\left[\mathbf{J}^{\mathrm{x}} - V_\epsilon\,\overline{\overline{\mathbf{h}}}\cdot\widetilde{\nabla}M_x\right] - u\widetilde{\nabla}\cdot\mathbf{M} - \tau_{x_{\mathrm{w}}} &= 0 \\
\overline{\overline{\mathbf{h}}} = \frac{1}{h_\xi}\mathbf{h}_\xi\otimes\mathbf{h}_\xi + \frac{1}{h_\zeta}\mathbf{h}_\zeta\otimes\mathbf{h}_\zeta, \qquad
V_\epsilon &= \epsilon\max_j(q_j), \qquad \epsilon \simeq 0.001\text{–}0.01
\end{aligned}
$$

**通俗解释：** 这里 $\mathbf{h}_\xi, \mathbf{h}_\zeta$ 是沿当前单元两条网格线方向的网格边向量（模长即局部网格步长 $h_\xi, h_\zeta$），张量 $\overline{\overline{\mathbf{h}}}$ 使得数值耗散自适应匹配网格各向异性尺度，$V_\epsilon$ 控制微小扩散速度。该扩散项使原本双曲的方程弱椭圆化，将尖锐梯度抹平至当前网格可解析的宽度；而由于它写在散度 $\widetilde{\nabla}\cdot[\cdots]$ 内部（守恒形式），类似于有限元二维 Euler 求解器中的守恒人工黏性，不会改变流出计算域的总动量/动能缺陷通量（除经由源项引入的二阶非线性误差外）。注：原文式 (70)–(71) 中将 $-u\widetilde{\nabla}\cdot\mathbf{M}$ 与 $-w\widetilde{\nabla}\cdot\mathbf{M}$ 误印为正号，而原文前后文式 (24)、(26) 及弱形式残差式 (74) 均为正确的负号；上式已依式 (24) 与 (74) 统一为正确符号并特此注明。

### 4.2 Galerkin 帐篷权函数残差与边界条件

按标准 Galerkin 有限元法，对每个节点 $i$ 构造由相邻单元双线性形函数拼接而成的“帐篷”权函数 $W_i = \sum_{\text{elements}} N_j^{\text{element}}$（在节点 $i$ 处为 1，其余节点为 0；边节点与角点为局部半帐篷，见论文中图 9）。

![[assets/drela-2013-3dibl/论文中图9_有限元节点权函数与边界法向示意.png]]
*图：论文中图 9。表面网格内部节点、边界节点与角点上的 Galerkin 双线性“帐篷”权函数 $W_i$、面内边界外法向 $\hat{\mathbf{n}}_S$ 及边界积分路径 $\ell$ 示意。*

将加权后的扩散散度项分部积分，得到节点 $i$ 的 $x$ 动量残差（其余五条残差 $\mathcal{R}_i^z, \mathcal{R}_i^*, \mathcal{R}_i^\circ, \mathcal{R}_i^{\tau x}, \mathcal{R}_i^{\tau z}$ 同理），所有面积分均在参考单元上用高斯求积计算：

$$
\begin{aligned}
\mathcal{R}_i^x &= \oint \left[-V_\epsilon\,\overline{\overline{\mathbf{h}}}\cdot\widetilde{\nabla}M_x\right]\cdot\hat{\mathbf{n}}_S W_i\,\mathrm{d}\ell
+ \iint \left[V_\epsilon\,\overline{\overline{\mathbf{h}}}\cdot\widetilde{\nabla}M_x\right]\cdot\widetilde{\nabla}W_i\,\mathrm{d}x\,\mathrm{d}z \\
&\quad + \iint \left[\nabla\cdot\mathbf{J}^{\mathrm{x}} - u\widetilde{\nabla}\cdot\mathbf{M}\right] W_i\,\mathrm{d}x\,\mathrm{d}z
- \iint \tau_{x_{\mathrm{w}}} W_i\,\mathrm{d}x\,\mathrm{d}z
+ \iint \left[\dot{M}_x - u\dot{m}\right] W_i\,\mathrm{d}x\,\mathrm{d}z
\end{aligned}
$$

**通俗解释：** 第一项是仅对区域边界节点（如机翼翼根对称面、翼尖边缘或前缘）非零的边界线积分，通过它自然施加边界条件：前缘通常施加零 Dirichlet 条件，无入流的侧边施加零 Neumann 条件，对称面施加零法向通量条件（$\mathbf{J}^{\mathrm{x}}\cdot\hat{\mathbf{n}}_s = \mathbf{J}^{\mathrm{z}}\cdot\hat{\mathbf{n}}_s = \mathbf{E}\cdot\hat{\mathbf{n}}_s = \mathbf{K}^\circ\cdot\hat{\mathbf{n}}_s = 0$）。整个残差构造不需要把物面展平为单一结构化参数域，因此能直接部署在任意四边形或三角形混合表面网格上。

### 4.3 强双向黏性-无黏耦合机制与非定常 Rayleigh 启动策略

若仅给定外缘速度 $\mathbf{q}_{\mathrm{i}}$ 求解边界层（直接模式），一旦遇到流动分离便会触发 **Goldstein 奇点（Goldstein singularity, 1948）** 导致求解崩溃。IBL3 通过将积分质量方程（式 22）与外区无黏求解器**联立为全局耦合牛顿系统**彻底消除了该奇点，同时支持两类主流无黏求解器接口：

1. **与全势流（Full Potential）Galerkin 有限元耦合**：对积分质量方程施加相同的帐篷权函数 $W_i$，得到壁面质量通量残差：

$$
\mathcal{R}_i^m = \iint \widetilde{\nabla}\cdot\mathbf{M}\,W_i\,\mathrm{d}x\,\mathrm{d}z + \iint \dot{m}\,W_i\,\mathrm{d}x\,\mathrm{d}z - \iint \left(\rho_{\mathrm{i}}\frac{\partial\phi}{\partial n}\right)_{\mathrm{w}} W_i\,\mathrm{d}A_{\mathrm{w}}
$$

**通俗解释：** 最后一项正是 Galerkin 全势流有限元求解器中自然出现的壁面法向速度势通量项 $\rho_{\mathrm{i}}(\partial\phi/\partial n)_{\mathrm{w}}$。因此，只需将前两项黏性蒸腾修正直接叠加至全势流壁面边界残差，即可实现无缝的强双向耦合。

2. **与低阶三维势流面元法（Panel Method）耦合**：在采用常值偶极子 $\mu_i$ 与常值源面元 $\sigma_i = -\mathbf{q}_\infty\cdot\hat{\mathbf{n}}_i + \lambda_i$ 的面元法中，由黏性排挤产生的额外源强 $\lambda_i$ 与表面切向速度满足：

$$
\rho\lambda_i = 2(\rho\mathbf{q})_{\mathrm{w}}\cdot\hat{\mathbf{n}}_{\mathrm{w}} = 2\widetilde{\nabla}\cdot\mathbf{M}\;\text{（平板镜像情形）}, \qquad
\mathbf{q}_i(\lambda_j) = \mathbf{q}_{\mathrm{INV}_i} + \mathbf{D}_{ij}\lambda_j
$$

**通俗解释：** 这里 $\mathbf{q}_{\mathrm{INV}_i}$ 是纯无黏基流表面速度，$\mathbf{D}_{ij}$ 是仅由物面与尾迹几何决定的**黏性蒸腾速度影响矩阵**（生成每一列的计算量与求解一次无黏流相当，但对固定几何只需预计算一次，之后可复用于任意来流风速与迎角）。在耦合牛顿系统中，$\mathbf{q}_i$ 由 $\lambda_j$ 显式给出而不再作为独立未知量，总未知量仅包含每个节点的 6 个黏性变量 $(\delta, \mathcal{A}, \mathcal{B}, \Psi, C_{\tau_1}, C_{\tau_2})_i$ 与每个单元的 1 个源强 $\lambda_i$。

3. **非定常 Rayleigh 脉冲启动策略**：由于强耦合非线性系统在分离流下对初值敏感，本文利用方程中内置的非定常项提出了一种高鲁棒启动方法——获得近似无黏解后，在全物面与尾迹上瞬间“开启”无滑移壁面条件，经过极短时间 $t_0$ 后，全表面初始化为脉冲启动平板的 **Rayleigh 精确解**：

$$
U(\eta) = \mathrm{erf}\!\left(\tfrac{1}{2}\eta\right), \quad W(\eta) = 0 \quad \longrightarrow \quad \delta \simeq 4.0\sqrt{\nu t_0}, \quad \mathcal{A} \simeq 2.5, \quad \mathcal{B} = 0, \quad \Psi = 0
$$

**通俗解释：** 该初始剖面的流向形状因子 $H_1 = \delta_1^*/\theta_{11} \simeq 2.4$，恰好介于平板 Blasius 流（$2.59$）与驻点流（$2.22$）之间。从这一光滑均匀初场出发，采用隐式向后欧拉时间推进让边界层自然“从壁面生长出来”，分离泡与复杂三维特征随之平顺演化；随后逐步放大时间步长 $\Delta t \to \infty$，即可无缝过渡至全稳态牛顿法的二阶收敛。

## 5. 实验设置与算例验证结果

论文设计了三组递进式三维验证算例，从附着交叉横流验证、强耦合闭合分离与非定常启动，推进到带分离的低展弦比双梯形机翼全三维黏性-无黏强耦合计算。各算例核心设置与结论汇总如下：

| 算例 | 几何与流动工况 | 耦合方式与离散规模 | 参考基准 | 核心验证结论 |
|---|---|---|---|---|
| **1a. 鱼雷体下方平板附着层流** | 平板上方布置三维点源模拟“鱼雷体”施加三维压力梯度；网格相对来流旋转 $45^\circ$；两入流边施加 Blasius 条件 | 单向给定外缘速度，四方程层流 IBL3 | 空间推进三维有限差分精确解 | $\theta_{11}, H_1, H_2, \Psi$ 全场吻合良好，精准捕捉 S 形交叉横流剖面 $W(\eta)$，**未知量较有限差分减少约 100 倍** |
| **1b. 鱼雷体下方平板闭合分离** | 点源强度加倍诱发强逆压分离；板长雷诺数 $Re_L = 10^5$ | 双向强耦合（每单元镜像源片 $\rho\lambda_i = 2\widetilde{\nabla}\cdot\mathbf{M}$），全局牛顿联立求解 | 物理流场拓扑检验 | 空间推进法失效而 IBL3 稳定收敛，清晰捕捉三维闭合分离泡的壁面摩阻流线拓扑（论文中图 13） |
| **2. 非定常启动与演化** | 同鱼雷体平板工况，从 Rayleigh 脉冲解出发 | 隐式向后欧拉推进（$t = 0.1, 0.4, 1.6, 5.0$） | 稳态解 | 边界层由壁面平滑生长，$t = 5.0$ 时 $\theta_{11}$ 与 $H_1$ 几乎完全收敛至定常解（论文中图 14） |
| **3. 低展弦比双梯形机翼** | HT08 翼型双梯形机翼；中央弦长 $Re = 40,000$；迎角 $\alpha = 0.0^\circ$ 与 $4.0^\circ$ | 低阶常偶极/常源面元法（$41\times 12$ 翼面 + $9\times 12$ 尾迹 = $50\times 12$ 面元）预计算 $\mathbf{D}_{ij}$ 强耦合，共 **6,528 未知量**，直接消元牛顿法 | 57% 展向截面（局部 $Re = 28,000$）对标二维 XFOIL v6.98（$\alpha = 2.5^\circ$） | 无需追踪即可自动捕捉三维分离线与前缘附着线；57% 展向 $C_p$、$Re_\theta$（含尾迹）与 $e^N$ 放大因子与 XFOIL 吻合，分离点 $x/c = 0.76$ 对标二维 $0.79$ |

### 5.1 鱼雷体下方平板：交叉横流验证与三维闭合分离捕捉

在附着工况（算例 1a）下，计算网格刻意与来流呈 $45^\circ$ 夹角以严苛检验局部笛卡尔基有限元的网格取向无关性。对比三维空间推进有限差分参考解（论文中图 11、图 12），IBL3 仅用约 $1/100$ 的未知量便在全平板域上准确复现了流向动量厚度 $\theta_{11}$、流向形状因子 $H_1 = \delta_1^*/\theta_{11}$、横流形状因子 $H_2 = \delta_2^*/\theta_{11}$ 以及扭转参数 $\Psi$ 的空间分布；在局部剖面对比中，四参数层流剖面族精准再现了近壁为负（$W \approx -0.025$）、外层为正（$W \approx +0.013$）的典型 S 形交叉横流剖面。

将点源强度加倍后（算例 1b，$Re_L = 10^5$），平板下方产生三维闭合分离，单向空间推进法因逆流与 Goldstein 奇点彻底崩溃。启用源片强耦合（式 77）并采用全牛顿联立求解后，IBL3 顺利收敛。如图 13 所示，外缘 EIF 流线（左）仅呈现平滑绕流偏转，而壁面摩阻流线（右）清晰揭示了中心位于 $(0.5, 0.5)$ 附近、由鞍点与涡心构成的三维闭合分离泡结构。

![[assets/drela-2013-3dibl/论文中图13_鱼雷体下方三维分离边界层流线.png]]
*图：论文中图 13。点源强度加倍后鱼雷体下方平板分离边界层（$Re_L = 10^5$）的计算流线对比：左图为外缘等效无黏流（EIF）流线，右图为壁面摩阻流线（skin friction lines），清晰展示了强耦合 IBL3 自动捕捉到的三维闭合分离泡。*

### 5.2 低展弦比双梯形机翼：自动捕捉分离线、附着线与 XFOIL 定量对标

双梯形机翼算例检验了 IBL3 在真实三维升力面与尾迹联合网格（$41\times 12$ 翼面 + $9\times 12$ 尾迹，共 6,528 个耦合未知量）上的工程适用性。机翼表面与尾迹共享同一套面元网格，其中对称面施加零法向通量条件，翼尖入流处施加零展向梯度条件，中央弦长雷诺数 $Re = 40,000$。

- **分离线与附着线的自动捕捉**：在 $\alpha = 0.0^\circ$ 下上翼面流动完全附着；在 $\alpha = 4.0^\circ$ 下，壁面摩阻流线在后缘前方自发汇聚形成清晰的三维分离线（论文中图 16）。作者指出，数学上三维分离线正是双曲型边界层方程特征线的汇聚线，其捕捉机理完全类比于二维 Euler 方程中的激波捕捉（shock capturing）。与此同时，机翼前缘壁面流线（论文中图 19）表明 IBL3 能够在计算网格内部任意位置自动捕捉驻点与前缘附着线，成为真正免人工干预的“hands-off”三维黏性求解器。
- **57% 展向截面的二维 XFOIL 定量对标**：在 $\alpha = 4.0^\circ$ 下，中展区（57% 展向位置）流动近似准二维，局部弦长雷诺数为 $q_\infty c/\nu = 28,000$。将其与匹配局部升力系数（$C_L = 0.2308, C_D = 0.01851$）的二维 XFOIL v6.98（HT08 翼型，$\alpha = 2.5^\circ$）对比：
  1. 压力分布 $C_p$ 整体贴合良好（论文中图 17），IBL3 预测的三维分离线位于 $x/c = 0.76$，与二维 XFOIL 分离点 $x/c = 0.79$ 合理接近（细微提前归因于真实三维边界层的展向汇聚效应）。
  2. 如图 18 所示，上下翼面及尾迹段（$x/c \in [1.0, 1.4]$）的动量厚度雷诺数 $Re_\theta$ 与 XFOIL 吻合良好（包括后缘 $x/c = 1.0$ 处上下边界层合流进入尾迹时的跃升）；右图所示层流不稳定波放大因子 $\ln(A/A_0)$ 在上翼面增长至约 $3.8\text{–}4.0$（在此极低雷诺数下未达临界值 $N_{\mathrm{cr}} = 6.0/9.0$，故机翼保持全层流至后缘 $x_{\mathrm{tr}}/c = 1.0$），与 XFOIL 的 $e^N$ 曲线高度一致，直接验证了 IBL3 内嵌三维转捩放大方程的定量准确性。

![[assets/drela-2013-3dibl/论文中图18_双梯形机翼57展向动量厚度与转捩因子对比.png]]
*图：论文中图 18。双梯形机翼 $\alpha = 4.0^\circ$ 在 57% 展向截面（局部 $Re = 28,000$，菱形符号）与二维 XFOIL（HT08 翼型 $\alpha = 2.5^\circ$，实线）的定量对比：左图为上下表面（蓝/红）及尾迹段（$x/c > 1.0$）的动量厚度雷诺数 $Re_\theta$，右图为层流不稳定波包络 $e^N$ 放大因子 $\ln(A/A_0)$。*

## 6. 关键贡献

1. **严格面内旋转不变的六方程三维 IBL 理论体系**：创造性地推导出旋转不变的**积分横向曲率缺陷方程（式 29）**，在不依赖任何坐标轴朝向的前提下提供第四个独立方程以表达三维交叉横流剖面，根除了 Stock 与 Mughal 启发式四方程模型破坏旋转不变性的缺陷。
2. **层流转捩与湍流滞后输运的方程级统一**：将 Bradshaw 外层雷诺剪应力输运方程在层流区无缝映射为 TS/CF 不稳定波包络 $e^N$ 增长方程，并以 $(C_{\tau_1}^2 + C_{\tau_2}^2)^{1/2} \lessgtr C_{\tau_{\mathrm{crit}}}$ 作为隐式切换判据，使三维自然转捩与分离诱发转捩成为全局牛顿系统的内生解，免除显式转捩线追踪。
3. **无曲线坐标的局部笛卡尔基表面有限元与保守扩散格式**：针对每个节点残差建立公共局部笛卡尔基，结合双线性等参元、实时高斯求积与沿网格线构造的保守各向异性数值扩散张量 $\overline{\overline{\mathbf{h}}}$，支持任意表面网格与几何斜率间断，同时自动捕捉驻点、附着线与分离线。
4. **可表征逆流与强横流的四参数剖面族**：提出修正 Bernstein 层流剖面族与三维 Spalding–Coles 扭转湍流剖面族，在保持每节点仅 6 个黏性未知量（相比三维有限差分缩减约两个数量级）的同时，精准拟合交叉横流与强逆流颈涡实验数据。
5. **通用强双向黏性-无黏耦合架构与非定常启动法**：给出了面向全势流有限元（式 76）与三维低阶面元法（预计算 $\mathbf{D}_{ij}$ 矩阵，式 79）的统一强耦合公式，并利用非定常 Rayleigh 脉冲解启动消除强耦合分离流的初值依赖。

## 7. 局限与适用边界

结合论文显式说明与实验覆盖范围，IBL3 当前仍存在以下边界与未尽问题：

1. **忽略表面高阶曲率与法向压力梯度**：当前公式采用标准一阶薄剪切层近似，略去了曲率项 $\mathcal{O}(\kappa(y_e - y_{\mathrm{w}}))$ 及 $y$ 动量方程（式 25）给出的法向壁面压力缺陷 $(p - p_{\mathrm{i}})_{\mathrm{w}}$，在极大壁面曲率或强法向压差区域（如极厚尾缘、紧耦合涡核附近）精度受限。
2. **热力学与高超声速/强传热假设受限**：密度与黏度剖面依赖 Crocco–Busemann 近似，仅对 $Pr = 1$、零压力梯度流动严格精确；对于显著壁面传热或强可压缩压力梯度流动，尚未求解独立的积分热缺陷方程。
3. **三维湍流与大规模迭代求解尚未在算例中完整验证**：文中对湍流剖面族仅完成了静态实验剖面拟合（Simpson 与 Hornung–Joubert），全部三维耦合求解算例均为低雷诺数层流工况（平板 $Re_L = 10^5$，双梯形机翼中心弦长 $Re = 40,000$ 且 57% 展向截面直至后缘仍未触发转捩）；此外，双梯形机翼 6,528 未知量仍采用直接消元求解，面向数万至数十万自由度通用全机构型时所需的 GMRES + ILU 预条件迭代求解器性能与收敛特性尚未实测。
4. **三维湍流闭合仍依赖强经验标定与数值扩散权衡**：外层剪应力输运假设常数 $a_1 = 0.15$、耗散尺度 $L$ 依赖二维 Clauser $G\text{–}\beta$ 轨迹标定，且原文印刷式 (49)–(50) 中 $S, T$ 剪应力闭合未显式区分 $C_{\tau_1}, C_{\tau_2}$ 的耦合形式；保守数值扩散参数 $\epsilon \simeq 0.001\text{–}0.01$ 虽不破坏全局通量守恒，但仍会在粗网格上抹平陡峭梯度并经由非线性源项引入次级误差。
5. **仅适用于附着流与有限闭合分离**：与所有基于 EIF 与薄层近似的黏性-无黏强耦合方法一样，IBL3 无法替代体网格 CFD 去刻画大尺度脱体尾涡、深失速后全翼面大分离或强激波-边界层脱体干扰。

## 8. 学术脉络与库内关联

### 核心学术脉络（3 篇关键先驱与承继文献）

1. **Le Balleur (1981) 与 Drela & Giles (1987, MSES) / Drela (1989, XFOIL)**：奠定了等效无黏流缺陷公式、包络 $e^N$ 强耦合转捩以及全局牛顿黏性-无黏强耦合的二维基石，本篇 IBL3 即是将这套成功范式系统性推广至三维通用构型的理论里程碑。
2. **Bradshaw (1971) 与 Mughal (1993, 1998) / Nishida & Drela (1995)**：Bradshaw 提供了三维湍流壁面律与雷诺剪应力滞后输运方程原型；Mughal 与 Nishida 率先在局部笛卡尔基下用有限元求解三维 IBL 以摆脱曲线坐标。本文正是针对这两项 MIT 前期博士工作在“交叉剖面旋转不变性”与“强耦合三维转捩”上的核心短板完成了根本重构。
3. **Zhang, Drela, Galbraith, Allmaras & Darmofal (AIAA 2022-1078)**：MIT 同课题组针对本篇 IBL3 三维积分框架在湍流闭合精度与高维参数空间标定上的瓶颈，进一步以物理约束神经网络（Physics-Constrained Neural Network, PCNN）与模型反演（Model Inversion）重构三维 IBL 闭合模型。

### 库内文献关联

- **直接继承**：[[Closure Modeling for Three-Dimensional Integral Boundary Layer Using Physics-Constrained Neural Network and Model Inversion|Zhang, Drela et al. (2022)]] —— 直接承接本文建立的三维积分边界层（3D IBL）框架，针对高维三维参数空间中解析剖面族与湍流剪应力输运闭合难以手工标定的瓶颈，利用嵌入横流对称性等物理约束的神经网络与模型反演自动学习三维 IBL 闭合与剪应力输运关系。
- **方法比较**：[[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]] —— 同样面向三维机翼低阶分离预测，但采用截然不同的工程路线：该文在涡格法（Vortex Lattice Method, VLM）中结合二维剖面黏性极曲线，通过从局部离体点铰接的抛物线“减弯”（decambering）迭代匹配各展向站位的升力与俯仰力矩，从而快速预报无后掠有限翼的近失速与失速后展向分离；相比之下，本文直接求解全三维旋转不变边界层偏微分积分方程并与势流强双向耦合，物理完备度更高、可捕捉横流与交叉剖面，但方程离散与闭合复杂度也显著更高。
- **互补模块**：[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] —— 从外区无黏边界元法（Boundary Element Method, BEM）出发，通过可微神经残差核把亚声速可压缩性注入势流叠加框架，但受限于全局奇异核难以表达边界层黏性与流动分离；而本文提供的表面蒸腾源强 $\lambda_i$ 与影响矩阵 $\mathbf{D}_{ij}$ 强耦合框架恰好是从面元/边界元一侧补全三维黏性阻力、转捩与闭合分离的经典白盒物理模块。
- **所属专题**：[[势流面元法与可微伴随]]
