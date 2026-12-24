---
title: "Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre/Poststall Flows"
authors:
  - "Sylvain Gallay"
  - "Éric Laurendeau"
year: 2015
venue: "AIAA Journal, Vol. 53, No. 7, pp. 1784–1792"
doi: "10.2514/1.J053530"
url: "https://doi.org/10.2514/1.J053530"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Gallay2015_NonlinearLiftingLinePoststall.pdf"
status: read
tags:
  - nonlinear-lifting-line
  - vortex-step-method
  - vortex-lattice-method
  - viscous-inviscid-coupling
  - poststall-aerodynamics
  - Newton-Raphson
  - Legendre-polynomials
  - artificial-viscosity
  - stall-cells
---

> [!abstract] 摘要译述
> 本文研究广义非线性升力线理论在椭圆机翼上的数值算法与求解特性，重点关注近失速与失速后流动。首先，通过对基于环量修正和基于攻角修正两类方法（分别称为 $\Gamma$ 法与 $\alpha$ 法）的深入分析，揭示了二者在失速后的数值行为特征，并证明该耦合框架在失速前具有唯一稳定解，而在失速后会产生多解。其次，证明在 $\alpha$ 法中引入人工耗散（人工黏性）能够有效控制失速后流动区域的求解行为。最后，提出一种强耦合算法，通过 Legendre 多项式展开省去迭代过程中的剖面数据插值阶段。所建模型揭示了失速后流动的演化机理，其预测的失速胞分布模式与多篇关于失速胞形成规律的既有文献相一致。

# 一句话定位

**这是一篇聚焦广义非线性升力线黏性–无黏耦合数值算法机理的基础研究论文：作者以存在解析基准解的椭圆机翼为测试平台，系统剖析 $\Gamma$ 法与 $\alpha$ 法在有效攻角离散、失速后多解分岔及失速胞演化上的本质差异，并提出基于 Legendre 多项式展开与人工黏性稳定的强耦合 Newton–Raphson $\alpha$ 法。**

---

## 1. 问题与动机

在飞行器初步设计阶段，工程师需要一种高效率、高鲁棒性的低阶气动模型，用以快速预测任意平面形状（arbitrary wing planforms）和不同局部雷诺数机翼的完整升力曲线，涵盖线性段、失速前非线性段及失速后段，从而隐式获得最大升力系数 $C_{L_{\max}}$。

既有快速 $C_{L_{\max}}$ 预测方法主要分为两类：

1. **半经验极值判据法**：例如工业界广泛使用的 Valarezo & Chin 方法（用 Hess–Smith 面元法计算表面压力分布，再结合基于局部雷诺数和来流马赫数的半经验压力差关系判定最大升力），以及 Phillips & Alley 方法（基于升力线理论结合固定雷诺数 $3\times 10^6$ 的 CFD 标定经验系数，且局限于线性尖削和线性扭转机翼）。此类方法只针对 $C_{L_{\max}}$ 单点估计，无法预测失速后的气动特性。
2. **非线性升力线理论（Nonlinear Lifting-Line Theory, NLLT）**：以 Prandtl 升力线理论（Lifting-Line Theory, LLT）为基础，将离散化后的无黏势流求解器（如 Weissinger 改进升力线法及 Blackwell 简化得到的涡阶法 Vortex Step Method, VSM）与二维（2D）黏性剖面升力数据库（风洞实验或 CFD 预计算）进行黏性–无黏耦合（Viscous–Inviscid Interaction, VII）。

然而，传统非线性升力线耦合存在三项核心数值瓶颈：

- **$\Gamma$ 法（环量修正法）收敛慢且失速后失效**：经典迭代格式需要极小的亚松弛因子（underrelaxation factor）才能收敛，计算耗时长，且在失速后攻角区往往振荡或发散。
- **$\alpha$ 法（攻角修正法）在最大升力点存在奇异性**：van Dam 提出的 $\alpha$ 法在更新攻角修正量时需要除以局部黏性升力线斜率 $C_{l_{\alpha v}}$，在 $C_{l_{\max}}$ 处斜率为零导致公式失效。
- **松耦合收敛阶数低、失速后解不唯一**：传统松耦合迭代仅为线性收敛，且在失速后斜率变负时，离散误差或微小扰动会触发非唯一解与失速胞（stall cells）分岔，难以稳定控制。

本文旨在系统诊断上述数值机理，并构建一套无需亚松弛、失速前具备二次收敛率、失速后可由人工黏性有效控制的强耦合 $\alpha$ 法。

---

## 2. 理论基准与无黏势流离散

### 2.1 椭圆机翼解析基准

对于展弦比为 $\lambda$ 的椭圆机翼，Prandtl 升力线理论给出其展向各剖面的有效攻角 $\alpha_e$ 处处相等，从而三维（3D）整机升力系数 $C_L(\alpha)$ 等于剖面升力系数 $C_l(\alpha_e)$。对攻角 $\alpha$ 求导得：

$$
\frac{\mathrm{d}C_L}{\mathrm{d}\alpha}
= \frac{\mathrm{d}C_l}{\mathrm{d}\alpha_e}\frac{\mathrm{d}\alpha_e}{\mathrm{d}\alpha}
= a\frac{\mathrm{d}(\alpha - \alpha_i)}{\mathrm{d}\alpha}
= a\left(1 - \frac{\mathrm{d}\alpha_i}{\mathrm{d}C_L}\frac{\mathrm{d}C_L}{\mathrm{d}\alpha}\right)
$$

**通俗解释：** 变量 $\alpha$ 是机翼几何攻角，$\alpha_i$ 是三维翼尖涡引起的诱导下洗角，$\alpha_e = \alpha - \alpha_i$ 是剖面实际感受到的有效攻角，$a = \mathrm{d}C_l/\mathrm{d}\alpha_e$ 是二维剖面升力线斜率。该链式法则说明三维机翼升力随攻角的变化率等于二维斜率乘以有效攻角的增长率，而诱导下洗会削弱有效攻角的增长。

椭圆环量分布对应的均匀诱导下洗角为 $\alpha_i = C_L/(\pi\lambda)$，代入上式解得椭圆机翼三维升力线斜率：

$$
\frac{\mathrm{d}C_L}{\mathrm{d}\alpha} = \frac{a}{1 + a/(\pi\lambda)}
$$

**通俗解释：** 展弦比 $\lambda$ 越小，分母 $1 + a/(\pi\lambda)$ 越大，诱导下洗对升力线斜率的折减越明显；当 $\lambda \to \infty$ 时恢复为二维斜率 $a$。

若引入常数黏性折减因子 $\eta \in [0,1]$，构造线性黏性剖面模型 $a = \eta 2\pi$，原文式 (3) 写作：

$$
C_L(\alpha) = \frac{\eta 2\pi}{1 + 2\eta/\lambda} = \frac{\eta 2\pi\lambda}{\lambda + 2\eta}
$$

**通俗解释：** 该式以常数因子 $\eta$ 模拟线性黏性对升力斜率的削弱，用于检验无黏–黏性耦合算法在线性段的精确性。注：原论文式 (3) 印刷中右端省略了因子 $\alpha$，严格而言该右端表达式为三维线性升力线斜率 $\mathrm{d}C_L/\mathrm{d}\alpha$，乘以 $\alpha$ 后即得文内图 7 验证所用的解析线性升力曲线 $C_L(\alpha) = \frac{\eta 2\pi\lambda}{\lambda + 2\eta}\alpha$。

### 2.2 涡阶法（VSM）与涡格法（VLM）的无黏实现

作者同时实现并验证了两种势流离散求解器：

- **涡阶法（Vortex Step Method, VSM）**：采用 Blackwell 对 Weissinger 改进升力线法的简化形式，适用于中高展弦比的平直翼与后掠翼；展向离散为分段常环量马蹄涡（horseshoe vortices），亦称有限步涡法。
- **涡格法（Vortex Lattice Method, VLM）**：采用 Katz & Plotkin 的标准涡格法公式。

常规 VSM/VLM 将控制点（collocation point）固定在面元 $3/4$ 弦长处，这仅在小攻角近似 $\sin\alpha \approx \alpha$ 下保证二维升力斜率为 $2\pi$。**本文针对大攻角流动调整了控制点位置，确保即使在高攻角下仍保持准确的二维斜率 $2\pi$。**在展弦比 $\lambda = 12.7$ 的椭圆机翼算例中（原文图 1），VSM 与 VLM 在 $\alpha = 0^\circ \text{–} 45^\circ$ 范围内彼此吻合且与理论解析解完全一致。除特别说明外，论文其余部分均采用 VSM 作为底层无黏求解器。

---

## 3. 松耦合算法对比：$\Gamma$ 法与 $\alpha$ 法

### 3.1 $\Gamma$ 法（环量修正法）

#### 3.1.1 Anderson 经典松耦合 $\Gamma$ 法

经典的松耦合 $\Gamma$ 法迭代步骤如下：

1. 假设初始展向环量分布（如椭圆分布）；
2. 根据 Prandtl 升力线诱导下洗积分计算各剖面 $y_n$ 的诱导攻角：

$$
\alpha_i(y_n) = \frac{1}{4\pi V_\infty}\int_{-b/2}^{b/2} \frac{(\mathrm{d}\Gamma/\mathrm{d}y)\,\mathrm{d}y}{y_n - y}
$$

**通俗解释：** $V_\infty$ 是来流速度，$b$ 是翼展，$\Gamma(y)$ 是展向环量分布。展向环量的变化率 $\mathrm{d}\Gamma/\mathrm{d}y$ 代表拖出自由涡（trailing vorticity）的强度，通过 Biot–Savart 定律沿翼展积分得到 $y_n$ 处的诱导下洗角 $\alpha_i(y_n)$。

3. 计算有效攻角并插值获取二维黏性剖面升力系数：

$$
\alpha_e = \alpha - \alpha_i \Rightarrow C_{l_{\mathrm{vi}}}(\alpha_e)
$$

**通俗解释：** 用几何攻角减去诱导下洗角得到剖面局部有效攻角 $\alpha_e$，据此从二维实验或 CFD 极曲线数据库中查表插值出黏性升力系数 $C_{l_{\mathrm{vi}}}$。

4. 用 Kutta–Joukowski 定理计算新环量分布：

$$
\Gamma = \frac{1}{2}V_\infty c C_{l_{\mathrm{vi}}}
$$

**通俗解释：** $c$ 为剖面弦长。该式把二维黏性升力系数直接换算为对应的剖面束缚涡环量 $\Gamma$，实现黏性信息向势流环量的回传。

5. 采用亚松弛更新环量，重复步骤 2–5 直至所有站位满足 $|\Gamma_{\mathrm{new}} - \Gamma_{\mathrm{old}}| \le \epsilon$：

$$
\Gamma_{\mathrm{input}} = \Gamma_{\mathrm{old}} + d(\Gamma_{\mathrm{new}} - \Gamma_{\mathrm{old}})
$$

**通俗解释：** $d \in (0,1]$ 为亚松弛因子。若直接全量更新（$d=1$）极易发散，Anderson 算法需要取 $d = 0.05$ 并迭代数百次（至机器精度约需 650 步）才能在失速前收敛，而在失速后完全无法可靠收敛。

#### 3.1.2 Chattot 线性化 $\Gamma$ 法与人工黏性

Chattot 从无量纲化的 Prandtl 积分微分方程出发：

$$
\Gamma(y) = \frac{1}{2}c(y)C_l\bigl[\alpha - \alpha_{0l}(y) + \arctan(w_{\mathrm{ind}}(y))\bigr]
$$

**通俗解释：** $\alpha_{0l}(y)$ 为剖面零升攻角，$w_{\mathrm{ind}}(y)$ 为无量纲诱导下洗速度（向上为正，故下洗时为负）。该方程将 Kutta–Joukowski 环量与非线性二维升力曲线直接耦合在同一积分微分方程中，并保留了 $\arctan(w_{\mathrm{ind}})$ 以适应较大诱导速度。

诱导速度与有效攻角定义为：

$$
w_{\mathrm{ind}}(y_n) = -\frac{1}{4\pi}\int_{-1}^{1}\frac{\Gamma'(\eta)\,\mathrm{d}\eta}{y_n - \eta},
\qquad
\alpha_e = \alpha + \arctan(w_{\mathrm{ind}}(y))
$$

**通俗解释：** 翼展无量纲化至 $[-1, 1]$，诱导速度由环量导数 $\Gamma'(\eta)$ 沿展向做 Cauchy 主值积分求得，再通过反正切折算为有效攻角偏移。

沿展向采用余弦加密布置控制节点 $y_j$ 与中点积分点 $\eta_k$：

$$
y_j = -\cos\!\left(\frac{j - 1}{jx - 1}\pi\right), \quad j = 1,\dots,jx;
\qquad
\eta_k = -\cos\!\left(\frac{k - 1/2}{jx - 1}\pi\right), \quad k = 1,\dots,jx - 1
$$

**通俗解释：** $jx$ 为展向节点总数。余弦分布在翼尖 $y = \pm 1$ 附近自动加密网格，同时使积分点 $\eta_k$ 严格交错在控制点 $y_j$ 之间，避免奇异核 $1/(y_j - \eta_k)$ 出现除零奇异性。

对控制方程做局部 Newton 线性化：

$$
\Gamma_j + \Delta\Gamma_j = \frac{1}{2}c_j\left(C_{l_j} + \frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha}\Delta\alpha_e\right)
$$

**通俗解释：** 在当前迭代态将非线性剖面升力 $C_l(\alpha_e)$ 一阶泰勒展开，把环量增量 $\Delta\Gamma_j$ 与有效攻角增量 $\Delta\alpha_e$ 线性关联起来。

其中有效攻角与局部诱导速度增量仅保留本站位环量增量 $\Delta\Gamma_j$ 的主对角贡献：

$$
\Delta\alpha_e = \frac{\Delta w_{\mathrm{ind}_j}}{1 + w_{\mathrm{ind}_j}^2},
\qquad
\Delta w_{\mathrm{ind}_j} = -\frac{1}{4\pi}\left(\frac{1}{y_j - \eta_{j-1}} - \frac{1}{y_j - \eta_j}\right)\Delta\Gamma_j = a_j\Delta\Gamma_j
$$

**通俗解释：** $a_j$ 衡量第 $j$ 站位单位环量变化对本站位诱导速度的影响系数。由于 $\eta_{j-1} < y_j < \eta_j$，括号内两项相减恒为正，故 $a_j < 0$（增加环量会增强本处向下诱导速度，从而减小有效攻角）。

整理得到逐站位递增扫描（Gauss–Seidel 风格）的迭代格式及更新律：

$$
\left(1 - \frac{1}{2}c_j\frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha}\frac{a_j}{1 + w_{\mathrm{ind}_j}^2}\right)\frac{\Delta\Gamma_j}{\omega} = \frac{1}{2}c_j C_{l_j} - \Gamma_j^n,
\qquad
\Gamma_j^{n+1} = \Gamma_j^n + \Delta\Gamma_j
$$

**通俗解释：** $\omega$ 为松弛因子。失速前 $\mathrm{d}C_{l_j}/\mathrm{d}\alpha > 0$ 且 $a_j < 0$，因此左端系数大于 $1$，格式天然对角占优且收敛到唯一解；但在失速后 $\mathrm{d}C_{l_j}/\mathrm{d}\alpha < 0$，左端第二项变负，削弱甚至破坏对角占优，导致解不再唯一且迭代失稳。

为在失速后恢复对角占优并耦合相邻展向站位，Chattot 引入人工黏性系数 $\mu$，原文式 (17)–(18) 给出：

$$
\left(1 - \frac{1}{2}c_j\frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha}\frac{a_j}{1 + w_{\mathrm{ind}_j}^2 + 2\mu}\right)\frac{\Delta\Gamma_j}{\omega}
= \frac{1}{2}c_j C_{l_j} - \Gamma_j^n + \mu(\Gamma_{j+1}^n - 2\Gamma_j^n + \Gamma_{j-1}^{n+1})
$$

**通俗解释：** 右端新增的 $\mu(\Gamma_{j+1}^n - 2\Gamma_j^n + \Gamma_{j-1}^{n+1})$ 是环量沿展向的二阶差分扩散项，用来抑制失速后相邻展向站位之间的高频锯齿振荡。注：原论文式 (17) 排版中将 $+2\mu$ 印在了分母 $1 + w_{\mathrm{ind}_j}^2 + 2\mu$ 内；按 Chattot [16] 原推导，隐式化 $-2\mu\Gamma_j^{n+1}$ 移项至左端后，$+2\mu$ 应位于分式外的主对角项 $1 + 2\mu - \frac{1}{2}c_j\frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha}\frac{a_j}{1+w_{\mathrm{ind}_j}^2}$ 上，这与下式 (18) 给出的对角占优阈值严格匹配。

人工黏性系数的下界条件为：

$$
\mu \ge \max\!\left(\frac{1}{4}c_j\frac{\mathrm{d}C_{l_j}}{\mathrm{d}\alpha}\frac{a_j}{1 + w_{\mathrm{ind}_j}^2},\; 0\right)
$$

**通俗解释：** 失速前 $\mathrm{d}C_{l_j}/\mathrm{d}\alpha > 0$ 且 $a_j < 0$，第一项为负，故取 $\mu = 0$（不引入多余耗散）；进入失速后负斜率段时，乘积转为正值，$\mu$ 自动开启以保证左端对角系数不低于 $1$。

在椭圆机翼（$\lambda = 12.75$，200 面元，解析黏性剖面 $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$）对比中（原文图 2–3）：Chattot 法在配合较小亚松弛因子和人工黏性后，能在整个 $0^\circ \text{–} 90^\circ$ 攻角区间精确跟踪解析解，在 $\alpha = 40^\circ$ 时约 300 步降至 $10^{-10}$（约 400 步至机器零）；而 Anderson 法在 $\alpha = 40^\circ$ 需超过 500 步才至 $10^{-10}$（约 650 步至机器零），失速前即存在明显升力偏移，失速后在 $\alpha > 50^\circ$ 剧烈振荡崩溃。此外，理论预测椭圆机翼所有剖面应同时失速，但数值离散误差叠加非线性耦合使 Anderson 法在翼根附近率先失速并沿展向传播。

---

### 3.2 $\alpha$ 法与有效攻角 $\alpha_e$ 的离散化分析

#### 3.2.1 van Dam 原始 $\alpha$ 法及其奇异性

van Dam 的 $\alpha$ 法在改进 Weissinger 无黏求解器中通过调整控制点位置使无黏升力线斜率等于局部黏性剖面斜率 $C_{l_{\alpha v}}$，其迭代步为：

1. 由无黏求解器输出的 $C_{l_{\mathrm{inv}}}$ 反算有效攻角：

$$
\alpha_e = \frac{C_{l_{\mathrm{inv}}}}{C_{l_{\alpha v}}} + \alpha_{0l} - \Delta\alpha
$$

**通俗解释：** $\Delta\alpha$ 是施加在剖面上的黏性攻角修正量（类似于有效弯度/攻角折减），该式从无黏升力系数反推出当前黏性剖面对应的有效攻角。

2. 用有效攻角插值黏性升力系数：

$$
\alpha_e = \alpha - \alpha_i \Rightarrow C_{l_{\mathrm{vi}}}(\alpha_e)
$$

**通俗解释：** 将上述有效攻角代入二维黏性数据库得到目标黏性升力 $C_{l_{\mathrm{vi}}}$。

3. 计算各剖面的攻角修正量并更新 Weissinger 求解器输入攻角，直至 $|C_{l_{\mathrm{vi}}} - C_{l_{\mathrm{inv}}}| \le \epsilon$：

$$
\Delta\alpha = \frac{C_{l_{\mathrm{vi}}} - C_{l_{\mathrm{inv}}}}{C_{l_{\alpha v}}}
$$

**通俗解释：** 将黏性升力与无黏升力之差除以局部斜率 $C_{l_{\alpha v}}$，折算为所需的攻角修正量。然而当攻角接近最大升力点 $\alpha_{C_{l_{\max}}}$ 时，真实翼型极曲线斜率 $C_{l_{\alpha v}} \to 0$，分母趋零导致该式失去意义。

#### 3.2.2 本文改进的 van Dam $\alpha$ 法（以 $2\pi$ 替代 $C_{l_{\alpha v}}$）

本文提出用常数理论无黏斜率 $2\pi$ 统一替代式中的 $C_{l_{\alpha v}}$，同时定位 VSM 控制点使其二维无黏升力斜率严格为 $2\pi$。该改写既完全消除了算法对具体翼型局部斜率的依赖，也根除了 $C_{l_{\max}}$ 处的除零奇异性。在黏性与无黏升力收敛相等时：

$$
C_{l_{\mathrm{vi}}} = C_{l_{\mathrm{inv}}} = 2\pi(\alpha - \Delta\alpha - \alpha_i)
$$

**通俗解释：** 施加黏性攻角折减 $\Delta\alpha$ 后，无黏求解器看到的有效攻角是 $\alpha - \Delta\alpha - \alpha_i$，产生的无黏升力 $2\pi(\alpha - \Delta\alpha - \alpha_i)$ 恰好与真实黏性升力 $C_{l_{\mathrm{vi}}}$ 相等（见原文图 4 的几何解释）。

由此直接反解出有效攻角 $\alpha_e$ 的代数表达式：

$$
\alpha - \alpha_i = \alpha_e = \frac{C_{l_{\mathrm{inv}}}}{2\pi} + \Delta\alpha
$$

**通俗解释：** 真实三维流动中的剖面有效攻角 $\alpha_e = \alpha - \alpha_i$ 只需由无黏升力 $C_{l_{\mathrm{inv}}}/(2\pi)$ 加上当前黏性修正角 $\Delta\alpha$ 即可一步算出，完全无需显式计算诱导下洗积分或 Fourier 展开。

#### 3.2.3 三种有效攻角离散求法的精度与网格收敛性对比

为检验上述公式的数值优势，作者将三种 $\alpha_e$ 计算方案在 $\alpha = 20^\circ$ 的椭圆机翼上进行对比：

1. **Prandtl 单翼方程 Fourier 级数法（Monoplan）**：将环量展为 $N$ 项正弦级数并求解系数 $A_N$：

$$
\Gamma(\phi) = 2bV_\infty \sum_{n=1}^{N} A_n \sin(n\phi),
\qquad
\frac{y}{b/2} = -\cos(\phi)
$$

**通俗解释：** 通过三角变量代换 $\phi = \arccos(-2y/b)$ 把展向坐标映射到 $[0,\pi]$，将环量分布表示为全局正弦基函数的线性组合，再由已知 $\Gamma(\phi)$ 反解线性方程组得到 Fourier 系数 $A_n$。

对应的诱导攻角为：

$$
\alpha_i(\phi) = \frac{\sum n A_n \sin(n\phi)}{n\sin(\phi)}
$$

**通俗解释：** 利用 Glauert 积分把奇异下洗积分解析化为级数求和，从而得到每个展向站位的诱导下洗角。（注：原论文式 (25) 分母多印了一个与求和指标同名的 $n$，标准 Prandtl 单翼方程中分母应为 $\sin(\phi)$，分子为 $\sum_{n=1}^N n A_n \sin(n\phi)$。）

2. **Anderson 中点梯形数值积分法**：对式 (4) 中的诱导下洗积分直接采用中点梯形法则数值求积。
3. **本文改进的 van Dam 代数公式**：直接使用 $\alpha_e = C_{l_{\mathrm{inv}}}/(2\pi) + \Delta\alpha$，无需显式知晓 $\Gamma(\phi)$ 的导数或级数系数。

![[assets/gallay-2015-nonlinear-gll/论文中图6_有效迎角网格收敛性对比.png]]

图 6 的面元数敏感性研究（$n$ 从数十增至 500，$\alpha = 20^\circ$）揭示了关键数值差异：

- **翼根处（$y/s = 0$）**：三种方法均随网格加密而收敛；改进 van Dam 法比理论值仅偏低 $0.5\%$，而 Monoplan 法和 Anderson 法分别高估约 $2\%$ 和 $3\%$。
- **翼尖处（$y/s = 1$）**：由于翼尖诱导速度场存在奇异不连续性，Monoplan 法随加密不断向下偏离，Anderson 中点梯形积分法更是发散至高达 $60^\circ$（相对理论值误差高达 $150\%$），这也直接解释了图 2 中 Anderson $\Gamma$ 法在椭圆机翼大攻角下出现偏移和失速后溃败的根本原因；**唯有改进 van Dam 法随面元加密单调收敛至有界解，并逼近解析理论值（误差仅 $0.5\%$）**。

---

## 4. 失速后多解性与失速胞（Stall Cells）现象

将采用改进 van Dam $\alpha_e$ 公式的松耦合 $\alpha$ 法应用于椭圆机翼（$\lambda = 12.75$，$n = 200$ 面元）：

1. **线性黏性剖面 $C_{l_{\mathrm{vi}}} = \eta 2\pi\alpha$（$\eta = 1, 0.8$）**：原文图 7 表明，改进 $\alpha$ 法与原始 van Dam 法在 $\alpha = 0^\circ \text{–} 15^\circ$ 内均与解析解完全吻合。
2. **非线性失速剖面 $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$**：原文图 8 显示，失速前松耦合 $\alpha$ 法与解析曲线高度一致，但失速后虽能收敛至机器零残差，其收敛解却偏离椭圆机翼的均匀解析解；相反，若将离散 $\alpha_e$ 替换为椭圆机翼的解析下洗关系（$\alpha_i = C_l/(\pi\lambda)$，原文此处简写为 $\alpha_e = C_l/\pi\lambda$），松耦合算法即可准确追踪解析解。这说明失速后偏离并非 $\alpha$ 迭代本身错误，而是离散误差在负斜率段激发了物理上同样满足方程的另一非均匀解分支。
3. **扰动稳定性测试与失速胞形成**：在半展长 $y/s = 0.10$、$0.50$ 和 $0.75$ 三个位置分别对 $\alpha_e$ 施加微小初始扰动：
   - **失速前线性段（$\alpha = 30^\circ$，原文图 9）**：所有位置的扰动都在 25 次迭代内被迭代格式完全抹平，收敛回唯一的光滑椭圆分布解。
   - **近失速区（$\alpha = 52.7^\circ$，图 10）**：微小扰动会立即触发局部失速并沿展向传播，形成清晰的周期性**失速胞（stall cells）**。并且最终解依赖扰动施加位置：$y/s = 0.1$ 触发向右传播，$y/s = 0.5$ 触发向左右两侧双向传播，$y/s = 0.75$ 触发向左传播。尽管所需迭代次数增至 $1000 \text{–} 2000$ 步，但每种模式均能收敛至机器零残差。这一现象与 Weihs & Katz、Winkelman & Barlow 及 Spalart 观察和理论分析的三维失速胞结构高度一致。

![[assets/gallay-2015-nonlinear-gll/论文中图10_近失速扰动与失速胞传播.png]]

---

## 5. 强耦合算法与 Legendre 多项式无插值构造

借鉴 1970 年代边界层黏性–无黏强耦合思想，作者不再像松耦合那样在无黏模块与黏性模块间交替显式传递 $\Delta\alpha$ 与 $C_{l_{\mathrm{vi}}}$（原文图 11），而是将无黏升力方程与线性化后的黏性修正方程联立为统一的增广方阵系统，用 Newton–Raphson 方法同步求解。

### 5.1 椭圆机翼解析强耦合模型

以解析黏性剖面 $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha_e)$ 为例，无黏升力系数与有效攻角分别满足：

$$
C_{l_{\mathrm{inv}}} = \frac{2\pi(\alpha - \Delta\alpha)}{1 + 2/\lambda},
\qquad
\alpha_e = \frac{\alpha - \Delta\alpha}{1 + 2/\lambda} + \Delta\alpha
$$

**通俗解释：** 第一式将攻角折减 $\Delta\alpha$ 代入椭圆机翼无黏升力公式；第二式把 $C_{l_{\mathrm{inv}}}/(2\pi)$ 代入 $\alpha_e = C_{l_{\mathrm{inv}}}/(2\pi) + \Delta\alpha$，建立了未知量 $\alpha_e$ 与 $\Delta\alpha$ 之间的第一条线性关系。

将未知量 $\alpha_e, \Delta\alpha$ 移至左端：

$$
\alpha_e - \left(1 - \frac{1}{1 + 2/\lambda}\right)\Delta\alpha = \frac{\alpha}{1 + 2/\lambda}
$$

**通俗解释：** 这是联立系统的第一行线性方程，完全来源于无黏三维升力线关系，没有任何非线性项。

第二条关系来自黏性修正定义 $\Delta\alpha = \alpha_e - C_{l_{\mathrm{vi}}}(\alpha_e)/(2\pi)$：

$$
\Delta\alpha = \frac{2\pi\alpha_e - \pi\sin(2\alpha_e)}{2\pi}
$$

**通俗解释：** 分子是理想无黏升力 $2\pi\alpha_e$ 与真实黏性升力 $\pi\sin(2\alpha_e)$ 之差，除以 $2\pi$ 即得到所需的黏性攻角折减量 $\Delta\alpha$。

在第 $n$ 步对非线性项 $\sin(2\alpha_e)$ 做一阶泰勒展开：

$$
\sin(2\alpha_e^{n+1}) = \sin(2\alpha_e^n) + 2\cos(2\alpha_e^n)(\alpha_e^{n+1} - \alpha_e^n)
$$

**通俗解释：** 在当前估计值 $\alpha_e^n$ 附近用切线局部替代正弦曲线，从而把非线性黏性关系转化为关于下一步未知量 $\alpha_e^{n+1}$ 的线性方程。

移项整理后原文式 (31) 写为：

$$
\bigl(1 - \cos(2\alpha_e^{n+1})\bigr)\alpha_e^{n+1} - \Delta\alpha = \frac{1}{2}\sin(2\alpha_e^n) - \alpha_e^n\cos(2\alpha_e^n)
$$

**通俗解释：** 该式将线性化后的黏性方程整理为未知量在左端、已知截距在右端的标准形式。（注：原文式 (31) 左端括号内误将已知态 $\cos(2\alpha_e^n)$ 印为 $\cos(2\alpha_e^{n+1})$，在紧接着的矩阵方程 (32) 中已正确写为 $\cos(2\alpha_e^n)$。）

联立无黏与黏性两行方程得到 $2\times 2$ 强耦合线性系统：

$$
\begin{bmatrix}
1 & \left(\dfrac{1}{1 + 2/\lambda} - 1\right) \\[8pt]
1 - \cos(2\alpha_e^n) & -1
\end{bmatrix}
\begin{bmatrix}
\alpha_e^{n+1} \\[4pt]
\Delta\alpha^{n+1}
\end{bmatrix}
=
\begin{bmatrix}
\dfrac{\alpha}{1 + 2/\lambda} \\[8pt]
\dfrac{1}{2}\sin(2\alpha_e^n) - \alpha_e^n\cos(2\alpha_e^n)
\end{bmatrix}
$$

**通俗解释：** 每步直接求解该 $2\times 2$ 线性方程组同步更新有效攻角和黏性修正角。原文图 12（$\lambda = 12.75$，$\alpha = 40^\circ$）显示，该解析强耦合算法仅用 **5 次迭代**即达到机器零残差（$\sim 10^{-14}$），而松耦合 $\alpha$ 法需 16 次、Chattot $\Gamma$ 法需 400 次、Anderson $\Gamma$ 法需 650 次。

### 5.2 一般机翼的离散强耦合格式与 Legendre 多项式展开

推广到由 $n$ 个展向面元离散的任意机翼，无黏 VSM/VLM 方程与黏性修正方程分别写作原文式 (33) 和 (34)：

$$
\begin{bmatrix}
I_{11}\Gamma_1 + I_{12}\Gamma_2 + \dots + I_{1n}\Gamma_n \\
\vdots \\
I_{n1}\Gamma_1 + I_{n2}\Gamma_2 + \dots + I_{nn}\Gamma_n
\end{bmatrix}
=
\begin{bmatrix}
\sin(\alpha - \Delta\alpha_1) \\
\vdots \\
\sin(\alpha - \Delta\alpha_n)
\end{bmatrix}
$$

**通俗解释：** $I_{ij}$ 是第 $j$ 个马蹄涡对第 $i$ 个控制点的无黏空气动力影响系数（Aerodynamic Influence Coefficient, AIC）矩阵元素。右端 $\sin(\alpha - \Delta\alpha_i)$ 表示施加局部黏性攻角修正 $\Delta\alpha_i$ 后，控制点处的无穿透法向速度边界条件。

$$
\begin{bmatrix}
\Delta\alpha_1 \\
\vdots \\
\Delta\alpha_n
\end{bmatrix}
=
\begin{bmatrix}
\dfrac{C_{l_{\mathrm{vi},1}} - C_{l_{\mathrm{inv},1}}}{2\pi} \\
\vdots \\
\dfrac{C_{l_{\mathrm{vi},n}} - C_{l_{\mathrm{inv},n}}}{2\pi}
\end{bmatrix}
=
\begin{bmatrix}
\dfrac{C_{l_{\mathrm{vi},1}} - 2\Gamma_1/(c_1 V_\infty)}{2\pi} \\
\vdots \\
\dfrac{C_{l_{\mathrm{vi},n}} - 2\Gamma_n/(c_n V_\infty)}{2\pi}
\end{bmatrix}
$$

**通俗解释：** 利用 $C_{l_{\mathrm{inv},i}} = 2\Gamma_i/(c_i V_\infty)$，将黏性修正角与环量及二维黏性升力联系起来，与无黏方程合起来构成以 $2n$ 维向量 $X = [\Gamma_1,\dots,\Gamma_n,\Delta\alpha_1,\dots,\Delta\alpha_n]^T$ 为未知量的非线性方程组 $F(X) = 0$。（注：原论文在 Sec. V.B 式 (34)、(38) 与 (39) 中沿用了松耦合步进更新的符号形式，同时文中改写有效攻角为 $\alpha_e = C_{l_{\mathrm{inv}}}/(2\pi) - \Delta\alpha$，与 Sec. IV.C 式 (23) 的 $+\Delta\alpha$ 及 Sec. V.A 式 (29) 的 $\Delta\alpha = \alpha_e - C_{l_{\mathrm{vi}}}/(2\pi)$ 存在符号与总量/增量记法差异，阅读代码复现时需以无穿透边界条件与 $C_{l_{\mathrm{inv}}} = C_{l_{\mathrm{vi}}}(\alpha_e)$ 恒等式统一核对符号。）

对该 $2n$ 维非线性系统采用标准 Newton–Raphson 迭代求解：

$$
X_{n+1} = X_n - \bigl[F'(X_n)\bigr]^{-1} F(X_n) = X_n - J^{-1}(X_n)F(X_n)
$$

**通俗解释：** $F(X_n)$ 是当前迭代步的 $2n$ 维残差向量，$J(X_n)$ 是对应的 $2n\times 2n$ Jacobian 矩阵。每一步用 Jacobian 的逆映射残差以获得全局耦合的牛顿更新步。

针对黏性剖面数据 $C_{l_{\mathrm{vi}}}(\alpha_e)$ 的引入方式，论文设计并比较了两种离散强耦合实现：

1. **带插值的强耦合算法（strongly）**：仍保留内外双循环——外循环根据当前有效攻角查表插值更新 $C_{l_{\mathrm{vi}}}$，内循环求解非线性系统。在单个内循环步中，将插值得到的 $C_{l_{\mathrm{vi}}}$ 视作常数（其对 $\Gamma, \Delta\alpha$ 的导数置零）。测试发现，内循环仅执行 **1 次** Newton–Raphson 迭代即可收敛至与多次内迭代相同的最终解。
2. **基于 Legendre 级数的“全强耦合”算法（strongly-Leg.）**：为彻底消除外循环插值并获得精确的黏性升力解析导数，作者利用 Gauss–Legendre 数值求积将任意离散二维升力曲线表示为 $N$ 阶 Legendre 多项式级数：

$$
C_{l_{\mathrm{vi}}}(\alpha_e) = \sum_{k=0}^{N} w_k P_k(\alpha_e),
\qquad
w_k = \frac{2}{(1 - x_i)^2 [P'(x_i)]^2}
$$

**通俗解释：** $P_k(\cdot)$ 为 $k$ 阶 Legendre 多项式，$x_i$ 为 Gauss 插值节点。通过将离散极曲线拟合为全局光滑正交多项式级数，不仅可任意求值，还可直接解析求导 $\mathrm{d}C_{l_{\mathrm{vi}}}/\mathrm{d}\alpha_e = \sum_{k=0}^{N} w_k P_k'(\alpha_e)$ 并写入 Jacobian 矩阵。注：原文式 (37) 给出的是 Gauss–Legendre 求积权重的标准形式（且分母通常写作 $(1 - x_i^2)[P_N'(x_i)]^2$），实际计算正交展开系数时需先将攻角区间映射至 $[-1,1]$ 并按 $c_k = \frac{2k+1}{2}\sum_i W_i C_{l_{\mathrm{vi}}}(x_i)P_k(x_i)$ 投影求得。

将 $\alpha_e = \Gamma_i/(\pi V_\infty c_i) - \Delta\alpha_i$ 代入式 (34) 右端，原文式 (38) 写作：

$$
\begin{bmatrix}
\dfrac{C_{l_{\mathrm{vi},1}} - 2\Gamma_1/(c_1 V_\infty)}{2\pi} \\
\vdots \\
\dfrac{C_{l_{\mathrm{vi},n}} - 2\Gamma_n/(c_n V_\infty)}{2\pi}
\end{bmatrix}
=
\begin{bmatrix}
\sum_{k=0}^{N} w_k P_k\!\bigl(\Gamma_1/(\pi V_\infty c_1) - \Delta\alpha_1\bigr) \\
\vdots \\
\sum_{k=0}^{N} w_k P_k\!\bigl(\Gamma_n/(\pi V_\infty c_n) - \Delta\alpha_n\bigr)
\end{bmatrix}
$$

**通俗解释：** 该替换把查表操作变成关于系统未知量 $\Gamma_i, \Delta\alpha_i$ 的闭式显函数，从而使整个黏性–无黏耦合系统只需运行一次单一的 Newton–Raphson 循环即可完全求解。（注：式 (38) 左右两端排版上将 $C_{l_{\mathrm{vi}}}$ 级数展开直接写在了整个分式右端，实际如后文式 (39)–(40) 所示，Legendre 级数仅替代其中的 $C_{l_{\mathrm{vi},i}}$ 项并仍保留 $1/(2\pi)$ 与 $-\Gamma_i/(\pi V_\infty c_i)$ 项。）

在真实翼型数据 **Lovell 机翼剖面升力曲线**上的逼近精度测试（原文图 13 与表 1，$\alpha = 12^\circ$ 处相对插值误差）表明：$N=5$ 时误差为 $20.3\%$，$N=10$ 时为 $3.45\%$，$N=20$ 时为 $0.48\%$，$N=40$ 时降至 $0.02\%$；因此论文其余算例统一选取 $N = 40$ 项。

![[assets/gallay-2015-nonlinear-gll/论文中图15_失速前后强弱耦合收敛对比.png]]

图 15 展示了松耦合（`loosely`）、带插值强耦合（`strongly`）和全强耦合 Legendre 算法（`strongly-Leg.`）在椭圆机翼上的残差收敛历程：

- **失速前（左图，$\alpha = 15^\circ$）**：强耦合算法展现出显著的二次收敛速率，约 7 次迭代即降至 $10^{-10}$，而另外两条线性收敛曲线分别需要约 25 次与 28 次迭代。（注：原论文图 15 左图图例将三角形标记标为 `loosely`、圆形标记标为 `strongly-Leg.`，但结合原文引言第 1784 页明确结论“强耦合算法在失速前通过二次收敛超越松耦合算法”以及图 12 的对照结果，左图中最快达到 $10^{-10}$ 的 7 步二次收敛曲线对应全强耦合算法，疑似原图左子图图例符号存在误标。）
- **失速后（右图，$\alpha = 65^\circ$）**：牛顿类强耦合方法初期受到收敛半径（radius of convergence）初始化限制，在前约 85 步（`strongly`）或 20 步（`strongly-Leg.`）出现残差振荡；一旦越过初始振荡进入收敛域，`strongly` 迅速恢复近二次收敛斜率，在约 140 步率先降至 $10^{-10}$，`strongly-Leg.` 在约 198 步收敛，均快于 `loosely` 的约 225 步。
- **失速后多解表现（原文图 14、16）**：三种算法在失速前完全一致；在未加人工黏性的失速后区，三者虽都收敛到机器零，但收敛到互不相同的失速胞分支，且 $\alpha$ 法的展向环量分布整体比 Anderson $\Gamma$ 法更光滑。

---

## 6. 强耦合 $\alpha$ 法的人工黏性稳定化

为消除失速后的多解漂移并使离散解回归理论解析解，作者参照 Chattot 在 $\Gamma$ 法中的思路，在全强耦合 Legendre $\alpha$ 法的黏性残差方程中引入展向二阶人工黏性项：

$$
F_i(\mathbf{\Gamma}, \mathbf{\Delta\alpha})
= \Delta\alpha_i - \frac{C_{l_{\mathrm{vi},i}}}{2\pi} + \frac{\Gamma_i}{\pi V_\infty c_i}
- \mu_i(\Delta\alpha_{i-1} - 2\Delta\alpha_i + \Delta\alpha_{i+1})
$$

**通俗解释：** 残差方程 $F_i = 0$ 中新增的 $-\mu_i(\Delta\alpha_{i-1} - 2\Delta\alpha_i + \Delta\alpha_{i+1})$ 对相邻展向站位的黏性攻角修正量施加拉普拉斯平滑（人工耗散），防止某一站位率先陷入深度失速而拉动周边形成非物理的锯齿或离散诱发失速胞。

系数 $\mu_i$ 的选取准则是保证 Jacobian 矩阵中黏性修正对角导数不小于其对环量的导数（即 $\partial F_i / \partial \Delta\alpha_i \ge \partial F_i / \partial \Gamma_i$），代入 $C_{l_{\mathrm{vi},i}} = \sum_{k=0}^{N} w_k P_k(\alpha_{e,i})$ 求导后得到局部人工黏性下界：

$$
\mu_i \ge \max\!\left(0,\; -\frac{1}{2}\left[\frac{1}{2\pi}\sum_{k=0}^{N} w_k P_k'\cdot\left(\frac{1}{\pi V_\infty c_i} + 1\right) - \left(\frac{1}{\pi V_\infty c_i} - 1\right)\right]\right)
$$

**通俗解释：** $\sum_{k=0}^N w_k P_k'$ 即为局部二维黏性升力线斜率 $\mathrm{d}C_{l_{\mathrm{vi},i}}/\mathrm{d}\alpha_e$。失速前该斜率为正且较大，方括号内通常为正，经负号后取 $\max(0, \cdot)$ 得到 $\mu_i = 0$；当进入失速后斜率变负时，方括号转负，公式自动给出一个正的最小人工黏性系数 $\mu_i$ 以维持 Jacobian 对角占优。

![[assets/gallay-2015-nonlinear-gll/论文中图17_人工黏性对失速后升力曲线的修正.png]]

图 17 与原文图 18 的验证结果显示：

- **失速后曲线恢复**：不加人工黏性时，升力曲线在 $\alpha > 65^\circ$ 后明显偏离并停留在高位平台（$C_L \approx 2.4 \text{–} 2.7$）；加入人工黏性后，曲线在整个 $0^\circ \text{–} 90^\circ$ 范围内紧密贴合理论解析曲线，展向环量分布也明显更光滑（原文图 18）。
- **人工耗散带来的模型偏差**：由于人工黏性项直接留在稳态残差方程 $F_i(\mathbf{\Gamma}, \mathbf{\Delta\alpha}) = 0$ 的右端，并非纯粹的迭代预条件项，因此会轻微改变方程的真实稳态解——图 17 中在 $\alpha > 60^\circ$（特别是接近 $80^\circ \text{–} 90^\circ$）以及失速峰顶附近可以看到与理论解之间存在小幅偏差。

---

## 7. 实验设置与核心定量结果汇总

本文属于纯粹的数值算法与理论机理研究，**未包含三维风洞实验或三维雷诺平均 Navier–Stokes（Reynolds-Averaged Navier–Stokes, RANS）整机对比算例**；全部数值实验基于解析基准椭圆机翼和一组二维真实剖面逼近测试：

| 算例 / 测试项 | 几何与离散设置 | 二维剖面输入 | 核心定量结果 |
|---|---|---|---|
| 无黏势流基准（图 1） | 椭圆机翼，$\lambda = 12.7$，VSM vs VLM，修正控制点位置 | 无黏 $2\pi$ 斜率 | $\alpha \in [0^\circ, 45^\circ]$ 内 VSM 与 VLM 均与解析解一致 |
| 有效攻角网格收敛（图 5–6） | 椭圆机翼，$\alpha = 20^\circ$，$n$ 增至 $500$ 面元 | 无黏基准 | 翼根误差：改进 van Dam $-0.5\%$，Monoplan $+2\%$，Anderson $+3\%$；翼尖误差：仅改进 van Dam 收敛（$0.5\%$），Anderson 达 $150\%$（发散至 $60^\circ$） |
| $\Gamma$ 法对比（图 2–3、12） | 椭圆机翼，$\lambda = 12.75$，$n = 200$ | $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$ | $\alpha = 40^\circ$ 至机器零迭代数：Anderson $\approx 650$（$d=0.05$，失速后溃败），Chattot $\approx 400$（加人工黏性后全攻角准确） |
| 解析强耦合收敛（图 12） | 椭圆机翼，$\lambda = 12.75$，$\alpha = 40^\circ$ | $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$ | 机器零迭代数：解析强耦合 **5** 次，松耦合 $\alpha$ 法 **16** 次，Chattot **400** 次，Anderson **650** 次 |
| 扰动与失速胞测试（图 9–10） | 椭圆机翼，$\lambda = 12.75$，$n = 200$，扰动位于 $y/s = 0.1, 0.5, 0.75$ | $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$ | $\alpha = 30^\circ$ 时 25 步内抹平扰动恢复唯一解；$\alpha = 52.7^\circ$ 时分别诱发右传、双传、左传失速胞，经 $1000 \text{–} 2000$ 步收敛至不同机器零解 |
| Legendre 逼近精度（表 1、图 13） | Lovell 机翼二维剖面升力曲线，$\alpha = 12^\circ$ | 离散实验/CFD 极曲线 | 相对误差：$N=5 \to 20.3\%$，$N=10 \to 3.45\%$，$N=20 \to 0.48\%$，$N=40 \to 0.02\%$ |
| 离散强弱耦合收敛（图 15） | 椭圆机翼，$\lambda = 12.75$，$n = 200$，$N = 40$ | $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$ | $\alpha = 15^\circ$（失速前）：二次收敛约 7 步至 $10^{-10}$（线性法需 25–28 步）；$\alpha = 65^\circ$（失速后）：`strongly` 约 140 步，`strongly-Leg.` 约 198 步，`loosely` 约 225 步 |
| 人工黏性修正（图 17–18） | 椭圆机翼，$\lambda = 12.75$，$N = 40$，强耦合 Legendre $\alpha$ 法 | $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$ | 消除 $\alpha > 65^\circ$ 失速后高估平台并平滑展向环量，但因改变稳态残差在 $\alpha > 60^\circ$ 存在轻度模型偏差 |

---

## 8. 关键贡献

1. **揭示有效攻角离散误差是失速后溃败的关键诱因**：证明了 Anderson 中点梯形积分在翼尖处误差可高达 $150\%$，提出用常数无黏斜率 $2\pi$ 替代局部黏性斜率 $C_{l_{\alpha v}}$ 的改进 van Dam $\alpha_e$ 公式，同时消除了最大升力点的除零奇异性与翼尖数值发散。
2. **阐明广义非线性升力线的失速后分岔与失速胞机理**：通过不同展向位置的微小扰动实验，证明了方程在失速前单值稳定、在失速后存在多个可收敛至机器零的失速胞分支，将数值算法的不稳定性与真实失速胞物理图景统一起来。
3. **提出基于 Legendre 级数的全强耦合 Newton–Raphson 框架**：将二维黏性升力曲线解析化为 $40$ 阶 Legendre 多项式，省去外循环查表插值并直接向 Jacobian 矩阵提供解析导数，实现失速前二次收敛与失速后进入收敛域后的近二次收敛。
4. **将人工黏性稳定策略推广至强耦合 $\alpha$ 法**：导出满足 Jacobian 对角占优条件的局部人工黏性下界公式，使强耦合 $\alpha$ 法在失速后得以可控地回归理论光滑解。

---

## 9. 局限与边界

1. **仅验证了理想椭圆机翼与解析黏性极曲线**：全文所有三维耦合算例都局限于单一椭圆机翼（文中还存在图 1 标为 $\lambda = 12.7$、其余小节为 $\lambda = 12.75$ 的轻微记法差异）和理想正弦曲线 $C_{l_{\mathrm{vi}}} = \pi\sin(2\alpha)$，尚未在此文中检验复杂后掠翼、尖削翼、多段高升力翼型或翼身/多翼面干扰构型，也未与三维风洞或 RANS 数据定量对比。
2. **人工黏性项改变了原稳态方程**：式 (39) 将人工黏性直接加入稳态残差方程（而非仅留在隐式左端预条件器中），因此收敛解会随 $\mu_i$ 产生轻度偏移，且在大失速攻角（$\alpha > 60^\circ$）尤为明显；此外，过度平滑会抑制真实可能存在的失速胞结构，需在数值稳定性与物理真实性间权衡。
3. **强耦合牛顿法在失速后对初值敏感**：失速后强耦合算法存在明显的收敛半径问题，需经历数十步振荡后才能进入二次收敛区，尚未结合延拓法（continuation）或线搜索/阻尼牛顿策略做全局化处理。
4. **Legendre 全局展开对局部陡峭失速的阶数代价**：对真实翼型极曲线（如 Lovell 剖面）需多达 $N = 40$ 项才能达到 $0.02\%$ 精度，对于存在尖锐前缘失速突降的翼型可能面临 Gibbs 振荡风险。
5. **原论文部分公式存在排版/符号瑕疵**：如式 (3) 漏印 $\alpha$、式 (17) 将 $+2\mu$ 误排入分母、式 (25) 分母多印 $n$、式 (31) 误印 $\cos(2\alpha_e^{n+1})$、Sec. V.B 中 $\Delta\alpha$ 符号及式 (37) 权系数记法与前文不完全自洽，以及图 15 左图图例疑似互换，复现实现时必须严格核对原始物理恒等式。

---

## 10. 核心相关文献与学术脉络

| 文献 | 核心方法与贡献 | 与本文的学术关系 |
|---|---|---|
| van Dam (2002), *Progress in Aerospace Sciences* 38(2), pp. 101–144 | 综述多段高升力翼设计并提出基于改进 Weissinger 法的 $\alpha$ 耦合方法 | **直接前驱**：本文改进的 $\alpha_e$ 公式与 $\alpha$ 耦合架构直接脱胎于 van Dam 方法，并克服了其 $C_{l_{\alpha v}} = 0$ 处的奇异性 |
| Chattot (2004), *Computational Fluid Dynamic Journal* 13(3), pp. 1–99 | 提出无量纲 Prandtl 方程的局部 Newton 线性化 $\Gamma$ 法，并首次在失速后引入展向人工黏性保证对角占优 | **机制借鉴与对比基准**：本文既将 Chattot $\Gamma$ 法作为核心对比基线，又将其人工黏性思想迁移并解析推导至强耦合 $\alpha$ 法的 Jacobian 对角占优条件 |
| [[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach\|Mukherjee & Gopalarathnam (2006)]], *Journal of Aircraft* 43(3), pp. 660–668 | 基于等效退弯（decambering）与多维 Newton 迭代的 VLM 后失速耦合方法，支持多升力面干扰与失速迟滞预测 | **平行路线对照**：同样以等效攻角/弯度修正替代直接环量更新以突破 $\Gamma$ 法失速瓶颈（本文引言引用其 2003 会议版指出 $\Gamma$ 法在失速后失效）；本文则重点发展基于 VSM + Legendre 强耦合 + 人工黏性的单翼算法机理 |

**学术脉络演进**：从经典松耦合 $\Gamma$ 法（Sivells & Neely 1947；Anderson 2001）经由带人工黏性的线性化 $\Gamma$ 法（Chattot 2004）与松耦合 $\alpha$ 法/退弯法（van Dam 2002；Mukherjee & Gopalarathnam 2006），到本文完成“改进 $\alpha_e$ 公式 + Legendre 无插值全强耦合 + 人工黏性稳定化”的算法机理奠基；此后该课题组进一步将此人工黏性耦合框架推广至耦合 2.5D 无限展长后掠翼 RANS 剖面数据的非线性涡格法高升力设计（[[VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design|Parenteau, Sermeus & Laurendeau (2018)]]），而另一支退弯法脉络也继续向更精细的展向分离点与失速分布预测演进（[[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]）。

---

## 关联

- [[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]（方法比较：退弯法 VLM 多维牛顿耦合 vs 本文强耦合 $\alpha$ 法）
- [[VLM Coupled with 2.5D RANS Sectional Data for High-Lift Design|Parenteau, Sermeus & Laurendeau (2018)]]（直接继承：同课题组将本文人工黏性非线性耦合思想扩展至 2.5D RANS 剖面数据驱动的高升力 VLM）
- [[Low-Order Method for Prediction of Separation and Stall on Unswept Wings|Hosangadi & Gopalarathnam (2021)]]（机制合流：低阶势流耦合二维黏性数据预测平直翼三维失速与分离模式）
- [[势流面元法与可微伴随]]
