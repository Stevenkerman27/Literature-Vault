---
title: "Transonic Corrections for the Unsteady Compressible Source and Doublet Panel Method"
authors:
  - "Grigorios Dimitriadis"
  - "Adrien Crovato"
  - "Mariano Sánchez Martínez"
  - "Vito Laraspata"
  - "Leonardo Soria"
  - "Spyridon Kilimtzidis"
  - "Vassilis Kostopoulos"
year: 2025
venue: "Journal of Aircraft, Vol. 62, No. 3, pp. 486–497"
doi: "10.2514/1.C038024"
url: "https://doi.org/10.2514/1.C038024"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Dimitriadis2024_TransonicCorrectionsSDPM.pdf"
status: read
tags:
  - transonic-aeroelasticity
  - potential-flow
  - panel-method
  - source-doublet-panel-method
  - doublet-lattice-method
  - transonic-correction
  - unsteady-aerodynamics
  - flutter
  - agard-445-6
---

> [!abstract] 摘要译述
> 偶极子格网法（Doublet Lattice Method, DLM）的定常与非定常气动预测通常需要借助风洞实验或更高保真度数值计算所提供的定常参考数据，对弯度、扭转以及跨声速效应进行修正。本文面向非定常可压缩源—偶极子面元法（Source and Doublet Panel Method, SDPM）提出了一种全新的跨声速修正技术。尽管 SDPM 的计算成本高于 DLM，但它能够直接针对机翼或机体的精确三维外形计算全表面的定常与谐振荡压力分布；因此，SDPM 无需针对弯度、扭转等几何特性进行额外修正，仅需修正跨声速流动现象。本文将修正后的 SDPM 预测结果与文献中两个经典实验算例的非定常压力分布测量数据进行对比，结果表明只要定常参考压力数据具备足够的质量，所提出的 SDPM 跨声速修正方法即可给出高精度预测。最后，本文将带跨声速修正的 SDPM 应用于 AGARD 445.6 机翼的颤振边界预测，验证了该方法能够准确捕捉跨声速颤振凹坑（transonic dip）。

# 一句话定位

**本文首次面向基于三维精确外形的非定常可压缩源—偶极子面元法（SDPM）建立了对角矩阵跨声速修正理论：仅利用定常高保真（全势/Euler/RANS）或风洞参考压力迎角导数 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$，通过施加后缘单位边界条件与 Moore–Penrose 伪逆最小二乘求解对角修正矩阵 $\boldsymbol{D}^{\mathrm{corr}}$，并仅作用于二阶可压缩非定常伯努利压力公式中的上洗项，使 SDPM 无需多项式频率拟合即可准确预测跨声速非定常表面压力分布与 AGARD 445.6 颤振凹坑。**

---

## 1. 问题与动机

在工业界跨声速气动弹性与颤振分析中，自 1970 年代以来，**偶极子格网法（Doublet Lattice Method, DLM）** 一直是频域非定常气动力计算的主力工具。然而，DLM 存在两类结构性局限：

1. **平板升力面几何理想化**：DLM 将机翼简化为零厚度的平面升力面，只能给出上下表面之间的压差 $\Delta c_p$，无法直接反映翼型厚度、弯度、扭转角以及机身等非升力厚体表面压力分布，因此在工程应用中必须借助定常参考数据同时施加**几何修正（弯度与扭转）** 与 **跨声速修正**。
2. **亚临界线性势流假设**：无论是 DLM 还是基于三维精确封闭几何表面的**非定常可压缩源—偶极子面元法（Source and Doublet Panel Method, SDPM）**，其底层控制方程均为亚声速线性化小扰动势流方程。在自由来流马赫数 $M_\infty < 1$ 但局部流动达到超声速并形成激波的跨声速工况下，两者均无法捕捉激波位置、激波运动以及由此引发的非线性气动相位滞后与颤振速度陡降（即跨声速凹坑）。

相比 DLM，最早由 Morino 提出的 SDPM 能够直接在机翼或全机精确几何表面划分面元（并辅以尾迹模型），输出上下表面完整的定常与非定常压力分布；近期研究已通过二阶非线性可压缩压力系数公式显著提升了 SDPM 在纯亚声速区的预测精度，使其天然**不再需要针对弯度、扭转或厚度进行修正**。然而，此前学术界尚未建立一套专门面向 SDPM 频域矩阵结构与二阶非定常压力公式的跨声速修正方法。本文正是为了填补这一空白，使 SDPM 成为在跨声速气动弹性领域可与修正 DLM 分庭抗礼的全功能替代方案。

---

## 2. 跨声速修正的物理基础与 DLM 对照基准

### 2.1 从线性小扰动方程到时间线性化跨声速小扰动方程（TLTSD）

经典亚声速非定常面元法求解线性化小扰动速度势方程：

$$
(1 - M_\infty^2)\phi_{xx} + \phi_{yy} + \phi_{zz} - \frac{2M_\infty}{a_\infty}\phi_{xt} - \frac{1}{a_\infty^2}\phi_{tt} = 0
$$

**通俗解释：** 该式描述了小扰动无黏无旋可压缩非定常流动，其中 $M_\infty$ 与 $a_\infty$ 分别为自由来流马赫数与声速，$\phi(x, y, z, t)$ 为扰动速度势，下标表示对空间坐标与时间的偏导数。当 $M_\infty < 1$ 时，方程空间项为椭圆型，仅能描述全场局部马赫数处处小于 1 的亚临界流动，无法形成激波间断。

为了模拟自由来流为亚声速但局部出现超声速区与弱激波的跨声速流动，需引入非线性**跨声速小扰动（Transonic Small Disturbance, TSD）** 方程（假设自由来流仅沿 $x$ 方向，速度为 $U_\infty$）：

$$
\left(1 - M_\infty^2 - \frac{\gamma + 1}{U_\infty}M_\infty^2 \phi_x\right)\phi_{xx} + \phi_{yy} + \phi_{zz} - \frac{2M_\infty}{a_\infty}\phi_{xt} - \frac{1}{a_\infty^2}\phi_{tt} = 0
$$

**通俗解释：** 与前式相比，括号内新增了非线性项 $-\frac{\gamma + 1}{U_\infty}M_\infty^2 \phi_x$（其中 $\gamma$ 为气体比热比）。当局部加速使 $\phi_x$ 足够大、括号内系数变号为负时，方程在局部由椭圆型转为双曲型，从而能够刻画超声速泡与弱激波。直接求解该非线性方程需要全场体网格或场元法（field-panel approach），代价较高。

若将总扰动速度势分解为定常背景势与小幅非定常扰动势之和，即 $\phi(\boldsymbol{x}, t) = \bar{\phi}(\boldsymbol{x}) + \phi'(\boldsymbol{x}, t)$ 且满足 $|\phi'(\boldsymbol{x}, t)| \ll |\bar{\phi}(\boldsymbol{x})|$，其中定常部分 $\bar{\phi}(\boldsymbol{x})$ 满足定常非线性 TSD 方程：

$$
\left(1 - M_\infty^2 - \frac{\gamma + 1}{U_\infty}M_\infty^2 \bar{\phi}_x\right)\bar{\phi}_{xx} + \bar{\phi}_{yy} + \bar{\phi}_{zz} = 0
$$

**通俗解释：** 定常背景流场 $\bar{\phi}$ 独立承载跨声速流动的非线性特征（包括静态激波位置与强度），既可通过定常 TSD 求解，也可由更高保真度的全势方程、Euler 方程或雷诺平均纳维—斯托克斯（Reynolds-Averaged Navier–Stokes, RANS）方程乃至风洞实验获得。

将上述分解代入非定常 TSD 方程，消去定常方程并略去高阶小量乘积，即得**时间线性化跨声速小扰动方程（Time-Linearized Transonic Small Disturbance, TLTSD）**：

$$
(1 - M_\infty^2)\phi'_{xx} + \phi'_{yy} + \phi'_{zz} - \frac{2M_\infty}{a_\infty}\phi'_{xt} - \frac{1}{a_\infty^2}\phi'_{tt} = \frac{\gamma + 1}{U_\infty}M_\infty^2 \frac{\partial}{\partial x}(\bar{\phi}_x \phi'_x)
$$

**通俗解释：** TLTSD 方程关于非定常扰动势 $\phi'$ 是**完全线性**的：其左端与纯亚声速线性小扰动方程一模一样，右端仅多出一个依赖已知定常背景流 $\bar{\phi}_x$ 的线性耦合项（对全势方程做时间线性化亦可得到类似结构）。这正是所有面元法跨声速修正技术的核心理论依据——只需利用已知的定常非线性流场信息对亚声速线性面元解进行修正，便能逼近 TLTSD 的非定常跨声速解；更进一步，工程修正无需获取全场三维 $\bar{\phi}_x$，仅需利用物面定常压力分布或其迎角导数即可。

### 2.2 对照方法：DLM 的对角修正与连续核展开（SKE）

作为对照，本文回顾了针对 $N$ 个平板面元的 DLM 跨声速修正框架。定常 DLM 方程写作 $-\alpha_0 \boldsymbol{I}_{N,1} = \tilde{\boldsymbol{A}}(0)\Delta\boldsymbol{c}_p(0, \alpha_0)$，其中 $\alpha_0$ 为平均迎角，$\boldsymbol{I}_{N,1}$ 为全 1 的 $N\times 1$ 向量，$\tilde{\boldsymbol{A}}(0)$ 为零频气动影响系数（Aerodynamic Influence Coefficient, AIC）矩阵，$\Delta\boldsymbol{c}_p$ 为上下表面压差向量。围绕参考迎角 $\alpha_{\mathrm{ref}}$ 做一阶泰勒展开并引入 $N\times N$ 修正矩阵 $\boldsymbol{D}^{\mathrm{corr}}$：

$$
\Delta\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}} = \frac{\Delta\boldsymbol{c}_p^{\mathrm{ref}}(\alpha_{\mathrm{ref}} + \Delta\alpha) - \Delta\boldsymbol{c}_p^{\mathrm{ref}}(\alpha_{\mathrm{ref}})}{\Delta\alpha} = -(\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}})^{-1}\boldsymbol{I}_{N,1}
$$

**通俗解释：** 该式要求经 $\boldsymbol{D}^{\mathrm{corr}}$ 左乘修正后的 DLM 零频压差导数与高保真计算或实验测得的归一化参考压差导数 $\Delta\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 严格一致。由于未知矩阵 $\boldsymbol{D}^{\mathrm{corr}}$ 有 $N^2$ 个元素而方程仅 $N$ 个，工程上通常强制 $\boldsymbol{D}^{\mathrm{corr}}$ 为对角矩阵。

由此可直接解出对角修正矩阵各元素，并得到任意小偏离迎角 $\alpha$ 下的修正定常压差分布：

$$
D_{I,I}^{\mathrm{corr}} = -\frac{1}{\sum_{J=1}^{N}\tilde{A}_{I,J}\Delta c_{p_\alpha, J}^{\mathrm{ref}}}, \qquad \Delta\boldsymbol{c}_p(\alpha) = -(\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}})^{-1}\boldsymbol{I}_{N,1}(\alpha - \alpha_{\mathrm{ref}}) + \Delta\boldsymbol{c}_p^{\mathrm{ref}}(\alpha_{\mathrm{ref}})
$$

**通俗解释：** 每一个面元的对角修正因子 $D_{I,I}^{\mathrm{corr}}$ 恰好等于该行 DLM 零频 AIC 与参考压差导数内积的负倒数（$I = 1, \dots, N$），无需额外求逆或迭代；在 $\alpha - \alpha_{\mathrm{ref}}$ 较小时，即可通过右式线性重构修正后的定常压差。

对于复数形式的非定常 DLM 方程 $\boldsymbol{w}(k) = \tilde{\boldsymbol{A}}(k)\Delta\boldsymbol{c}_p(k)$（其中 $\boldsymbol{w}(k)$ 为运动引起的法向上洗速度向量，减缩频率 $k = \omega c_0 / (2Q_\infty)$，$Q_\infty$ 为来流速度，$c_0$ 为参考根弦长），简单缩放虽能修正幅值却难以正确修正相位。为此，**连续核展开技术（Successive Kernel Expansion, SKE）** 将 $\boldsymbol{w}(k)$、$\tilde{\boldsymbol{A}}(k)$ 与 $\Delta\boldsymbol{c}_p(k)$ 按 $\mathrm{i}k$ 展开为二阶幂级数（$\boldsymbol{w}_2 = \boldsymbol{0}$）：

$$
\boldsymbol{w}(k) = \boldsymbol{w}_0 + \mathrm{i}k\boldsymbol{w}_1 + \dots, \qquad \tilde{\boldsymbol{A}}(k) = \tilde{\boldsymbol{A}}_0 + \mathrm{i}k\tilde{\boldsymbol{A}}_1 + (\mathrm{i}k)^2\tilde{\boldsymbol{A}}_2 + \dots, \qquad \Delta\boldsymbol{c}_p(k) = \Delta\boldsymbol{c}_{p_0} + \mathrm{i}k\Delta\boldsymbol{c}_{p_1} + (\mathrm{i}k)^2\Delta\boldsymbol{c}_{p_2} + \dots
$$

**通俗解释：** 通过在包含 $k=0$ 在内的 3 个减缩频率下计算 $\tilde{\boldsymbol{A}}(k)$ 并逐元素做关于 $\mathrm{i}k$ 的二次多项式拟合，即可得到系数矩阵 $\tilde{\boldsymbol{A}}_0, \tilde{\boldsymbol{A}}_1, \tilde{\boldsymbol{A}}_2$（其中 $\tilde{\boldsymbol{A}}_0 = \tilde{\boldsymbol{A}}(0)$）。该方法源自 Watkins 等人对亚声速振荡有限翼核函数的理论渐近展开。

匹配 $(\mathrm{i}k)^0, (\mathrm{i}k)^1, (\mathrm{i}k)^2$ 同次幂系数并仅对最外层 $\tilde{\boldsymbol{A}}_0^{-1}$ 施加对角修正矩阵 $\boldsymbol{D}^{\mathrm{corr}}$，得到修正后的各阶非定常压差分量：

$$
\begin{aligned}
\Delta\boldsymbol{c}_{p_0}^{\mathrm{corr}} &= (\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}}_0)^{-1}\boldsymbol{w}_0 \\
\Delta\boldsymbol{c}_{p_1}^{\mathrm{corr}} &= (\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}}_0)^{-1}(\boldsymbol{w}_1 - \tilde{\boldsymbol{A}}_1\tilde{\boldsymbol{A}}_0^{-1}\boldsymbol{w}_0) \\
\Delta\boldsymbol{c}_{p_2}^{\mathrm{corr}} &= -(\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}}_0)^{-1}\bigl(\tilde{\boldsymbol{A}}_2\tilde{\boldsymbol{A}}_0^{-1}\boldsymbol{w}_0 + \tilde{\boldsymbol{A}}_1\tilde{\boldsymbol{A}}_0^{-1}(\boldsymbol{w}_1 - \tilde{\boldsymbol{A}}_1\tilde{\boldsymbol{A}}_0^{-1}\boldsymbol{w}_0)\bigr)
\end{aligned}
$$

**通俗解释：** 注意并非所有 $\tilde{\boldsymbol{A}}_0$ 都需要乘以 $\boldsymbol{D}^{\mathrm{corr}}$，仅最左侧主逆算子被替换为 $(\boldsymbol{D}^{\mathrm{corr}}\tilde{\boldsymbol{A}}_0)^{-1}$。将三式代回 $\Delta\boldsymbol{c}_p(k)$ 幂级数即可同时修正非定常压差的幅值与相位。这一方法虽成功服务于 DLM，却无法直接照搬至 SDPM——因为 SDPM 求解的是三维封闭物面上的偶极子势强度 $\boldsymbol{\mu}(\omega)$，还涉及物面数值微分求扰动速度以及二阶可压缩伯努利压力关系。

---

## 3. 非定常可压缩 SDPM 及其跨声速修正方法

### 3.1 Prandtl–Glauert 变换与频域边界积分方程

引入亚声速可压缩因子 $\beta = \sqrt{1 - M_\infty^2}$ 与 **Prandtl–Glauert 坐标变换** $\xi = x/\beta, \; \eta = y, \; \zeta = z$，线性化小扰动势方程（第 2.1 节首式）化为：

$$
\phi_{\xi\xi} + \phi_{\eta\eta} + \phi_{\zeta\zeta} - \frac{2M_\infty}{a_\infty \beta}\phi_{\xi t} - \frac{1}{a_\infty^2}\phi_{tt} = 0
$$

**通俗解释：** 该变换沿流向拉伸坐标，使得方程的定常空间部分化为标准三维拉普拉斯方程 $\nabla_{\xi\eta\zeta}^2 \phi = 0$，从而能够直接复用经典的不可压缩常强度源面元与偶极子面元影响系数公式，再通过频域相位因子引入非定常可压缩传播延迟效应。

在频域（角频率 $\omega$）下，将三维机翼精确表面离散为 $N$ 个面元（弦向 $2m$ 个，含下表面 $m$ 个与上表面 $m$ 个；展向 $n$ 个，$N = 2mn$），尾迹离散为 $N_w = m_w n$ 个偶极子面元。应用 Green 定理（Morino 边界积分格式），得到关于 $N\times 1$ 翼面偶极子强度向量 $\boldsymbol{\mu}(\omega)$ 的线性方程组：

$$
\left(\bar{\boldsymbol{B}}_\phi(\omega) - \frac{1}{2}\boldsymbol{I} + \bar{\boldsymbol{C}}_\phi(\omega)\boldsymbol{P}_e(\omega)\boldsymbol{P}_c\right)\boldsymbol{\mu}(\omega) = -\bar{\boldsymbol{A}}_\phi(\omega)\boldsymbol{\sigma}(\omega)
$$

**通俗解释：** 这是非定常可压缩 SDPM 的核心边界积分代数方程。$\bar{\boldsymbol{A}}_\phi(\omega)$、$\bar{\boldsymbol{B}}_\phi(\omega)$（均为 $N\times N$）与 $\bar{\boldsymbol{C}}_\phi(\omega)$（$N\times N_w$）分别为翼面源面元、翼面偶极子面元和尾迹偶极子面元对翼面控制点的非定常可压缩影响系数矩阵；$-\frac{1}{2}\boldsymbol{I}$ 源自偶极子势在物面上的跳跃项；$\boldsymbol{P}_c$ 是用于施加后缘 Kutta 条件（将上下后缘偶极子强度差传递至脱落尾迹）的面元选择矩阵；$\boldsymbol{P}_e(\omega)$ 表示尾迹涡/偶极子随时间对流向下游传播的频域相位延迟矩阵。

上述频域影响系数矩阵的元素由定常不可压面元矩阵 $A_{\phi_{I,J}}, B_{\phi_{I,J}}, C_{\phi_{I,J}}$（可按 Hess–Smith 或 Katz–Plotkin 解析式计算，且 $B_{\phi_{II}} = 0$）附加可压缩亥姆霍兹型延迟因子构成（原文附录）：

$$
\begin{aligned}
\bar{A}_{\phi_{IJ}}(\omega) &= \mathrm{e}^{-\mathrm{i}\Omega(-M_\infty(\xi_{c_I} - \xi_{c_J}) + r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J}))} A_{\phi_{I,J}} \\
\bar{B}_{\phi_{IJ}}(\omega) &= -\mathrm{i}\Omega\,\mathrm{e}^{-\mathrm{i}\Omega(-M_\infty(\xi_{c_I} - \xi_{c_J}) + r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J}))} M_\infty n_\xi(\boldsymbol{\xi}_{c_J}) A_{\phi_{I,J}} \\
&\quad + \bigl(1 + \mathrm{i}\Omega r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J})\bigr)\mathrm{e}^{-\mathrm{i}\Omega(-M_\infty(\xi_{c_I} - \xi_{c_J}) + r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J}))} B_{\phi_{I,J}} \\
\bar{C}_{\phi_{IJ}}(\omega) &= \bigl(1 + \mathrm{i}\Omega r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J})\bigr)\mathrm{e}^{-\mathrm{i}\Omega(-M_\infty(\xi_{c_I} - \xi_{c_J}) + r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J}))} C_{\phi_{I,J}}
\end{aligned}
$$

**通俗解释：** 其中 $\Omega = \omega / (a_\infty \beta)$ 为折合声学频率，$r(\boldsymbol{\xi}_{c_I}, \boldsymbol{\xi}_{c_J}) = \sqrt{(\xi_{c_I}-\xi_{c_J})^2 + (\eta_{c_I}-\eta_{c_J})^2 + (\zeta_{c_I}-\zeta_{c_J})^2}$ 为 Prandtl–Glauert 空间中第 $I$ 与第 $J$ 控制点间距。指数项精确编码了扰动以有限声速在运动介质中的传播时滞；对于偶极子项，额外因子 $(1 + \mathrm{i}\Omega r)$ 来自对基本解求法向导数，而 $\bar{B}_{\phi_{IJ}}$ 第一项来自可压缩法向质量通量修正。配套的 Kutta 选择矩阵与尾迹时滞矩阵定义为 $\boldsymbol{P}_c = (\boldsymbol{0}_{n\times (2m-1)n}\;\boldsymbol{I}_n) - (\boldsymbol{I}_n\;\boldsymbol{0}_{n\times (2m-1)n})$ 以及 $\boldsymbol{P}_e(\omega) = [\boldsymbol{I}_n\mathrm{e}^{-\mathrm{i}\omega\Delta t},\; \boldsymbol{I}_n\mathrm{e}^{-\mathrm{i}\omega 2\Delta t}, \dots, \boldsymbol{I}_n\mathrm{e}^{-\mathrm{i}\omega m_w\Delta t}]^T$（时间步长取 $\Delta t = c_0 / (m Q_\infty)$）。

源面元强度向量 $\boldsymbol{\sigma}(\omega)$ 由物面**零法向质量通量边界条件**确定：

$$
\boldsymbol{\sigma}(\omega) = \mathrm{i}\Omega M_\infty \boldsymbol{n}_\xi \circ \boldsymbol{\mu}(\omega) - \left(\frac{1}{\beta}\boldsymbol{u}_m(\omega)\circ\boldsymbol{n}_\xi + \boldsymbol{v}_m(\omega)\circ\boldsymbol{n}_\eta + \boldsymbol{w}_m(\omega)\circ\boldsymbol{n}_\zeta\right)
$$

**通俗解释：** 其中 $\circ$ 表示 **Hadamard 积**（向量或矩阵按元素相乘），$\boldsymbol{u}_m, \boldsymbol{v}_m, \boldsymbol{w}_m$ 为各控制点处机翼相对来流的运动速度分量，$\boldsymbol{n}_\xi, \boldsymbol{n}_\eta, \boldsymbol{n}_\zeta$ 为 Prandtl–Glauert 坐标系下的物面单位法向量分量。该式将可压缩非定常无穿透条件与自由来流/弹性振动速度联系起来，联立边界积分方程即可解出 $\boldsymbol{\mu}(\omega)$。

### 3.2 物面速度微分与二阶定常/非定常压力系数

解得偶极子强度 $\boldsymbol{\mu}(\omega)$ 后，通过在三维物面沿弦向和展向做有限差分数值微分，并将局部切向/法向速度投影回全局直角坐标系，得到各控制点处的三维扰动速度向量 $\boldsymbol{\phi}_x(\omega), \boldsymbol{\phi}_y(\omega), \boldsymbol{\phi}_z(\omega)$：

$$
\boldsymbol{\phi}_x(\omega) = \boldsymbol{K}_x(\omega)\boldsymbol{\sigma}(\omega), \qquad \boldsymbol{\phi}_y(\omega) = \boldsymbol{K}_y(\omega)\boldsymbol{\sigma}(\omega), \qquad \boldsymbol{\phi}_z(\omega) = \boldsymbol{K}_z(\omega)\boldsymbol{\sigma}(\omega)
$$

**通俗解释：** 上式将扰动速度直接写成已知源强向量 $\boldsymbol{\sigma}(\omega)$ 的线性映射。线性算子 $\boldsymbol{K}_x, \boldsymbol{K}_y, \boldsymbol{K}_z$ 打包了边界积分矩阵求逆、表面差分微分与坐标投影全部过程，使后续对不同运动自由度求压力导数变得极为简洁。

上述算子矩阵的具体定义为：

$$
\begin{aligned}
\boldsymbol{K}_x(\omega) &= -\frac{1}{\beta}\bigl((\boldsymbol{a}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{a}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}(\omega) - \boldsymbol{I}\boldsymbol{a}_3\bigr) \\
\boldsymbol{K}_y(\omega) &= (\boldsymbol{b}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{b}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}(\omega) - \boldsymbol{I}\boldsymbol{b}_3 \\
\boldsymbol{K}_z(\omega) &= -\bigl((\boldsymbol{c}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{c}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}(\omega) - \boldsymbol{I}\boldsymbol{c}_3\bigr) \\
\boldsymbol{K}(\omega) &= \left(\bar{\boldsymbol{B}}_\phi(\omega) - \frac{1}{2}\boldsymbol{I} + \bar{\boldsymbol{C}}_\phi(\omega)\boldsymbol{P}_e(\omega)\boldsymbol{P}_c\right)^{-1}\bar{\boldsymbol{A}}_\phi(\omega)
\end{aligned}
$$

**通俗解释：** 其中 $\oslash$ 表示按元素除法（注：原文式 (24) 与 (36) 中 $\boldsymbol{K}_x$ 的第二项印刷时漏印了 $\oslash$ 符号，依物理量纲与 $\boldsymbol{K}_y, \boldsymbol{K}_z$ 一致性此处补全为 $\oslash \Delta\boldsymbol{s}_n$）。$\boldsymbol{D}^m, \boldsymbol{D}^n$ 为 $N\times N$ 弦向与展向差分矩阵（首尾边界采用一阶单侧差分，内部面元采用二阶中心差分），$\Delta\boldsymbol{s}_m, \Delta\boldsymbol{s}_n$ 为相邻控制点沿弦向与展向的弧长间距；几何投影系数向量 $\boldsymbol{a}_i, \boldsymbol{b}_i, \boldsymbol{c}_i$（$i=1,2,3$）由控制点法向量 $\boldsymbol{n}$ 与弦/展向切向量 $\boldsymbol{\tau}_m, \boldsymbol{\tau}_n$ 的叉积除以混合积行列式 $\boldsymbol{d}$ 解析给出（详见原文附录）。$\boldsymbol{K}(\omega)$ 则是从源强 $\boldsymbol{\sigma}$ 到 $-\boldsymbol{\mu}$ 的核心边界元逆算子。

利用零频扰动速度，采用**二阶近似**的定常可压缩伯努利方程计算定常表面压力系数分布：

$$
\boldsymbol{c}_p(0) = 1 - \frac{\boldsymbol{u}(0)^2 + \boldsymbol{v}(0)^2 + \boldsymbol{w}(0)^2}{Q_\infty^2} + \frac{M_\infty^2}{Q_\infty^2}\boldsymbol{\phi}_x(0)^2
$$

**通俗解释：** 其中总速度分量 $\boldsymbol{u}(0) = U_\infty + \boldsymbol{\phi}_x(0)$、$\boldsymbol{v}(0) = V_\infty + \boldsymbol{\phi}_y(0)$、$\boldsymbol{w}(0) = W_\infty + \boldsymbol{\phi}_z(0)$，$(U_\infty, V_\infty, W_\infty)$ 为自由来流速度 $Q_\infty$ 的三分量。相比粗略的一阶线性化公式 $c_p = -2\phi_x/Q_\infty$，该二阶公式完整保留了速度平方项与可压缩性二阶项 $\frac{M_\infty^2}{Q_\infty^2}\boldsymbol{\phi}_x(0)^2$，从而大幅改善纯亚声速下的厚翼型表面压力预测精度。

对于绕俯仰轴 $(x_f, y_f, z_f)$ 以基频 $\omega_0$ 做简谐俯仰振荡的机翼（傅里叶变换写作 $\alpha(\omega) = \alpha_0\delta(\omega) + \frac{\alpha_1}{2\mathrm{i}}\delta(\omega - \omega_0) - \frac{\alpha_1}{2\mathrm{i}}\delta(\omega + \omega_0)$，其中 $\alpha_0$ 为平均迎角，$\alpha_1$ 为俯仰幅值），基频非定常振荡压力分量表达为：

$$
\boldsymbol{c}_p(\omega_0) = \boldsymbol{c}_{p_\alpha}(\omega_0)\alpha(\omega_0) + \mathrm{i}\omega_0\boldsymbol{c}_{p_{\dot{\alpha}}}(\omega_0)\alpha(\omega_0) + (\mathrm{i}\omega_0)^2\boldsymbol{c}_{p_{\ddot{\alpha}}}(\omega_0)\alpha(\omega_0)
$$

**通俗解释：** 上式将基频复数振荡压力分布按俯仰角位移 $\alpha$、角速度 $\dot{\alpha}$ 与角加速度 $\ddot{\alpha}$ 拆解为三项压力导数贡献（原文式 (26) 与 (40) 中第二项写作 $\mathrm{i}\omega$，实质均在基频 $\omega_0$ 处求值）。这一展开仍严格保持非定常可压缩伯努利方程的二阶近似精度（忽略 $2\omega_0$ 倍频二次谐波）。

三项频域压力导数向量及其中间算子矩阵 $\boldsymbol{C}_0(\omega_0), \boldsymbol{C}_1(\omega_0)$ 分别定义为：

$$
\begin{aligned}
\boldsymbol{c}_{p_\alpha}(\omega_0) &= -Q_\infty \boldsymbol{C}_0(\omega_0)\boldsymbol{n}_\zeta - \frac{2}{Q_\infty}\boldsymbol{w}(0) \\
\boldsymbol{c}_{p_{\dot{\alpha}}}(\omega_0) &= \frac{1}{\beta}\boldsymbol{C}_0(\omega_0)(\boldsymbol{n}_\xi \circ \boldsymbol{z}_c) - \boldsymbol{C}_0(\omega_0)(\boldsymbol{n}_\zeta \circ \boldsymbol{x}_c) - Q_\infty\boldsymbol{C}_1(\omega_0)\boldsymbol{n}_\zeta + \frac{2}{Q_\infty^2}\boldsymbol{u}(0)\circ\boldsymbol{z}_c - \frac{2}{Q_\infty^2}\boldsymbol{w}(0)\circ\boldsymbol{x}_c \\
\boldsymbol{c}_{p_{\ddot{\alpha}}}(\omega_0) &= \frac{1}{\beta}\boldsymbol{C}_1(\omega_0)(\boldsymbol{n}_\xi \circ \boldsymbol{z}_c) - \boldsymbol{C}_1(\omega_0)(\boldsymbol{n}_\zeta \circ \boldsymbol{x}_c)
\end{aligned}
$$

**通俗解释：** 上式中 $\boldsymbol{x}_c, \boldsymbol{y}_c, \boldsymbol{z}_c$ 是以俯仰轴 $(x_f, y_f, z_f)$ 为原点的面元控制点相对坐标；$\boldsymbol{C}_0(\omega_0)$ 项对应由振荡速度引起的速度平方变化（准定常/环量贡献），而 $\boldsymbol{C}_1(\omega_0)$ 项对应非定常势函数时间导数 $\partial\phi/\partial t$（附加质量/非定常惯性贡献）。

其中 $\boldsymbol{C}_0(\omega_0)$ 与 $\boldsymbol{C}_1(\omega_0)$ 耦合了定常背景流场速度 $(\boldsymbol{u}(0), \boldsymbol{v}(0), \boldsymbol{w}(0), \boldsymbol{\phi}_x(0))$ 与非定常速度/势算子：

$$
\begin{aligned}
\boldsymbol{C}_0(\omega_0) &= \frac{2M_\infty^2}{Q_\infty^2}\boldsymbol{K}_x(\omega_0)\circ\boldsymbol{\phi}_x(0) - \frac{2}{Q_\infty^2}\boldsymbol{K}_x(\omega_0)\circ\boldsymbol{u}(0) - \frac{2}{Q_\infty^2}\boldsymbol{K}_y(\omega_0)\circ\boldsymbol{v}(0) - \frac{2}{Q_\infty^2}\boldsymbol{K}_z(\omega_0)\circ\boldsymbol{w}(0) \\
\boldsymbol{C}_1(\omega_0) &= \frac{2}{Q_\infty^2}\boldsymbol{K}(\omega_0) - \frac{2M_\infty^2}{Q_\infty^3}\boldsymbol{K}(\omega_0)\circ\boldsymbol{\phi}_x(0)
\end{aligned}
$$

**通俗解释：** 这里符号 $\circ$ 推广表示将矩阵的每一列分别与右侧同一列向量按元素相乘。可以看到，定常背景流场 $(\boldsymbol{\phi}_x(0), \boldsymbol{u}(0), \boldsymbol{v}(0), \boldsymbol{w}(0))$ 以乘法权重的形式显式进入非定常压力算子，这为跨声速定常流场信息耦合进非定常压力预测提供了天然接口。

### 3.3 核心创新：SDPM 对角跨声速修正矩阵的构造与伪逆求解

在存在弱激波的跨声速工况下，设已在参考迎角 $\alpha_{\mathrm{ref}}$ 处通过高保真 CFD 或风洞测量获得了定常参考压力分布 $\boldsymbol{c}_p^{\mathrm{ref}}$ 及其迎角导数 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$。为了建立可解的修正方程，作者**仅在推导修正矩阵 $\boldsymbol{D}^{\mathrm{corr}}$ 这一步**将定常压力系数线性化为：

$$
\boldsymbol{c}_p(0) = -2\frac{\boldsymbol{\phi}_x(0)}{Q_\infty} = \frac{2}{\beta Q_\infty}\bigl(\boldsymbol{A}_{12}\boldsymbol{K}(0) - \boldsymbol{I}\boldsymbol{a}_3\bigr)\boldsymbol{\sigma}(0)
$$

**通俗解释：** 式中定义物面切向微分组合矩阵 $\boldsymbol{A}_{12} = \boldsymbol{a}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{a}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n$，而定常源强向量为 $\boldsymbol{\sigma}(0) = -(U_\infty\boldsymbol{n}_\xi/\beta + V_\infty\boldsymbol{n}_\eta + W_\infty\boldsymbol{n}_\zeta)$。这一线性化步骤使得压力系数与核心势算子 $\boldsymbol{K}(0)$ 呈现简洁的线性乘积关系。

在小迎角近似 $U_\infty \approx Q_\infty, \; V_\infty = 0, \; W_\infty = Q_\infty\alpha_0$ 下，对上式关于 $\alpha_0$ 求导，并在 $\boldsymbol{A}_{12}$ 与 $\boldsymbol{K}(0)$ 之间嵌入 $N\times N$ 对角修正矩阵 $\boldsymbol{D}^{\mathrm{corr}}$，令左端等于参考定常压力迎角导数 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$：

$$
\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}} = -\frac{2}{\beta}\bigl(\boldsymbol{A}_{12}\boldsymbol{D}^{\mathrm{corr}}\boldsymbol{K}(0) - \boldsymbol{I}\boldsymbol{a}_3\bigr)\boldsymbol{n}_\zeta
$$

**通俗解释：** 这是本文最核心的修正关系式。$\boldsymbol{D}^{\mathrm{corr}}$ 左乘 $\boldsymbol{K}(0)$ 相当于按面元对偶极子势响应强度进行局部跨声速重标定；与 DLM 修正矩阵不同，这里的 $\boldsymbol{D}^{\mathrm{corr}}$ 直接作用于三维全表面所有上下翼面面元的势解算子。

直接对 $\boldsymbol{A}_{12}$ 求逆来解 $\boldsymbol{D}^{\mathrm{corr}}$ 在数学上行不通，因为有限差分矩阵 $\boldsymbol{A}_{12}$ 存在**秩亏（rank deficient）**。作者巧妙利用 $\boldsymbol{D}^{\mathrm{corr}}$ 的对角性，将上式恒等重排为关于对角向量 $\bar{\boldsymbol{x}} = \mathrm{diag}(\boldsymbol{D}^{\mathrm{corr}})$ 的标准线性系统：

$$
-\frac{\beta}{2}\left(\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}} - \frac{2}{\beta}\boldsymbol{I}\boldsymbol{a}_3\boldsymbol{n}_\zeta\right) = \bigl(\boldsymbol{A}_{12} \circ (\boldsymbol{K}(0)\boldsymbol{n}_\zeta)^T\bigr)\,\mathrm{diag}(\boldsymbol{D}^{\mathrm{corr}}) \quad \Longleftrightarrow \quad \bar{\boldsymbol{A}}\bar{\boldsymbol{x}} = \bar{\boldsymbol{b}}
$$

**通俗解释：** 通过恒等式 $\boldsymbol{A}_{12}\mathrm{diag}(\bar{\boldsymbol{x}})(\boldsymbol{K}(0)\boldsymbol{n}_\zeta) = (\boldsymbol{A}_{12}\circ (\boldsymbol{K}(0)\boldsymbol{n}_\zeta)^T)\bar{\boldsymbol{x}}$，未知对角元被抽离为列向量 $\bar{\boldsymbol{x}}$，系数矩阵 $\bar{\boldsymbol{A}} = \boldsymbol{A}_{12} \circ (\boldsymbol{K}(0)\boldsymbol{n}_\zeta)^T$ 与右端项 $\bar{\boldsymbol{b}} = -\frac{\beta}{2}(\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}} - \frac{2}{\beta}\boldsymbol{I}\boldsymbol{a}_3\boldsymbol{n}_\zeta)$ 全部已知。然而，由于 $\boldsymbol{A}_{12}$ 在每个展向站位沿弦向求差分时均存在 1 维常值零空间，$N\times N$ 矩阵 $\bar{\boldsymbol{A}}$ 的秩仅为 $N - n$，仍需补充物理边界条件以消除秩亏。

按机翼面元编号规则，令 $i = 1, \dots, n$ 表示**下表面后缘**的 $n$ 个面元，$i = (2m-1)n + 1, \dots, 2mn$ 表示**上表面后缘**的 $n$ 个面元，对其施加**后缘单位修正边界条件**：$D_{i,i}^{\mathrm{corr}} = 1$（即 $\bar{\boldsymbol{x}}_1 = \bar{\boldsymbol{x}}_3 = \boldsymbol{I}_{n\times 1}$）。将 $\bar{\boldsymbol{A}} = (\bar{\boldsymbol{A}}_1\;\bar{\boldsymbol{A}}_2\;\bar{\boldsymbol{A}}_3)$ 按下后缘、内部面元、上后缘分块后，利用 **Moore–Penrose 伪逆** $\bar{\boldsymbol{A}}_2^+$ 在最小二乘意义下求解其余 $N - 2n$ 个内部面元的修正因子：

$$
\mathrm{diag}(\boldsymbol{D}^{\mathrm{corr}}) =
\begin{pmatrix}
\boldsymbol{I}_{n\times 1} \\
\bar{\boldsymbol{A}}_2^+\bigl(\bar{\boldsymbol{b}} - \bar{\boldsymbol{A}}_1\boldsymbol{I}_{n\times 1} - \bar{\boldsymbol{A}}_3\boldsymbol{I}_{n\times 1}\bigr) \\
\boldsymbol{I}_{n\times 1}
\end{pmatrix}
$$

**通俗解释：** 后缘边界条件 $D_{i,i}^{\mathrm{corr}} = 1$ 背后的物理假设是：对于激波位于机翼表面的弱跨声速流动，流动在后缘处已重新减速为亚声速且满足 Kutta 条件，未修正的 SDPM 在后缘处预测足够准确。在代数层面上，矩阵 $\bar{\boldsymbol{A}}$ 原本的秩为 $N-n$，固定上下后缘共 $2n$ 个未知数后，剩余的 $N \times (N - 2n)$ 子矩阵 $\bar{\boldsymbol{A}}_2$ 变为**列满秩**超定系统，通过伪逆求最小二乘解既稳定又唯一，且所有非对角元素保持为零。

### 3.4 选择性上洗修正与非定常压力/颤振广义气动力重构

获得 $\boldsymbol{D}^{\mathrm{corr}}$ 后，构造修正后的频域势算子与速度算子：

$$
\begin{aligned}
\boldsymbol{K}^{\mathrm{corr}}(\omega) &= \boldsymbol{D}^{\mathrm{corr}}\left(\bar{\boldsymbol{B}}_\phi(\omega) - \frac{1}{2}\boldsymbol{I} + \bar{\boldsymbol{C}}_\phi(\omega)\boldsymbol{P}_e(\omega)\boldsymbol{P}_c\right)^{-1}\bar{\boldsymbol{A}}_\phi(\omega) \\
\boldsymbol{K}_x^{\mathrm{corr}}(\omega) &= -\frac{1}{\beta}\bigl((\boldsymbol{a}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{a}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}^{\mathrm{corr}}(\omega) - \boldsymbol{I}\boldsymbol{a}_3\bigr) \\
\boldsymbol{K}_y^{\mathrm{corr}}(\omega) &= (\boldsymbol{b}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{b}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}^{\mathrm{corr}}(\omega) - \boldsymbol{I}\boldsymbol{b}_3 \\
\boldsymbol{K}_z^{\mathrm{corr}}(\omega) &= -\bigl((\boldsymbol{c}_1 \circ \boldsymbol{D}^m \oslash \Delta\boldsymbol{s}_m + \boldsymbol{c}_2 \circ \boldsymbol{D}^n \oslash \Delta\boldsymbol{s}_n)\boldsymbol{K}^{\mathrm{corr}}(\omega) - \boldsymbol{I}\boldsymbol{c}_3\bigr)
\end{aligned}
$$

**通俗解释：** 与 DLM 必须用 SKE 在 3 个频率下做二次多项式近似不同，此处定常求得的 $\boldsymbol{D}^{\mathrm{corr}}$ 直接左乘任意频率 $\omega$ 下的精确可压缩非定常边界元算子 $\boldsymbol{K}(\omega)$，并经由相同的表面差分与坐标投影得到修正速度算子 $\boldsymbol{K}_x^{\mathrm{corr}}(\omega), \boldsymbol{K}_y^{\mathrm{corr}}(\omega), \boldsymbol{K}_z^{\mathrm{corr}}(\omega)$。

本文的一项关键物理策略是**仅对与上洗速度（$\boldsymbol{n}_\zeta$ 方向）相关的项施加修正**，而保持沿流向（$\boldsymbol{n}_\xi$ 方向，主要反映厚度排挤）的项不作修正。具体表现为修正定常扰动速度：

$$
\begin{aligned}
\boldsymbol{\phi}_x^{\mathrm{corr}}(0) &= -\frac{Q_\infty}{\beta}\boldsymbol{K}_x(0)\boldsymbol{n}_\xi - Q_\infty\boldsymbol{K}_x^{\mathrm{corr}}(0)\boldsymbol{n}_\zeta\alpha_0 \\
\boldsymbol{\phi}_y^{\mathrm{corr}}(0) &= -\frac{Q_\infty}{\beta}\boldsymbol{K}_y(0)\boldsymbol{n}_\xi - Q_\infty\boldsymbol{K}_y^{\mathrm{corr}}(0)\boldsymbol{n}_\zeta\alpha_0 \\
\boldsymbol{\phi}_z^{\mathrm{corr}}(0) &= -\frac{Q_\infty}{\beta}\boldsymbol{K}_z(0)\boldsymbol{n}_\xi - Q_\infty\boldsymbol{K}_z^{\mathrm{corr}}(0)\boldsymbol{n}_\zeta\alpha_0
\end{aligned}
$$

**通俗解释：** 因为 $\boldsymbol{D}^{\mathrm{corr}}$ 是利用迎角变化导数 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$（对应法向上洗 $\boldsymbol{n}_\zeta$ 激励）标定出来的，只修正与 $Q_\infty\alpha_0\boldsymbol{n}_\zeta$ 相乘的部分既符合标定逻辑，又能避免扭曲零迎角厚度流场。由此得到修正定常总速度 $\boldsymbol{u}^{\mathrm{corr}}(0) = U_\infty + \boldsymbol{\phi}_x^{\mathrm{corr}}(0)$（$\boldsymbol{v}^{\mathrm{corr}}, \boldsymbol{w}^{\mathrm{corr}}$ 同理）。作者指出，虽然可将修正总速度代入二阶伯努利公式算出 $\boldsymbol{c}_p^{\mathrm{corr}}(0)$，但定常压力本身无需计算——直接采用已有的高保真参考定常压力 $\boldsymbol{c}_p^{\mathrm{ref}}$ 即可。

将修正后的算子与定常速度代入二阶非定常伯努利框架，得到修正后的振荡压力算子与压力导数：

$$
\begin{aligned}
\boldsymbol{C}_0^{\mathrm{corr}}(\omega_0) &= \frac{2M_\infty^2}{Q_\infty^2}\boldsymbol{K}_x^{\mathrm{corr}}(\omega_0)\circ\boldsymbol{\phi}_x^{\mathrm{corr}}(0) - \frac{2}{Q_\infty^2}\boldsymbol{K}_x^{\mathrm{corr}}(\omega_0)\circ\boldsymbol{u}^{\mathrm{corr}}(0) \\
&\quad - \frac{2}{Q_\infty^2}\boldsymbol{K}_y^{\mathrm{corr}}(\omega_0)\circ\boldsymbol{v}^{\mathrm{corr}}(0) - \frac{2}{Q_\infty^2}\boldsymbol{K}_z^{\mathrm{corr}}(\omega_0)\circ\boldsymbol{w}^{\mathrm{corr}}(0) \\
\boldsymbol{C}_1^{\mathrm{corr}}(\omega_0) &= \frac{2}{Q_\infty^2}\boldsymbol{K}^{\mathrm{corr}}(\omega_0) - \frac{2M_\infty^2}{Q_\infty^3}\boldsymbol{K}^{\mathrm{corr}}(\omega_0)\circ\boldsymbol{\phi}_x^{\mathrm{corr}}(0)
\end{aligned}
$$

**通俗解释：** 上式将修正后的频域势/速度算子 $\boldsymbol{K}^{\mathrm{corr}}(\omega_0), \boldsymbol{K}_x^{\mathrm{corr}}(\omega_0), \boldsymbol{K}_y^{\mathrm{corr}}(\omega_0), \boldsymbol{K}_z^{\mathrm{corr}}(\omega_0)$ 与修正后的定常背景速度场 $\boldsymbol{\phi}_x^{\mathrm{corr}}(0), \boldsymbol{u}^{\mathrm{corr}}(0), \boldsymbol{v}^{\mathrm{corr}}(0), \boldsymbol{w}^{\mathrm{corr}}(0)$ 重新耦合，构成了跨声速修正的二阶非定常速度平方算子 $\boldsymbol{C}_0^{\mathrm{corr}}(\omega_0)$ 与非定常势时间导数算子 $\boldsymbol{C}_1^{\mathrm{corr}}(\omega_0)$。

随后代入非定常压力导数式，仅对与法向上洗（$\boldsymbol{n}_\zeta$）相关的项启用修正算子：

$$
\begin{aligned}
\boldsymbol{c}_{p_\alpha}^{\mathrm{corr}}(\omega_0) &= -Q_\infty\boldsymbol{C}_0^{\mathrm{corr}}(\omega_0)\boldsymbol{n}_\zeta - \frac{2}{Q_\infty}\boldsymbol{w}^{\mathrm{corr}}(0) \\
\boldsymbol{c}_{p_{\dot{\alpha}}}^{\mathrm{corr}}(\omega_0) &= \frac{1}{\beta}\boldsymbol{C}_0(\omega_0)(\boldsymbol{n}_\xi \circ \boldsymbol{z}_c) - \boldsymbol{C}_0^{\mathrm{corr}}(\omega_0)(\boldsymbol{n}_\zeta \circ \boldsymbol{x}_c) - Q_\infty\boldsymbol{C}_1^{\mathrm{corr}}(\omega_0)\boldsymbol{n}_\zeta \\
&\quad + \frac{2}{Q_\infty^2}\boldsymbol{u}(0)\circ\boldsymbol{z}_c - \frac{2}{Q_\infty^2}\boldsymbol{w}^{\mathrm{corr}}(0)\circ\boldsymbol{x}_c \\
\boldsymbol{c}_{p_{\ddot{\alpha}}}^{\mathrm{corr}}(\omega_0) &= \frac{1}{\beta}\boldsymbol{C}_1(\omega_0)(\boldsymbol{n}_\xi \circ \boldsymbol{z}_c) - \boldsymbol{C}_1^{\mathrm{corr}}(\omega_0)(\boldsymbol{n}_\zeta \circ \boldsymbol{x}_c)
\end{aligned}
$$

**通俗解释：** 尽管求解 $\boldsymbol{D}^{\mathrm{corr}}$ 时对定常压力做了线性化，但最终重构的振荡压力 $\boldsymbol{c}_p^{\mathrm{corr}}(\omega_0) = \boldsymbol{c}_{p_\alpha}^{\mathrm{corr}}\alpha + \mathrm{i}\omega_0\boldsymbol{c}_{p_{\dot{\alpha}}}^{\mathrm{corr}}\alpha + (\mathrm{i}\omega_0)^2\boldsymbol{c}_{p_{\ddot{\alpha}}}^{\mathrm{corr}}\alpha$ 依然完整保留了**二阶非线性可压缩非定常伯努利精度**；同时在 $\boldsymbol{c}_{p_{\dot{\alpha}}}^{\mathrm{corr}}$ 与 $\boldsymbol{c}_{p_{\ddot{\alpha}}}^{\mathrm{corr}}$ 中严格贯彻“仅修正上洗（$\boldsymbol{n}_\zeta$）项”原则——与 $\boldsymbol{n}_\xi \circ \boldsymbol{z}_c$ 及 $\boldsymbol{u}(0)\circ\boldsymbol{z}_c$ 对应的水平运动项保持未修正，而所有法向上洗与沉浮相关项均替换为带 $\mathrm{corr}$ 上标的跨声速修正算子。

### 3.5 向弹性模态颤振分析的推广

面向柔性机翼（如 AGARD 445.6）的模态气动弹性分析，设有限元结构模型提取前 $M$ 阶固有模态，广义坐标为 $\boldsymbol{q}(k_0)$，映射到气动面元控制点上的面外弯曲与扭转模态振型矩阵分别为 $\tilde{\boldsymbol{\Phi}}_z, \tilde{\boldsymbol{\Phi}}_\theta \in \mathbb{R}^{N\times M}$。引入无量纲化背景速度 $\bar{\boldsymbol{u}}(0) = \boldsymbol{u}(0)/U_\infty$（$\bar{\boldsymbol{v}}, \bar{\boldsymbol{w}}, \bar{\boldsymbol{\phi}}_x$ 同理）以及无量纲化修正算子 $\bar{\boldsymbol{C}}_0^{\mathrm{corr}}(k_0), \bar{\boldsymbol{C}}_1^{\mathrm{corr}}(k_0)$，修正后的各模态压力导数矩阵写为：

$$
\begin{aligned}
\boldsymbol{c}_{p_\theta}^{\mathrm{corr}}(k_0) &= -\bar{\boldsymbol{C}}_0^{\mathrm{corr}}(k_0)(\tilde{\boldsymbol{\Phi}}_\theta \circ \boldsymbol{n}_\zeta) - 2\bar{\boldsymbol{w}}^{\mathrm{corr}}(0)\circ\tilde{\boldsymbol{\Phi}}_\theta \\
\boldsymbol{c}_{p_{\dot{z}}}^{\mathrm{corr}}(k_0) &= -\frac{2}{c_0}\bigl(\bar{\boldsymbol{C}}_0^{\mathrm{corr}}(k_0)(\tilde{\boldsymbol{\Phi}}_z \circ \boldsymbol{n}_\zeta) + 2\bar{\boldsymbol{w}}^{\mathrm{corr}}(0)\circ\tilde{\boldsymbol{\Phi}}_z\bigr) \\
\boldsymbol{c}_{p_{\dot{\theta}}}^{\mathrm{corr}}(k_0) &= -\frac{2}{c_0}\bar{\boldsymbol{C}}_1^{\mathrm{corr}}(k_0)(\tilde{\boldsymbol{\Phi}}_\theta \circ \boldsymbol{n}_\zeta) \\
\boldsymbol{c}_{p_{\ddot{z}}}^{\mathrm{corr}}(k_0) &= -\frac{4}{c_0^2}\bar{\boldsymbol{C}}_1^{\mathrm{corr}}(k_0)(\tilde{\boldsymbol{\Phi}}_z \circ \boldsymbol{n}_\zeta)
\end{aligned}
$$

**通俗解释：** 上式将刚体俯仰推广至任意三维弹性弯曲—扭转耦合振动，其中 $\bar{\boldsymbol{C}}_0^{\mathrm{corr}}(k_0) = 2M_\infty^2\boldsymbol{K}_x^{\mathrm{corr}}(k_0)\circ\bar{\boldsymbol{\phi}}_x^{\mathrm{corr}}(0) - 2\boldsymbol{K}_x^{\mathrm{corr}}(k_0)\circ\bar{\boldsymbol{u}}^{\mathrm{corr}}(0) - 2\boldsymbol{K}_y^{\mathrm{corr}}(k_0)\circ\bar{\boldsymbol{v}}^{\mathrm{corr}}(0) - 2\boldsymbol{K}_z^{\mathrm{corr}}(k_0)\circ\bar{\boldsymbol{w}}^{\mathrm{corr}}(0)$，$\bar{\boldsymbol{C}}_1^{\mathrm{corr}}(k_0) = 2\boldsymbol{K}^{\mathrm{corr}}(k_0) - 2M_\infty^2\boldsymbol{K}^{\mathrm{corr}}(k_0)\circ\bar{\boldsymbol{\phi}}_x^{\mathrm{corr}}(0)$，因子 $2/c_0$ 与 $4/c_0^2$ 来自对时间导数按减缩频率 $k_0 = \omega_0 c_0 / (2Q_\infty)$ 做的无量纲变换。

将压力导数与面元面积向量 $\boldsymbol{s}$、法向垂向分量 $\boldsymbol{n}_z$ 相乘并投影回模态空间，构造广义气动力（Generalized Aerodynamic Force, GAF）矩阵 $\boldsymbol{Q}_0, \boldsymbol{Q}_1, \boldsymbol{Q}_2$，代入频域气动弹性运动方程求解颤振特征值：

$$
\boldsymbol{A}\ddot{\boldsymbol{q}} + \boldsymbol{C}\dot{\boldsymbol{q}} + \boldsymbol{E}\boldsymbol{q} = \frac{1}{2}\rho Q_\infty^2\Bigl(\boldsymbol{Q}_0(k_0) + \mathrm{i}k_0\boldsymbol{Q}_1(k_0) + (\mathrm{i}k_0)^2\boldsymbol{Q}_2(k_0)\Bigr)\boldsymbol{q}
$$

**通俗解释：** 左端 $\boldsymbol{A}, \boldsymbol{C}, \boldsymbol{E}$ 分别为广义质量、结构阻尼与结构刚度矩阵（在频域中用复比例刚度阻尼 $(1 + \mathrm{i}g)\boldsymbol{E}\boldsymbol{q}(\omega)$ 替代 $\boldsymbol{C}\dot{\boldsymbol{q}} + \boldsymbol{E}\boldsymbol{q}$）；右端三个 GAF 矩阵分别为 $\boldsymbol{Q}_0(k_0) = \tilde{\boldsymbol{\Phi}}_\theta^T(\boldsymbol{c}_{p_\theta}^{\mathrm{corr}}\circ\boldsymbol{s}\circ\boldsymbol{n}_z)$（气动刚度）、$\boldsymbol{Q}_1(k_0) = \tilde{\boldsymbol{\Phi}}_z^T(\boldsymbol{c}_{p_{\dot{z}}}^{\mathrm{corr}}\circ\boldsymbol{s}\circ\boldsymbol{n}_z) + \tilde{\boldsymbol{\Phi}}_\theta^T(\boldsymbol{c}_{p_{\dot{\theta}}}^{\mathrm{corr}}\circ\boldsymbol{s}\circ\boldsymbol{n}_z)$（气动阻尼）和 $\boldsymbol{Q}_2(k_0) = \tilde{\boldsymbol{\Phi}}_z^T(\boldsymbol{c}_{p_{\ddot{z}}}^{\mathrm{corr}}\circ\boldsymbol{s}\circ\boldsymbol{n}_z)$（气动附加质量），通过**行列式迭代法（determinant iteration technique）** 即可求得颤振速度 $Q_F$ 与颤振频率 $\omega_F$。

---

## 4. 实验设置与结果分析

本文依次通过三个权威跨声速基准算例对方法进行递进验证：前两个为刚体俯仰强迫振荡非定常压力测试——基准超临界机翼（Benchmark SuperCritical Wing, BSCW）与 LANN 机翼（Lockheed-Georgia, U.S. Air Force Flight Dynamics Laboratory, NASA Langley, and Nationaal Lucht en Ruimtevaart Laboratorium Wing），第三个为北约航空研究与发展顾问团（Advisory Group for Aerospace Research and Development, AGARD）发布的 AGARD 445.6 弹性机翼跨声速颤振边界测试。

### 4.1 算例设置总览

| 基准算例 | 几何特征与翼型 | 试验工况 | 参考 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 来源与求解设置 | 差分迎角步长 $\Delta\alpha$ |
| --- | --- | --- | --- | --- |
| **BSCW**（Benchmark SuperCritical Wing） | 矩形半翼；$c_0 = 0.406\text{ m}$，$b/2 = 0.813\text{ m}$，$AR = 4$；NASA SC(2)-0414 超临界翼型；俯仰轴 $x_f/c_0 = 0.5$ | NASA 跨声速动力学风洞（Transonic Dynamics Tunnel, TDT）；测压截面 $2y/b = 0.6$；$\alpha_0 = 5^\circ$；$M_\infty = 0.7$（$k = 0.011, 0.326$）与 $M_\infty = 0.85$（$k = 0.009, 0.270$）；$\alpha_1 \in [0.17^\circ, 1^\circ]$ | **ANSYS Fluent 2023 定常 RANS**：计算域 $100c_0$，1370 万单元，$y^+ \approx 0.26$；$k\text{-}\omega$ 剪应力输运（Shear Stress Transport, SST）湍流模型（湍流度与黏度比均取 0.1）；二阶迎风对流、中心差分扩散、Green–Gauss 梯度；受算力限制迭代 500 步 | $\alpha_0 = 4.5^\circ, 5^\circ, 5.5^\circ$（中心差分 $\Delta\alpha = 1^\circ$） |
| **LANN 机翼** | 后掠梯形半翼；$AR = 7.92$，根梢比 $0.4$，前缘后掠 $27.493^\circ$，扭转 $-4.8^\circ$，$c_0 = 0.3608\text{ m}$，$b/2 = 1\text{ m}$，$S = 0.2526\text{ m}^2$；12% 厚度超临界翼型；$x_f = 0.224\text{ m}$ | 6 个展向测压截面（$2y/b = 0.2, 0.325, 0.475, 0.65, 0.825, 0.95$，每站最多 40 测压孔）；工况 1：$M_\infty = 0.77, Re = 5.22\times 10^6, \alpha_0 = 2.6^\circ, \alpha_1 = 0.25^\circ, k = 0 / 0.108$；工况 2：$M_\infty = 0.82, Re = 5.43\times 10^6, \alpha_0 = 0.6^\circ, \alpha_1 = 0.25^\circ, k = 0 / 0.051$ | **双路对比**：① **SU2 定常 RANS**（半球域 $50c_0$，Gmsh 生成 700 万三棱柱+四面体网格，壁面尺寸 $0.5\%\text{–}1.0\%$ 弦长，壁面函数 $y^+ \approx 50$，Spalart–Allmaras 模型，二阶 Jameson–Schmidt–Turkel (JST) 格式）；② **风洞 $k=0$ 准定常实测 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$**（按弧长插值并外推至 SDPM 网格） | $M_\infty = 0.77$：$\alpha_0 = 2.59^\circ, 2.60^\circ, 2.61^\circ$（$\Delta\alpha = 0.02^\circ$）；$M_\infty = 0.82$：原文印作 $0.05^\circ, 0.06^\circ, 0.07^\circ$（疑为 $0.59^\circ\text{–}0.61^\circ$ 或 $0.5^\circ\text{–}0.7^\circ$ 笔误） |
| **AGARD 445.6**（弱化构型） | 后掠柔性半翼；$c_0 = 0.589\text{ m}$，根梢比 $\lambda = 0.6576$，$b/2 = 0.762\text{ m}$，四分之一弦线后掠 $\Lambda_{c/4} = 45^\circ$，半展弦比 $1.6525$；顺气流 NACA 65A004 翼型 | NASA Langley TDT（空气与氟利昂介质），$\alpha_0 = 0^\circ$，$M_\infty \in [0.34, 1.14]$；结构采用等效板法（Equivalent Plate Method, EPM）提取前 $M=5$ 阶模态，阻尼 $g = 0.02$ | **三保真度定常参考**（施加于 $M_\infty = 0.90, 0.96$）：① **DART 全势方程（Full Potential Equation, FPE）**（$20c_0$ 盒域，54 万四面体网格含尾迹加密，拟牛顿线搜索）；② **SU2 Euler**（$50c_0$ 半球域，41 万网格，二阶 JST）；③ **SU2 RANS**（同域，350 万网格，$y^+ = 1$，Spalart–Allmaras，二阶 JST） | $\alpha = -0.1^\circ, +0.1^\circ$（中心差分 $\Delta\alpha = 0.2^\circ$） |

在将 CFD 表面压力映射至结构化 SDPM 面元网格时，本文使用如下非均匀（前/后缘与翼根/翼尖加密）节点分布，并以翼型中弧线将 CFD 表面划分为上下两面分别插值：

$$
x_{p_i} = c_0\left(1 - \sin\left(\frac{\pi}{2m}(i - 1)\right)\right), \qquad y_{p_j} = \frac{b}{2}\cos\left(\pi - \frac{\pi}{n}(j - 1)\right)
$$

**通俗解释：** 其中 $i = 1, \dots, 2m+1$，$j = 1, \dots, n+1$。该半正弦/余弦分布自动在前缘、后缘、翼根与翼尖处加密面元，同时将 $i = 1, \dots, m$ 归为下表面面元、$i = m+1, \dots, 2m$ 归为上表面面元，与第 3.3 节中后缘边界条件索引严格对应。

### 4.2 算例一：BSCW 跨声速俯仰振荡非定常压力分布

- **定常 RANS 参考数据特征（原文 Fig. 1 & Fig. 2）**：在 $\alpha_0 = 5^\circ, 2y/b = 0.6$ 处，当 $M_\infty = 0.7$ 时，上翼面存在单道激波，RANS 预测激波位置略偏实验下游；由 $\alpha = 4.5^\circ, 5.5^\circ$ 中心差分得到的 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 在 $x/c \approx 0.2$ 处呈现深负峰（约 $-35$），反映迎角增大时上翼面激波向下游移动。当 $M_\infty = 0.85$ 时，上下表面均出现激波，RANS 预测的上翼面激波明显偏实验上游，且 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 在 $x/c \in [0.4, 0.6]$ 区间呈现宽大正峰（约 $+26$），表明迎角增大时上翼面激波反常**向上游移动**（受激波诱导分离影响），下表面则有较弱负峰。
- **非定常压力修正效果（图 3）**：
  - 在 $M_\infty = 0.7$（$k = 0.011$ 与 $k = 0.326$）下，未修正 SDPM（红点线）在激波区完全平滑、彻底丢失振荡压力峰值；经跨声速修正后的 SDPM（蓝实线）成功在实部与虚部均再现了激波引起的剧烈压力脉动峰，大幅逼近风洞实测值。残留偏差（修正峰幅值偏高且位置略偏下游）直接继承自上游定常 RANS 的激波位置偏差与 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 负峰过深。
  - 在 $M_\infty = 0.85$（$k = 0.009$ 与 $k = 0.270$）下，修正 SDPM 同样捕捉到了 $x/c \approx 0.4\text{–}0.6$ 处的上表面正实部压力峰及下游相位翻转，显著优于未修正 SDPM。但受 RANS 差分参考数据宽峰和数值噪声影响，修正结果峰宽偏大，且在激波上游（$x/c < 0.4$）出现了轻微的数值锯齿振荡。

![[assets/dimitriadis-2024-transonic-sdpm/论文中图3_BSCW俯仰振荡压力分布修正对比.png]]

### 4.3 算例二：LANN 机翼——CFD 参考 vs. 实验参考的对照诊断

LANN 机翼的关键实验价值在于其提供了 $k = 0$ 准定常振荡实测数据，使实测复压力实部精确等于 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$（虚部为零）。这使得作者得以在完全相同的 SDPM 修正算法下，严格剥离**“修正算法自身误差”** 与 **“参考数据质量误差”**：

- **定常 RANS 与实测 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 差异（原文 Fig. 4 & Fig. 5）**：在 $M_\infty = 0.77, \alpha_0 = 2.6^\circ$ 下，SU2 定常压力分布 $c_p$ 与六个展向站位实验数据整体吻合良好（仅翼根处激波略偏下游）；但经 $\Delta\alpha = 0.02^\circ$ 差分求得的 RANS $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 在所有六个站位的峰值幅值均显著高于风洞实测值（例如 $2y/b = 0.825$ 处 RANS 峰值达 $-85$ 以上，而实验值仅约 $-30$）。作者指出，这可能归因于风洞极低频测量中残留的微弱非定常效应，或 RANS 极小迎角有限差分放大了激波跳变梯度。
- **非定常振荡压力 $c_{p_{\alpha_1}}(\omega_0) = 2\mathrm{i}c_p(\omega_0)/\alpha_1$ 修正对比（图 6 与原文 Fig. 7）**：
  - 在 $M_\infty = 0.77, k = 0.108$（图 6）下，使用实验参考数据的 **`SDPM Exp.`（红实线）在 $2y/b = 0.2 \sim 0.825$ 五个展向截面上的实部与虚部均与风洞测量点高度吻合**，有力证实本文提出的 SDPM 对角修正理论本身在数学和物理上是完全可靠的。
  - 反观使用 RANS 参考数据的 `SDPM CFD`（蓝虚线），虽然激波位置与符号方向基本正确，但实部与虚部峰值幅值在各站位均系统性偏高（直接映射了 Fig. 5 中 RANS $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 的峰值高估）。
  - 在最靠近翼尖的站位（$2y/b = 0.95$），无论是 `SDPM Exp.` 还是 `SDPM CFD` 均无法准确预测振荡压力的**虚部**，暴露出强三维翼尖涡与近翼尖跨声速流动在纯表面对角修正下的局限。
  - 在更高马赫数工况 $M_\infty = 0.82, \alpha_0 = 0.6^\circ, k = 0.051$（原文 Fig. 7）下，结论高度一致：`SDPM Exp.` 依然紧贴实验曲线；`SDPM CFD` 的幅值高估较 $M_\infty = 0.77$ 有所缓解，但激波峰值位置系统性偏于实验上游。

![[assets/dimitriadis-2024-transonic-sdpm/论文中图6_LANN机翼非定常压力分布CFD与实验参考修正对比.png]]

### 4.4 算例三：AGARD 445.6 颤振边界与跨声速凹坑预测

AGARD 445.6 采用极薄对称翼型（NACA 65A004，相对厚度仅 4%），文献研究表明其翼面激波仅在 $M_\infty > 0.9$ 后出现。因此作者在 $M_\infty = 0.90$ 与 $M_\infty = 0.96$ 两个关键跨声速点分别引入 **RANS（350 万网格）**、**Euler（41 万网格）** 与 **全势方程 FPE（DART，54 万网格）** 三套定常参考数据，计算有量纲颤振速度 $Q_F$、颤振频率 $\omega_F$（图 8）以及无量纲颤振速度指数 $Q_F^*$ 与频率比 $\omega_F/\omega_\alpha$（图 9）。其中无量纲颤振速度指数定义为：

$$
Q_F^* = \frac{2Q_F}{c_0 \omega_\alpha \sqrt{\mu}}
$$

**通俗解释：** 其中 $\omega_\alpha$ 为有限元模型算得的第一阶扭转固有频率，$\mu$ 为实验质量比。用 $Q_F^*$ 表征颤振边界可消除风洞气体密度与声速变化的影响，从而清晰凸显跨声速颤振凹坑。

- **有量纲颤振速度与频率（图 8）**：
  - 在亚声速及临界前区（$M_\infty = 0.50, 0.68, 0.90$），由于尚未形成强激波，未修正 SDPM（蓝实线）预测的颤振速度已与风洞实验吻合良好（$M_\infty = 0.90$ 时约 $303\text{ m/s}$ 对比实验约 $297\text{ m/s}$）；颤振频率在 $M_\infty = 0.50, 0.68$ 处略偏高（约 $138 / 125\text{ rad/s}$ 对比实验 $128 / 113\text{ rad/s}$），但在 $M_\infty \ge 0.90$ 处与实验高度接近。
  - 当马赫数升至 $M_\infty = 0.96$ 时，**未修正 SDPM 发生非物理跃升**，颤振速度虚高至约 $340\text{ m/s}$，完全无法体现跨声速刚度软化。
  - 施加跨声速修正后，**RANS、Euler 与 FPE 三套修正方案均将 $M_\infty = 0.96$ 的颤振速度拉回至约 $315\text{–}320\text{ m/s}$**，大幅逼近风洞实测集群（约 $308\text{–}312\text{ m/s}$），同时颤振频率保持在约 $87\text{–}88\text{ rad/s}$，与实验值高度一致。

![[assets/dimitriadis-2024-transonic-sdpm/论文中图8_AGARD4456颤振速度与频率跨声速修正对比.png]]

- **无量纲颤振速度指数与跨声速凹坑（图 9）**：
  - 在无量纲视图下，三种修正方案预测的 $Q_F^*$ 在 $M_\infty = 0.90 \to 0.96$ 区间均呈现出比未修正 SDPM（$0.360 \to 0.319$）更为陡峭的下降趋势，**成功捕捉到了 AGARD 445.6 的跨声速颤振凹坑**（$M_\infty = 0.96$ 处修正值落于 $Q_F^* \approx 0.296\text{–}0.303$，紧邻实验值 $0.306\text{–}0.310$；频率比 $\omega_F/\omega_\alpha \approx 0.347\text{–}0.351$）。
  - **极具工程价值的鲁棒性发现**：尽管前两个算例表明 CFD 有限差分得到的局部 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 存在激波位置偏移或峰值过冲，但在积分求取广义气动力矩阵与颤振特征值时，这些局部细节误差的影响被显著平滑——**计算代价最低的定常全势方程（DART FPE）修正所给出的跨声速颤振速度与频率，与昂贵的 Euler 及 350 万网格 RANS 修正几乎完全一致**！

![[assets/dimitriadis-2024-transonic-sdpm/论文中图9_AGARD4456无量纲颤振速度指数与跨声速凹坑.png]]

---

## 5. 关键贡献

1. **填补 SDPM 跨声速修正理论空白**：针对三维精确几何非定常可压缩源—偶极子面元法，提出了基于对角矩阵 $\boldsymbol{D}^{\mathrm{corr}}$ 的跨声速修正公式，利用后缘单位边界条件（$D_{i,i}^{\mathrm{corr}} = 1$）与 Moore–Penrose 伪逆最小二乘法克服了表面切向差分矩阵 $\boldsymbol{A}_{12}$ 秩亏（秩 $N-n$）的数值难题。
2. **保留二阶非定常可压缩伯努利精度且免于频率拟合**：虽然仅在推导 $\boldsymbol{D}^{\mathrm{corr}}$ 时线性化定常压力公式，但在重构非定常振荡压力与模态广义气动力时完整保留了二阶可压缩非定常伯努利非线性耦合项，且只修正上洗（$\boldsymbol{n}_\zeta$）方向贡献，无需像 DLM 的 SKE 方法那样对核矩阵进行多频多项式展开。
3. **系统验证了局部压力敏感性与全局颤振鲁棒性的解耦规律**：通过 BSCW 与 LANN（尤其是 LANN 的 `SDPM CFD` vs `SDPM Exp.` 消融对比）证明了修正方法自身的数学严密性以及局部振荡压力对 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 质量的强依赖；又通过 AGARD 445.6 三保真度（FPE / Euler / RANS）颤振对比，证明整体颤振边界对参考求解器保真度不敏感，极低成本的定常全势求解即可准确捕捉跨声速颤振凹坑。
4. **赋予精确几何面元法替代 DLM 的工程实用性**：因 SDPM 本身已建模精确厚度、弯度与扭转，叠加本跨声速修正（亦能隐式吸收定常参考数据中的黏性去弯度与轻微分离效应）后，可作为比 DLM 输出更丰富三维表面压力信息的全功能工业替代工具。

---

## 6. 局限性与适用边界

1. **强依赖定常参考导数 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 的精度与数值求导稳定性**：对于局部非定常压力分布预测，上游定常 CFD 若出现激波位置偏差（如 BSCW $M_\infty = 0.85$ 与 LANN $M_\infty = 0.82$），修正后的非定常激波峰位会直接继承该偏移；且通过对两个相邻迎角定常 RANS 解做有限差分求 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$ 易放大激波跳变噪声与峰高过冲（未来若能采用高保真求解器的离散伴随或切线性导数，有望显著消除差分噪声）。
2. **弱激波与后缘无激波假设的约束**：求解 $\boldsymbol{D}^{\mathrm{corr}}$ 时强制上下后缘面元满足 $D_{i,i}^{\mathrm{corr}} = 1$，隐含激波位于翼面内部、后缘流动已恢复亚声速且满足 Kutta 条件的假设；当跨声速马赫数进一步升高、激波逼近后缘或发生剧烈激波诱导大分离（强抖振）时，该边界条件及时间线性化 TLTSD 物理基础将不再成立。
3. **强三维翼尖流动虚部预测不足**：在 LANN 机翼 $2y/b = 0.95$ 近翼尖站位，即便输入风洞实测 $\boldsymbol{c}_{p_\alpha}^{\mathrm{ref}}$，修正 SDPM 仍无法准确捕捉非定常压力的虚部（相位分量），反映出纯对角、仅按定常上洗标定的矩阵难以完全刻画翼尖三维复杂非定常相移。
4. **仅修正基频一次谐波，未涵盖倍频非线性**：本文未对二倍频压力分量 $\boldsymbol{c}_p(2\omega_0)$ 施加修正；对于常规线性颤振边界分析这已足够，但若应用于强非线性跨声速气动弹性（如采用谐波平衡法计算跨声速极限环振荡），则需进一步扩展高次谐波修正。
5. **未涵盖超临界后超声速区（$M_\infty \ge 1$）与大攻角动态失速**：受 Prandtl–Glauert 变换 $\beta = \sqrt{1 - M_\infty^2}$ 限制，方法严格限定在 $M_\infty < 1$ 的亚声速至跨声速区，无法跨过声障进入超声速域（例如 AGARD 445.6 在 $M_\infty > 1$ 的恢复支无法覆盖），且未计入大迎角非定常动态失速迟滞。

---

## 7. 核心相关脉络与知识图谱关联

### 核心相关工作

1. **DLM 跨声速修正与连续核展开脉络（Giesing, Kalman & Rodden, 1976；Palacios et al., 2001；Silva et al., 2008）**：自 1970 年代起，DLM 发展出基于定常参考压差导数的对角因子修正（$W_{jj}$ / $\boldsymbol{D}^{\mathrm{corr}}$）以兼顾弯度、扭转与激波效应；Silva 等人（2008）结合 Watkins 核展开提出 SKE 技术，将零频修正推广至非定常幅值与相位。本文是该经典工业思想向**三维精确几何闭体源—偶极子面元法**的首次系统跃迁，消除了几何修正负担与多频核拟合步骤。
2. **可压缩非定常 SDPM 与二阶压力理论基础（Morino, 1974/1975；Martínez & Dimitriadis, 2022；Dimitriadis et al., 2024a/2024b）**：Morino 奠定了三维可压缩势流频域边界积分框架；Dimitriadis 团队在前期工作中建立了基于物面有限差分与二阶可压缩伯努利方程的非定常 SDPM 气动导数及亚声速颤振求解器。本文在此基础上嵌入 $\boldsymbol{D}^{\mathrm{corr}}$ 修正，补齐了该求解器体系的跨声速关键拼图。
3. **跨声速颤振凹坑与全势伴随参考流（Crovato et al., 2023；Stanford & Jacobson, 2024）**：Crovato 等人（同课题组）开发的开源离散伴随全势求解器 **DART** 为本文 AGARD 445.6 颤振算例提供了低成本定常跨声速参考流场；Stanford & Jacobson（2024）系统剖析了 AGARD 445.6 翼面激波起始于 $M_\infty > 0.9$ 及其颤振凹坑物理机理，为本文在 $M_\infty = 0.90, 0.96$ 实施针对性修正提供了物理依据。

### 文献库知识图谱关联

所属专题：[[势流面元法与可微伴随]]

- **[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]**（**方法比较 / 物理注入层级对照**）：两者均致力于在不放弃边界元/面元法无体网格与高效率骨架的前提下，借助高保真 CFD 数据突破线性不可压/亚临界势流假设。不同之处在于：Preston 等通过端到端自动微分直接学习替代点源/点涡底层**基本解核函数**，面向二维亚声速光滑可压缩流（明确排除含激波跨声速工况）；而本文保留解析可压缩 SDPM 核函数，通过在势解算子外层施加由定常参考压力导数标定的**对角矩阵 $\boldsymbol{D}^{\mathrm{corr}}$**，实现了对三维跨声速**含激波非定常流动与颤振凹坑**的高效修正。
- **[[Solving Nonlinear Subsonic Compressible Flow in Infinite Domain via Multi-Stage Neural Networks|Qian, Tao & Wang (2026)]]**（**机制对照 / 非线性可压缩势流求解范式**）：Qian 等人直接在无限域内以多阶段神经网络高精度求解非线性可压缩势流偏微分方程，避免线性小扰动近似；与之形成鲜明对照，本文基于时间线性化跨声速小扰动（TLTSD）理论，采取“定常非线性背景流（FPE/Euler/RANS）+ 修正线性频域边界元”的混合分解策略，特别针对高维三维非定常频域振荡与模态颤振特征值问题大幅压缩了在线计算代价。
- **[[VortexAD A Graph-Based Linear Potential Flow Analysis Framework for Large-Scale MDO|VortexAD (Scotzniovsky & Hwang, 2026)]]**（**互补模块 / 架构对比**）：VortexAD 基于计算图框架构建了面向大规模多学科设计优化（Multidisciplinary Design Optimization, MDO）的可微线性面元/涡格求解体系，强调全自动伴随求导与计算加速，但受限于线性势流物理模型本身；本文则从物理保真度维度补强了三维面元法的跨声速非定常气动弹性能力，两者在“大规模可微面元优化架构”与“跨声速激波/颤振物理修正”上具有清晰的互补性。
- **[[Enhanced Unsteady Vortex Lattice Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation|Düssler & Palacios (2024)]]**（**方法比较 / 低保真气动修正路线对照**）：两者均针对势流面元/涡格法耦合外部高保真数据修正气动弹性预测。Düssler & Palacios 面向大柔性低速飞行器时域大变形仿真，在非定常涡格法（Unsteady Vortex-Lattice Method, UVLM）外部以单向剖面极曲线查表修正黏性阻力与失速起始，并用源面元补充机身非升力体；本文则面向跨声速频域颤振分析，直接在三维精确几何 SDPM 边界积分算子与二阶可压缩非定常压力方程内部施加全表面矩阵修正，能够同步修正激波引起的非定常幅值与相位。

---

## 8. 关键术语与缩写

| 缩写/术语 | 英文全称 | 含义 |
| --- | --- | --- |
| **SDPM** | Source and Doublet Panel Method | 源—偶极子面元法，基于三维精确物面与尾迹的边界积分势流求解方法 |
| **DLM** | Doublet Lattice Method | 偶极子格网法，频域气动弹性分析中经典的平板升力面势流方法 |
| **TSD / TLTSD** | (Time-Linearized) Transonic Small Disturbance | （时间线性化）跨声速小扰动方程，揭示了非定常跨声速流可分解为定常非线性流加线性非定常扰动的物理基础 |
| **AIC** | Aerodynamic Influence Coefficient | 气动影响系数（矩阵），表征单位强度面元奇点对各控制点速度或势的线性影响 |
| **SKE** | Successive Kernel Expansion | 连续核展开技术，通过关于 $\mathrm{i}k$ 的多项式展开实现 DLM 非定常幅值与相位跨声速修正 |
| **GAF** | Generalized Aerodynamic Force | 广义气动力（矩阵），将物面非定常气动压力投影至结构固有模态空间所得矩阵 |
| **RANS** | Reynolds-Averaged Navier–Stokes | 雷诺平均纳维—斯托克斯方程，本文用于生成定常黏性跨声速参考压力数据 |
| **FPE** | Full Potential Equation | 全势方程，保留非线性可压缩激波特征的无黏无旋势流控制方程（本文由 DART 求解） |
| **JST** | Jameson–Schmidt–Turkel | 经典中心差分加人工黏性有限体积离散格式，本文在 SU2 的 Euler/RANS 计算中采用 |
| **BSCW** | Benchmark SuperCritical Wing | NASA 基准超临界机翼，采用 NASA SC(2)-0414 翼型的跨声速俯仰振荡风洞标准算例 |
| **LANN** | Lockheed-Georgia, U.S. Air Force Flight Dynamics Laboratory, NASA Langley, and Nationaal Lucht en Ruimtevaart Laboratorium | 四机构联合研制的超临界后掠测压风洞标准机翼 |
| **TDT** | Transonic Dynamics Tunnel | NASA Langley 跨声速动力学风洞，BSCW 与 AGARD 445.6 试验设施 |
| **EPM** | Equivalent Plate Method | 等效板法，本文用于建立 AGARD 445.6 机翼前 5 阶模态的有限元结构模型 |
| **AGARD** | Advisory Group for Aerospace Research and Development | 北约航空研究与发展顾问团，AGARD 445.6 为跨声速气动弹性颤振验证经典标准柔性机翼 |
| **SST** | Shear Stress Transport | 剪应力输运湍流模型（$k\text{-}\omega$ SST），用于 BSCW 算例的定常 RANS 参考流场计算 |
| **UVLM** | Unsteady Vortex-Lattice Method | 非定常涡格法，面向薄升力面时域气动弹性仿真的经典势流方法 |
| **MDO** | Multidisciplinary Design Optimization | 多学科设计优化 |
| **Hadamard 积/除（$\circ, \oslash$）** | Hadamard Product / Division | 同维向量或矩阵的逐元素相乘与逐元素相除运算 |
| **Moore–Penrose 伪逆（$\bar{\boldsymbol{A}}_2^+$）** | Moore–Penrose Pseudoinverse | 列满秩超定线性系统的最小二乘广义逆矩阵 |
