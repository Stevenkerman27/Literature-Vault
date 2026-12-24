---
title: "Closure Modeling for Three-Dimensional Integral Boundary Layer Using Physics-Constrained Neural Network and Model Inversion"
authors:
  - "Shun Zhang"
  - "Mark Drela"
  - "Marshall C. Galbraith"
  - "Steven R. Allmaras"
  - "David L. Darmofal"
year: 2022
venue: "AIAA SCITECH 2022 Forum, AIAA 2022-1078"
doi: "10.2514/6.2022-1078"
url: "https://doi.org/10.2514/6.2022-1078"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Zhang2022_3DIBL_PhysicsConstrainedNN.pdf"
status: read
tags:
  - integral-boundary-layer
  - 3d-boundary-layer
  - closure-modeling
  - physics-constrained-neural-network
  - field-inversion
  - turbulence-modeling
  - sparse-input-regularization
  - discontinuous-galerkin
  - viscous-inviscid-interaction
---

> [!abstract] 摘要译述
> 积分边界层（Integral Boundary Layer, IBL）方法在黏性气动分析中兼具高计算效率与良好有效性，因此尤其适用于飞行器与风力涡轮机的初步设计。尽管二维（2D）IBL 及同类方法已经十分成熟，但可直接投入工程使用的三维（3D）IBL 方法仍不完善，主要瓶颈在于缺乏恰当且可靠的闭合建模（closure modeling）。为弥补这一空白，本文构建了适用于层流与湍流边界层气动分析的 3D IBL 闭合模型。研究首先通过边界层流动数值求解收集了大规模 3D 边界层数据集，随后基于前馈神经网络（Feed-Forward Neural Network, FNN）的回归方法构造闭合关系。其中，利用数据驱动的稀疏输入正则化方法进行输入变量筛选，并通过定制函数表达结构精确嵌入物理约束（如横流对称性与二维极限一致性）。此外，本文结合模型反演（model inversion）与神经网络回归对 3D IBL 湍流模型进行了重新标定。装配新闭合模型的 3D IBL 求解结果与高保真边界层数值参考解的对比验证了该整体框架的有效性。

# 一句话定位

**本文针对四方程三维积分边界层（3D IBL）缺乏可靠闭合关系的瓶颈，基于三维微分边界层有限差分求解器（3D Differential Boundary Layer, DBL3）与带 Spalart–Allmaras 湍流模型的雷诺平均 Navier–Stokes（Reynolds-Averaged Navier–Stokes with Spalart–Allmaras, RANS-SA）数据集，构建了一套带组稀疏输入筛选与精确横流对称/二维极限硬约束的紧凑 $\tanh$ 前馈神经网络（FNN）闭合簇，并提出无须迭代优化的一步式场反演（one-shot field inversion）方法直接标定湍流能量耗散系数修正因子 $\beta$，实现了兼顾自动微分可微性与高精度黏性预测的 3D IBL 闭合建模框架。**

---

## 1. 问题与动机

在飞行器与风力涡轮机的初步气动设计阶段，设计空间探索需要极高频率、低成本的黏性气动评估，但现有方法存在明显断层：

1. **高保真三维黏性 CFD 代价过高**：求解三维 RANS 方程几乎仍是当前三维黏性气动分析的唯一常规手段，但其体网格生成与迭代求解开销在初步设计的大量查询场景下难以承受。
2. **二维与三维 IBL 发展极不均衡**：二维 IBL 与黏性-无黏干扰耦合（Viscous-Inviscid Interaction, VII）工具（如经典二维翼型分析程序 XFOIL 与多段翼型/叶栅求解器 MSES）已非常成熟且极其高效；但三维 IBL 尽管在一般构型控制方程与数值离散上已有重要进展（如 Drela 的四方程 3D IBL 与间断 Galerkin 离散），真正“开箱即用”的 3D IBL 仍受阻于**三维闭合建模**的缺失。
3. **既有 3D IBL 闭合方案的两类缺陷**：
   - **假设速度剖面族法（Assumed Profile Approach）**（如 Drela 四方程框架的原始闭合）：用少量形状参数构造解析/多项式归一化速度剖面 $U(n), W(n)$。一方面，人为预设的剖面族既可能遗漏真实物理模态，又可能引入非物理病态模态；另一方面，由于只参数化了速度剖面，每次评估积分厚度和耗散系数都必须在有限元（Finite Element Method, FEM）的每个求积点实时执行昂贵的数值积分，尤其对于对数律区呈指数变化特征的湍流剖面，既耗时又容易因求积精度不足而产生误差。
   - **二维经验关联式的启发式三维外推**（如 Nishida 的三方程 3D IBL，以 $Q_{\mathrm{IBL}} \equiv \{\delta_1^*, \delta_2^*, \theta_{11}\}$ 为主未知量）：虽然闭合项数量较少，但横流相关闭合量 $\{\theta_{12}, \theta_{21}, \theta_{22}, \theta_2^*, c_{f_2}\}$ 主要依赖启发式假设推导而非系统性三维数据回归，三维信息增强有限，极易错误表征复杂横流（尤其是发生方向反转的交叉型/S 型横流剖面）。

此外，从二维 IBL 沿用的湍流滞后方程（lag equation）与能量耗散关系在直接迁移到三维 RANS 基准数据时也存在显著偏差，亟需与闭合模型协同标定。因此，本文的核心目标是：**摒弃在线剖面求积与启发式三维外推，建立“物理引导变量选择 + 精确硬约束神经回归 + 一步式场反演湍流标定”的 3D IBL 闭合建模体系**。

---

## 2. 三维积分边界层控制方程与闭合定义

### 2.1 四方程 3D IBL 控制方程

本文沿用 [[Three-Dimensional Integral Boundary Layer Formulation for General Configurations|Drela (2013) 3D IBL]] 的四方程三维积分边界层控制方程。该方程组定义在三维物理空间中的二维拓扑流形（即边界层附着发展的物面）上，在薄剪切层假设（thin shear layer approximation）与一阶边界层近似下由质量与动量守恒沿法向积分推导得出，适用于无显著分离的高雷诺数气动流动。

设 $\hat{\mathbf{n}}$ 为指向流场外部的单位物面法向量，$\widetilde{\nabla}(\cdot)$ 与 $\widetilde{\nabla}\cdot(\cdot)$ 分别表示物面内梯度与物面内散度算子，$\mathbf{q}_{\mathrm{e}}$（幅值 $q_{\mathrm{e}}$）为外势流/无黏流模型给出的边界层外缘速度。完整方程组如下（原文 Eqs. (1)–(4)）：

$$
\frac{\partial m}{\partial t} + \widetilde{\nabla} \cdot \mathbf{M} - \rho_{\mathrm{e}} \mathbf{q}_{\mathrm{e}} \cdot \hat{\mathbf{n}}_{\mathrm{w}} = 0
$$

**通俗解释：** 这是**质量亏损（mass defect）积分方程**。其中 $m$ 为单位面积质量亏损，$\mathbf{M}$ 为面内质量通量亏损向量，$\rho_{\mathrm{e}}$ 为外缘密度，$\hat{\mathbf{n}}_{\mathrm{w}}$ 为壁面法向单位向量。该式将边界层内流体因黏性减速产生的排挤效应转化为等效壁面抽吸/吹出（transpiration）质量通量 $\rho_{\mathrm{e}}\mathbf{q}_{\mathrm{e}}\cdot\hat{\mathbf{n}}_{\mathrm{w}}$，在黏性-无黏耦合求解中充当外无黏流场的壁面边界条件，而不属于 4 个边界层内部演化方程本身。

$$
\frac{\partial \mathbf{M}}{\partial t} - \mathbf{q}_{\mathrm{e}} \frac{\partial m}{\partial t} + \widetilde{\nabla} \cdot \overline{\overline{\mathbf{P}}} + \mathbf{M} \cdot \widetilde{\nabla}\mathbf{q}_{\mathrm{e}} - \boldsymbol{\tau}_{\mathrm{w}} = \mathbf{0}
$$

**通俗解释：** 这是**动量亏损（momentum defect）积分方程**，本质上是物面切平面内的二维向量方程，包含 **2 个独立标量分量**。其中 $\overline{\overline{\mathbf{P}}}$ 是二阶动量亏损通量张量，$\boldsymbol{\tau}_{\mathrm{w}}$ 是壁面剪应力向量。该式刻画边界层内动量亏损在面内对流输运、外缘速度梯度（即压力梯度）驱动以及壁面摩阻消耗三者之间的平衡。

$$
\frac{\partial e}{\partial t} - \rho_{\mathrm{e}} \mathbf{Q} \cdot \frac{\partial \mathbf{q}_{\mathrm{e}}}{\partial t} - q_{\mathrm{e}}^2 \frac{\partial m}{\partial t} + \widetilde{\nabla} \cdot \mathbf{K} + \mathbf{D} \cdot \widetilde{\nabla}\left(q_{\mathrm{e}}^2\right) - 2\mathcal{D} = 0
$$

**通俗解释：** 这是**动能亏损（kinetic energy defect）标量积分方程**。其中 $e$ 为总动能亏损，$\mathbf{Q}$ 为速度亏损向量，$\mathbf{K}$ 为动能亏损通量向量，$\mathbf{D}$ 为密度亏损通量向量（不可压流动中恒为零），$\mathcal{D}$ 为黏性/湍流耗散积分。该方程是第 3 个控制方程，它独立于动量方程追踪边界层速度剖面的饱满程度（对应二维中的形状因子演化），是捕捉逆压梯度下剖面畸变与分离趋势的关键。

$$
\frac{\partial k^\circ}{\partial t} + \frac{e}{q_{\mathrm{e}}^2}\left(\mathbf{q}_{\mathrm{e}} \times \frac{\partial \mathbf{q}_{\mathrm{e}}}{\partial t}\right) \cdot \hat{\mathbf{n}} - \rho_{\mathrm{e}} \mathbf{Q} \times \frac{\partial \mathbf{q}_{\mathrm{e}}}{\partial t} \cdot \hat{\mathbf{n}} - 2\rho_{\mathrm{e}} \mathbf{Q}^\circ \cdot \frac{\partial \mathbf{q}_{\mathrm{e}}}{\partial t} + \widetilde{\nabla} \cdot \mathbf{K}^\circ + \left\{\mathbf{q}_{\mathrm{e}} \times \left[\left(\frac{\mathbf{E}}{q_{\mathrm{e}}^2} \cdot \widetilde{\nabla}\right)\mathbf{q}_{\mathrm{e}}\right]\right\} \cdot \hat{\mathbf{n}} - \frac{1}{2}\rho_{\mathrm{e}} \mathbf{Q} \times \widetilde{\nabla}\left(q_{\mathrm{e}}^2\right) \cdot \hat{\mathbf{n}} - \rho_{\mathrm{e}} \mathbf{Q}^\circ \cdot \widetilde{\nabla}\left(q_{\mathrm{e}}^2\right) + \mathcal{D}^\times + 2\mathcal{D}^\circ = 0
$$

**通俗解释：** 这是第 4 个标量控制方程——**横向曲率（lateral curvature）积分方程**。其中 $k^\circ$ 为曲率亏损，$\mathbf{K}^\circ$ 为曲率亏损通量，$\mathbf{Q}^\circ$ 为亏损曲率体积通量，$\mathbf{E}$ 为总动能通量亏损，$\mathcal{D}^\times$ 为剪应力各向异性做功积分，$\mathcal{D}^\circ$ 为横向黏性做功积分。在三维边界层中，若横向压力梯度沿程反号，壁面附近低动量流体比外缘高动量流体更早转向，会形成沿法向正负交错的**交叉型（crossover / S 型）横流速度剖面**。早期三方程 3D IBL（仅含动量与动能方程）无法分辨这种 S 型剖面与零横流剖面，加入该方程正是为了引入额外的横流自由度以准确刻画交叉横流。

### 2.2 局部流向-横流坐标系与积分闭合量定义

在薄剪切层近似下忽略法向速度，将三维边界层内速度剖面 $\mathbf{q}(n)$ 投影到由外缘无黏速度 $\mathbf{q}_{\mathrm{i}}$（一阶边界层理论中沿法向恒等于 $\mathbf{q}_{\mathrm{e}}$）定义的局部**流向-横流正交右手基** $\{\hat{\mathbf{s}}_1, \hat{\mathbf{s}}_2, \hat{\mathbf{n}}\}$ 上（原文 Eqs. (6)–(8)）：

$$
\begin{aligned}
\mathbf{q}(n) &\approx \widetilde{\mathbf{q}}(n) \equiv U\mathbf{q}_1 + W\mathbf{q}_2, \qquad \mathbf{q}_1 \equiv q_{\mathrm{i}}\hat{\mathbf{s}}_1, \qquad \mathbf{q}_2 \equiv q_{\mathrm{i}}\hat{\mathbf{s}}_2 \\
\hat{\mathbf{s}}_1 &\equiv \frac{\mathbf{q}_{\mathrm{i}}}{q_{\mathrm{i}}}, \qquad \hat{\mathbf{s}}_2 \equiv \frac{\hat{\mathbf{n}} \times \hat{\mathbf{s}}_1}{\|\hat{\mathbf{n}} \times \hat{\mathbf{s}}_1\|}, \qquad \hat{\mathbf{n}} \equiv \hat{\mathbf{s}}_1 \times \hat{\mathbf{s}}_2, \qquad \Delta\psi(n) = \psi - \psi_{\mathrm{i}} = \arctan\frac{W}{U}
\end{aligned}
$$

**通俗解释：** 下标 `1` 代表局部外缘流向，下标 `2` 代表垂直于外缘流向的物面横流方向；$U(n)$ 与 $W(n)$ 分别是经外缘速度幅值 $q_{\mathrm{i}}$ 归一化的无量纲流向与横流速度剖面；$\Delta\psi(n)$ 是边界层内局部速度方向相对于外缘无黏流向的偏转角剖面。论文特别指出，本文采用右手系 $\{\hat{\mathbf{s}}_1, \hat{\mathbf{s}}_2, \hat{\mathbf{n}}\}$，这与 Drela (2013) 原文存在手性约定差异，仅导致部分横流闭合量（如 $\mathcal{D}^\circ$ 中 $\pm(\psi_{\mathrm{i}}-\psi)$ 的正负号）出现记号差别，不改变物理本质。

![[assets/zhang-2022-3dibl-pcnn/论文中图2_三维边界层流向与横流速度剖面.png]]

利用局部基 $\{\mathbf{q}_1, \mathbf{q}_2\}$，控制方程中全部积分亏损量、壁面剪应力与耗散积分均可拆解为厚度变量与无量纲系数（如 $\mathbf{M} = \rho_{\mathrm{e}}(\delta_1^*\mathbf{q}_1 + \delta_2^*\mathbf{q}_2)$，$\overline{\overline{\mathbf{P}}} = \rho_{\mathrm{e}}\sum_{i,j\in\{1,2\}}\theta_{ij}\mathbf{q}_i\otimes\mathbf{q}_j$，$\mathbf{K} = \rho_{\mathrm{e}}q_{\mathrm{e}}^2(\theta_1^*\mathbf{q}_1+\theta_2^*\mathbf{q}_2)$，$\mathbf{K}^\circ = \rho_{\mathrm{e}}q_{\mathrm{e}}^2(\theta_1^\circ\mathbf{q}_1+\theta_2^\circ\mathbf{q}_2)$，$\boldsymbol{\tau}_{\mathrm{w}} = \frac{1}{2}\rho_{\mathrm{e}}q_{\mathrm{e}}(c_{f_1}\mathbf{q}_1+c_{f_2}\mathbf{q}_2)$，$\mathcal{D} = \rho_{\mathrm{e}}q_{\mathrm{e}}^3 c_{\mathcal{D}}$，$\mathcal{D}^\times = \rho_{\mathrm{e}}q_{\mathrm{e}}^3 c_{\mathcal{D}}^\times$，$\mathcal{D}^\circ = \rho_{\mathrm{e}}q_{\mathrm{e}}^3 c_{\mathcal{D}}^\circ$）。在薄剪切层近似下，三个耗散积分简化为（原文 Eq. (9)）：

$$
\mathcal{D} \approx \int \boldsymbol{\tau} \cdot \frac{\partial \mathbf{q}}{\partial n}\,\mathrm{d}n, \qquad
\mathcal{D}^\times \approx \int \boldsymbol{\tau} \times \frac{\partial \mathbf{q}}{\partial n} \cdot \hat{\mathbf{n}}\,\mathrm{d}n, \qquad
\mathcal{D}^\circ \approx \int \boldsymbol{\tau} \cdot \frac{\partial\left[(\psi_{\mathrm{i}}-\psi)\mathbf{q}\right]}{\partial n}\,\mathrm{d}n
$$

**通俗解释：** 上述三式把三维应力张量散度与速度场的复杂点积/叉积简化为沿法向 $n$ 的剪应力向量 $\boldsymbol{\tau}$ 与法向速度梯度 $\partial\mathbf{q}/\partial n$ 的积分。关键物理推论是：对于**层流**或**各向同性涡黏假设的湍流**（如 RANS-SA），剪应力 $\boldsymbol{\tau}$ 与速度法向梯度 $\partial\mathbf{q}/\partial n$ 处处同向平行，因此叉积项 $\mathcal{D}^\times$（即 $c_{\mathcal{D}}^\times$）**恒等于零**。

引入名义边界层厚度 $\delta$、无量纲法向坐标 $\eta \equiv n/\delta$、无量纲密度剖面 $R(n) \equiv \rho(n)/\rho_{\mathrm{e}}$、归一化合速度平方 $Q^2 \equiv U^2 + W^2$ 以及无量纲剪应力剖面 $S(n) \equiv \frac{1}{Re_\delta}\frac{\mu(n)}{\mu_{\mathrm{e}}}\frac{\mathrm{d}U}{\mathrm{d}\eta}$、$T(n) \equiv \frac{1}{Re_\delta}\frac{\mu(n)}{\mu_{\mathrm{e}}}\frac{\mathrm{d}W}{\mathrm{d}\eta}$（其中 $Re_\delta \equiv \rho_{\mathrm{e}}q_{\mathrm{e}}\delta/\mu_{\mathrm{e}}$），全部 19 个厚度变量与 5 个摩阻/耗散系数定义为（原文 Eqs. (10)–(11)）：

$$
\begin{aligned}
\delta_0^* &\equiv \delta\int(1-R)\,\mathrm{d}\eta, & \theta_{11} &\equiv \delta\int(1-U)RU\,\mathrm{d}\eta, & \delta_1^\circ &\equiv \delta\int(-\Delta\psi)U\,\mathrm{d}\eta \\
\delta_1^* &\equiv \delta\int(1-RU)\,\mathrm{d}\eta, & \theta_{12} &\equiv \delta\int(1-U)RW\,\mathrm{d}\eta, & \delta_2^\circ &\equiv \delta\int(-\Delta\psi)W\,\mathrm{d}\eta \\
\delta_2^* &\equiv \delta\int(-RW)\,\mathrm{d}\eta, & \theta_{21} &\equiv \delta\int(-W)RU\,\mathrm{d}\eta, & \theta_0^\circ &\equiv \delta\int(-\Delta\psi)Q^2 R\,\mathrm{d}\eta \\
\delta'_1 &\equiv \delta\int(1-U)\,\mathrm{d}\eta, & \theta_{22} &\equiv \delta\int(-W)RW\,\mathrm{d}\eta, & \theta_1^\circ &\equiv \delta\int(-\Delta\psi)Q^2 RU\,\mathrm{d}\eta \\
\delta'_2 &\equiv \delta\int(-W)\,\mathrm{d}\eta, & \theta_0^* &\equiv \delta\int(1-Q^2)R\,\mathrm{d}\eta, & \theta_2^\circ &\equiv \delta\int(-\Delta\psi)Q^2 RW\,\mathrm{d}\eta \\
\theta_{10} &\equiv \delta\int(1-U)R\,\mathrm{d}\eta, & \theta_1^* &\equiv \delta\int(1-Q^2)RU\,\mathrm{d}\eta, & c_{f_1} &= 2S(0), \quad c_{f_2} = 2T(0) \\
\theta_{20} &\equiv \delta\int(-W)R\,\mathrm{d}\eta, & \theta_2^* &\equiv \delta\int(1-Q^2)RW\,\mathrm{d}\eta, & c_{\mathcal{D}} &= \int\left(S\frac{\mathrm{d}U}{\mathrm{d}\eta}+T\frac{\mathrm{d}W}{\mathrm{d}\eta}\right)\mathrm{d}\eta \\
c_{\mathcal{D}}^\times &= \int\left(S\frac{\mathrm{d}W}{\mathrm{d}\eta}-T\frac{\mathrm{d}U}{\mathrm{d}\eta}\right)\mathrm{d}\eta, & c_{\mathcal{D}}^\circ &= \int\left(S\frac{\mathrm{d}(-\Delta\psi U)}{\mathrm{d}\eta}+T\frac{\mathrm{d}(-\Delta\psi W)}{\mathrm{d}\eta}\right)\mathrm{d}\eta
\end{aligned}
$$

**通俗解释：** 这组积分把连续的法向速度与应力剖面压缩为 19 个厚度变量与 5 个摩阻/耗散无量纲系数（包括壁面流向/横流摩阻系数 $c_{f_1}, c_{f_2}$ 以及总耗散、各向异性做功和横向做功系数 $c_{\mathcal{D}}, c_{\mathcal{D}}^\times, c_{\mathcal{D}}^\circ$）。与 Drela (2013) 将 $\delta$ 作为主未知量求解不同，本文闭合模型中 $\delta$ 仅起名义归一化作用，不作为求解变量出现。

将所有厚度变量除以**流向动量厚度** $\theta_{11}$，定义 18 个无量纲形状因子（原文 Eq. (13)）：$H_0=\delta_0^*/\theta_{11}$、$H_1=\delta_1^*/\theta_{11}$、$H_2=\delta_2^*/\theta_{11}$、$H_{k_1}=\delta'_1/\theta_{11}$、$H_{k_2}=\delta'_2/\theta_{11}$、$H_{10}=\theta_{10}/\theta_{11}$、$H_{20}=\theta_{20}/\theta_{11}$、$H_{12}=\theta_{12}/\theta_{11}$、$H_{21}=\theta_{21}/\theta_{11}$、$H_{22}=\theta_{22}/\theta_{11}$、$H_0^*=\theta_0^*/\theta_{11}$、$H_1^*=\theta_1^*/\theta_{11}$、$H_2^*=\theta_2^*/\theta_{11}$、$H_{d_1}=\delta_1^\circ/\theta_{11}$、$H_{d_2}=\delta_2^\circ/\theta_{11}$、$H_0^\circ=\theta_0^\circ/\theta_{11}$、$H_1^\circ=\theta_1^\circ/\theta_{11}$、$H_2^\circ=\theta_2^\circ/\theta_{11}$。由积分定义可直接导出 4 条精确代数恒等式，且在本文测试所假设的**不可压流动**（$R(n)\equiv 1, \mu(n)\equiv\mu_{\mathrm{e}}$）下额外满足 3 条简化关系（原文 Eqs. (14)–(15)）：

$$
\begin{aligned}
H_{10} &\equiv H_1 - H_0, & H_{20} &\equiv H_2, & H_{21} &\equiv H_{12} + H_2, & H_0^* &\equiv -H_0 + H_1 + 1 + H_{22} \\
H_0 &\equiv 0, & H_{k_1} &\equiv H_1, & H_{k_2} &\equiv H_2 && (\text{不可压简化})
\end{aligned}
$$

**通俗解释：** 上述精确恒等式与不可压简化直接消去了 7 个冗余形状因子（无需通过神经网络拟合，从而杜绝模型违背守恒代数关系），极大压缩了闭合映射的输出维度。一般而言，3D IBL 闭合问题的核心任务就是建立从低维独立参数 $\boldsymbol{v} \equiv (\mathbf{q}_{\mathrm{e}}, \rho_{\mathrm{e}}, \mu_{\mathrm{e}}, Q_{\mathrm{IBL}})$（其中 $Q_{\mathrm{IBL}} \in \mathbb{R}^4$ 为四方程 IBL 黏性求解变量）到完整闭合量向量 $\mathcal{F}(\boldsymbol{v})$ 的映射 $\boldsymbol{v} \mapsto \mathcal{F}(\boldsymbol{v})$，并分解为**变量选择**与**闭合函数构造**两大子任务。

### 2.3 湍流剪应力滞后方程与基准耗散关系

为模拟湍流边界层中的非平衡湍流剪应力历史效应，本文在四方程 3D IBL 基础上耦合求解第 5 个输运方程——**滞后方程（lag equation）**（原文 Eq. (18)）：

$$
\frac{\partial \mathcal{G}}{\partial t} + \mathbf{q}_{\mathrm{e}} \cdot \widetilde{\nabla}\mathcal{G} - \frac{q_{\mathrm{e}}}{2\widetilde{\delta}}\left[5.6\left((c_\tau)_{\mathrm{eq}}^{1/2} - c_\tau^{1/2}\right)\right] - \frac{q_{\mathrm{e}}}{B_{\mathrm{eq}}\delta_1^*}\left[\frac{c_{f_1}}{2} - \left(\frac{H_1 - 1}{A_{\mathrm{eq}}K_{\mathrm{dl}}H_1}\right)^2\right] + \widetilde{\nabla}\cdot\mathbf{q}_{\mathrm{e}} = 0
$$

**通俗解释：** 其中 $c_\tau \equiv \tau/(\rho_{\mathrm{e}} q_{\mathrm{e}}^2) \approx {q'}^2/q_{\mathrm{e}}^2$ 表征湍流剪应力幅值，对数变换变量 $\mathcal{G} \equiv \ln(q'/q_{\mathrm{e}}) = \ln(c_\tau^{1/2})$ 用于保证数值求解过程中 $c_\tau$ 严格为正；参数集 $\{\widetilde{\delta}, (c_\tau)_{\mathrm{eq}}, K_{\mathrm{dl}}, A_{\mathrm{eq}}, B_{\mathrm{eq}}, U_S\}$ 沿用 Zhang 等（2019）的定义。方程左侧前两项为 $\mathcal{G}$ 沿外缘流线的随流导数，第三项以平衡剪应力 $(c_\tau)_{\mathrm{eq}}$ 为目标驱动 $c_\tau$ 松弛衰减（体现“滞后”机制），后两项反映壁面摩阻、形状因子偏离平衡态以及外流散度对湍流剪应力的调制。

湍流剪应力 $c_\tau$ 仅通过能量耗散关系耦合回 3D IBL 控制方程。沿用自二维 IBL（Drela & Giles, 1987）的基准耗散关系为（原文 Eq. (19)）：

$$
c_{\mathcal{D}} = \frac{c_{f_1}}{2} U_S + c_\tau (1 - U_S)
$$

**通俗解释：** 该式将边界层总能量耗散系数 $c_{\mathcal{D}}$ 拆分为两部分：近壁黏性底层贡献 $\frac{1}{2}c_{f_1} U_S$ 与外层湍流尾迹区贡献 $c_\tau(1-U_S)$，其中 $U_S$ 为等效滑移速度（equivalent slip velocity）。由于该关联式最初针对二维边界层标定，在三维 RANS 基准数据下存在系统误差，因此本文第 3.5 节利用模型反演对其进行重新标定。

---

## 3. 核心方法论：物理约束神经网络闭合与模型反演

### 3.1 3D 边界层高保真数据集构建

为覆盖有利压力梯度、逆压梯度、强横流与近分离等多样化三维边界层状态，作者构建了一组**受空间变化压力梯度作用的三维平板边界层**算例库（例如改变平板上方“鱼雷形”扰动体的外形参数与空间位置以产生丰富压力场）：

- **三维层流数据集（15,000 个剖面样本）**：采用 Mark Drela 开发的 3D 微分边界层有限差分求解器 **DBL3** 生成。在薄剪切层假设下，DBL3 数值解在离散误差范围内可认为精确。
- **三维湍流数据集（78,000 个剖面样本）**：采用麻省理工学院（Massachusetts Institute of Technology, MIT）自主开发的解自适应数值模拟器 **SANS**（Solution Adaptive Numerical Simulator）求解 **RANS-SA** 方程生成。
- **数据粒度与取舍说明**：每个样本对应一个局部三维边界层剖面实例。论文明确说明未采用大涡模拟（Large Eddy Simulation, LES）、直接数值模拟（Direct Numerical Simulation, DNS）或风洞实验数据，原因在于其可用样本量极少、获取成本过高，且往往无法完整提取 Eq. (17) 所需的全部积分与耗散闭合量。

### 3.2 物理可解释的状态参数化与轻量级 FNN 架构

从数学上看，闭合建模属于“低维输入 $\boldsymbol{v}$ → 高维闭合向量 $\mathcal{F}(\boldsymbol{v})$”的降维回归问题。作者拒绝使用自编码器（autoencoder）等纯数据驱动潜空间方法，因为其数据需求过大且学出的潜变量缺乏物理可解释性；转而基于物理先验选定 5 维黏性状态向量：

$$
Q_{\mathrm{IBL}} \equiv \left\{\delta_1^*,\, \delta_2^*,\, \theta_{11},\, \theta_{12},\, c_\tau\right\}
$$

**通俗解释：** 前 4 个厚度变量分别刻画流向排挤效应（$\delta_1^*$）、横流排挤效应（$\delta_2^*$）、流向动量亏损（$\theta_{11}$）以及流向-横流耦合动量亏损（$\theta_{12}$），足以区分单调横流与交叉型 S 型横流模态；第 5 个变量 $c_\tau$ 配合滞后方程刻画湍流剪应力演化。

结合 $\theta_{11}$ 归一化、代数恒等式 Eq. (14)、不可压假设 Eq. (15) 以及各向同性剪应力恒等式 $c_{\mathcal{D}}^\times \equiv 0$，需要构造的无量纲输入向量与 12 维闭合输出向量缩减为（原文 Eqs. (20)–(21)）：

$$
\begin{aligned}
\boldsymbol{v} &\equiv \left(H_1,\, H_2,\, H_{12},\, Re_{\theta_{11}},\, c_\tau\right) \\
\mathcal{F}(\boldsymbol{v}) &\equiv \left(H_{22},\, H_1^*,\, H_2^*,\, H_{d_1},\, H_{d_2},\, H_0^\circ,\, H_1^\circ,\, H_2^\circ,\, c_{f_1},\, c_{f_2},\, c_{\mathcal{D}},\, c_{\mathcal{D}}^\circ\right)
\end{aligned}
$$

**通俗解释：** $\boldsymbol{v}$ 是经动量厚度 $\theta_{11}$ 与局部黏性无量纲化后的 5 个输入特征（若扩展至可压缩流，只需向 $\boldsymbol{v}$ 追加外缘马赫数 $M_{\mathrm{e}}$；其中 $Re_{\theta_{11}} = \rho_{\mathrm{e}}q_{\mathrm{e}}\theta_{11}/\mu_{\mathrm{e}}$ 因服从对数正态分布，在网络输入中实际取常用对数 $\lg(Re_{\theta_{11}})$）；$\mathcal{F}(\boldsymbol{v})$ 是需要由神经网络拟合的 12 个剩余独立无量纲闭合量。

**神经网络结构与训练配置**：
- **分立式子网络**：为 $\mathcal{F}(\boldsymbol{v})$ 的每一个标量分量**单独训练一个全连接前馈神经网络（FNN）**，不共享隐藏层，以最大化各闭合量的拟合精度。
- **刻意轻量化的拓扑**：经试错超参数调优，每个子网络仅含 **2 个隐藏层**，且每层宽度**等于输入维度 $d$**。论文强调，相比深而宽的大型网络，紧凑型网络在闭合建模中至关重要——因为在求解离散偏微分方程（Partial Differential Equation, PDE）的非线性系统时，每个有限元求积点在每次牛顿迭代中都需要高频前向评估并利用**自动微分（Automatic Differentiation, AD）**计算闭合雅可比导数。
- **平滑激活函数**：统一采用双曲正切激活函数 $\tanh$，以确保闭合函数无限次光滑可微，满足牛顿非线性求解器对雅可比连续可微的刚性要求。
- **训练细节**：数据集按 **80% 训练 / 20% 验证**划分以监测过拟合；由于网络本身复杂度极低，额外对权重/偏置施加 $L_1/L_2$ 正则化经观察并非必需。优化器采用自适应矩估计（Adaptive Moment Estimation, **ADAM**），学习率设为 $10^{-3}$；训练与模型筛选基于 **TensorFlow** 实现，最终导出部署至 MIT 内部数值求解器 **SANS** 中。

### 3.3 组稀疏输入正则化与自动变量筛选

为给每个闭合分量寻找最低维、抗过拟合且物理精简的输入子集，本文引入受组稀疏正则化（group sparse regularization / group Least Absolute Shrinkage and Selection Operator, Group Lasso）启发的**稀疏输入正则化（sparse-input regularization）**。将一般 FNN 写为复合函数 $h = g \circ a$，其中 $a(\boldsymbol{v})$ 为首层仿射变换，$g$ 封装首层激活函数及后续所有层（原文 Eq. (22)）：

$$
a(\boldsymbol{v}) = W\boldsymbol{v} + \mathbf{b} = \begin{bmatrix} | & | & \\ \mathbf{w}_1 & \mathbf{w}_2 & \cdots \\ | & | & \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ \vdots \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \\ \vdots \end{bmatrix}
$$

**通俗解释：** 权重矩阵 $W$ 的第 $i$ 列向量 $\mathbf{w}_i$ 承载了输入分量 $v_i$ 传向第一隐藏层全部神经元的连接权重。由于各输入分量 $v_i$ 均已归一化到相近数值区间，列向量的欧氏范数 $\|\mathbf{w}_i\|_2$ 直接量化了特征 $v_i$ 对网络输出的整体影响力；若整列 $\mathbf{w}_i \to \mathbf{0}$，则输入 $v_i$ 对网络完全失活。

训练时在常规均方误差（Mean Square Error, MSE）损失上叠加输入列范数惩罚项（原文 Eq. (23)）：

$$
\mathcal{L}_{\mathrm{reg}} = \gamma \sum_{i=1}^{d} \|\mathbf{w}_i\|_2
$$

**通俗解释：** 其中 $d$ 为候选输入维度，$\gamma$ 为权衡最小二乘拟合精度与输入稀疏性的可调超参数。与逐元素 $L_1$ 惩罚不同，对列向量取 $L_2$ 范数再求和（即组 Lasso 结构）会促使冗余输入特征的**整列权重同步衰减至零**，从而在训练过程中自动识别最小有效特征集。筛选完成后，剔除不显著输入并用精简子集重新训练最终闭合网络。

以湍流闭合量 $H_2^\circ\bigl(H_1, H_2, H_{12}, \lg(Re_{\theta_{11}})\bigr)$ 为例，各输入列向量的归一化 $L_2$ 范数如下表所示（原文 Table 1）：

| 输入分量 $v_i$ | $H_1$ | $H_2$ | $H_{12}$ | $\lg(Re_{\theta_{11}})$ |
| --- | :---: | :---: | :---: | :---: |
| $\dfrac{\|\mathbf{w}_i\|_2}{\max_j \|\mathbf{w}_j\|_2}$ | $0.446$ | $1.00$ | $0.492$ | $0.0275$ |

可见 $\lg(Re_{\theta_{11}})$ 的相对权重仅为 $2.75\%$，对 $H_2^\circ$ 影响微弱，因此将其剔除并简化为 $H_2^\circ(H_1, H_2, H_{12})$。对全部 12 个层流与湍流闭合量完成变量筛选后，得到最终函数依赖关系（原文 Eqs. (24)–(25)）：

$$
\begin{aligned}
&\text{层流：} && H_{22}(H_1, H_2, H_{12}), && H_1^*(H_1), && H_2^*(H_2, H_{12}), && H_{d_1}(H_2), \\
& && H_{d_2}(H_1, H_2, H_{12}), && H_0^\circ(H_2, H_{12}), && H_1^\circ(H_2, H_{12}), && H_2^\circ(H_1, H_2, H_{12}), \\
& && Re_{\theta_{11}} c_{f_1}(H_1), && Re_{\theta_{11}} c_{f_2}(H_1, H_2, H_{12}), && Re_{\theta_{11}} c_{\mathcal{D}}(H_1), && Re_{\theta_{11}} c_{\mathcal{D}}^\circ(H_1, H_2, H_{12})
\end{aligned}
$$

**通俗解释：** 在**层流**闭合关系中，依据层流雷诺数相似律，将摩阻与耗散系数预先乘以 $Re_{\theta_{11}}$（即拟合 $Re_{\theta_{11}}c_{f_1}, Re_{\theta_{11}}c_{f_2}, Re_{\theta_{11}}c_{\mathcal{D}}, Re_{\theta_{11}}c_{\mathcal{D}}^\circ$）后，全部 12 个层流闭合量均完全消除了对 $Re_{\theta_{11}}$ 的显式依赖；且流向主导量 $H_1^*, Re_{\theta_{11}}c_{f_1}, Re_{\theta_{11}}c_{\mathcal{D}}$ 经稀疏筛选后仅保留对流向形状因子 $H_1$ 的依赖，与经典二维层流相似解物理规律完全吻合。

$$
\begin{aligned}
&\text{湍流：} && H_{22}(H_1, H_2, H_{12}), && H_1^*(H_1, Re_{\theta_{11}}), && H_2^*(H_2, H_{12}), && H_{d_1}(H_2, H_{12}), \\
& && H_{d_2}(H_2, H_{12}), && H_0^\circ(H_2, H_{12}), && H_1^\circ(H_2, H_{12}), && H_2^\circ(H_1, H_2, H_{12}), \\
& && c_{f_1}(H_1, H_2, Re_{\theta_{11}}), && c_{f_2}(H_1, H_{12}, Re_{\theta_{11}}), && c_{\mathcal{D}}(Re_{\theta_{11}}, H_1, H_2, H_{12}, c_\tau), && c_{\mathcal{D}}^\circ(H_2, H_{12}, Re_{\theta_{11}}, c_{\mathcal{D}})
\end{aligned}
$$

**通俗解释：** 在**湍流**闭合关系中，由于对数律速度剖面受雷诺数调制，流向能量形状因子 $H_1^*$ 及全部壁面摩阻、能量耗散系数均显式保留了对 $Re_{\theta_{11}}$ 的依赖；其中总耗散系数 $c_{\mathcal{D}}$ 耦合了全部 5 个无量纲状态变量（并通过第 3.5 节模型反演重标定），横向耗散系数 $c_{\mathcal{D}}^\circ$ 则直接将 $c_{\mathcal{D}}$ 引入作为输入变量。

### 3.4 物理对称性与二维极限一致性的精确硬约束嵌入

普通 FNN 仅靠最小化数据上的均方误差属于“软约束”：受数据噪声、优化非凸性和样本量限制，既无法保证物理对称性严格成立，又会显著增加所需样本数。为此，本文通过对无约束基网络 $h: \mathbb{R}^d \to \mathbb{R}$ 进行代数包装，**以解析恒等方式精确嵌入三类物理硬约束**：

1. **横流镜像对称与反对称约束（Crossflow Symmetry / Anti-Symmetry）**：当横流速度剖面取反 $W(n) \mapsto -W(n)$（即流场关于外缘流向镜像翻转）时，流向偶对称量 $\{H_{22}, H_1^*, H_{d_2}, H_2^\circ, c_{f_1}, c_{\mathcal{D}}\}$ 必须保持不变，而横流奇反对称量 $\{H_2^*, H_{d_1}, H_0^\circ, H_1^\circ, c_{f_2}, c_{\mathcal{D}}^\circ\}$ 必须精确变号。令 $\overline{\boldsymbol{v}}$ 表示仅将 $\boldsymbol{v}$ 中横流相关分量（如 $H_2, H_{12}$）取反的镜像输入向量，构造目标闭合函数 $f(\boldsymbol{v})$ 为（原文 Eqs. (26)–(27)）：

$$
\begin{aligned}
f(\boldsymbol{v}) &\equiv h(\boldsymbol{v}) + h(\overline{\boldsymbol{v}}) &&\Longrightarrow & f(\boldsymbol{v}) &\equiv f(\overline{\boldsymbol{v}}) && (\text{对称 / 偶函数}) \\
f(\boldsymbol{v}) &\equiv h(\boldsymbol{v}) - h(\overline{\boldsymbol{v}}) &&\Longrightarrow & f(\boldsymbol{v}) &\equiv -f(\overline{\boldsymbol{v}}) && (\text{反对称 / 奇函数})
\end{aligned}
$$

**通俗解释：** 只需把同一个无约束神经网络 $h$ 分别在原输入 $\boldsymbol{v}$ 和横流取反输入 $\overline{\boldsymbol{v}}$ 上求值并相加或相减，就能在任意权重取值下**机器精度级**严格满足偶对称或奇反对称（例如 $H_{22}(H_1, H_2, H_{12}) \equiv H_{22}(H_1, -H_2, -H_{12})$ 与 $c_{f_2}(H_1, H_{12}, Re_{\theta_{11}}) \equiv -c_{f_2}(H_1, -H_{12}, Re_{\theta_{11}})$，原文 Eqs. (28)–(29)）。这种多元构造比 Mattheakis 等（2019）的单变量对称嵌入更简洁，且顺带使所有反对称闭合量在零横流二维状态下自动为零。

2. **二维成熟闭合关系的精确退化一致性**：当三维流动退化为无横流二维状态 $\boldsymbol{v}_{2\mathrm{D}}$（例如 $(H_1, H_2, H_{12}) = (H_1, 0, 0)$）时，三维闭合模型应无缝还原至经过长期验证的二维闭合模型 $f_{2\mathrm{D}}$（原文 Eq. (30)）：

$$
f(\boldsymbol{v}) \equiv f_{2\mathrm{D}}(\boldsymbol{v}) + h(\boldsymbol{v}) - h(\boldsymbol{v}_{2\mathrm{D}}) \quad \Longrightarrow \quad f(\boldsymbol{v}_{2\mathrm{D}}) \equiv f_{2\mathrm{D}}(\boldsymbol{v}_{2\mathrm{D}})
$$

**通俗解释：** 该结构将神经网络改造成相对于二维已知关联式的**纯三维残差修正项** $h(\boldsymbol{v}) - h(\boldsymbol{v}_{2\mathrm{D}})$。当横流为零时，$\boldsymbol{v} = \boldsymbol{v}_{2\mathrm{D}}$ 使残差精确抵消，三维闭合自动严格退化为成熟的二维闭合公式，防止三维拟合误差破坏二维基准精度。

3. **二维零截距（Zero-Intercept）条件**：对于偶对称但纯属三维效应的量（如 $H_{22}$ 在无横流时按定义恒为零，即 $H_{22}(H_1, 0, 0) \equiv 0$），通过减去二维基点值强制归零（原文 Eq. (31)）：

$$
f(\boldsymbol{v}) \equiv h(\boldsymbol{v}) - h(\boldsymbol{v}_{2\mathrm{D}}) \quad \Longrightarrow \quad f(\boldsymbol{v}_{2\mathrm{D}}) \equiv 0
$$

**通俗解释：** 尽管 $H_{22}$ 是横流的偶函数（$W$ 与 $-W$ 给出相同正/负号），但在横流严格消失时其积分 $\int(-W)RW\,\mathrm{d}\eta$ 必为零；上式确保网络在 $\boldsymbol{v}_{2\mathrm{D}}$ 处不产生非物理的残余截距偏置（并且可与偶对称形式叠加为 $h(\boldsymbol{v}) + h(\overline{\boldsymbol{v}}) - 2h(\boldsymbol{v}_{2\mathrm{D}})$）。

### 3.5 基于一步式模型反演的湍流耗散模型标定

由于湍流模型仅通过能量耗散系数 $c_{\mathcal{D}}$ 作用于 3D IBL 控制方程，本文在二维基准关系 Eq. (19) 上引入空间分布的乘法修正因子 $\beta(x, y, z)$（原文 Eq. (32)）：

$$
c_{\mathcal{D}} = \beta (c_{\mathcal{D}})_{2\mathrm{D}} = \beta \left[\frac{c_{f_1}}{2} U_S + c_\tau (1 - U_S)\right]
$$

**通俗解释：** 修正因子 $\beta$ 吸收了三维湍流效应及 RANS-SA 参考模型与经典二维经验公式 $(c_{\mathcal{D}})_{2\mathrm{D}}$ 之间的全部差异；若 $\beta \equiv 1$ 则退回原始二维耗散关系。

按照场反演与机器学习（Field Inversion and Machine Learning, FIML）思想，反演目标定义为在每个参考仿真算例的计算域上极小化 $c_{\mathcal{D}}$ 预测误差（原文 Eq. (33)）：

$$
\arg\min_{\beta} \left\| c_{\mathcal{D}} - (c_{\mathcal{D}})_{\mathrm{data}} \right\|
$$

**通俗解释：** 其中 $(c_{\mathcal{D}})_{\mathrm{data}}$ 是从高保真 RANS-SA 参考流场直接积分提取的能量耗散系数参考场。这一反演策略包含两项极为精妙的算法设计：

1. **避免下游综合量反演的不适定性**：与传统 FIML 通过匹配升力系数、阻力系数或转捩位置等下游关注物理量（Quantity of Interest, QoI）来反演 $\beta$ 不同，本文直接以中间物理量 $(c_{\mathcal{D}})_{\mathrm{data}}$ 为目标。作者指出，匹配下游积分 QoI 往往是不适定的，极易将数值离散误差或其他闭合模型误差混入湍流修正项，导致“误差偶然抵消”或过拟合。
2. **绕开迭代伴随优化的“一步式（one-shot）”最优反演**：常规场反演需要构建 PDE 约束优化（通常配合伴随梯度），在每次优化迭代中反复求解完整控制方程，计算代价高昂。而在 3D IBL 框架中，因为 $(c_{\mathcal{D}})_{\mathrm{data}}$ 可从参考解直接获取并作为已知场注入 3D IBL 方程组，这本身就对应 Eq. (33) 的**理论零误差最优解**！因此，**只需单次求解 3D IBL 方程**即可同时得到最优状态下的基准耗散场 $(c_{\mathcal{D}})_{2\mathrm{D}}$，继而通过简单代数除法 $\beta = (c_{\mathcal{D}})_{\mathrm{data}} / (c_{\mathcal{D}})_{2\mathrm{D}}$ 直接获得最优 $\beta$ 空间分布。最后，汇总所有算例反演得到的 $\beta$ 样本，沿用第 3.2–3.4 节的 FNN 回归方法拟合闭合映射 $(H_1, H_2, H_{12}, Re_{\theta_{11}}, c_\tau) \mapsto \beta$，从而具备对未知算例的预测能力。

---

## 4. 实验设置与结果分析

所有训练好的物理约束 FNN 闭合模型与标定后的湍流耗散闭合模型均嵌入 MIT 的 **SANS** 代码库中，采用**间断 Galerkin（Discontinuous Galerkin, DG）有限元法**对四方程 3D IBL 与滞后方程进行离散，并利用牛顿非线性求解器（借助自动微分求闭合雅可比）进行求解。论文报告了两组核心验证算例。

### 4.1 算例一：三维层流边界层（鱼雷形物体诱导平板流）

- **实验设置**：采用 Drela (2013) 提出的经典三维层流验证算例——平板上方放置一个由鼻部三维点源近似模拟的“鱼雷形（torpedo-shaped）”扰动体，在下方平板上诱导出显著的流向顺压/逆压梯度及强烈横向压力梯度，从而在平板上激发强加速、近分离以及交叉型（crossover）横流等多种三维边界层剖面（见图 3）。**关键在于：该测试构型未包含在闭合模型的训练数据集中**，属于分布外测试构型。计算域为相对来流（沿 $+x$ 方向）旋转 $45^\circ$ 布置的 **$50 \times 50$ 四边形网格**（$x \in [0.1, 1.4]$，$y \in [-0.67, 0.67]$ 左右），在两条上游入流边施加 Blasius 层流边界条件；参考解由 Drela 的三维微分边界层空间推进有限差分求解器 **DBL3** 在同一 $50 \times 50$ 网格上算得。

![[assets/zhang-2022-3dibl-pcnn/论文中图3_鱼雷形物体平板三维层流边界层算例设置.png]]

- **压力场特征与定量结果**：如图 4 所示，鱼雷体在平板表面诱导出强烈的三维非对称压力系数分布，$c_p$ 从上游高压滞止峰（$x \approx 0.45, y = 0$ 处达到 $+1.61 \times 10^{-1}$）骤降至下游低压吸力峰（$x \approx 0.63, y = 0$ 处低至 $-1.77 \times 10^{-1}$），随后在下游恢复产生显著逆压梯度与横向压力梯度。

![[assets/zhang-2022-3dibl-pcnn/论文中图4_平板表面压力系数分布.png]]

- **IBL3 与 DBL3 对比**：图 5 展示了三维积分边界层求解器（3D Integral Boundary Layer solver, IBL3）与高保真微分边界层参考解（DBL3）的流向动量厚度 $\theta_{11}$（图中标注为 `t11`，该量直接决定远场下游阻力预测）的三维曲面叠加图与二维云图对比。全计算域内 $\theta_{11}$ 的变化跨度超过 6 倍（从低压加速区中心 $x \approx 0.6, y = 0$ 处的最小值 $5.45 \times 10^{-4}$ 增长至下游中心线出口 $x \approx 1.4, y = 0$ 处的峰值 $3.57 \times 10^{-3}$）。从三维网格叠加和左右并排云图可见，装配物理约束 FNN 闭合的 IBL3 在整个三维复杂压梯场中（包括低压谷值区、横向偏折区和下游剧烈增厚脊线）与 DBL3 高度吻合，证实了新闭合模型对未知三维层流构型的有效泛化能力。

![[assets/zhang-2022-3dibl-pcnn/论文中图5_IBL3与DBL3流向动量厚度对比.png]]

### 4.2 算例二：模型反演重新标定的湍流能量耗散关系

- **实验设置**：考察零压力梯度（zero pressure gradient）平板全湍流边界层（计算域 $x \in [0, 1.0]$，$y \in [-0.5, 0.0]$），对比 **SANS-IBL3** 分别采用基准二维耗散公式 Eq. (19) 与经一步式模型反演 + 神经网络回归标定后的修正公式 Eq. (32) 所预测的耗散系数 $c_{\mathcal{D}}$，以 SANS 求解的 **RANS-SA** 结果作为参考基准。

![[assets/zhang-2022-3dibl-pcnn/论文中图6_基准与模型反演标定湍流耗散系数对比.png]]

- **定量结果对比**（读自论文图 6 坐标轴与色标）：
  - **RANS-SA 参考解**：沿平板流向 $x \in [0, 1.0]$，$c_{\mathcal{D}}$ 从前缘附近的 $0.0024$ 单调平滑衰减至后缘附近的 $0.0015$。
  - **基准二维耗散模型（图 6a，Eq. (19)）**：在前缘区域显著高估耗散系数（最高达 $0.00312$，较 RANS 参考值 $0.0024$ 高出约 $30\%$），而在中下游（约 $x > 0.45$）转而低估（降至 $0.00144$），三维剖面图中红线（IBL3）与蓝线（RANS）呈明显交叉偏离。
  - **模型反演重标定模型（图 6b，Eq. (32)）**：除极近前缘入口过渡处存在轻微上冲（色标上限 $0.00280$）外，自 $x \approx 0.08$ 直至后缘 $x = 1.0$，SANS-IBL3 预测曲线（红线）与 RANS-SA 参考解（蓝线）紧密重合，下游终点值 $0.00152$ 与参考值 $0.0015$ 高度一致，显著消除了基准二维公式的系统性偏差。

---

## 5. 关键贡献

1. **构建了面向四方程 3D IBL 的全数据驱动神经闭合体系**：收集了 15,000 个三维层流（DBL3）与 78,000 个三维湍流（RANS-SA）边界层剖面样本，采用面向自动微分与牛顿求解优化的紧凑分立式 $\tanh$ 前馈神经网络（2 隐层、宽等于输入维度），规避了假设剖面法在线数值求积的效率与精度瓶颈以及启发式外推对交叉横流的误表征。
2. **提出组稀疏输入正则化特征筛选流程**：在 FNN 首层权重矩阵列范数上施加 $\gamma\sum_i \|\mathbf{w}_i\|_2$ 惩罚，以数据驱动方式自动精简全部 12 个层流与湍流闭合量的输入依赖，恢复出符合层流相似律与湍流对数律物理直觉的低维精简映射。
3. **实现了多种物理约束的解析级精确硬嵌入**：通过极简洁的网络包装结构 $h(\boldsymbol{v}) \pm h(\overline{\boldsymbol{v}})$ 与 $f_{2\mathrm{D}}(\boldsymbol{v}) + h(\boldsymbol{v}) - h(\boldsymbol{v}_{2\mathrm{D}})$，在不增加网络深度的前提下以机器精度同时保证横流镜像对称/反对称性、二维成熟闭合退化一致性与零截距条件。
4. **提出面向 IBL 湍流耗散标定的一步式模型反演方法**：精准定位到 $c_{\mathcal{D}}$ 是滞后方程影响 IBL 的唯一通道，通过直接将高保真参考场 $(c_{\mathcal{D}})_{\mathrm{data}}$ 注入 IBL 方程并在单次正向求解中代数提取最优修正因子 $\beta = (c_{\mathcal{D}})_{\mathrm{data}}/(c_{\mathcal{D}})_{2\mathrm{D}}$，彻底避免了昂贵的迭代 PDE 伴随反演及下游 QoI 匹配的不适定风险。

---

## 6. 局限性与适用边界

1. **物理假设与流动状态覆盖边界**：本文测试算例全部基于**不可压流动**假设（$R(n)\equiv 1, \mu(n)\equiv\mu_{\mathrm{e}}$），尚未引入马赫数 $M_{\mathrm{e}}$ 演示可压缩高速边界层闭合；同时四方程 IBL 本身依赖薄剪切层与一阶边界层近似，不适用于大尺度流动分离；此外文中亦未纳入自然转捩（free transition）闭合验证。
2. **湍流精度受限于参考数据源的物理天花板**：论文坦承，模型反演标定得到的湍流模型无法超越参考数据源本身的物理局限。由于湍流训练集与标定基准来自假设各向同性涡黏的 **RANS-SA**（隐含 $c_{\mathcal{D}}^\times \equiv 0$），标定后的 3D IBL 只能以远低于 RANS 的代价逼近 RANS-SA 精度，而无法捕捉三维强横流中的剪应力-应变率不共线（各向异性）效应；要突破此瓶颈需换用 LES/DNS 等更高保真数据源。
3. **验证算例复杂度与定量报告深度有限**：湍流验证仅展示了**二维零压力梯度平板**上的 $c_{\mathcal{D}}$ 分布，尚未在带强三维横流、强逆压梯度或真实三维机翼构型的全湍流边界层（尤其是与外势流双向强耦合的 VII 闭环）中检验新闭合的精度与牛顿求解鲁棒性；且层流验证仅以云图/曲面图展示了 $\theta_{11}$，未给出 $H_1, H_2, c_{f_1}, c_{f_2}$ 或交叉横流剖面的定量误差统计表及实际加速比数据。
4. **一步式场反演的前提条件**：单次求解免迭代反演高度依赖参考高保真流场能够直接提取出精确的中间物理场 $(c_{\mathcal{D}})_{\mathrm{data}}$；当仅有稀疏风洞实验压力/气动力数据而缺乏完整剖面耗散场时，该捷径失效，仍需回退到基于伴随的迭代场反演框架。

---

## 7. 核心相关文献与学术脉络

本文处于“经典边界层积分理论”与“物理约束科学机器学习”的交汇点，其直接学术脉络由以下 3 篇核心文献勾勒：

1. **Drela (2013)** —— [[Three-Dimensional Integral Boundary Layer Formulation for General Configurations|Drela (2013) 3D IBL]]：在一般三维曲面流形上提出了包含横向曲率方程的**四方程 3D IBL 理论体系**与鱼雷体平板基准算例，首次使 IBL 具备系统刻画交叉型（S 型）横流剖面的控制方程基础，但其原始闭合依赖假设速度剖面与在线数值求积。本文直接继承其全部控制方程与测试基准，用物理约束 FNN 替换其闭合核心。
2. **Nishida (1996)**（MIT 博士论文，*Fully Simultaneous Coupling of the Full Potential Equation and the Integral Boundary Layer Equations in Three Dimensions*）：将二维 XFOIL/MSES 关联式与全势流强耦合推广至三维，构建了以 $\{\delta_1^*, \delta_2^*, \theta_{11}\}$ 为主未知量的三方程 3D IBL，但其横流闭合项基于启发式假设构造，难以捕捉复杂横流畸变。本文通过系统性三维高保真数据回归与四方程参数化突破了该局限。
3. **Singh, Medida & Duraisamy (2017)**（*AIAA Journal*, *Machine-Learning-Augmented Predictive Modeling of Turbulent Separated Flows over Airfoils*）：奠定了**场反演与机器学习（FIML）**范式，先通过离散伴随迭代优化反演出湍流模型空间修正场 $\beta(\mathbf{x})$，再训练神经网络将局部流动特征映射到 $\beta$。本文将其思想迁移到 3D IBL 滞后方程标定中，并针对 IBL 耗散项的单一入口特性将其大幅简化为免迭代的一步式最优场反演。

### 文献库跨笔记关联

- **直接继承**：[[Three-Dimensional Integral Boundary Layer Formulation for General Configurations|Drela (2013) 3D IBL]] —— 本文直接采用其四方程 3D IBL 控制方程组（Eqs. (1)–(4)）与鱼雷体平板三维层流验证算例，将其假设剖面在线求积闭合升级为物理约束 FNN 闭合与模型反演标定。
- **机制合流**：[[NeuralFoil An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning|NeuralFoil (Sharpe & Hansman, 2025)]] —— 同样源自 MIT 气动生态并将物理对称性/先验结构硬编码进紧凑神经网络以加速黏性气动预测；差异在于 NeuralFoil 是直接以神经网络替代整个二维 XFOIL 气动映射（端到端代理），而本文保留三维 PDE 控制方程骨架，仅用紧凑可微 FNN 替代底层局部本构闭合。
- **方法比较**：[[Solver-in-the-Loop Learning from Differentiable Physics to Interact with Iterative PDE-Solvers|Solver-in-the-Loop (Um et al., 2020)]] —— 两者均探索神经网络与 PDE 数值求解器的深度融合以修正低保真模型偏差；Solver-in-the-Loop 通过穿过迭代可微求解器的端到端反向传播在线学习修正算子，而本文利用 IBL 耗散通道的显式解耦特性，通过一步式场反演离线构造 $\beta$ 监督信号并配合精确对称性硬约束训练局部闭合网络。
- **互补模块**：[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]] —— Preston 等人以带不变性约束的神经网络修正边界元/势流**外流**基本解核函数以引入压缩性，而本文以带对称性硬约束的神经网络闭合三维**近壁黏性**积分边界层方程，两者分别在黏性-无黏耦合（VII）框架的无黏外场与黏性内层两条路径上推进“物理骨架 + 神经本构”范式。
- **所属专题**：[[势流面元法与可微伴随]]。
