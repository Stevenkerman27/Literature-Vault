---
title: "NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning"
authors:
  - "Peter Sharpe"
  - "R. John Hansman"
year: 2025
venue: "arXiv preprint"
arxiv: "2503.16323"
url: "https://arxiv.org/abs/2503.16323"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Sharpe2025_NeuralFoil.pdf"
status: read
tags:
  - airfoil-aerodynamics
  - physics-informed-ml
  - surrogate-modeling
  - xfoil
  - integral-boundary-layer
  - uncertainty-quantification
  - automatic-differentiation
  - shape-optimization
  - cst-parameterization
  - compressibility-correction
---

> [!abstract] 摘要译述
> NeuralFoil 是一个基于 Python 的开源快速翼型气动分析工具，其设计目标与 XFoil 相似。在控制等效精度的前提下，NeuralFoil 相比 XFoil 实现了 8 倍至 1,000 倍的计算加速。它能够在极宽的输入空间上同时计算宏观与局部气动量（升力、阻力、速度分布等），覆盖范围包括：18 维翼型几何空间（可包含舵面偏转）、$360^\circ$ 全迎角范围、$10^2$ 至 $10^{10}$ 量级雷诺数、从零马赫数至跨声速阻力发散的亚声速流动，以及可变的来流湍流与转捩参数。其预测结果与 XFoil 高度吻合：在常规简单工况下阻力平均相对误差仅为 0.37%，而在包含大量失速后与转捩敏感工况的测试集上也低至 2.0%。得益于 $C^\infty$ 无限次光滑连续解、原生兼容自动微分以及无不收敛问题的有界计算耗时，NeuralFoil 特别适用于基于梯度的气动外形优化。
>
> NeuralFoil 融合了物理信息机器学习技术与解析物理模型。其中的物理先验包括结构化嵌入网络架构的对称性、基于领域知识的潜空间特征工程，以及面向已知物理极限工况的保证外推能力。本文还提出了一种新的代理模型不确定性量化方法，用以支撑鲁棒气动设计优化。最后，文章通过多项验证与实用翼型设计优化案例（同时包含气动与非气动约束）展示了该工具的方法与性能：NeuralFoil 驱动的优化可在数秒内生成在几何外形与气动性能上均几乎等同于专家设计的翼型，为后续专家精细修形提供高质量起点。

# 一句话定位

**本文构建了面向亚声速翼型分析与梯度优化的开源物理信息混合代理模型 NeuralFoil：以约 791 万次不可压 XFoil 样本为底座，通过 18 维 CST 几何参数化、物理潜空间编解码、Swish $C^\infty$ 连续网络、镜像翻转对称性硬嵌入、Mahalanobis 距离修正的自报告分析置信度，以及 $360^\circ$ 失速后与 Laitone/Mason 亚跨声速解析修正，在等效精度下较 XFoil 实现 $8\times\text{–}1,000\times$ 加速，并彻底消除传统耦合边界层求解器的不收敛、非唯一与梯度突变瓶颈。**

## 1. 问题与动机

飞行器概念设计中，机翼外形设计通常分解为平面形状设计与二维翼型设计。翼型设计是一项典型的多学科权衡问题，需要同时兼顾多工况剖面阻力（含非设计点性能）、俯仰力矩与后缘弯度（决定配平阻力与发散速度）、舵面铰链力矩与操纵效率、失速特性、结构梁与燃油容积所需的厚度分布、边界层转捩与表面粗糙度敏感性、前缘吸力峰（控制临界马赫数或空化）、激波稳定性以及可制造性（如平底/凸包蒙皮与最小后缘夹角）。

目前计算辅助翼型设计主要有三类范式：
1. **反设计法**（如 XFoil 与 Eppler Profil）：利用保角变换由目标压力分布反推翼型外形，物理直观但难以直接施加结构厚度、制造工艺等非气动约束，且保角变换严格仅适用于势流主导的无黏压力分布；
2. **直接手工法**：人工迭代修改几何并调用 XFoil、MSES 或雷诺平均 Navier–Stokes（Reynolds-Averaged Navier–Stokes, RANS）CFD 工具正算，容易满足非气动约束，但高度依赖专家经验；
3. **数值优化法**：对参数化翼型在气动与非气动约束下极小化目标函数，能在复杂非常规约束下以低几个数量级的工程工时达到专家水平（前提是优化问题表述得当）。

在亚声速翼型分析领域，Drela 开发的 **XFoil**（势流面元法强耦合积分边界层 Integral Boundary Layer, IBL）是公认的黄金标准——在该流动域内精度甚至高于常规 RANS CFD，而计算代价低约 $1,000\times$。然而，XFoil 存在四项根本性缺陷，使其极不适合直接驱动梯度优化或实时飞行控制：

- **不保证收敛**：面对激进几何或敏感工况时，XFoil 常发散给出无意义极值，甚至陷入死循环或异常崩溃；而数值优化与实时模型预测控制需要“对任意输入始终给出合理结果”的鲁棒求解器（在高不确定区域宁可略微保守高估阻力，以将优化器推回合理设计域）。
- **解的非唯一性与迟滞**：同一组输入（翼型、迎角、雷诺数、马赫数）可能存在多个物理真实解（例如迎角上扫至 $12^\circ$ 分离而下扫需至 $11^\circ$ 以下才再附），导致微小参数扰动引发解在不同 Newton 吸引域之间跳变，使有限差分梯度无界失效。
- **非光滑性（仅 $C^0$ 连续而非 $C^1$ 连续）**：XFoil 的 von Kármán 动量与动能积分边界层方程对层流与湍流采用不同的经验闭合关系（将动能形状因子 $H^*$、摩阻系数 $c_f$、耗散系数 $c_{\mathcal{D}}$ 表示为形状因子 $H$ 与动量厚度雷诺数 $\mathrm{Re}_\theta$ 的函数）。尽管 XFoil 在转捩区间引入了割单元（cut-cell）处理以维持 $C^0$ 连续（避免转捩点在离散节点间硬跳变），每当单个节点由层流方程切换至湍流方程时，导数仍发生剧烈折断，导致梯度优化器提前停滞在虚假局部极小点。
- **磁盘输入输出（I/O）通信瓶颈**：多数外部优化器通过读写硬盘文本文件与 XFoil 交互而非内存共享，在单次运行极快的高通量优化或气动建库任务中引入不可忽视的运行开销。

因此，作者提出 **NeuralFoil**，旨在保留 XFoil 的高精度与轻量特性，同时借助物理信息机器学习（Physics-Informed Machine Learning）与解析物理模型的混合架构，获得**确定性、静态计算图、$C^\infty$ 无限次可微、兼容自动微分（Automatic Differentiation, AD）且附带自报告可信度**的翼型气动分析引擎。

## 2. 整体架构与前向管线

NeuralFoil 采用**完全显式、无迭代求解器、无数值分支判断**的静态计算图结构。这保证了任意输入均在固定有界时间内返回确定性结果，无需初猜，且可无缝接入自动微分框架（如 AeroSandbox）。

### 2.1 用户级输入与输出空间

NeuralFoil 的输入与输出定义如下：

- **用户级输入**：
  1. 翼型几何（支持 $(x,y)$ 坐标数组、标准 `.dat` 文件、CST 参数或 AeroSandbox `Airfoil` 对象）；
  2. 迎角 $\alpha$（支持完整 $360^\circ$ 范围）；
  3. 弦长雷诺数 $\mathrm{Re}_c = u_\infty c / \nu$（典型覆盖 $10^2\text{–}10^{10}$，并可向 Stokes 流等极限合理外推）；
  4. 来流马赫数 $M_\infty$（从 $0$ 至跨声速阻力发散区）；
  5. 来流湍流临界放大因子 $N_{\mathrm{crit}}$（$e^N$ 转捩判据，反映表面粗糙度与来流湍流度）；
  6. 可选的上下表面强迫转捩位置 $x_{\mathrm{tr,top,forced}}/c$、$x_{\mathrm{tr,bot,forced}}/c$（无强迫转捩时取 $1$）；
  7. 可选的控制舵面参数（铰链点位置与偏转角，支持约 $\pm 40^\circ$ 大偏角）。
- **用户级输出**：
  - **宏观标量**：升力系数 $C_L$、阻力系数 $C_D$、俯仰力矩系数 $C_M$、临界马赫数 $M_{\mathrm{crit}}$、上下表面实际层流-湍流转捩位置 $x_{\mathrm{tr,top}}/c$ 与 $x_{\mathrm{tr,bot}}/c$，以及自报告**分析置信度（Analysis Confidence）**；
  - **局部边界层分布向量（沿翼面 64 个采样位置）**：边界层动量厚度 $\theta$、边界层形状因子 $H = \delta^*/\theta$（由此可直接导出位移厚度 $\delta^* = H\theta$）以及边界层外缘无量纲速度分布 $u_e/u_\infty$（在薄剪切层假设下与物面压力系数分布包含等价信息）。

### 2.2 六步计算流程

1. **前处理（Pre-solve）**：将任意输入几何及舵面偏转通过相似变换重归一化，并以最小二乘法拟合为统一的 18 维 CST 参数。
2. **物理编码（Encoding）**：将除马赫数外的所有输入通过领域知识解析变换映射至 25 维输入潜空间 $z_{\mathrm{in}}$。
3. **神经核心与对称性嵌入（Learned Model）**：使用多层感知机（Multi-Layer Perceptron, MLP）对原始工况与上下翻转镜像工况同时求值并按物理奇偶性合成，输出潜空间向量 $z_{\mathrm{out}}$。
4. **物理解码（Decoding）**：将 $z_{\mathrm{out}}$ 逆映射回不可压状态下的宏观气动力与 64 点局部边界层分布。
5. **不确定性量化与失速后模型融合（UQ & Fusion）**：利用含 Mahalanobis 距离惩罚的自报告分析置信度，将附着流神经网络预测与 Truong 解析失速后模型平滑融合，实现 $360^\circ$ 迎角覆盖。
6. **可压缩性修正（Compressibility Correction）**：基于 Laitone 准则修正压力主导力（$C_L, C_M$），并用符号回归显式估算 $M_{\mathrm{crit}}$ 与跨声速波阻增量。

## 3. 核心方法论

### 3.1 18 维 CST 几何参数化与舵面重归一化

NeuralFoil 底层采用 Kulfan 提出的类形变换（Class-Shape Transformation, CST）参数化方案，并纳入 Kulfan 后续补充的前缘修正（Leading-Edge Modification, LEM）模态与后缘（Trailing Edge, TE）厚度参数，总计 **18 个几何参数**（对应 Kulfan 原论文中的 8 阶 Bernstein 多项式配置 `BPO8`）：

- **上表面形状权重**：8 个 Bernstein 多项式基函数系数 $c_{\mathrm{upper},1},\dots,c_{\mathrm{upper},8}$；
- **下表面形状权重**：8 个 Bernstein 多项式基函数系数 $c_{\mathrm{lower},1},\dots,c_{\mathrm{lower},8}$；
- **前缘修正模态（LEM）**：1 个标量权重，用于精细刻画前缘（Leading Edge, LE）高曲率区与鼻部斜率而无需提高全局多项式阶次；
- **后缘厚度参数**：1 个标量，控制后缘有限厚度间隙。

依据 Masters 等（2017）的系统评估，CST 在气动外形参数效率上名列前茅，且气动力拟合误差恰在 18 维阈值附近显著收敛。相比基于翼型库奇异值分解（Singular Value Decomposition, SVD）得到的全局耦合模态，CST 各模态近似局部支承、线性叠加、物理可解释性强，并与 OpenVSP 等主流航空设计工具天然互通。任意用户坐标几何均通过高效线性最小二乘拟合自动映射为这 18 个参数。

对于**控制舵面偏转**，NeuralFoil 不额外增维，而是将其归约为标准翼型分析的退化问题：
1. 在原翼型铰链处施加舵面偏转；
2. 施加几何相似变换（旋转、平移与缩放），将偏转后翼型的前缘与后缘重新锚定至标准无量纲弦坐标 $(0,0)$ 与 $(1,0)$，再投影拟合至 18 维 CST 空间；
3. 将几何旋转角补偿为有效迎角增量 $\Delta\alpha$，将缩放因子同步缩放输入雷诺数 $\mathrm{Re}_c$（影响通常较小），并依据平移造成的力作用中心偏移修正最终俯仰力矩系数 $C_M$。

虽然 CST 光滑基函数会把舵面铰链处的折角磨圆，但作者指出这在气动上可接受：**舵面偏转在吸力面铰链处几乎必然诱发边界层转捩为湍流，而铰链下游的湍流边界层对局部几何细节与压力分布的敏感度远低于层流**。对比验证表明，即便在 NACA0012（$\mathrm{Re}_c = 10^6, \alpha = 0^\circ$，铰链位于 $x/c = 0.70$）上施加高达 $\pm 40^\circ$ 的激进偏角，NeuralFoil 仍与 XFoil 保持较高一致性（原文 Fig. 4）。

### 3.2 物理启发潜空间编解码与压缩感知传感器布点

为了使神经网络内部近似学习一个“近仿射（close-to-affine）”映射——从而同时大幅提升参数效率（单位参数精度）并保证分布外物理一致外推——NeuralFoil 在网络前后构造了显式潜空间编解码变换。

#### 输入潜空间编码

用户级输入（不含 $M_\infty$）通过式 (1) 编码为 25 维输入潜空间向量 $z_{\mathrm{in}}$：

$$
z_{\mathrm{in}} = \mathrm{Affine}\!\left(
\begin{bmatrix}
\text{Airfoil shape (18 parameters)} \\
\sin(2\alpha) \\
\sin^2(\alpha) \\
\cos(\alpha) \\
\ln(\mathrm{Re}_c) \\
N_{\mathrm{crit}} \\
x_{\mathrm{tr,top,forced}} \\
x_{\mathrm{tr,bot,forced}}
\end{bmatrix}
\right)
$$

**通俗解释：** 上式将 18 个 CST 几何参数与 7 个经物理特征工程变换后的工况变量拼接为 25 维向量，再执行逐元素仿射标准化（基于训练数据统计量使各分量均值近似为 $0$、标准差近似为 $1$），以稳定训练并提升权重衰减正则化效果。其中三处物理设计尤为关键：（1）迎角 $\alpha$ 仅以纯三角函数 $\sin(2\alpha)$、$\sin^2(\alpha)$、$\cos(\alpha)$ 出现，从结构上保证 $\alpha=0^\circ$ 与 $\alpha=360^\circ$ 映射至完全相同的潜空间点（天然满足 $360^\circ$ 周期性），且 $\sin(2\alpha)$ 与 $\sin^2(\alpha)$ 分别正比于 Hoerner 与 Truong 大分离失速后升阻力解析模型，显著增强数据稀疏区的泛化；（2）$\mathrm{Re}_c$ 取自然对数 $\ln(\mathrm{Re}_c)$，与输出端的 $\ln(C_D)$ 配合，使网络在潜空间中的仿射外推等价于物理空间中的幂律关系 $C_D \propto \mathrm{Re}_c^k$，完美契合层流 Falkner–Skan 与湍流 Schlichting 边界层理论；（3）特意不将马赫数 $M_\infty$ 纳入输入空间，核心网络仅学习不可压流动（$M_\infty=0$），从而避免采样维度灾难，把可压缩效应留给后置解析修正。

#### 输出潜空间解码

神经网络输出的潜空间向量 $z_{\mathrm{out}}$ 与物理输出量的对应关系由式 (2) 给出：

$$
z_{\mathrm{out}} = \mathrm{Affine}\!\left(
\begin{bmatrix}
\text{Analysis Confidence} \\
C_L \\
\ln(C_D) \\
C_M \\
x_{\mathrm{tr,top}} \\
x_{\mathrm{tr,bot}} \\
\ln(\mathrm{Re}_\theta)\ \text{at 64 locations} \\
\ln(H)\ \text{at 64 locations} \\
u_e/u_\infty\ \text{at 64 locations}
\end{bmatrix}
\right)
$$

**通俗解释：** 该式定义了神经网络直接回归与分类的标准化潜空间目标，包含 6 项宏观标量（分析置信度原始 logit、升力系数 $C_L$、对数阻力系数 $\ln(C_D)$、俯仰力矩系数 $C_M$、上下表面转捩位置 $x_{\mathrm{tr,top}}, x_{\mathrm{tr,bot}}$）以及沿翼型上下表面 64 个采样位置处的 3 组局部边界层物理量：对数动量厚度雷诺数 $\ln(\mathrm{Re}_\theta)$（其中 $\mathrm{Re}_\theta = u_e \theta / \nu$）、对数形状因子 $\ln(H)$（其中 $H = \delta^*/\theta$）以及无量纲边界层外缘速度 $u_e/u_\infty$。推理时先对输出做逆仿射变换并取指数，即可保证 $C_D > 0$、$\theta > 0$、$H > 0$ 且可直接由 $\theta = \mathrm{Re}_\theta \nu / u_e$ 与 $\delta^* = H\theta$ 还原动量厚度与位移厚度。*（注：原文第 15 页正文记为 195 维，但按式 (2) 列出的 6 项标量加 $3 \times 64$ 项分布量实际总计为 198 维，作者开源代码库文档亦标注输出潜空间为 198 维，此处保留原式并注记该处正文计数差异。）*

关于 64 个边界层采样点（“虚拟传感器”）的布置方式，作者使用 PySensors 工具包（近似正交三角分解 QR factorization 压缩感知选点法）对 XFoil 数据开展了最优传感器位置研究（原文 Fig. 6）：重构动量厚度 $\theta(s)$ 的最优采样点在弦向上近似均匀分布，而重构形状因子 $H(s)$ 的最优采样点高度集中于**前缘附近**——物理原因在于 $H$ 直接支配层流/湍流状态与转捩位置，前缘附近 $H$ 的微小变化对整个下游边界层演化具有放大效应。最终 NeuralFoil 在上下表面按归一化 $x$ 坐标布置 64 个离散采样位置。

### 3.3 多规模 MLP 架构、Swish 连续性与迎角对称性硬嵌入

NeuralFoil 的核心学习模型是全连接前馈网络（MLP），提供 8 种宽度与深度组合以供用户在精度与速度间按需权衡（见表 1）。

| 模型规模 | 隐藏层数 | 每层神经元数（宽度） |
| :--- | :---: | :---: |
| `xxsmall` | 1 | 48 |
| `xsmall` | 2 | 48 |
| `small` | 2 | 64 |
| `medium` | 3 | 64 |
| `large` | 3 | 128 |
| `xlarge`（默认） | 4 | 128 |
| `xxlarge` | 4 | 256 |
| `xxxlarge` | 5 | 512 |

*表 1：NeuralFoil 提供的 8 种神经网络规模配置（原文 Table 1）。*

#### 激活函数选择：Swish（SiLU）的双重物理作用

所有隐藏层之间统一采用 $\beta = 1$ 的 Swish（即 Sigmoid Linear Unit, SiLU）激活函数：

$$
\sigma_{\mathrm{Swish}}(x) = \frac{x}{1 + e^{-x}}
$$

**通俗解释：** 相比常规机器学习任务，激活函数在此处同时决定**可微光滑性**与**外推渐近律**两项关键性质：（1）Swish 处处 $C^\infty$ 无限次可微，使得整个 NeuralFoil 映射成为 $C^\infty$ 光滑函数，彻底消除了 XFoil 仅 $C^0$ 连续导致的优化停滞与 ReLU 折线梯度跳跃；（2）根据 Xu 等（2021）关于神经网络外推行为的理论，渐近分段线性且正负斜率不同的激活函数（如 Swish、ReLU、Softplus）在分布外渐近趋向**局部仿射函数**，而 Sigmoid、Tanh 等饱和激活函数渐近趋向局部常数。由于前文编码已将 $\ln(\mathrm{Re}_c)\text{–}\ln(C_D)$ 等物理关系拉直为仿射关系，Swish 保证了网络在训练集之外仍按合理幂律外推而非“拉平锁死”。作者同样测试了满足上述条件的 Softplus，但 Swish 在测试集上取得了略优的泛化精度。

#### 迎角上下翻转对称性硬嵌入（Image Approach）

对于任意带弯度翼型在迎角 $\alpha$ 下的绕流，将其上下镜像翻转并置于 $-\alpha$ 下的流动物理必须精确等价且正负反号。单纯依靠数据翻倍增强只能近似学习对称性，会在实际工程中留下残余偏差（例如垂直尾翼采用对称翼型在 $\alpha = 0^\circ$ 飞行时，任何微小数值非对称都会产生虚假净偏航力矩）。

NeuralFoil 借鉴 Zhang（2022）的对称嵌入思路，在**训练与推理阶段均采用“镜像双算合并”结构**：将原输入 $z_{\mathrm{in}}$ 与上下翻转后的镜像输入 $z_{\mathrm{in}}^{\mathrm{flip}}$（上下表面 CST 参数取反互换、$\alpha \to -\alpha$、上下强迫转捩位置互换）分别送入同一网络 $f_\theta$，然后按物理奇偶性合成最终潜空间输出：
- **偶对称量**（如 $C_D$、分析置信度）：取两者均值 $\frac{1}{2}\bigl(f_\theta(z_{\mathrm{in}}) + f_\theta(z_{\mathrm{in}}^{\mathrm{flip}})\bigr)$；
- **奇对称量**（如 $C_L$、$C_M$）：取两者半差 $\frac{1}{2}\bigl(f_\theta(z_{\mathrm{in}}) - f_\theta(z_{\mathrm{in}}^{\mathrm{flip}})\bigr)$；
- **上下表面成对量**（如 $x_{\mathrm{tr,top}} \leftrightarrow x_{\mathrm{tr,bot}}$ 及上下表面边界层分布）：镜像输出对调上下表面后再与原输出取平均。

该硬约束保证对称翼型在 $\alpha = 0^\circ$ 时精确输出 $C_L = 0$、$C_M = 0$（达到机器精度，仅余矩阵乘法补偿求和误差），且上下表面转捩位置严格相等。

### 3.4 自报告不确定性量化与 $360^\circ$ 失速后融合

机器学习代理在分布外（Out-of-Distribution, OOD）区域不可避免地失效，而普通神经网络往往无法自知何时正在产生虚假外推。NeuralFoil 引入了**分析置信度（Analysis Confidence）**作为自报告可信度指标：其监督标签直接来源于样本生成阶段 XFoil 是否成功收敛（二分类问题），反映底层物理求解器在该输入邻域给出可靠解的概率。

然而，若直接用 Swish MLP 预测置信度 logit，网络在远离训练分布时按局部仿射外推，可能反而向 $+\infty$ 增长，导致对极端离谱输入报告接近 100% 的虚假高置信度。为此，作者提出在**训练与推理阶段同步加入负平方 Mahalanobis 距离修正项**：

$$
\text{Analysis Confidence} = \sigma\!\left((\text{Raw Logit}) - (\vec{z}_{\mathrm{in}} - \vec{\mu})^\top S^{-1} (\vec{z}_{\mathrm{in}} - \vec{\mu})\right)
$$

**通俗解释：** 式中 $\sigma(x) = 1/(1+e^{-x})$ 为 Logistic 函数，将最终结果压缩至 $(0,1)$ 区间；$\text{Raw Logit}$ 为神经网络直接输出的对数几率；$\vec{z}_{\mathrm{in}}$ 为输入潜空间查询点；$\vec{\mu}$ 与 $S$ 分别为训练数据分布在该输入潜空间中的样本均值向量与协方差矩阵。附加项 $-(\vec{z}_{\mathrm{in}} - \vec{\mu})^\top S^{-1}(\vec{z}_{\mathrm{in}} - \vec{\mu})$ 即查询点相对训练分布的负平方 Mahalanobis 距离（多维标准化 $z$-score 的欧氏范数平方）。其具备两项深刻数学优势：（1）因为协方差矩阵 $S$ 正定，该二次型沿任意方向远离训练集时均以二次速率发散至 $-\infty$，严格压倒 Swish MLP 最多线性（局部仿射）增长的 $\text{Raw Logit}$，从而**严格保证远离训练分布时分析置信度必单调趋近于 $0$**，同时因训练时即已包含该项，在训练分布内部几乎不损失分类精度；（2）正定二次型具有正定 Hessian 矩阵，使置信度等值面更趋近凸集，将其直接作为鲁棒气动优化的约束（如要求 $\text{Analysis Confidence} \ge c_{\min}$）时，可显著改善下游梯度优化的收敛性。作者选用单位权重 $1$ 以平衡外推保守性与附加非线性。

基于该置信度，NeuralFoil 在大分离失速后工况下将神经网络附着流结果与 **Truong（2020）回归自高迎角风洞试验数据的 $360^\circ$ 解析失速后模型**进行光滑融合。图 7 展示了 NACA0012 在 $\mathrm{Re}_c = 1.8 \times 10^6$ 下 $0^\circ\text{–}180^\circ$ 迎角范围内与 Langley 风洞数据（NACA TN 3361）的对比：NeuralFoil 对大迎角失速后的升力系数 $C_L$ 与阻力系数 $C_D$ 预测准确且过渡完全光滑，仅俯仰力矩系数 $C_M$ 精度相对偏弱，且未捕捉 $\alpha \approx 180^\circ$ 附近的倒流再附效应。

![[assets/sharpe-2025-neuralfoil/论文中图7_大分离失速后融合模型验证.png]]

### 3.5 亚声速可压缩性修正与跨声速阻力发散模型

由于核心神经网络在 $M_\infty = 0$ 不可压流中训练，NeuralFoil 在后处理阶段引入经典高阶解析压缩性修正。论文对比了三代由不可压压力系数 $C_{p_0}$ 与来流马赫数 $M_\infty$ 映射至可压缩压力系数 $C_p$ 的解析关系：

$$
\begin{aligned}
\text{Prandtl-Glauert:}\qquad & C_p = \frac{C_{p_0}}{\beta} \\[6pt]
\text{Karman-Tsien:}\qquad & C_p = \frac{C_{p_0}}{\beta + \dfrac{M_\infty^2}{1 + \beta}\cdot\dfrac{C_{p_0}}{2}} \\[6pt]
\text{Laitone (1951):}\qquad & C_p = \frac{C_{p_0}}{\beta + \dfrac{M_\infty^2}{\beta}\cdot\dfrac{C_{p_0}}{2}\cdot\left(1 + \dfrac{\gamma - 1}{2}M_\infty^2\right)}
\end{aligned}
$$

**通俗解释：** 上述三式依次保留了更高阶的可压缩非线性修正项，其中 $\beta = \sqrt{1 - M_\infty^2}$ 为 Prandtl–Glauert 因子，$\gamma$ 为工作流体比热比（标准空气取 $1.4$）。NeuralFoil 选用精度最高的 **Laitone 准则**。理论上可压缩压力修正仅影响物面法向压差力而对切向黏性剪应力影响甚微，因此 NeuralFoil 近似将 Laitone 修正仅施加于压力主导的升力系数 $C_L$ 与俯仰力矩系数 $C_M$，而不对通常由剪切主导的阻力系数 $C_D$ 施加该因子。

为估算流动首次出现局部超声速的临界马赫数 $M_{\mathrm{crit}}$，根据等熵流关系，局部达到声速（$M=1$）对应的临界压力系数 $C_{p_{\mathrm{crit}}}$ 为：

$$
C_{p_{\mathrm{crit}}} = \frac{2}{\gamma M_\infty^2}\left(\left(\frac{1 + \frac{\gamma - 1}{2}M_\infty^2}{1 + \frac{\gamma - 1}{2}}\right)^{\frac{\gamma}{\gamma - 1}} - 1\right)
$$

**通俗解释：** 当翼型表面压力系数最低点（最大加速吸力峰）的真实可压缩压力系数恰好降至 $C_{p_{\mathrm{crit}}}$ 时，该处局部流速刚好达到声速，此时的来流马赫数即临界马赫数 $M_{\mathrm{crit}}$。联立 Laitone 准则与上式即可建立不可压最小压力系数 $C_{p_0,\min}$ 到 $M_{\mathrm{crit}}$ 的一一映射。

但上述联立方程无解析闭式解，若在运行时做非线性迭代求根，会破坏静态计算图、妨碍自动微分并引入初猜不收敛风险。为此，作者借助开源符号回归框架 **PySR**（Python Symbolic Regression）构造了显式闭式代理公式，并由神经网络预测的最大表面无量纲速度 $u_{\max}/u_\infty$ 直接计算不可压最小压力系数：

$$
M_{\mathrm{crit}} = \left(1.0083619 - C_{p_0,\min} + \left(-0.51058894 \cdot C_{p_0,\min}\right)^{0.6553655}\right)^{-0.5536965}
$$

**通俗解释：** 上式是通过 PySR 符号回归对 Laitone 准则与等熵声速压力系数联立隐式关系拟合出的纯显式闭式公式，输入仅为不可压最小压力系数 $C_{p_0,\min}$，直接输出临界马赫数 $M_{\mathrm{crit}}$。该显式代理在 $M \in [0.001, 0.999]$ 上相对精确数值解的均方根（Root Mean Square, RMS）误差仅为 $0.0014$，同时保持完全静态可微的计算图、彻底消除了运行时非线性迭代求根不收敛的风险。

其中不可压吸力峰最小压力系数 $C_{p_0,\min}$ 直接由神经网络预测的 64 点物面速度分布最大值 $u_{\max}/u_\infty$ 依据不可压 Bernoulli 关系导出：

$$
C_{p_0,\min} = 1 - \left(\frac{u_{\max}}{u_\infty}\right)^2 \qquad \text{at } M_\infty = 0
$$

**通俗解释：** 式中 $u_{\max}$ 为不可压流动中翼型表面局部速度幅值的最大值（由 NeuralFoil 输出的 64 点 $u_e/u_\infty$ 分布取极大获得），$u_\infty$ 为来流速度幅值。物面流速越快，该点静压越低（$C_{p_0,\min}$ 越负），流动在更低来流马赫数下便会率先触及局部声速。

当来流马赫数超过 $M_{\mathrm{crit}}$ 并逼近阻力发散马赫数 $M_{\mathrm{dd}}$（按 Mason 准则定义为 $\partial C_D / \partial M_\infty \ge 0.1$）时，NeuralFoil 叠加了遵循 Mason（2006）推导的经验跨声速波阻增长项。作者明确指出该经验波阻公式刻意偏向**保守高估波阻**：虽然深跨声速区激波阻力的绝对精度有限，但对跨声速起始边界的预测相当可靠，且足以在概念优化中有效驱离易产生强激波的过厚翼型。

### 3.6 数据集生成与多任务训练策略

#### 合成数据集生成

所有训练与测试数据均在不可压条件（$M_\infty = 0$）下由 XFoil 自动生成，随机采样流程包含三步：
1. **三父本 CST 混合**：从包含 **2,174 个手工清洗翼型**的母库（主要源自 UIUC 与 TraCFoil 数据库，公开于 AeroSandbox）中随机抽取 3 个父翼型并转为 18 维 CST 参数，以随机权重线性混合为全新翼型；
2. **几何多样性扰动**：先以对数正态分布 $\mathrm{Lognormal}(\mu=0, \sigma=0.15)$ 随机缩放翼型厚度，再叠加按母库 CST 样本均值与协方差矩阵采样的多元正态随机向量；
3. **广谱流动工况采样**：迎角 $\alpha$ 采自均匀分布与正态分布之和，雷诺数 $\mathrm{Re}_c$ 采自对数正态分布，来流临界放大因子 $N_{\mathrm{crit}} \sim \mathcal{U}[0,18]$，强迫转捩点以 80% 概率设为自然转捩、以 20% 概率在 $[0,1]$ 上均匀随机采样。

借助麻省理工学院（Massachusetts Institute of Technology, MIT）的 SuperCloud 计算集群耗时约 **24 小时**，共生成并分析 **7,913,292 个数据点**（比既有同类翼型机器学习研究大约两个数量级）。其中 **56%** 的算例在 XFoil 中成功收敛，收敛样本分布覆盖了极宽的气动范围（$C_L \in [-2.67, +3.44]$，详见表 2）；另对表面收敛但违反物理约束（如 $\theta < 0$、$H < 1$ 或非物理 $u_e$）的极端算例进行自动过滤并标记为未收敛（仅占 $0.03\%$）。所有未收敛算例虽不参与物理量回归训练，但作为负样本完整保留以训练分析置信度分类器。

| 流动参数 | 最小值 | 2.5% 分位 | 25% 分位 | 50%（中位数） | 75% 分位 | 97.5% 分位 | 最大值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 迎角 $\alpha$ | $-27.9^\circ$ | $-17.3^\circ$ | $-7.5^\circ$ | $+0.9^\circ$ | $+8.7^\circ$ | $+17.6^\circ$ | $+28.6^\circ$ |
| 雷诺数 $\mathrm{Re}_c$ | $0.916$ | $1.87\mathrm{k}$ | $31.1\mathrm{k}$ | $296\mathrm{k}$ | $3.47\mathrm{M}$ | $262\mathrm{M}$ | $2.92\mathrm{T}$ |
| 临界放大因子 $N_{\mathrm{crit}}$ | $0$ | — | — | 在 $[0, 18]$ 均匀分布 | — | — | $18$ |
| 强迫转捩位置 $x_{\mathrm{tr,forced}}/c$ | $0$ | — | — | 80% 自然转捩；20% 在 $[0, 1]$ 均匀分布 | — | — | $1$ |

*表 2：总体数据集中 XFoil 成功收敛子集的流动工况统计分布（后缀 $\mathrm{k}, \mathrm{M}, \mathrm{T}$ 分别表示 $10^3, 10^6, 10^{12}$；生成器真实覆盖范围略更宽；原文 Table 2）。*

#### 优化、正则化与多任务损失

模型使用 PyTorch 框架在 MIT SuperCloud GPU 上训练，数据集按 **95% 训练 / 5% 测试（395,665 个测试算例）**划分：
- **优化器与学习率调度**：采用修正自适应矩估计优化器（Rectified Adaptive Moment Estimation, RAdam），配合基于训练损失平台期衰减的学习率调度；
- **正则化策略**：对比了批归一化（Batch Normalization）、Dropout 与权重衰减（Weight Decay，即对全部权重和偏置施加 $L_2$ 范数惩罚），结果发现**仅使用权重衰减一致获得最高的测试集泛化精度**，且有效抑制过拟合使所有模型可训练至测试集损失完全收敛到渐近平台；超参数通过并行网格搜索确定；
- **复合损失函数**：对式 (2) 中全部连续物理潜空间输出采用 **Huber 损失**（$L_1\text{–}L_2$ 过渡阈值设为 $\delta = 0.05$，单位对应标准化后的约 1 个标准差），对分析置信度采用二元交叉熵（Binary Cross-Entropy, BCE）损失；
- **多任务加权与物理表征涌现**：各物理输出按重要性赋予递减权重（$C_D > C_L > C_M > x_{\mathrm{tr}}$），以最小化测试集阻力预测误差为目标调优权重。实验得出一项极具启发性的发现：**阻力预测的泛化误差并非在将全部权重倾斜给 $C_D$ 时达到最小，而是在同时对 64 点详细边界层输出赋予“虽小但显著”的权重时最低**——说明迫使网络学习完整边界层中间物理表征能够显著增强宏观气动力的泛化能力，超越了浅层记忆拟合。

## 4. 实验设置与定量结果

### 4.1 分布外翼型点验证与自报告分析置信度

为检验模型是否真正习得底层流动物理而非记忆训练集，作者选取了一款来自实际高空长航时（High-Altitude Long-Endurance, HALE）飞行器 Dawn One 项目的反设计翼型 **`HALE_03`**。该翼型既未进入训练集，也不存在于 2,174 个母库翼型中，属于严格分布外（OOD）测试样本。

测试跨越四个数量级雷诺数（$\mathrm{Re}_c \in \{10\mathrm{k}, 80\mathrm{k}, 200\mathrm{k}, 1\mathrm{M}, 100\mathrm{M}\}$），固定 $N_{\mathrm{crit}}=9$、自然转捩、$M_\infty = 0$。对比表明（原文 Fig. 9 与图 10）：
- **极曲线高精度复现与敏感物理捕捉**：`NF "xxxlarge"` 在全迎角与全雷诺数范围内与 XFoil 几乎完全重合（`NF "medium"` 精度略有下降但速度大幅提升）。尤为关键的是，在 $\mathrm{Re}_c = 80\times 10^3$、$C_L \approx 1.0$ 附近，该翼型上表面边界层存在极为脆弱的流动模态切换——低于该升力时层流分离后不再附着，高于该升力时则形成**层流分离泡（Laminar Separation Bubble, LSB）**并发生湍流再附，使极曲线出现陡峭跳跃。此类现象仅在极窄的几何、$\mathrm{Re}_c$ 与 $N_{\mathrm{crit}}$ 窗口中出现，`xxxlarge` 仍精准捕捉了该跳跃，同时凭借 $C^\infty$ 连续性自动平滑了 XFoil 在剧烈转捩区产生的锯齿振荡。
- **自报告置信度精准预警**：如图 10 所示，颜色映射的分析置信度不仅立即标红失速后大分离区，还敏锐地捕捉到了两个隐蔽的高不确定物理区——上述 $\mathrm{Re}_c = 80\mathrm{k}, C_L \approx 1.0$ 的层流分离泡临界跳跃区，以及 $\mathrm{Re}_c = 100\mathrm{M}, C_L \approx 1.0$ 处因前缘驻点移动导致下表面转捩点突变的狭窄窗口。

![[assets/sharpe-2025-neuralfoil/论文中图10_分布外翼型极曲线与自报告分析置信度.png]]

### 4.2 大规模测试集精度与批量加速基准

在由 395,665 个未参与训练的广谱算例（包含大量失速后与转捩敏感工况）构成的测试集上，以 XFoil 为参考基准，在普通笔记本 CPU（AMD Ryzen 7 5800H）上测得全部 8 种规模 NeuralFoil 模型的平均绝对误差（Mean Absolute Error, MAE，$L_1$ 范数）与运行耗时如表 3 所示。

| 气动模型 | 升力系数 $C_L$ MAE | 对数阻力系数 $\ln(C_D)$ MAE（相对误差） | 力矩系数 $C_M$ MAE | 转捩位置 $x_{\mathrm{tr}}/c$ MAE | 单次耗时（1 次） | 批量总耗时（100,000 次） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NF "xxsmall"` | $0.040$ | $0.078\ (7.8\%)$ | $0.007$ | $0.044$ | $1.2\ \mathrm{ms}$ | $0.87\ \mathrm{s}$ |
| `NF "xsmall"` | $0.030$ | $0.057\ (5.7\%)$ | $0.005$ | $0.033$ | $1.2\ \mathrm{ms}$ | $1.03\ \mathrm{s}$ |
| `NF "small"` | $0.027$ | $0.050\ (5.0\%)$ | $0.005$ | $0.027$ | $1.3\ \mathrm{ms}$ | $1.14\ \mathrm{s}$ |
| `NF "medium"` | $0.020$ | $0.039\ (3.9\%)$ | $0.003$ | $0.020$ | $1.3\ \mathrm{ms}$ | $1.36\ \mathrm{s}$ |
| `NF "large"` | $0.016$ | $0.030\ (3.0\%)$ | $0.003$ | $0.014$ | $1.3\ \mathrm{ms}$ | $2.34\ \mathrm{s}$ |
| `NF "xlarge"` | $0.013$ | $0.024\ (2.4\%)$ | $0.002$ | $0.010$ | $1.4\ \mathrm{ms}$ | $2.80\ \mathrm{s}$ |
| `NF "xxlarge"` | $0.012$ | $0.022\ (2.2\%)$ | $0.002$ | $0.009$ | $1.6\ \mathrm{ms}$ | $5.13\ \mathrm{s}$ |
| `NF "xxxlarge"` | $0.012$ | $0.020\ (2.0\%)$ | $0.002$ | $0.007$ | $6.1\ \mathrm{ms}$ | $12.0\ \mathrm{s}$ |
| **XFoil（基准）** | $0$ | $0$ | $0$ | $0$ | $73\ \mathrm{ms}$ | $42\ \mathrm{min}$ |

*表 3：8 种规模 NeuralFoil 模型在 395,665 个测试算例上的精度（以 XFoil 为真值）与 CPU 耗时对比（AMD Ryzen 7 5800H；原文 Table 3）。*

即便在包含大量失速与敏感转捩的严苛测试集上，`xxxlarge` 的阻力平均相对误差也仅 **$2.0\%$**、$C_L$ MAE 仅 $0.012$、转捩位置误差仅 $0.7\%$ 弦长；而十万次批量评估仅需 $0.87\text{–}12.0\ \mathrm{s}$（XFoil 需 $42\ \mathrm{min}$，加速比达 $210\times\text{–}2,900\times$）。

### 4.3 精度可控条件下的速度–精度权衡（公平基准）

作者特别批判了代理模型文献中“不控制等效精度即宣称加速比”的常见误区——传统求解器只需放粗网格即可廉价提速。为此，本文构建了严格控制等效精度的 Pareto 前沿评测实验：

- **测试基准构造**：选取 63 个 NACA 4 位系列翼型（最大弯度位置固定在 $x/c = 0.4$，厚度 $t/c \in [0.08, 0.16]$ 步长 $0.01$，最大弯度 $m \in [0.00, 0.06]$ 步长 $0.01$）× 3 个雷诺数（$500\mathrm{k}, 2\mathrm{M}, 8\mathrm{M}$），共 **189 个算例**，统一设 $\alpha = 5^\circ, M_\infty = 0, N_{\mathrm{crit}} = 9$。作者特意选择这批“简单附着流”工况并统计**中位耗时**以偏向 XFoil（迭代算法在简单工况更快，中位数亦过滤掉了 XFoil 慢收敛的长尾正偏）。
- **真值与调节旋钮**：真值取自 XFoil 6.98 允许且不触发 `IDX` 数组静默截断尾迹点的最高离散分辨率——**289 个表面点**。XFoil 通过将翼型离散点数在 $20\text{–}260$ 之间变动来调节精度（平均收敛率 95%）；NeuralFoil 通过切换表 1 的 8 种模型规模调节精度。

![[assets/sharpe-2025-neuralfoil/论文中图11_精度可控条件下速度与精度权衡曲线.png]]

图 11 揭示了三项关键结论：
1. **同精度下全线大幅领先**：即使采用朴素逐例循环调用，全部 8 种 NeuralFoil 模型在同等阻力相对误差下均比 XFoil 快 **8 倍以上**；当利用 NumPy 矩阵向量化一次性批量评估全部 189 个算例时，同精度加速比接近 **1,000 倍**。
2. **常规工况误差低至 0.37%**：在无极端大分离的常规附着流工况下，`xxxlarge` 的阻力平均相对误差仅为 **0.37%**（远低于含大量失速样本全测试集的 2.0%），表明跨研究对比代理精度时必须充分考虑测试集难度。
3. **默认规模选择**：曲线拐点（knee）位于 **`xlarge`** 附近，兼顾亚毫秒级单次开销（批量每例数微秒级）与极高精度，因此被设定为 NeuralFoil 的默认模型。

### 4.4 跨声速流动验证（RAE2822 超临界翼型）

为验证 Laitone 压缩性修正与 Mason 波阻模型，作者在经典跨声速基准 **RAE2822 超临界翼型**（$\mathrm{Re}_c = 6.5 \times 10^6, \alpha = 1^\circ, N_{\mathrm{crit}} = 9$，自然转捩）上扫描马赫数 $M_\infty \in [0, 0.8]$，与四套多保真求解器横向对比：
- **XFoil 6.98**：边界元势流 + Kármán–Tsien 修正 + IBL + $e^N$ 转捩（无激波捕捉，因此无 $M_{\mathrm{dd}}$）；
- **XFoil 7.02**：网格全势求解器（可捕捉激波）+ IBL + $e^N$ 转捩；
- **MSES**：混合 Euler / 全势求解器 + 位移体耦合 IBL + $e^N$ 转捩（本文视为弱激波跨声速流最准确基准）；
- **SU2**：RANS 求解器 + Spalart–Allmaras（SA）湍流模型 + Langtry–Menter（LM）/ Malan 局部相关转捩模型（来流湍流度设 $0.07\%$，依 Drela 关系近似对应 $N_{\mathrm{crit}} = 9$，但 LM 转捩预测略早导致亚声速黏性阻力偏高）。

![[assets/sharpe-2025-neuralfoil/论文中图12_RAE2822跨声速阻力发散多求解器验证.png]]

| 求解方法 | 临界马赫数 $M_{\mathrm{crit}}$ | 阻力发散马赫数 $M_{\mathrm{dd}}$（$\partial C_D/\partial M_\infty \ge 0.1$） |
| :--- | :---: | :---: |
| `NeuralFoil "large"` | $0.671$ | $0.739$ |
| `NeuralFoil "xxxlarge"` | $0.673$ | $0.741$ |
| `XFoil 6.98`（Potential Flow + IBL） | $0.688$ | N/A |
| `XFoil 7.02`（Full Potential + IBL） | $0.705$ | $0.739$ |
| `MSES`（Euler + IBL） | $0.714$ | $0.738$ |
| `SU2`（RANS-SA + LM） | — | $0.738$ |

*表 4：不同求解器对 RAE2822 翼型（$\mathrm{Re}_c = 6.5\times 10^6, \alpha = 1^\circ$）临界马赫数与阻力发散马赫数的预测对比（Drela 文献参考值为 $M_{\mathrm{crit}} = 0.71$；原文 Table 4）。*

如图 12 与表 4 所示，NeuralFoil 预测的阻力发散位置（$M_{\mathrm{dd}} = 0.739\text{–}0.741$）及陡增斜率与 XFoil 7.02（$0.739$）、MSES（$0.738$）和 SU2（$0.738$）几乎完全吻合；临界马赫数 $M_{\mathrm{crit}} = 0.671\text{–}0.673$ 相比 Drela 引用值 $0.71$ 与 MSES $0.714$ 略偏保守低估。

此外，图 12 揭示了一项细微而真实的跨声速物理现象：**XFoil 7.02 与 MSES 在 $M_{\mathrm{crit}}$ 与 $M_{\mathrm{dd}}$ 之间捕捉到了短暂的阻力轻微下降**，这是因为局部超声速区产生了强顺压梯度、推迟了上表面层流转捩。由于捕捉该现象需要“激波解析外流 + 高精度转捩边界层”的双向耦合，NeuralFoil、XFoil 6.98 与 SU2 均未能复现该局部凹坑——这也精准标定了 NeuralFoil 解耦式可压缩修正的物理边界。

### 4.5 与既有翼型机器学习代理模型对比

表 5 总结了 NeuralFoil 与代表性翼型机器学习代理在设计空间覆盖范围、数据来源与精度上的对比。

| 对比维度 | NeuralFoil（本文） | Du et al. (2021) | Bouhlel et al. (2020) | Peng et al. (2022) |
| :--- | :--- | :--- | :--- | :--- |
| 几何多样性 | 18 维 CST 变量 | 16 个可动控制点 | 14 维（亚声速）/ 8 维（跨声速） | UIUC 库（约 1,500 固定翼型） |
| 迎角范围 | 均匀+正态；中心 95% 落于 $[-17^\circ, +18^\circ]$（支持 $360^\circ$） | $0^\circ\text{–}3^\circ$ | $-0.5^\circ\text{–}6^\circ$（亚）/ $-1.5^\circ\text{–}4.5^\circ$（跨） | $-2^\circ\text{–}10^\circ$ |
| 雷诺数范围 | 对数正态；中心 95% 落于 $[1.9\times 10^3, 262\times 10^6]$ | $10^4\text{–}10^{10}$（训练） | 未指定 | 固定 $13\times 10^6$ |
| 马赫数范围 | 核心 $M_\infty=0$，解析修正覆盖至 $M_{\mathrm{crit}}$ 及阻力发散 | $0.3\text{–}0.6$（亚）/ $0.6\text{–}0.7$（跨） | $0.3\text{–}0.6$（亚）/ $0.7\text{–}0.75$（跨） | 固定 $0.3$ |
| 转捩与湍流 | $N_{\mathrm{crit}}\in[0,18]$；强迫转捩覆盖 LE 至 TE | 未指定（假定全湍 $\tilde\nu=0$） | 未指定（假定全湍 $\tilde\nu=0$） | 未指定（假定 $N_{\mathrm{crit}}=9$） |
| 训练数据源 | XFoil（约 7.5M 样本，实为 7.91M） | ADflow RANS-SA（86k） | ADflow RANS-SA（42k） | XFoil（16k） |
| $C_L$ MAE | $0.012$ | $0.010$ | 未报告 | $1.0\%$（相对） |
| $C_D$ 相对误差 | $2.0\%$（困难全集）/ $0.37\%$（简单集） | $1.7\%$ | $0.3\%$ | 未尝试预测 |

*表 5：NeuralFoil 与既有代表性翼型机器学习气动代理模型的综合对比（后三者均需将亚声速与跨声速拆分为独立模型；因各研究测试分布难度差异极大，精度数值仅作定性参考；原文 Table 5）。*

NeuralFoil 的突出优势在于打破了以往代理模型对迎角、雷诺数与固定转捩假设的窄域限制——尤其允许围绕 $N_{\mathrm{crit}}$ 与强迫转捩位置开展多点鲁棒优化，从而克服优化器对单一层流分离泡位置“过度特化（over-optimize）”导致非设计点性能崩塌的顽疾。

### 4.6 实战气动外形优化：MIT Daedalus DAE-11 抗对抗验证

工程优化本质上是**对抗性过程**：优化器既会利用真实物理，也会无情钻营代理模型的误差漏洞，产出“代理预测极优、实测或高保真复核崩坏”的虚假外形。为检验 NeuralFoil 是否抗拒此类模型误差利用，作者复现了 Drela（1998）中带有已知专家权威解的经典案例——**MIT Daedalus 人力飞机中心翼型 DAE-11** 设计问题。

#### 优化问题精确表述

- **目标函数**：在恒定 $Re_c \sqrt{C_L}$（定升力极曲线）条件 $\mathrm{Re}_c = 500\mathrm{k} \cdot (C_L / 1.25)^{-0.5}$ 与 $M_\infty = 0.03$ 下，极小化 6 个工况点 $C_L = [0.8, 1.0, 1.2, 1.4, 1.5, 1.6]$ 处阻力系数 $C_D$ 的加权平均值 $C_{D,\mathrm{mean}}$（对应相对权重为 $[5, 6, 7, 8, 9, 10]$）；
- **设计变量**：18 维 CST 翼型形状变量及各升力工况对应迎角 $\alpha$；
- **气动、结构与制造约束**：
  - 全升力工况俯仰力矩约束：$C_M \ge -0.133$；
  - 后缘制造夹角约束：$\theta_{\mathrm{TE}} \ge 6.03^\circ$；
  - 前缘钝头约束：$\theta_{\mathrm{LE}} = 180^\circ$（防止形成尖锐前缘）；
  - 主梁结构厚度约束：在 $x/c = 0.33$ 处 $t/c \ge 0.128$；
  - 后梁结构厚度约束：在 $x/c = 0.90$ 处 $t/c \ge 0.014$。

此外，作者还总结了复杂翼型优化的两项通用几何正则化“最佳实践”（本简单案例虽不依赖它们即可收敛）：（1）全域正厚度约束，防止自交非物理翼型；（2）参照 Wahba（2007）样条正则化定义的全局表面曲率指标——**波动度（wiggliness）$w$** 及其基于离散 Kulfan 系数的二阶差分近似：

$$
w(\text{airfoil}) = \int_0^1 \left(\frac{d^2}{dx^2} y_{\mathrm{lower}}(x)\right)^2 + \left(\frac{d^2}{dx^2} y_{\mathrm{upper}}(x)\right)^2 dx
$$

**通俗解释：** 该连续积分式沿弦向 $x \in [0,1]$ 累加下表面坐标 $y_{\mathrm{lower}}(x)$ 与上表面坐标 $y_{\mathrm{upper}}(x)$ 的二阶导数平方和，等价于一维样条平滑正则化中的弯曲能量，用于定量度量翼型表面整体曲率振荡的剧烈程度。

在实际 CST 参数化优化中，可基于离散 Kulfan 系数序列对其进行轻量级二阶差分近似：

$$
w(\text{airfoil}) \approx \sum_{i=2}^{N-1} \left(c_{\mathrm{lower},i+1} - 2 c_{\mathrm{lower},i} + c_{\mathrm{lower},i-1}\right)^2 + \left(c_{\mathrm{upper},i+1} - 2 c_{\mathrm{upper},i} + c_{\mathrm{upper},i-1}\right)^2
$$

**通俗解释：** 式中 $c_{\mathrm{lower},i}, c_{\mathrm{upper},i}$ 分别为下、上表面的第 $i$ 个 Kulfan（CST）基系数（$N$ 为单面阶数）。利用相邻系数的二阶差分平方和无需离散积分即可光滑近似表面波动度；工程启发式做法是将该指标限制在初始猜测翼型（如 NACA0012）的 4 倍以内，从而阻止优化器产生边界层极难准确刻画的高频表面波纹。

#### 优化效率与 XFoil 复核结果

将 NeuralFoil 接入 AeroSandbox 框架，利用其自动微分梯度从远离最优解的对称 **NACA0012** 初猜出发，普通笔记本仅耗时 **约 7 秒**即完成收敛。图 14 对比了 NeuralFoil 优化翼型、XFoil 直接优化翼型、Drela 专家手工设计 DAE-11 及 NACA0012 初猜的外形，以及**统一用 XFoil 事后复算**的 $\mathrm{Re}_c = 500\mathrm{k}$ 气动极曲线：

![[assets/sharpe-2025-neuralfoil/论文中图14_MIT_Daedalus翼型气动外形优化对比.png]]

- **无对抗性误差利用**：经 XFoil 独立复核后，NeuralFoil 优化所得翼型无论在轮廓几何还是极曲线性能上均与 XFoil 优化翼型和专家设计的 DAE-11 高度接近（在 $C_L \in [0.8, 1.5]$ 设计区间几乎完全贴合 DAE-11 极曲线），证实 NeuralFoil 有效抵御了代理误差利用；
- **工程建模启示**：NeuralFoil 优化翼型与 XFoil 优化翼型在 $x/c \approx 0.15$ 下表面处均自发形成了轻微内凹，而专家设计的 DAE-11 下表面更为平直。原因在于 MIT Daedalus 采用热缩 Mylar 薄膜蒙皮，下表面内凹会导致薄膜脱离翼肋鼓起气泡——这一隐含工艺约束未被写入数学表述，也印证了 Drela 的名言：“优化所得翼型的质量上限取决于优化问题本身的表述完备性”。借助 NeuralFoil 的秒级反馈，工程师得以极快迭代完善问题表述。

## 5. 关键贡献

1. **提出面向梯度优化的物理信息混合翼型分析工具 NeuralFoil**：以全显式、无迭代静态计算图与纯 NumPy 轻量化实现替代传统迭代求解流程，彻底消除 XFoil 的不收敛、迟滞非唯一与 $C^0$ 梯度突变障碍，在严格控制等效精度下实现 **$8\times\text{–}1,000\times$ 加速**。
2. **系统性的物理先验结构化嵌入**：将 18 维 CST 局部模态参数化、$360^\circ$ 纯三角与对数幂律潜空间编解码、Swish $C^\infty$ 局部仿射外推激活函数，以及训练/推理同步执行的镜像翻转对称性硬约束（机器精度级奇偶对称）有机统一，在远超既有研究的 25 维广谱流动空间上兼顾宏观气动力（简单工况 $C_D$ 误差 $0.37\%$）与 64 点详细边界层分布，并证实多任务联合预测边界层中间量可显著改善宏观阻力泛化。
3. **提出具备数学外推保证的自报告代理置信度机制**：将 XFoil 收敛分类 logit 与输入潜空间负平方 Mahalanobis 距离相结合，在几乎不损域内分类精度的前提下，严格保证远离训练分布时置信度必趋于 $0$ 且等值面更趋凸性，同时支撑平滑的 $360^\circ$ 失速后解析模型融合与鲁棒优化约束。
4. **构建解耦式亚/跨声速解析可微扩展与实战闭环验证**：以 Laitone 准则、PySR 符号回归闭式 $M_{\mathrm{crit}}$ 代理（RMS 误差 $0.0014$）与 Mason 经验波阻模型拓展马赫数适用范围，并在 MIT Daedalus DAE-11 案例中证实了秒级自动微分优化的抗对抗稳健性。

## 6. 局限与适用边界

1. **单段翼型几何约束**：18 维 CST 参数化仅适用于单段连续翼型，无法直接分析多段翼型（如前缘缝翼、多缝襟翼），且对带控制舵面的翼型会因基函数光滑性抹平铰链处折角（在大偏角下仍会引入一定精度损失）。
2. **解耦可压缩修正缺失双向流固/边界层耦合**：核心网络仅在 $M_\infty = 0$ 训练，Laitone 修正仅作用于外流压力导出量而**未将可压缩修正后的压力分布反向反馈给边界层方程**。因此无法捕捉 $M_{\mathrm{crit}}$ 与 $M_{\mathrm{dd}}$ 之间由局部超声速顺压梯度推迟转捩引起的真实阻力微降（见 RAE2822 算例）；同时深跨声速区（$M_\infty > M_{\mathrm{dd}}$）的 Mason 经验波阻模型较为粗糙且偏向高估，不可用于精细超临界翼型激波设计。
3. **失速后力矩偏差与倒流再附缺失**：在大迎角大分离融合区间，$C_L$ 与 $C_D$ 与风洞试验吻合良好，但俯仰力矩系数 $C_M$ 精度较差，且未能捕捉 $\alpha \approx 180^\circ$ 附近的倒流再附现象。
4. **物理保真度上限受限于 XFoil 基准与数据缩放规律未明**：核心网络以不可压 XFoil 为训练真值，因此会继承 XFoil 在强分离、极端低雷诺数或强三维效应下的既有模型偏差；此外，约 791 万样本的数据规模比同类研究高出约两个数量级，论文坦言尚未开展样本量缩放律（scaling law）研究以确认是否存在更数据高效的采样阈值。
5. **独立开源包与 AeroSandbox 功能边界**：论文第 VI 节注明，独立 `neuralfoil` Python 包仅依赖 NumPy 即可运行核心不可压模型，但文中所述的部分高级物理扩展（$360^\circ$ 全迎角失速融合、可压缩性修正与舵面偏转重归一化）需通过 `AeroSandbox` 框架调用获取。

## 7. 核心相关脉络

- **经典耦合边界层求解器与物理约束神经闭合（Drela XFoil/MSES, 1989/2007；[[Closure Modeling for Three-Dimensional Integral Boundary Layer Using Physics-Constrained Neural Network and Model Inversion|Zhang, Drela et al. (2022)]]）**：Drela 开创的势流强耦合积分边界层（IBL）范式是亚声速翼型分析的基石；Zhang 等在三维 IBL 中提出了用嵌入物理对称性与不变性的神经网络学习边界层闭合模型。本文直接承袭了 XFoil 的物理输出体系与 Zhang 的结构化对称嵌入方法，但选择跳过迭代耦合求解器本身，改为以物理信息端到端静态网络直接替代整个 XFoil 映射以换取 $C^\infty$ 可微性与千倍吞吐。
- **数据驱动翼型气动代理模型（Bouhlel et al., 2020；Du & He, 2021；Peng et al., 2022；[[Predicting Airfoil Pressure Distribution Using Boundary Graph Neural Networks|B-GNNs (Jena et al., 2025)]]）**：早期翼型神经代理多依托小规模（$16\mathrm{k}\text{–}86\mathrm{k}$）RANS 或 XFoil 数据，在窄迎角范围、固定全湍流或固定雷诺数假设下训练，且常需拆分为亚声速与跨声速独立模型；B-GNNs 则进一步以边界图网络学习翼面压力分布。NeuralFoil 在此脉络上通过 18 维 CST、广谱转捩/雷诺数采样（7.91M 样本）、物理潜空间外推及自报告置信度，将通用性与工程优化可用性推进至接近替代 XFoil 的实用阶段。
- **物理先验与解析模型融合的可微气动建模（[[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]；[[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]）**：在气动建模中融合解析机理与数据修正存在多条互补路线——Mukherjee & Gopalarathnam 通过翼型非线性失速数据驱动三维升力面减弯迭代以拓展大迎角预测，Preston 等将神经网络作为残差核函数直接嵌入可微边界元底层以学习亚声速可压缩性；而本文则是“纯显式神经核心 + 后置解析失速与压缩性物理修正”的典范，三者共同勾勒出可微多保真气动建模的不同粒度层级。

## 8. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
| :--- | :--- | :--- |
| CST | Class-Shape Transformation | Kulfan 提出的类形变换翼型参数化方法，本文采用 18 维 `BPO8` 含前缘修正与后缘厚度 |
| LEM | Leading-Edge Modification | Kulfan 前缘修正模态，以单参数增强前缘鼻部高曲率拟合能力 |
| LE / TE | Leading Edge / Trailing Edge | 翼型前缘 / 后缘 |
| BL / IBL | Boundary Layer / Integral Boundary Layer | 边界层 / 积分边界层方法（如 XFoil 中强耦合的 von Kármán 动量-动能积分方程） |
| LSB | Laminar Separation Bubble | 层流分离泡，中低雷诺数下层流分离后转捩为湍流并再附翼面的敏感流动结构 |
| MLP | Multi-Layer Perceptron | 多层感知机，NeuralFoil 核心网络架构（提供 8 种深度/宽度规模） |
| Swish / SiLU | Swish / Sigmoid Linear Unit | 光滑激活函数 $x/(1+e^{-x})$，兼顾 $C^\infty$ 可微性与分布外局部仿射外推 |
| AD | Automatic Differentiation | 自动微分，沿静态计算图精确求取输出对几何与工况参数的解析梯度 |
| UQ | Uncertainty Quantification | 不确定性量化，本文通过 Mahalanobis 距离修正的收敛概率 logit 实现自报告置信度 |
| OOD | Out-of-Distribution | 分布外，指未出现在训练集与母库中的全新翼型或超出训练分布的工况 |
| RANS / SA / LM | Reynolds-Averaged Navier–Stokes / Spalart–Allmaras / Langtry–Menter | 雷诺平均 Navier–Stokes 方程 / SA 一方程湍流模型 / LM 局部相关转捩模型 |
| RAdam | Rectified Adaptive Moment Estimation | 修正自适应矩估计优化器，用于稳定 NeuralFoil 网络训练 |
| PySR | Python Symbolic Regression | 基于进化算法的开源符号回归库，用于发现显式闭式 $M_{\mathrm{crit}}(C_{p_0,\min})$ 公式 |
| QR / SVD | QR Factorization / Singular Value Decomposition | 正交三角分解（用于压缩感知传感器布点）/ 奇异值分解（用于几何模态降维对比） |
| MAE / RMS | Mean Absolute Error / Root Mean Square | 平均绝对误差（$L_1$ 范数）/ 均方根误差 |
| HALE | High-Altitude Long-Endurance | 高空长航时飞行器（文中 OOD 测试翼型 `HALE_03` 所属平台类型） |
| UIUC / NACA / RAE | University of Illinois Urbana-Champaign / National Advisory Committee for Aeronautics / Royal Aircraft Establishment | 经典翼型数据库与标准测试翼型系列机构缩写 |

## 关联

- [[Closure Modeling for Three-Dimensional Integral Boundary Layer Using Physics-Constrained Neural Network and Model Inversion|Zhang, Drela et al. (2022)]]（**直接继承与机制合流**：NeuralFoil 明确引用并沿用 Zhang 的对称性硬嵌入范式，二者同出 MIT 航空体系，前者用物理约束神经网络替换三维 IBL 内部闭合律，后者将二维 XFoil 整体映射为物理信息端到端静态网络）
- [[Data-Driven Aerodynamic Kernel Functions for Boundary Element Flow Models|Preston et al. (2026)]]（**方法比较**：二者均面向可微快速亚声速气动分析，Preston 等保留边界元线性系统并仅学习底层的可微残差奇点核函数以捕捉可压缩流场，NeuralFoil 则用纯显式物理信息 MLP 替代整个势流-边界层耦合求解器并外挂解析可压缩修正）
- [[Predicting Airfoil Pressure Distribution Using Boundary Graph Neural Networks|B-GNNs (Jena et al., 2025)]]（**方法比较**：二者均预测翼型表面局部速度/压力分布，B-GNNs 在非结构边界图节点上直接操作任意翼型网格，NeuralFoil 借助 18 维 CST 压缩表示与 64 个压缩感知表面采样点换取极致的单次微秒级批量吞吐与 $C^\infty$ 优化光滑性）
- [[Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach|Mukherjee & Gopalarathnam (2006)]]（**互补模块**：二者均关注从附着流向失速后非线性大分离区的拓展，前者以二维翼型失速特性驱动三维多升力面减弯耦合分析，后者通过自报告置信度将二维附着流神经代理平滑融合至 $360^\circ$ 解析失速后模型，天然可为三维失速后气动分析提供高速可微剖面输入）
- [[势流面元法与可微伴随]]
- [[神经网络与物理场算子]]
