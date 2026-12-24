---
title: An ensemble weighted average conservative multi-fidelity surrogate modeling method for engineering optimization
authors:
  - Jiexiang Hu
  - Yutong Peng
  - Quan Lin
  - Huaping Liu
  - Qi Zhou
year: 2022
venue: Engineering with Computers
doi: 10.1007/s00366-020-01203-8
tags:
  - literature
  - surrogate-model
  - multi-fidelity
  - conservative-optimization
  - uncertainty-quantification
  - kriging
status: read
source: "未提供本地 PDF；原文 https://doi.org/10.1007/s00366-020-01203-8"
---

> [!abstract] 摘要直译
> 多保真度（Multi-Fidelity，MF）代理模型已被广泛用于工程优化问题中，通过替代计算代价高昂的仿真来降低设计成本。忽略由有限样本数引起的 MF 模型预测不确定性，可能得到不可行解。能够有效提高约束可行性的保守 MF 代理模型，是解决该问题的一种有前景的方法。本文提出一种集成加权平均（Ensemble Weighted Average，EWA）保守多保真建模方法，融合不同误差度量的性能。在所提方法中，对自助法（bootstrap）和均方误差法（Mean Squared Error，MSE）进行合理加权，以计算 MF 代理模型的安全裕度。两种度量的权重通过一个优化问题确定，该问题考察二者在样本点不同子集上的表现。通过若干数值算例和压力容器设计问题说明了所提方法的有效性。结果表明，所提方法在不同问题中构建的保守 MF 代理模型比其他方法更准确。此外，将构建的保守 MF 代理模型用于优化问题，能够在保证最优解可行性的同时得到更准确的最优解。

# 一句话定位

**本文面向有限高保真样本下的工程约束优化问题，以连续设计变量及高/低保真仿真数据为输入，在改进层级克里金（IHK）多保真代理上仅对约束施加结合全局自助法裕度 $S_B$ 与局部 GP 方差 MSE 裕度 $S_M(x)$ 的集成加权平均（EWA）安全裕度，并通过 HF 子样本留出真实误差以 SQP 校准组合权重。** **在 30 HF + 80 LF 的压力容器算例（95% 置信水平）中，OCMF-EWA 与纯自助法均达 `100%`（20/20）可行率（普通 MF 仅 `70%`、MSE 仅 `80%`），同时将平均材料消耗从 `0.1558` 降至 `0.1474`，但该方法依赖样本内重划分误差、在两度量同向失配或未见失效区不具严格可靠性保证，且高维反复拟合 IHK 计算成本较高。**

## 问题与动机

代理模型优化的风险并不只在于预测误差大，还在于**约束边界附近的误差方向未知**。设真实约束为 $g(x)\leq0$，若直接把代理预测 $\hat g(x)$ 代入优化器，即使 $\hat g(x)\leq0$，真实 $g(x)$ 仍可能为正，最终设计在高保真仿真中失效。样本稀少时，这种风险在最优点附近尤其严重，因为优化器会主动寻找约束边界。

多保真代理利用大量低保真（Low-Fidelity，LF）样本学习响应的宽域趋势，再用少量高保真（High-Fidelity，HF）样本校正偏差，从而以较低成本获得比单保真模型更好的近似。但它仍是不完美模型；仅因采用了多保真数据，并不会使约束预测自动可信。

本文要解决的是：**在不知道真实误差分布、且难以预先判断哪一种误差估计最可靠时，如何构造既不冒进、又不过分牺牲目标值的多保真约束代理。** 作者的核心观察是：

- 自助法从重采样得到的外部预测误差通常偏大，安全但可能把可行域缩得过小；
- 高斯过程预测方差导出的 MSE 裕度通常偏小，目标值较好，却可能仍接受不可行解；
- 因而不应固定选择其中一个，而应利用已有 HF 样本的多个训练/测试划分，学习二者在当前问题上的组合权重。

## 多保真基础：改进层级克里金

论文以改进层级克里金（Improved Hierarchical Kriging，IHK）作为 MF 代理。其形式为：

$$
\hat y_{MF}(x)=h(x)\hat y_{LF}(x)+z(x).
$$

其中，$\hat y_{LF}(x)$ 是先由 LF 数据建立的代理预测；$h(x)$ 是带二阶交互项的响应面，用来把 LF 趋势缩放和弯曲到 HF 的量级；$z(x)$ 是零均值平稳高斯过程（Gaussian Process，GP），用于拟合剩余的局部差异。论文使用高斯相关函数，并以最大似然估计学习相关长度、过程方差和回归参数。

这比简单的 $y_{HF}=\rho y_{LF}+\delta$ 更灵活：$h(x)$ 随设计变量变化，因此允许低高保真间的尺度关系在不同区域改变；$z(x)$ 再处理无法由该趋势解释的局部偏差。IHK 还输出未采样点的预测标准差 $\sigma(x)$，这是后续 MSE 型安全裕度的来源。

## 保守代理与两种安全裕度

作者将原 MF 代理加上安全裕度，得到保守多保真（Conservative Multi-Fidelity，CMF）模型：

$$
\hat y_{CMF}(x)=\hat y_{MF}(x)+SP(x).
$$

对本文压力约束这类“响应不超过上限”的约束，加正裕度会使预测更严格。若实际约束是下限形式（例如 $V\geq V_{min}$），实现时应相应在保守方向上移动，即不能机械地总是加正值。保守程度以目标置信水平 $C$ 控制；本质上是希望真实模型落在所留裕度以内的比例接近 $C$。

### MSE 裕度：局部，但倾向乐观

IHK 的 GP 假设给出未采样点的正态预测分布。MSE 方法在每一点按预测标准差设置：

$$
S_M(x)=\Phi^{-1}\left(\frac{C}{100}\right)\sigma(x),
$$

其中 $\Phi^{-1}$ 为标准正态分布的逆累积分布函数。由于 $\sigma(x)$ 随位置变化，$S_M(x)$ 是**点态裕度**：离训练数据远、模型方差大的区域，保护更强；训练点处插值方差为零，裕度也为零。

优势是空间分辨率高、计算直接；问题是 Kriging 方差只表达模型假设下的插值不确定性，未必覆盖趋势函数失配、低保真系统偏差和数值噪声。论文的算例中，它多数情况下低估真实误差，造成“看似带裕度，实际仍不够保守”。

### 自助法裕度：经验化，但倾向保守

自助法反复从现有样本中**有放回重采样**，对每个重采样集建立中间 IHK 模型，并在未抽中的样本上记录预测误差。所有误差构成经验累积分布函数（Cumulative Distribution Function，CDF），于是安全裕度为：

$$
S_B=-F^{-1}_{boot}\left(1-\frac{C}{100}\right).
$$

与 $S_M(x)$ 相比，$S_B$ 是从全部保留误差的分布取出的**全局常数裕度**，不随 $x$ 变化。IHK 是插值模型，重采样会产生重复输入点并导致相关矩阵退化；论文没有删除重复点，而是先归一化输入，再对重复点的每个设计变量添加 $0$ 到 $10^{-7}$ 的微扰，响应值保持不变。这样保留了 0.632 自助法的重采样概率结构。

它捕捉了“从有限样本重新建模会错多少”的经验信息，往往比 GP 方差保守；代价是误差样本少时分位数离散，而且全局常数会在模型其实很可靠的区域也施加同样大裕度。

## EWA：把两种偏差校准为一个裕度

![[assets/ewa-conservative-mf/ocmf-ewa-workflow-p009.png]]

*图 1：基于 EWA 保守多保真优化（Optimization with Conservative Multi-Fidelity Ensemble Weighted Average，OCMF-EWA）流程。先为目标和约束建立普通 MF 代理；之后只对约束构造 CMF 代理，再在二者共同参与下执行优化。*

EWA 的安全裕度为：

$$
SP(x)=\omega_BS_B+\omega_MS_M(x),\qquad \omega_B+\omega_M=1.
$$

这不是按经验设定 $\omega_B$ 与 $\omega_M$。作者以现有 HF 样本进行类似留出验证的划分：将“大样本集”划为若干小训练集和相应测试集；每个小训练集训练一个中间 IHK；在其测试集上既能看到真实保留误差 $e_{true}^{-k}$，也能计算自助法估计 $e_{boot}^{-k}$ 与 MSE 估计 $e_{MSE}^{-k}$。随后求解约束优化问题，使组合误差

$$
\omega_Be_{boot}^{-k}+\omega_Me_{MSE}^{-k}
$$

在全部划分上尽量贴近对应的 $e_{true}^{-k}$。论文采用顺序二次规划（Sequential Quadratic Programming，SQP）求权重。换言之，EWA 学到的不是“哪种方法理论上最好”，而是“在当前数据被拿掉一部分重新训练时，怎样组合二者最接近真正失误”。

一维演示例给出这个机制的直观量化：以 7 个 HF、11 个 LF 样本建模，在 90% 置信水平下，自助法给出 $S_B=4.2166$，会把几乎整个响应面抬得过高；MSE 裕度又很小。学习所得权重为 $\omega_B=0.1158$、$\omega_M=0.8842$，组合模型的实际保守性随目标保守性的变化更接近理想对角线。

### 用于优化时的角色分工

设计变量 $x$ 的优化写作：

$$
\min_x f(x)\qquad \text{s.t.}\quad \hat g_{CMF,i}(x)\leq0,\ i=1,\ldots,N.
$$

流程中的重要选择是：

1. 用试验设计（Design of Experiments，DOE）产生尽可能均匀的 HF/LF 样本；文中采用拉丁超立方抽样（Latin Hypercube Sampling，LHS）。
2. 对**目标与约束**均建立普通 MF 代理，以减少高成本调用。
3. 仅对**约束**计算 EWA 安全裕度并形成 CMF 代理；目标通常仍用 MF 预测。因为给目标加保守裕度不能提高可行性，只会无差别扭曲最优性。
4. 在普通目标代理和保守约束代理上运行优化器，最终再用真实 HF 评估候选解。

## 误差度量筛选实验

在提出 EWA 前，作者先对 IHK 的四种不确定度度量进行系统比较：自助法、MSE、留一法（Leave-One-Out，LOO）和模型保真度预测估计（Predictive Estimation of Model Fidelity，PEMF）。测试使用 8 个合成多保真函数 P1--P8，涵盖 1、2、3、6、8、10 维及不同非线性；每种配置重复 100 次，以减弱单次样本布局的偶然性。

- HF 样本数随维数 $d$ 变化：P1--P6 取 $6d$ 至 $12d$ 的七档，P7--P8 因 PEMF 的最小样本要求而取 $9d$ 至 $15d$；LF 固定为 $25d$。
- 另分别考察 LF 数量、HF 响应噪声（0%、5%、10%、15%）和低/高保真相关系数（0.2--0.6）。
- 以独立样本 $t$ 检验（显著性水平 0.05）对比每种度量与真实误差，避免只看曲线的主观判断。

结论不是“四种指标中存在绝对赢家”。自助法与 MSE 最能跟随真实误差的**变化趋势**：自助法多偏高，MSE 多偏低；LOO 在几乎所有情形中高估，PEMF 对低维和噪声较敏感、稳定性不足。因此 EWA 选择前两者。这个筛选过程也解释了为什么作者没有把四种度量全部加权：LOO 与 PEMF 需要大量中间模型，计算成本高，四权重优化也更不稳定。

## 数值验证

作者选取 P2、P4、P5、P7 四个代表性问题，分别覆盖不同维数和非线性。每个问题设置高/中/低三档 HF 样本、两档 LF 样本，共六种组合；每种组合独立重复 30 次，取结果中位数。目标置信水平从 50% 扫描至 100%，评价“实际保守性”与“目标保守性”的距离。

- 低维问题中，EWA 在 P2 的多数设置、及 P4 的全部设置中最接近目标保守性；部分 P2 设置在 50%--90% 区间由 MSE 略好，但 90%--100% 时 EWA 更好。
- 增加 HF 或 LF 样本后，三种方法均更接近目标线，说明校准方法不能替代充足高保真数据。
- 高维问题中，低目标保守性时 MSE 有时优于自助法；目标提高后自助法可能反超。若两者同时向同一方向错估，EWA 可能反而不如恰好选中的单一方法。作者把 EWA 的价值定位为降低“不知道该选哪个度量”时的最坏偏差，而不是保证每个函数、每个置信水平都取得最低误差。

## 工程算例：长圆筒压力容器

工程验证对象为储存压缩天然气的长圆筒压力容器：筒体长度 6000 mm，内压 23 MPa，材料杨氏模量 207 GPa、泊松比 0.3。优化目标是最小化材料消耗 $MM$，约束为最大 von Mises 应力不超过 250 MPa、内腔体积不小于 $0.63\,\mathrm{m^3}$。5 个连续变量及范围如下：

| 变量 | 含义 | 范围（mm） |
| --- | --- | ---: |
| $h_1$ | 封头高度 | 280--320 |
| $r_1$ | 封头内半径 | 40--50 |
| $t_1$ | 封头厚度 | 19--27 |
| $r_2$ | 筒身内半径 | 165--205 |
| $t_2$ | 筒身厚度 | 13--23 |

材料消耗和体积可由显式几何式直接计算，最大应力则调用 ANSYS 参数化设计语言（ANSYS Parametric Design Language，APDL）18.2 有限元仿真。利用对称性只计算四分之一容器：HF 网格为 12,328 个单元、单次约 18 s；LF 网格为 888 个单元、单次约 5 s。用 LHS 生成 30 个 HF 和 80 个 LF 样本，对应力建立 IHK；以 95% 置信水平构建 EWA-CMF；最后用遗传算法（Genetic Algorithm，GA）求解。为隔离 DOE 布局影响，整个过程重复 20 次。

表中 OMF 表示“使用普通多保真模型优化”（Optimization with Multi-Fidelity）；OCMF-M 和 OCMF-B 分别表示“使用 MSE 保守多保真模型优化”（Optimization with Conservative Multi-Fidelity based on MSE）与“使用自助法保守多保真模型优化”（Optimization with Conservative Multi-Fidelity based on Bootstrap）；OCMF-EWA 为图 1 所示的 EWA 版本。

| 方法 | 平均材料消耗 $MM$ | 平均最大应力（MPa） | 平均体积（m$^3$） | 20 次中可行数 |
| --- | ---: | ---: | ---: | ---: |
| OMF：直接使用 MF | 0.1284 | 249.6320 | 0.6350 | 14（70%） |
| OCMF-M：仅 MSE 裕度 | 0.1302 | 249.2730 | 0.6422 | 16（80%） |
| OCMF-B：仅自助裕度 | 0.1558 | 218.0975 | 0.6561 | 20（100%） |
| OCMF-EWA：本文方法 | 0.1474 | 221.3945 | 0.6311 | 20（100%） |

直接 MF 给出最低表观材料消耗，但 30% 解不可行；MSE 仅把可行率提升至 80%，印证其裕度偏小。自助法与 EWA 均达到 100% 可行，但前者把应力压到 218 MPa、体积推到 0.6561 $\mathrm{m^3}$，明显牺牲了目标。EWA 同样保证这 20 次均可行，却把 $MM$ 从 0.1558 降至 0.1474。这是论文最有工程意义的结论：它不是让优化结果“更保守”，而是在给定置信目标下避免过保守的可行性代价。

## 关键贡献

- 将“保守代理”从单保真场景扩展到 IHK 多保真模型，明确处理有限 HF 样本下的约束失效风险。
- 先用 8 个函数分析不同不确定度指标的系统偏差，再基于互补的偏高自助法和偏低 MSE 构建 EWA，而非未经验证地拼接指标。
- 用子样本上的真实留出误差标定权重，使安全裕度能随具体问题的数据特征变化。
- 将保守性限定在约束模型，而让目标保持普通 MF 代理，在压力容器算例中实现 100% 可行率且比纯自助法更接近原始最优目标。

## 局限与可复用启发

- **校准只能纠正可见的误差模式。** 权重来自已有 HF 样本的重划分；若关键失效机理在所有 HF 样本之外，或 LF/HF 相关性在边界处崩溃，留出误差会低估外推风险。最终候选解必须回代 HF 验证。
- **EWA 不是严格可靠性保证。** 它追求经验上的目标保守性，并未建立概率失效约束或覆盖模型形式失配的完整置信区间。尤其当自助法和 MSE 同时高估或低估时，混合会继承共同偏差；作者的高维算例已显示这种情况。
- **计算成本可观。** 计算权重需要多次建立 IHK，再在多个测试点运行自助误差估计。论文建议用十折交叉验证（ten-fold cross-validation）替代逐点留出，以平衡中间模型质量和代价，并可并行化；在 HF 本身极昂贵、但代理重建较快时通常值得。
- **约束方向与约束筛选需要工程判断。** 上限应力适合加正裕度，下限体积需反向处理；若每一个约束都独立做 CMF，多约束系统可能总体过保守。作者也将“识别真正关键的约束”列为后续工作。
- **适用于气动代理优化的方式。** 对 [[SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN]] 这类代理优化流程，可先为升阻力、结构载荷或热流响应建立普通 MF 代理，再只对升力下限、失速裕度、最大载荷或温度上限等硬约束施加方向正确的 EWA 裕度。若 HF 是 RANS 或风洞数据，仍应保留独立验证工况，而不能把同一批数据既用于权重学习又当作最终通过证据。

## 关联

- [[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]]：同样用低保真趋势与高保真校正建立代理；该文重点在自适应补充高保真气动样本，本文重点在将代理不确定度转为约束安全裕度。
- [[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]]：两者都将多保真信息用于有限预算决策；贝叶斯优化主动决定下一次评价位置，EWA 则在既有代理上控制约束可行性风险。
- [[Multi-fidelity aerodynamic data analysis by using composite neural network]]：该文以神经网络实现多保真数据融合，本文使用 IHK 并显式把预测不确定度用于保守优化；两者可组合为“神经网络趋势模型 + 校准不确定度/保守约束”的工程工作流，但后者需要另行验证不确定度是否可信。

## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|气动代理与多保真学习]] · [[传统飞行器设计与优化|气动优化与设计空间探索]]

**重点关联**：

- **物理约束互补**：[[Towards a Foundation-Model Paradigm for Aerodynamic Prediction in Three-dimensional Design|Towards a Foundation-Model Paradigm for Aerodynamic Prediction in Three-dimensional Design]] — 全局力预测精度与保守可行性评估是不同保障。
- **约束可靠性互补**：[[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method|Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]] — 从多保真拟合进一步考虑优化阶段的保守裕度。
- **决策互补**：[[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization|Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]] — 选在哪里补点与约束裕度校准回答不同问题。
