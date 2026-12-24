---
title: "Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method"
authors:
  - Halil Kaya
  - Hakan Tiftikci
  - Umit Kutluay
  - Evren Sakarya
year: 2019
venue: "Aerospace Science and Technology"
doi: "10.1016/j.ast.2019.105511"
tags:
  - literature
  - surrogate-model
  - multi-fidelity
  - co-kriging
  - aerodynamic-modeling
  - UCAV
status: read
source: "D:\\3D\\Projects\\Papers\\storage\\YSPTGBB8\\Kaya 等 - 2019 - Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Krigin.pdf"
---

> [!abstract] 摘要直译
> 本文提出了一种多保真度气动建模方法，用于生成北约 AVT-251 任务组的无人作战航空器构型 MULDICON 的气动模型。气动数据由 CFD 仿真生成。大量成本较低但精度也较低的欧拉仿真，与数量较少、成本较高但精度更高的 RANS 仿真相耦合。尽管当前研究仅限于一维数据，研究发现表明，所展示的方法有潜力以合理的工作量获得现代飞机的高分辨率多维气动模型。

# 一句话定位

**本文面向 NATO AVT-251 无尾 UCAV（MULDICON）在 $Ma=0.2$、$Re=28\times10^6$ 下的一维迎角（`-10°` 至 `20°`）气动数据库建模，以 31 个廉价欧拉 CFD 样本（耗时约为 RANS 的 `1/50`）与极稀疏 RANS 样本为输入，利用 Kennedy–O'Hagan 自回归协同克里金融合全局趋势与残差，并以多保真与单保真模型的等权预测分歧自适应挑选下一 RANS 补点。** **采用二次多项式趋势的通用协同克里金仅额外补 `4` 个 RANS 点（初始 3 点）即达平均相对误差低于 `5%`（$C_L/C_D/C_M$ RMSD 为 `0.006`/`0.0017`/`0.0008`），但实验仅限一维迎角、无风洞锚定，且当低保真与高保真强非线性趋势失配时分歧准则可能误导补点。**

## 问题与动机

无尾、融合翼等新型 UCAV（Unmanned Combat Aerial Vehicle，无人作战航空器）通常依赖飞控律保持稳定，因此飞行力学分析与控制律设计需要覆盖整个飞行包线的气动数据库。数据库不仅要包含马赫数、迎角和侧滑角，还应包含各舵面偏转及其交互效应。

传统的 [[OFAT]]（One Factor At a Time，一次只改变一个因素）建库法逐项扫描变量，隐含线性、可叠加、状态与控制量相互独立等假设，既难以表达强非线性耦合，也会消耗大量 CFD 计算。直接用高精度 RANS（Reynolds-Averaged Navier-Stokes，雷诺平均纳维-斯托克斯）覆盖高维空间同样昂贵。本文的目标是：利用便宜但有系统偏差的欧拉解把握总体趋势，只在信息最需要的迎角位置补充昂贵 RANS 数据，得到可用于飞控分析的高保真代理模型。

## 方法

### 多保真协同克里金

低保真欧拉解不包含黏性和湍流闭合，精度低于 RANS，但对该类涡主导 UCAV 仍能重现升力非线性、阻力的主要趋势及部分俯仰力矩突变。论文因此将欧拉结果作为低保真数据，将 RANS 结果作为高保真数据，而非采用无法有效捕捉涡相互作用的势流模型。

采用 Kennedy-O'Hagan 自回归协同克里金：

$$
\hat y_{HF}(x) = \rho\hat y_{LF}(x) + \hat y_{\delta}(x)
$$

其中，$\hat y_{LF}$ 是由低保真样本训练的克里金预测，$\rho$ 是通过最大似然估计学习的尺度因子，$\hat y_{\delta}$ 是第二个高斯过程（Gaussian Process, GP）对“高保真结果减去缩放低保真结果”的残差建模。因而模型不是把两类数据简单拼接，而是分成“全局趋势 + 偏差校正”两层；在同一输入已有高保真值时，高保真值被视为正确观测。

![[assets/ucav-adaptive-co-kriging/co-kriging-overview-p003.png]]

*协同克里金的一维示意：低保真数据刻画整体变化，高保真数据锚定真实量级，绿色曲线为融合后的预测。*

作者同时比较了两类趋势函数：普通克里金把全局回归趋势设为未知常数；通用克里金使用二次多项式趋势。相关函数的平滑参数固定为 2，超参数及尺度因子以准牛顿法最大化似然函数。由于升力和阻力随迎角带有明显的低阶全局趋势，二次趋势为残差 GP 留下更平稳、更易学习的局部校正量。

### 自适应高保真补点

初始高保真 RANS 样本只取迎角区间两端和中点。随后，作者在致密测试点上并行构建：

1. 使用低保真与当前高保真数据的协同克里金模型；
2. 只使用当前高保真数据的克里金模型。

以两者预测差的绝对值作为可免费计算的误差指示量，并选择误差最大的测试点运行下一次 RANS。这个准则基于一个假设：当低保真数据与高保真数据具有足够相关性时，当前的多保真模型应优于仅靠稀疏高保真点的模型；随着 RANS 点持续增加，两者应收敛。三个输出 $C_L$（升力系数）、$C_D$（阻力系数）和 $C_M$（俯仰力矩系数）的指示量等权平均。迭代直至测试点的平均相对误差低于 5%。

这是一种“用模型分歧决定仿真位置”的策略，而不是以预测方差、预期改进等采集函数直接驱动；它特别适合已有完整低成本曲线、但高成本曲线极稀疏的气动建库情形。

## 实验设置

- **对象与变量**：NATO（North Atlantic Treaty Organization，北大西洋公约组织）AVT-251 的 MULDICON 构型；当前仅以迎角为输入，范围为 $-10^\circ$ 至 $20^\circ$。
- **工况**：马赫数固定为 0.2；以平均气动弦长 6 m 计的雷诺数为 $28\times10^6$。
- **CFD 配置**：ANSYS Fluent 16.1 稳态、压力基隐式求解；压力-速度耦合采用 SIMPLE（Semi-Implicit Method for Pressure-Linked Equations，半隐式压力联立方程法）；RANS 使用 Spalart-Allmaras 单方程湍流模型。
- **网格与成本**：半模型。黏性网格约 2,500 万个混合体单元、35 层棱柱层，首层高度 $3\times10^{-6}$ m，确保 $y^+<1$；无黏欧拉网格约 500 万个四面体单元。单次欧拉计算平均约为 RANS 计算时间的 $1/50$。
- **训练和验证**：低保真欧拉在每 1 度迎角提供 31 个样本；模型初始仅用 3 个 RANS 样本。另以每 1 度得到的 RANS 结果作为独立验证数据。对升力、阻力、俯仰力矩分别训练模型，补点时综合三者的等权误差。
- **评价**：除以 5% 平均相对误差作为停止条件外，还用 RMSD（Root Mean Square Deviation，均方根偏差）衡量预测相对验证 RANS 数据的偏差；阻力误差也以 drag count 表达，1 drag count 等于 $10^{-4}$ 的 $C_D$。

## 结果与解读

低保真欧拉数据虽与 RANS 存在量值偏移，但正确再现了升力和阻力的主体形状，因而协同克里金在不补点时已能较好预测这两个系数。俯仰力矩则高度非线性，初始模型中估计出的尺度因子过大，放大了欧拉趋势，导致预测失准，说明该方法的前提不是“低保真必须准确”，而是“低保真趋势必须与高保真足够相关”。

通用协同克里金在补充 4 个 RANS 点后达到整体平均误差低于 5%：升力只需额外 1 点，阻力需额外 2 点，最终瓶颈是俯仰力矩的强非线性。此时三个系数的 RMSD 分别为 0.006、0.0017 和 0.0008。

普通协同克里金的补点效率明显较差。即使多加 4 点仍无法满足 5% 阈值；为分别使升力、阻力和包含俯仰力矩的总误差满足目标，最终需要额外 1、9 和 14 个点。其最终 RMSD 为 0.01、0.0047、0.0056，约为通用协同克里金的 2 至 7 倍。对于阻力，通用的仅高保真克里金 RMSD 已达 42 drag counts，而普通版本为 398 drag counts，说明选择与物理响应相符的全局趋势函数，本身就会显著影响样本效率。

## 关键贡献

- 在实际 UCAV 构型上验证了“欧拉全局趋势 + RANS 残差校正”的多保真代理建模，而非仅展示合成测试函数。
- 将自适应补点与多输出气动模型耦合，用三个气动系数的综合模型分歧决定高成本 RANS 的投放位置。
- 给出低保真计算约快 50 倍、通用协同克里金仅补 4 个高保真点即可达 5% 目标的具体证据。
- 表明通用克里金的多项式趋势对气动响应尤其重要：它显著减少 RANS 样本需求，并改善非线性响应的拟合质量。

## 局限与启发

- **维度有限**：论文只覆盖单一迎角；真正的飞行包线还需同时处理马赫数、侧滑、多个舵面偏转及交互项。维度增加后，31 个低保真点的密度和当前“最大模型分歧”补点策略是否仍有效尚未验证。
- **缺少实验锚定**：高保真基准是 RANS 而不是风洞或飞行试验，因此代理模型继承 RANS 在失速、分离和复杂涡破裂区域的模型误差。
- **误差指示量依赖假设**：多保真模型与仅高保真模型的分歧并非真实误差；当低保真模型发生错误拓扑或与高保真趋势弱相关时，补点可能被误导。俯仰力矩的初始失败已是警示。
- **工程可复用性**：可先以便宜 CFD 覆盖完整设计空间，采用具有物理合理趋势函数的协同克里金，再将 RANS 预算集中到模型分歧最大和气动突变最可能发生的位置。进入高维后，宜结合空间填充初始设计、交叉验证及不确定性度量，避免把模型间差异当作唯一可靠的误差来源。

## 关联

- [[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]]：同样讨论多保真贝叶斯优化，但将物理先验与人工交互纳入优化循环；本文则面向离线气动数据库生成。
- [[SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN]]：可将本文生成的高效气动代理模型作为代理优化工具的响应模型。
- [[Data-driven surrogate model for aerodynamic design using separable shape tensor method]]：两者都关注以有限高成本气动样本构建代理模型；本文的关键维度是仿真保真度，后者的关键维度是几何形状表示。
- [[Kennedy and O'Hagan multifidelity co-Kriging]]：本文使用的自回归多保真高斯过程基础。

## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|气动代理与多保真学习]] · [[传统飞行器设计与优化|气动优化与设计空间探索]]

**重点关联**：

- **多保真比较**：[[Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning|Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning]] — 统计相关性联合拟合与低保真预训练再微调。
- **多保真比较**：[[Multi-fidelity aerodynamic data analysis by using composite neural network|Multi-fidelity aerodynamic data analysis by using composite neural network]] — Co-Kriging 与复合神经网络的融合机制不同。
- **约束可靠性互补**：[[An ensemble weighted average conservative multi-fidelity surrogate modeling method for engineering optimization|An ensemble weighted average conservative multi-fidelity surrogate modeling method for engineering optimization]] — 从多保真拟合进一步考虑优化阶段的保守裕度。
- **主动加点互补**：[[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization|Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]] — 已有响应建模与新样本/保真度选择形成流程互补。
