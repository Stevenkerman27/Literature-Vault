---
title: Multi-fidelity aerodynamic data analysis by using composite neural network
authors:
  - Zhu Xingyu
  - Mei Liquan
year: 2024
venue: Journal of Northwestern Polytechnical University
doi: 10.1051/jnwpu/2024420328
tags:
  - literature
  - aerodynamic-data-modeling
  - multi-fidelity
  - surrogate-model
  - deep-neural-network
  - flight-test-data
status: read
source: "未提供本地 PDF；原文 https://doi.org/10.1051/jnwpu/2024420328"
---

> [!abstract] 摘要直译
> 将深度学习应用于气动数据建模具有重要的实际意义。本文将复合神经网络应用于空气动力学，充分利用高、低保真气动数据的不同特性；同时采用多保真分析技术研究两类数据之间的相关性，从而建立复合神经网络。实验结果表明，基于复合神经网络模型对多保真气动数据进行学习，能更好地捕捉气动输入与输出数据之间的映射关系。与单一神经网络比较验证了，本文模型在气动数据回归建模中具有优良性能。

# 一句话定位

**本文面向飞行器宽包线三维气动力系数 $(C_a,C_n,C_z)$ 回归建模，以飞行状态 $(Ma,\alpha,\beta)$ 为输入，融合 `174,267` 个规则网格低保真 CFD 样本与少量高保真飞行试验轨迹（E 训练、A–D 验证）：先训练 5×128 Tanh 网络预测低保真输出 $N_L(x_H)$，再将 $(x_H, N_L(x_H))$ 级联输入 1×16 高保真网络学习非线性校正（实验简化了理论上的线性/非线性混合权重 $\alpha$）。** **在四条未训练飞行轨迹上相对单精度 DNN 的 MSE 在 A/B/C 上分别降低约 `57%`/`69%`/`75%`（D 持平），MAE 全面不劣于单精度基线并多优于或逼近 CNN，但未量化高低保真重叠相关性、缺乏不确定度估计及跨构型外推测试与完整试验采样细节披露。**

## 问题与动机

飞行器气动力数据库既需要覆盖宽广的马赫数、迎风角和侧滑角空间，又需要接近真实飞行状态。两类数据在成本和可信度上互补：计算流体力学（CFD）可在网格化工况空间中低成本地产生大量、连续的数据，能够告诉模型总体趋势；飞行试验数据更接近真实飞行器，却昂贵、数量少，且只覆盖有限的实际轨迹。仅用试验数据训练深度神经网络（Deep Neural Network，DNN）容易因样本稀少而在局部偏离真值；直接把两类样本混合，又会让低保真偏差污染目标。

本文的目标是建立从飞行状态 $x=(Ma,\alpha,\beta)$ 到三维无量纲气动力系数 $y=(C_a,C_n,C_z)$ 的回归模型。其中 $Ma$ 是马赫数，$\alpha$ 是迎风角（攻角），$\beta$ 是侧滑角；$C_a$、$C_n$、$C_z$ 分别为气动轴向力、法向力和横向力系数。其核心判断是：应先让网络吸收低保真数据的广域趋势，再让少量高保真数据学习两者之间的校正关系。

## 复合网络的核心思想

![[assets/multi-fidelity-composite-neural-network/composite-network-architecture-p003.png]]

*图 1：论文的复合全连接网络。低保真网络 $N_L$ 先给出 $y_L$；高保真分支 $N_{H1}$ 与 $N_{H2}$ 分别表达线性和非线性校正，合成高保真预测 $y_H$。图中裁掉了与结构无关的正文和表格。*

论文先给出一般的双保真关系：

$$
y_H=\alpha F_l(x_H,y_L)+(1-\alpha)F_{nl}(x_H,y_L),\qquad \alpha\in[0,1].
$$

这里 $y_L=N_L(x_H)$ 是低保真网络在高保真工况 $x_H$ 上的预测，不是高保真数据的真实低保真配对值；$F_l$ 和 $F_{nl}$ 分别表示线性与非线性映射；$\alpha$ 控制两种关系的权重。若 $\alpha$ 较大，作者将其解释为两种保真度之间的线性相关更强。

一般结构包含三个全连接子网络：

1. **低保真网络 $N_L(x_L;\theta_L)$**：用密集 CFD 样本学习 $x\rightarrow y_L$ 的全局趋势。
2. **线性高保真支路 $N_{H1}(x_H,y_L)$**：不使用激活函数，用于近似 $F_l$。
3. **非线性高保真支路 $N_{H2}(x_H,y_L)$**：以带激活函数的网络近似 $F_{nl}$，处理 CFD 与飞行试验之间由流动、模型误差或未建模因素造成的非线性差异。

训练目标同时约束低、高保真输出的均方误差（Mean Squared Error，MSE）：

$$
E=E_{y_L}+E_{y_H}
=\frac{1}{N_L}\sum_i(\hat y_{L,i}-y_{L,i})^2
+\frac{1}{N_H}\sum_j(\hat y_{H,j}-y_{H,j})^2.
$$

这比“一个网络预测高保真标签”的关键差别在于：高保真校正网络的输入显式含有 $N_L(x_H)$。因此，它可以把大量 CFD 数据已经学到的马赫数、攻角、侧滑角变化趋势当作先验，只以少量试验样本学习从趋势到实测的残差映射。

### 论文实际采用的简化版本

作者认为本问题中输入和输出的关系具有很强非线性，实验阶段将上式简化为：

$$
y_H=F_{nl}(x_H,y_L).
$$

也就是说，图 1 中的完整“线性 + 非线性”混合架构是理论起点，但报告的气动实验最终使用非线性辅助映射。实现流程为：

1. 用全部低保真 CFD 数据训练 $N_L$。
2. 对每个高保真试验工况计算 $z_i=N_L(x_i)$。
3. 把拼接后的 $(x_i,z_i)$ 作为输入、实测 $y_i$ 作为标签，训练最终网络 $N_{L-H}$。

该流程本质上是**级联式残差校正**：前级网络提供低保真状态预测，后级网络根据原始工况和前级输出恢复高保真气动力。它不是以共享骨干、多个任务头实现的多任务学习，也不是在训练损失中加入物理方程残差的物理信息神经网络（Physics-Informed Neural Network，PINN）。

## 数据与实验设置

### 两个保真度来源

- **低保真数据。** 由 CFD 生成，输入为 $Ma$、$\alpha$、$\beta$，输出为 $C_a$、$C_n$、$C_z$。计算状态完整遍历：$\alpha=-25^\circ,\ldots,25^\circ$ 的 51 个整数值，$\beta=-25^\circ,\ldots,25^\circ$ 的 51 个整数值，$Ma=0.4,0.5,\ldots,7.0$ 的 67 个值，共 $51\times51\times67=174\,267$ 个样本。这个规则网格是模型获得宽域覆盖的主要来源。
- **高保真数据。** 由五组实测飞行气动力数据组成，记为 A、B、C、D、E，输入输出变量与 CFD 数据一致。论文将 E 用于训练高保真模型，并将 A--D 作为非训练飞行轨迹上的外部验证集；图中各轨迹的马赫数时程不同，因而验证的是跨试验轨迹的泛化，而不是随机打散后测试。

### 网络和训练细节

低保真网络 $N_L$ 采用 5 层、每层 128 个隐藏神经元；高保真校正网络 $N_H$ 采用 1 层、16 个隐藏神经元。超参数由验证集选定。所有网络使用双曲正切（hyperbolic tangent，Tanh）激活函数，原因是目标数据含负值且 Tanh 输出范围为 $[-1,1]$；参数以 Xavier 初始化保持层间方差相对稳定，并用 Adam 优化器最小化 MSE。

论文同时比较两类基线：

- **单精度 DNN**：只用高保真试验数据 E 训练，不接收 CFD 辅助输出。
- **卷积神经网络（Convolutional Neural Network，CNN）**：同样使用 Tanh 与 Adam，用作常见深度学习结构的对照。

文中未交代每组飞行试验的确切采样点数、训练集/验证集的时间切分、输入与输出是否归一化、三个气动力系数是一个多输出网络还是三个独立网络，也未提供 CFD 的网格、湍流模型和求解设置。因此该实验可复现其总体流程，却无法仅凭论文完全复现数值结果。

## 结果与解读

对于训练数据 E，单精度 DNN 的预测已大体跟随真值，但散点偏离对角线的情况更多；引入低保真辅助输出后，$C_a$、$C_n$、$C_z$ 的预测点整体更贴近真值。更有意义的是 A--D 的未参与训练轨迹测试，结果如下。

| 验证集 | MSE：单精度 | MSE：复合网络 | MSE：CNN | 平均绝对误差（Mean Absolute Error，MAE）：单精度 | MAE：复合网络 | MAE：CNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.0075 | 0.0032 | 0.0044 | 0.0639 | 0.0340 | 0.0330 |
| B | 0.0052 | 0.0016 | 0.0015 | 0.0530 | 0.0277 | 0.0220 |
| C | 0.0067 | 0.0017 | 0.0029 | 0.0590 | 0.0253 | 0.0258 |
| D | 0.0002 | 0.0002 | 0.0018 | 0.0117 | 0.0103 | 0.0199 |

复合网络相对单精度 DNN 的 MSE 在 A、B、C 上分别下降约 57%、69%、75%，在 D 上持平；MAE 也在四个数据集上都不劣于单精度 DNN。它与 CNN 没有绝对优势：B 的 MSE 与 MAE 均略高于 CNN，A 的 MAE 也略高；但在 A、C、D 的 MSE 和 C、D 的 MAE 上更好。因而合理结论应是：该复合结构在低保真趋势与实测数据确有相关性的前提下，能稳定改善仅用稀少实测数据的基线，并可达到或超过此处 CNN 基线，而不能据此断言它对任意数据都优于 CNN。

## 关键贡献

- 将 174,267 个规则覆盖的 CFD 样本与少量飞行试验样本放在明确的“趋势预测 + 高保真校正”因果结构中，而非直接合并数据源。
- 使用低保真网络输出 $N_L(x_H)$ 作为高保真预测的辅助特征，使高保真模型学习更小、更有针对性的差异映射。
- 在四条非训练飞行轨迹上报告 MSE 与 MAE，并与单精度 DNN、CNN 同时比较，给出了多保真辅助对泛化的直接证据。
- 为气动数据库构建提供一个计算上轻量的两阶段方案：离线训练低保真趋势模型，新增实测数据后仅更新高保真校正层即可。

## 局限与可复用启发

- **“多保真”的前提未被量化。** 论文假设 CFD 与飞行试验在同一状态空间存在可学习的关联，却未报告两者重叠点的偏差、相关系数或不确定度。若低保真模型在失速、激波或分离流区域给出错误趋势，后级小网络可能无法可靠修正。
- **通用混合结构没有完整实证。** 文中介绍了由 $\alpha$ 加权的线性/非线性双支路结构，但实际实验退化为纯非线性映射，且未报告 $\alpha$ 的学习结果或线性支路消融。因此应把结果理解为级联非线性校正的证据，而非完整混合公式每个部件都已验证。
- **验证仍处于单一构型和有限轨迹。** A--D 是未训练数据，但输入变量与构型、输出定义均与训练任务一致；没有跨构型、跨气动布局或真正稀疏外推区域的测试。
- **没有不确定度。** 预测只给点估计。若用于飞控包线、载荷边界或设计优化，宜结合 [[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]] 一类显式建模高低保真相关性与方差的模型，或至少以集成网络、保形预测量化置信区间。
- **工程实现建议。** 新项目可沿用其阶段化思路，但应保存高低保真同工况配对、独立的轨迹级测试集和校正前后的误差图；当高保真样本可以按需追加时，可进一步采用 [[Toward Accelerating Discovery via Physics-Driven and Interactive Multifidelity Bayesian Optimization]] 的主动采样思想，把试验预算投向模型不确定且低高保真差异最大的区域。

## 关联

- [[Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning]]：同样以神经网络融合不同保真度；该文通过迁移学习从低保真模型迁入参数，本文则把低保真预测值作为高保真网络的输入。
- [[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]]：两者都把廉价模型用于补足高保真数据稀缺；协同克里金还给出预测方差与自适应采样机制，复合网络更适合处理大规模非线性数据。
- [[Advanced UAV Design Optimization Through Deep Learning-Based Surrogate Models]]：后者面向构型多学科优化，代理训练数据主要来自单类离线物理模型；本文说明若能获得少量飞行试验，低成本模型与实测的分层融合可成为其气动代理的校正层。


## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|气动代理与多保真学习]]

**重点关联**：

- **多保真比较**：[[Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method|Generation of surrogate-based aerodynamic model of an UCAV configuration using an adaptive co-Kriging method]] — Co-Kriging 与复合神经网络的融合机制不同。
- **多保真比较**：[[Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning|Multi-fidelity convolutional neural network surrogate model for aerodynamic optimization based on transfer learning]] — 基于 transfer learning 与基于 composite mapping 的不同方案。
