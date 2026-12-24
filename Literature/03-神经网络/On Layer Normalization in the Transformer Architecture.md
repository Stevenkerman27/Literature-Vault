---
title: "On Layer Normalization in the Transformer Architecture"
authors:
  - "Ruibin Xiong"
  - "Yunchang Yang"
  - "Di He"
  - "Kai Zheng"
  - "Shuxin Zheng"
  - "Chen Xing"
  - "Huishuai Zhang"
  - "Yanyan Lan"
  - "Liwei Wang"
  - "Tie-Yan Liu"
year: 2020
venue: "Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119"
doi: "10.48550/arXiv.2002.04745"
source: "未提供本地 PDF；原文 https://doi.org/10.48550/arXiv.2002.04745"
tags:
  - normalization
  - Transformer
  - Pre-LN
  - Post-LN
  - warmup
status: read
---

> [!abstract] 原文摘要翻译
> Transformer 的训练通常需要精心设计的 learning-rate warm-up，这既减慢优化，也增加超参数调节成本。本文从理论上研究为什么 warm-up 如此重要，并指出 **Layer Normalization（LN）的位置本身会改变优化行为**。作者用 mean field theory 分析初始化阶段：原始 Post-LN Transformer 把 LN 放在 residual block 之后，其靠近输出层的参数具有较大的期望梯度，因此直接使用较大学习率容易不稳定，warm-up 可以缓解这一问题；而 Pre-LN Transformer 把 LN 放在 residual branch 内、sublayer 之前，其初始化梯度更良态。实验显示，Pre-LN 可以在不使用 warm-up 的情况下达到与基线相当的最终性能，并减少训练时间与超参数调节。

# 一句话定位

**面向 Post-LN Transformer 必须依赖精调 learning-rate warm-up 才能避免训练崩溃的问题，本文利用初始化均场理论证明 Post-LN 靠近输出端的梯度上界保持 $O(d\sqrt{\ln d})$（不随深度 $L$ 衰减），而 Pre-LN 将残差流保留为恒等路径并使最后一层梯度上界压降至 $O(d\sqrt{\ln d / L})$，在 IWSLT14、WMT14 与 BERT 预训练上支持直接移除 warm-up 且 BERT 收敛提速约 40%，但理论分析依赖单头、$W_Q=W_K=0$ 等初始化简化假设，且结论强调更快优化而非必然更高最终精度。**

## 问题与动机

原始 Transformer 常用 Post-LN：

$$
\text{sublayer}\rightarrow\text{residual add}\rightarrow\text{LayerNorm}.
$$

实际训练中，它往往必须从很小 learning rate 开始，再经过数百到数千 steps 逐渐增加到目标 learning rate，即 warm-up。论文首先在 IWSLT14 德英翻译上确认：无论 Adam 还是 Stochastic Gradient Descent（**SGD，随机梯度下降**），直接去掉 Post-LN 的 warm-up 都容易训练失败或严重退化，因此问题不能简单归因于 Adam 的自适应学习率方差。

作者随后把视角集中到**初始化时的梯度尺度**。

## Post-LN 与 Pre-LN 的结构

### 1. Post-LN

令 $F(\cdot)$ 表示 attention 或 Feed-Forward Network（**FFN**）子层，则一个简化的 Post-LN residual block 可以写成

$$
x' = \mathrm{LN}(x+F(x)).
$$

Transformer layer 中 attention 与 FFN 各有一次这种结构。

### 2. Pre-LN

Pre-LN 改成

$$
x' = x+F(\mathrm{LN}(x)).
$$

**通俗解释：** $x$ 是残差主干特征，$F(\cdot)$ 代表 attention 或 FFN 子层。Post-LN 在残差相加后截断主干执行 $\mathrm{LN}$，导致输出端反向梯度集中偏大；Pre-LN 把 $\mathrm{LN}$ 移入子层支路前端，使主干恒等直通（Stack 末尾再补一次 final LN），从而在初始化阶段获得更均匀的跨层梯度传播。

这样 residual path 本身保持严格 identity；完整 stack 最后再额外做一次 final LayerNorm，再送入 prediction head。

## 核心图片

### 论文中图1：Post-LN 与 Pre-LN 的拓扑差异

![[assets/On Layer Normalization in the Transformer Architecture/论文中图1.png]]

左侧 Post-LN 中，主 residual stream 每通过一个子层后都立刻进入 LayerNorm；右侧 Pre-LN 中，LayerNorm 只在 residual branch 进入 attention / FFN 之前出现，而主干 addition path 直接向上累加。这一“identity path 是否被 LN 截断”是后续梯度分析的核心。

## 理论方法：初始化阶段的 mean-field 分析

### 1. 理论设置中的简化假设

为了得到可解析结果，作者对真实 Transformer 做了几项简化：

- single-head attention，而不是 multi-head attention；
- 各 projection / FFN weight matrix 均取 $d\times d$；
- $W_Q,W_K$ 初始化为零，使 attention 在初始化时变成 uniform distribution；
- 其余主要权重使用 Xavier-style Gaussian initialization；bias 初始化为 0；
- LayerNorm scale $\gamma=1$、bias $\beta=0$；
- 输入 embedding 向量假设来自高斯分布；
- 对 hidden-state norm 使用 concentration 假设。

因此理论结论应该理解为“解释真实现象的初始化尺度模型”，而不是对任意实际 Transformer 的无条件精确等式。

> [!note] 概念补充（外部资料）：神经网络中的 Mean Field Theory
> 这里的 mean field theory（均场理论）不是把每个 neuron 的具体随机值逐一跟踪，而是在宽网络初始化下，用均值、方差、norm 等统计量描述大量随机连接的集体行为，从而分析 signal propagation 和 gradient propagation。相关例子可见 *A Mean Field Theory of Batch Normalization*：<https://arxiv.org/abs/1902.08129>。本文借同类思想估计不同 LayerNorm 位置下 hidden-state norm 与 Jacobian 的尺度。

### 2. LayerNorm Jacobian 为什么关键

作者证明，对 $x\in\mathbb{R}^d$，LayerNorm Jacobian 的 spectral norm 满足量级

$$
\|J_{\mathrm{LN}}(x)\|_2
=
O\left(\frac{\sqrt d}{\|x\|_2}\right).
$$

**通俗解释：** $d$ 为特征维度，$\|x\|_2$ 为输入向量欧氏范数，左侧为 LayerNorm 雅可比矩阵的谱范数。这表明反向梯度穿过 LN 时按约 $1/\|x\|_2$ 被缩放，输入范数越大对梯度的抑制越强。

因此：**送进 LN 的向量 norm 越大，反向梯度经过 LN 时被缩放得越强。**

### 3. Post-LN 与 Pre-LN 的 hidden-state norm

初始化时，作者得到：

- Post-LN：每层被 LN 重新固定尺度，所以被分析的中间 residual state 的期望 squared norm 保持 $O(d)$；
- Pre-LN：residual stream 不断把 branch output 加到主干上，满足

$$
\left(1+\frac l2\right)d
\le
\mathbb{E}\|x_l^{\mathrm{pre}}\|_2^2
\le
\left(1+\frac{3l}{2}\right)d.
$$

**通俗解释：** $x_l^{\mathrm{pre}}$ 为第 $l$ 层 Pre-LN 的残差主干状态，该不等式表明其期望平方范数随层深度 $l$ 线性累积增长（范数按 $\sqrt l$ 增长）。因此末尾 final LN 的雅可比自动产生约 $1/\sqrt L$ 的全局梯度抑制，而在 Post-LN 中每层归一化固定了范数从而缺乏这一衰减。

也就是说 Pre-LN residual stream 的**平方范数随深度约线性增长**，norm 本身约按 $\sqrt l$ 增长。最终 LayerNorm 因而产生约 $1/\sqrt L$ 级别的梯度缩放。

### 4. 最后一层 FFN 的梯度尺度定理

对 $L$ 层 Transformer 最后一层 FFN 的 $W_{2,L}$，论文得到高概率上界量级：

#### Post-LN

$$
\left\|
\frac{\partial \widetilde{\mathcal L}}
{\partial W_{2,L}}
\right\|_F
\le
O\left(d\sqrt{\ln d}\right).
$$

它不随 $L$ 增大而变小。

#### Pre-LN

$$
\left\|
\frac{\partial \widetilde{\mathcal L}}
{\partial W_{2,L}}
\right\|_F
\le
O\left(
 d\sqrt{\frac{\ln d}{L}}
\right).
$$

**通俗解释：** $W_{2,L}$ 为第 $L$ 层（最后一层）FFN 的输出权重矩阵，左侧是损失函数 $\widetilde{\mathcal L}$ 对其梯度的 Frobenius 范数。Post-LN 的上界与网络深度 $L$ 无关，导致初始化阶段靠近输出层易因大梯度配合大学习率失稳；Pre-LN 多出 $1/\sqrt L$ 因子，使深层网络初期梯度尺度更良态、更易免去 warm-up。

因此深度增加时，Pre-LN 靠近输出端的梯度尺度会得到额外抑制。

### 5. 扩展到不同层

进一步的近似分析给出更重要的结构性结论：

- **Post-LN**：越靠近 output 的参数 gradient 越大；向早期 layer 传播时 gradient scale 倾向衰减，因此不同深度层的更新尺度很不均匀。
- **Pre-LN**：不同层的 gradient scale 更接近，初始化时更“well-behaved”。

这就解释了为什么 Post-LN 从一开始不能直接配一个较大的 learning rate：output-side layers 会先受到过强更新；warm-up 通过前期小步更新让模型进入更稳定区域。

## 论文中图3：真实 Transformer 的梯度统计验证

![[assets/On Layer Normalization in the Transformer Architecture/论文中图3.png]]

图3(a,b)显示 6-6 Transformer 中，Post-LN 初始化梯度随 layer index 增大而明显增大，而 Pre-LN 更均匀；Post-LN 经过 warm-up 后梯度显著减小。图3(c,d)进一步验证：模型层数增加时，Pre-LN 最后一层梯度下降，而 Post-LN 大致保持同一量级，与理论预期一致。

## warm-up 实验：先证明 Post-LN 的问题真实存在

### IWSLT14 German-to-English

- encoder 6 层 + decoder 6 层；
- embedding / attention hidden size 512；FFN hidden size 1024；4 attention heads；
- label-smoothed cross entropy，$\epsilon=0.1$；dropout 0.1；
- batch size 4096 tokens；
- Adam 使用 $(\beta_1,\beta_2)=(0.9,0.98)$；同时测试 vanilla SGD。

Post-LN 使用不同 $lr_{max}$ 与 warm-up steps $T_{warmup}\in\{1,500,4000\}$（$T=1$ 近似无 warm-up）。

结果：Adam 无 warm-up 时 BLEU 只能约 8.45，而 4000-step warm-up 可达到约 34；SGD 也呈现相同趋势。说明 warm-up 作用并非 Adam 独有。

作者还用固定小学习率 $10^{-4}$ 训练无 warm-up Post-LN：确实可以缓解崩溃，但收敛显著更慢。这进一步支持“主要问题是初始化的大梯度与过大 step size 的组合”。

## Pre-LN 无 warm-up 实验

### 1. 机器翻译

#### IWSLT14 De-En

- Pre-LN：去掉 warm-up，initial learning rate $5\times10^{-4}$，第 8 epoch 乘 0.1。
- Post-LN baseline：4000 warm-up steps，之后 inverse-square-root scheduler。

Pre-LN 无 warm-up 可达到与 Post-LN baseline 接近的验证损失与 BLEU，并且更快进入高性能区间。

#### WMT14 En-De

- Transformer base；
- Pre-LN 初始 learning rate 分别测试 $7\times10^{-4}$ 与 $1.5\times10^{-3}$；第 6 epoch 后进入 inverse-square-root decay；
- Post-LN 对应设置保留 4000-step warm-up。

Pre-LN 同样表现出更快优化，同时最终 BLEU 与 Post-LN 基本可比。

### 2. BERT 预训练

Bidirectional Encoder Representations from Transformers（**BERT**）base：

- 12 Transformer layers；hidden / embedding size 768；12 heads；
- English Wikipedia + BookCorpus，约 3.4B words；
- 32 张 NVIDIA Tesla P40；
- Post-LN：10k warm-up steps，$lr_{max}=10^{-4}$；
- Pre-LN：无 warm-up，从 $3\times10^{-4}$ 开始 linear decay。

论文的验证曲线与下游 MRPC / RTE 曲线都显示 Pre-LN 更快达到相近性能；作者将 BERT 预训练中的训练步数节省概括为约 **40% speed-up**，并强调这一差距远大于单纯删掉 10k warm-up steps，说明收益来自更容易使用较大 learning rate 优化，而不只是“省掉预热本身”。

## 关键贡献

1. 把 Transformer warm-up 需求与 **LayerNorm placement** 建立理论联系，而不是只把 warm-up 看成经验技巧。
2. 用 mean-field 初始化分析给出 Post-LN output-side gradient 偏大的机制解释。
3. 证明 Pre-LN 的梯度尺度在初始化时更均匀，并据此提出直接移除 warm-up。
4. 在两类机器翻译任务与 BERT pretraining 上验证：Pre-LN 无 warm-up 仍可达到可比最终性能，并更快优化。

## 局限与启发

- 理论分析依赖较强简化：single-head、$W_Q/W_K=0$、Gaussian input、concentration assumption 等；它解释趋势，但不等同于真实大模型训练的完整动力学证明。
- 分析重点是 initialization 和 early optimization。训练进入后期后，参数分布早已偏离随机初始化假设。
- 论文的结论是“Pre-LN 更容易优化且可去 warm-up”，不是“Pre-LN 在任何任务上最终 accuracy 一定更高”。实验强调的是 comparable final performance + faster optimization。
- 这里改变的是 **normalization 的位置**。它与 normalization 的具体公式可以组合，因此理论上可以讨论 Pre-LN + [[Root Mean Square Layer Normalization]]，二者并不冲突。

## 文献研究脉络（核心 3 篇）

1. **Vaswani 等, Attention Is All You Need（2017）**：原始 Transformer 使用 Post-LN residual design，并引入经典 warm-up + inverse-square-root learning-rate schedule，是本文要解释的基线。
2. **Wang 等, Learning Deep Transformer Models for Machine Translation（2019）**：针对深 Transformer 的优化问题探索 Pre-LN 等结构，并观察到 Pre-LN 在深层设置中的稳定性优势。
3. **Nguyen & Salazar, Transformers without Tears（2019）**：在低资源翻译中经验性发现 PreNorm 可减轻 warm-up 依赖；本文进一步用理论和更广泛实验解释这一现象。

## 关联

- [[Layer Normalization]]：提供这里被重新放置的基础 normalization operator。
- [[Root Mean Square Layer Normalization]]：改变 normalization 的统计定义；与 Pre/Post placement 属于不同设计轴。
- [[Query-Key Normalization for Transformers]]：QKNorm 也在低资源 Transformer 中与 PreNorm 联用，但它规范的是 attention 内部的 Query / Key，而不是 residual stream。
- [[归一化方法脉络与对比]]
- 所属专题：[[神经网络与物理场算子]]
