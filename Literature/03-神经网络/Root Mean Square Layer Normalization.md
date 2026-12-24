---
title: "Root Mean Square Layer Normalization"
authors:
  - "Biao Zhang"
  - "Rico Sennrich"
year: 2019
venue: "Advances in Neural Information Processing Systems 32 (NeurIPS 2019)"
doi: "10.48550/arXiv.1910.07467"
source: "未提供本地 PDF；原文 https://doi.org/10.48550/arXiv.1910.07467"
tags:
  - normalization
  - RMSNorm
  - layer-normalization
  - efficiency
status: read
---

> [!abstract] 原文摘要翻译
> 层归一化（Layer Normalization, **LayerNorm/LN**）通过重新中心化与重新缩放输入及权重相关的激活，有助于稳定训练和加快收敛，但它也带来额外计算开销，尤其会拖慢循环神经网络。本文提出一个假设：LayerNorm 的 **re-centering invariance（平移/中心化不变性）可能并非必要**。据此提出 Root Mean Square Layer Normalization（**RMSNorm，均方根层归一化**），只使用均方根（Root Mean Square, **RMS**）对一层的 summed inputs 做尺度归一化，从而保留 re-scaling invariance，并带来隐式学习率自适应。进一步提出 partial RMSNorm（**pRMSNorm**），仅用一部分 hidden units 估计 RMS。多任务实验中，RMSNorm 与 LayerNorm 的质量相当，同时相对 LayerNorm 获得约 7%–64% 的运行速度提升。

# 一句话定位

**面向 LayerNorm 计算均值与方差带来运行开销（尤其在序列化 RNN 中被放大）的效率瓶颈，RMSNorm 提出移除均值中心化（re-centering）而仅按均方根 $\mathrm{RMS}(a)$ 执行尺度归一化（并可选部分估计 pRMSNorm），在 WMT14 翻译、阅读理解与跨模态检索上保持与 LN 相当的质量并提速 7%–64%，但该结论属实验验证而非普遍保证——在 CIFAR-10 卷积任务上仍逊于 BatchNorm，且 pRMSNorm 受限于切片开销未必稳定快于全估计。**

## 问题与动机

LayerNorm 同时完成两件事：

1. **re-centering**：减去 feature mean；
2. **re-scaling**：除以 standard deviation。

论文观察到，计算 mean + variance 会增加归一化层的运行开销；尤其在循环神经网络（Recurrent Neural Network, **RNN**）中，一条序列会顺序执行许多次 normalization，单步额外成本会被放大。

作者提出假设：LayerNorm 能稳定训练的核心可能主要来自 **re-scaling invariance**，re-centering 并非必要。RMSNorm 就是这一假设的最小化验证。

## 方法

### 1. 从 LayerNorm 到 RMSNorm

LayerNorm 对 $a\in\mathbb{R}^n$ 使用

$$
\mu=\frac{1}{n}\sum_{i=1}^n a_i,
\qquad
\sigma=\sqrt{\frac{1}{n}\sum_{i=1}^n(a_i-\mu)^2},
$$

并输出

$$
\bar a_i=\frac{a_i-\mu}{\sigma}g_i.
$$

RMSNorm 删除 $\mu$：

$$
\mathrm{RMS}(a)=\sqrt{\frac{1}{n}\sum_{i=1}^n a_i^2},
$$

$$
\bar a_i=\frac{a_i}{\mathrm{RMS}(a)}g_i.
$$

**通俗解释：** $a\in\mathbb{R}^n$ 为单层激活向量，$n$ 为特征维数，$g_i$ 为第 $i$ 维的可学习增益系数。RMSNorm 省去均值计算 $\mu$ 与减法平移，直接除以向量各元素平方均值的平方根以稳定激活幅值；当激活均值恰好为 0 时退化为标准 LayerNorm，但不再具有平移不变性。

在论文的一般层表达式里，归一化后的向量再与 gain $g$ 逐元素相乘并加 bias $b$，再进入非线性函数。

当 $a$ 的均值恰好为 0 时，

$$
\mathrm{RMS}(a)=\sigma(a),
$$

因此 RMSNorm 与 LayerNorm 等价。

### 2. 几何直觉：把表示约束到 $\sqrt{n}$ 半径球面

因为

$$
\left\|\frac{a}{\mathrm{RMS}(a)}\right\|_2^2
=
\frac{\sum_i a_i^2}{\frac1n\sum_i a_i^2}=n,
$$

**通俗解释：** 归一化后的向量平方 $\ell_2$ 范数恒等于维数 $n$，即被严格约束在半径为 $\sqrt{n}$ 的超球面上，既控制了激活整体尺度又保持随特征维数自动缩放的几何比例。

所以归一化后的向量 $\ell_2$ 范数恒为 $\sqrt{n}$。RMSNorm 的直接作用因此是稳定 layer activation 的整体 magnitude，而不强迫其均值为 0。

论文也测试了直接使用 $L_2$ norm；由于 $\|a\|_2=\sqrt{n}\,\mathrm{RMS}(a)$，两者只差 $\sqrt n$，但实验中简单的 $L_2$-Norm 并没有达到 RMSNorm 的效果。作者据此认为“随向量维数缩放的球面半径”可能对跨不同维度的鲁棒性重要。

### 3. re-scaling invariance

RMS 满足正比例缩放的线性关系：

$$
\mathrm{RMS}(\alpha x)=\alpha\,\mathrm{RMS}(x).
$$

因此若整个 weight matrix 被放大 $\delta$ 倍，

$$
\frac{\delta Wx}{\mathrm{RMS}(\delta Wx)}
=
\frac{Wx}{\mathrm{RMS}(Wx)}.
$$

输入整体放大时同理。所以 RMSNorm 对以下操作保持尺度不变：

- 整个 weight matrix 的统一 re-scaling；
- 整个 dataset 的统一 re-scaling；
- 单个 training case 的统一 re-scaling。

但它**不**像 LayerNorm 那样具有 re-centering invariance，也不对某个单独 weight vector 的独立缩放保持不变。

### 4. 梯度分析：为什么作者称它有“implicit learning-rate adaptation”

对 gain $g$ 与 bias $b$，反向传播梯度依赖的是归一化后的 $Wx/\mathrm{RMS}(a)$，因此对输入和整体 weight matrix 的统一缩放不敏感。

对 weight matrix $W$，论文推导出一个包含

$$
R=\frac{1}{\mathrm{RMS}(a)}\left(
I-\frac{(Wx)(Wx)^T}{n\,\mathrm{RMS}(a)^2}
\right)
$$

的 Jacobian 项。当 $W\to\delta W$ 时，$R\to R/\delta$。

**通俗解释：** $W$ 为权重矩阵，$x$ 为输入向量，$a=Wx$，$I$ 为单位阵。矩阵 $R$ 度量归一化层输出对预激活的导数（同时投影掉平行于 $Wx$ 的径向分量）；当权重整体放大 $\delta$ 倍时，$R$ 精确缩小为 $1/\delta$，起到范数增大即自动降步长的隐式学习率调节作用。

因此 weight matrix 越大，相应梯度尺度会被压低。作者把这解释为一种**隐式学习率适配器**：参数 norm 变大时，有效更新自动变小，从而减少大范数权重和不稳定更新。

### 5. pRMSNorm：只用部分 feature 估计 RMS

令 $k=\lceil n\cdot p\rceil$，只用前 $p\%$ 个元素估计

$$
\widetilde{\mathrm{RMS}}(a)
=
\sqrt{\frac{1}{k}\sum_{i=1}^{k}a_i^2}.
$$

**通俗解释：** $k=\lceil n\cdot p\rceil$ 为截取的特征子集长度（通常取 $p=6.25\%$ 或 $12.5\%$）。该式仅用前 $k$ 维近似整体均方根以减少归约计算量，但 $p$ 过小时估计方差上升会损害梯度稳定性，且张量切片开销可能抵消实际运行加速。

因为同样满足比例缩放关系，所以理论上的 re-scaling invariance 不变。作者在多数实验中设 $p=6.25\%$；CIFAR-10 小模型中设为 $12.5\%$。

需要注意：部分估计会增加统计误差，论文观察到 $p$ 太小时可能出现 gradient instability；而且 tensor slicing 的实现开销会导致 pRMSNorm **理论 FLOPs 更少但实际未必更快**。

## 核心图片

### 论文中图1：LayerNorm 的“步数收益”与“时间成本”并不等价

![[assets/Root Mean Square Layer Normalization/论文中图1.png]]

左图按 training steps 比较时，LayerNorm 明显让损失下降更快；右图改成 wall-clock training time 后，这一优势缩小。这个图就是论文提出“归一化也有运行时成本”这一问题的直接动机。

### 论文中图2：RMSNorm 与 LayerNorm 的收敛质量

![[assets/Root Mean Square Layer Normalization/论文中图2.png]]

在 GRU-based RNNSearch 上，RMSNorm 与 LayerNorm 的 BLEU 收敛曲线接近，而完全不归一化 baseline 收敛更慢；简单 $L_2$-Norm 明显较差。

## 实验设置与结果

### 1. WMT14 英德机器翻译

训练数据约 4.5M aligned sentence pairs；newstest2013 为开发集，newstest2014 与 newstest2017 为测试集；使用 32k merge 的 Byte Pair Encoding（**BPE，字节对编码**），目标函数为 maximum log-likelihood + label smoothing 0.1。

#### GRU-based RNNSearch

- word embedding size：512；hidden size：1024；
- source/target 最大长度：80；
- Adam，learning rate $10^{-4}$，batch size 80；
- 在 recurrent connection 与 feed-forward layer 加 normalization；
- 比较 Baseline、LayerNorm、$L_2$-Norm、RMSNorm、pRMSNorm。

结果：RMSNorm 与 LayerNorm 的最终 BLEU 基本可比，但不同框架中 RMSNorm 相对 LayerNorm 的 step-time speedup 约 **11%–34%**；TensorFlow Nematus 设置中约 25%。

#### Transformer

- base setting：model dimension 512，Feed-Forward Network（**FFN**）hidden 2048，8 heads；
- inverse-square-root learning-rate schedule，4000 warm-up steps；
- 每 batch 约 25,000 source/target tokens；Adam $(\beta_1,\beta_2)=(0.9,0.98)$。

结果：无 normalization 的 Transformer 训练失败；RMSNorm 与 LayerNorm BLEU 基本相同，RMSNorm 约快 **6.9%**，pRMSNorm 约快 **9.3%**。论文指出 Transformer 的 normalization 相对计算占比低于 RNN，所以速度收益也较小。

### 2. CNN/Daily Mail 阅读理解

- bidirectional attentive reader；
- LSTM hidden size 240；
- Adam，batch size 64，learning rate $8\times10^{-5}$；
- RMSNorm 只加入 LSTM，与 LayerNorm 及 recurrent Batch Normalization（**BN**）比较。

结果：RMSNorm 与 LayerNorm 验证误差相近，但 RMSNorm 的训练时间约比 LayerNorm 快 **15%**。

### 3. 图像-文本检索

- Microsoft COCO；
- order-embedding（OE）模型；文本由 GRU 编码，图像由预训练 VGG 10-crop feature 表示；
- word embedding 300，GRU hidden 1024；batch size 128；Adam learning rate $10^{-3}$。

结果：RMSNorm 与 LayerNorm 都改善收敛和检索质量；运行时间上 RMSNorm 相对 LayerNorm 快约 **40.8%**，pRMSNorm 快约 **63.9%**。

### 4. CIFAR-10 分类

- modified ConvPool-CNN-C；
- Adam，batch size 100；Baseline learning rate 0.0003，其余 normalization 模型 0.003；
- pRMSNorm 使用 $p=12.5\%$。

测试误差：Baseline 8.96%，BatchNorm 8.25%，WeightNorm 8.28%，LayerNorm 10.49%，RMSNorm 8.83%，pRMSNorm 10.37%。RMSNorm 比 LayerNorm 更快且泛化更好，但该任务上 BatchNorm / WeightNorm 仍优于 RMSNorm。

## 关键贡献

1. 证明“LayerNorm 必须减均值”不是唯一合理设计，提出只做尺度归一化的 RMSNorm。
2. 给出 RMSNorm 的 re-scaling invariance 与梯度尺度分析，并提出 implicit learning-rate adaptation 解释。
3. 设计 pRMSNorm，通过部分 feature 估计 RMS，探讨进一步减少统计计算的可能性。
4. 在 RNN、Transformer、阅读理解、跨模态检索、图像分类等不同架构上验证：大多数设置中 RMSNorm 质量接近 LayerNorm，但运行更快。

## 局限与启发

- 论文的“re-centering 可舍弃”是通过这些任务得到的经验结论，不等于所有网络、所有初始化下中心化都永远无用。
- pRMSNorm 的速度优势对框架实现非常敏感；切片与 kernel 调度成本可抵消理论计算量节省。
- 小 $p$ 的 RMS 估计噪声会导致梯度不稳定；因此 pRMSNorm 并不是“p 越小越好”。
- CIFAR-10 结果明确说明 normalization 设计与架构相关：在卷积任务里 BatchNorm 仍可更优。
- 这篇论文解决的是**归一化算子内部要统计什么**；[[On Layer Normalization in the Transformer Architecture]] 解决的是**归一化在 residual block 中放在哪里**，两者是正交设计维度。

## 文献研究脉络（核心 3 篇）

1. **Ba、Kiros、Hinton 的 [[Layer Normalization]]**：RMSNorm 的直接起点。LN 同时减均值和除标准差，本文通过消融式重构只保留 scale normalization。
2. **Salimans & Kingma, Weight Normalization（2016）**：同样强调权重/激活尺度对优化的影响，但它通过 weight reparameterization 处理单个 weight vector；RMSNorm 直接标准化整层 activation vector。
3. **Wu & He, Group Normalization（2018）**：按 feature groups 计算统计量，说明 normalization statistics 不必总覆盖完整 feature set；pRMSNorm 的“部分估计”思想受这一路径启发。

## 关联

- [[Layer Normalization]]：RMSNorm 的基线与理论出发点。
- [[On Layer Normalization in the Transformer Architecture]]：Pre-LN / Post-LN 关注 normalization 的位置，不规定一定使用 LN 还是 RMSNorm。
- [[Query-Key Normalization for Transformers]]：也删除 magnitude 对相似度的影响，但作用对象是 attention 的 Query/Key，而不是 residual stream hidden state。
- [[归一化方法脉络与对比]]
- 所属专题：[[神经网络与物理场算子]]
