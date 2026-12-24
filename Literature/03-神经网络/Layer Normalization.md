---
title: "Layer Normalization"
authors:
  - "Jimmy Lei Ba"
  - "Jamie Ryan Kiros"
  - "Geoffrey E. Hinton"
year: 2016
venue: "arXiv preprint arXiv:1607.06450"
doi: "10.48550/arXiv.1607.06450"
source: "未提供本地 PDF；原文 https://doi.org/10.48550/arXiv.1607.06450"
tags:
  - normalization
  - layer-normalization
  - RNN
  - optimization
status: read
---

> [!abstract] 原文摘要翻译
> 训练先进深度神经网络的计算代价很高，归一化神经元活动可以缩短训练时间。批归一化（Batch Normalization, **BN**）利用一个小批量样本上某个神经元的加权输入分布来估计均值和方差，但它依赖 batch size，且难以自然应用到循环神经网络。本文提出层归一化（Layer Normalization, **LN**）：对**单个训练样本、单个层内部所有神经元的加权输入**计算均值与方差，再进行标准化，并为每个神经元保留可学习的增益与偏置。LN 在训练和测试时执行完全相同的计算，也可以在循环神经网络每个时间步独立计算统计量。实验显示，LN 能稳定循环网络的隐状态动力学，并显著缩短多类模型的训练时间。

# 一句话定位

**面向批归一化（BN）依赖 batch size 且难以适配变长序列 RNN 的局限，Layer Normalization（LN）沿单样本、单层内的全部 $H$ 个隐藏单元计算均值 $\mu^l$ 与标准差 $\sigma^l$ 执行中心化与缩放，使训练/推理计算完全一致并在图像-文本检索中以约 60% 时间达到基线最佳结果、在极小 batch 与长序列任务中稳定收敛，但卷积网络实验显示其效果仍逊于 BN 且对单一神经元的独立权重缩放不具不变性。**

## 问题与动机

批归一化（Batch Normalization, BN）的统计量来自同一神经元在一批训练样本上的分布。对前馈网络这很有效，但对循环神经网络（Recurrent Neural Network, **RNN**）会产生两个直接问题：

1. 序列长度可变，如果按时间步维护 BN 统计量，就需要为不同时间步保存不同统计量；测试序列还可能比训练序列更长。
2. BN 的效果依赖 mini-batch，batch 很小时统计量噪声大；纯在线学习（batch size = 1）尤其不自然。

本文的出发点是把统计轴“转置”：不再跨样本计算某个 neuron 的统计量，而是在**同一个样本内部、同一层所有 hidden unit 上**计算统计量。

## 方法

### 1. 基本定义

设某层有 $H$ 个 hidden units，该层线性变换后的 summed input 为

$$
a_i^l=(w_i^l)^T h^l.
$$

LN 对一个样本的向量 $a^l\in\mathbb{R}^H$ 计算

$$
\mu^l=\frac{1}{H}\sum_{i=1}^{H}a_i^l,
$$

$$
\sigma^l=\sqrt{\frac{1}{H}\sum_{i=1}^{H}(a_i^l-\mu^l)^2}.
$$

然后对每个 hidden unit 使用自己的可学习 gain $g_i$ 和 bias $b_i$：

$$
\bar a_i^l=\frac{g_i^l}{\sigma^l}(a_i^l-\mu^l),
\qquad
h_i^{l+1}=f(\bar a_i^l+b_i^l).
$$

**通俗解释：** 上述四式定义单样本层归一化：$a_i^l$ 是第 $l$ 层第 $i$ 个神经元的加权输入，$H$ 是该层神经元总数，$\mu^l, \sigma^l$ 沿单一样本的特征维求均值和标准差，再由可学习缩放 $g_i^l$ 和偏置 $b_i^l$ 恢复表示自由度后进入激活函数 $f$。该计算不跨样本通信，因此训练与推理完全一致且不受 batch size 影响；但假设同一层各神经元统计量可比，在空间异质性强的卷积特征上往往不如 BN。

这里最重要的是统计维度：**$\mu^l,\sigma^l$ 在 feature / hidden-unit 维上求，而不是 batch 维。**

### 2. 为什么训练和推理完全一致

BN 训练时使用当前 batch 统计量，推理时通常使用累计的 population statistics。LN 的 $\mu,\sigma$ 只依赖当前样本本身，因此训练与推理无需切换统计机制，也没有 running mean / running variance。

### 3. 在 RNN 中如何使用

标准 RNN 的 pre-activation 为

$$
a^t=W_{hh}h^{t-1}+W_{xh}x^t.
$$

LN 在每个时间步 $t$ 对 $a^t$ 的 hidden dimension 计算 $\mu^t,\sigma^t$：

$$
h^t=f\left[
\frac{g}{\sigma^t}\odot(a^t-\mu^t)+b
\right].
$$

**通俗解释：** $a^t$ 是 RNN 第 $t$ 时间步合并隐状态与输入的预激活向量，$\mu^t, \sigma^t$ 在当前时间步内部重新统计，而 $g, b$ 在所有时间步共享。这样无需按时间步维护统计表，天然适应训练与测试时的任意序列长度。

其中 $g,b$ 在所有时间步共享。这样就不需要为 $t=1,2,\ldots$ 分别维护统计量。

论文补充材料进一步给出了长短期记忆网络（Long Short-Term Memory, **LSTM**）与门控循环单元（Gated Recurrent Unit, **GRU**）的具体插入方式。例如 LSTM 中，作者分别对 $W_hh_{t-1}$、$W_xx_t$ 做 LN，并对 cell state $c_t$ 在输出非线性前再做一次 LN；GRU 则分别归一化 recurrent 与 input projection。

### 4. 不变性分析

论文比较了 BN、Weight Normalization（权重归一化）与 LN 的函数不变性。对 LN 而言：

- 整个 weight matrix 同比例缩放时，输出不变；
- 整个 weight matrix 增加同一个 shift 向量时，均值项会抵消这一变化；
- 一个样本整体按比例缩放时，输出不变；
- 但**单独缩放某一个 neuron 的 weight vector**并不保持不变，因为 LN 的统计量由整层共同决定。

这说明 LN 约束的是“整层表示的相对结构”，而不是逐神经元独立归一化。

## 关键但容易忽略的理论点：归一化也在改变优化几何

论文并不只把 LN 解释成“稳定激活值”，还用广义线性模型（Generalized Linear Model, **GLM**）与信息几何分析参数空间。

模型输出分布之间的局部 Kullback-Leibler divergence（**KL divergence**）可以用 Fisher Information Matrix（**FIM，费希尔信息矩阵**）二阶近似：

$$
ds^2\approx\frac{1}{2}\delta^T F(\theta)\delta.
$$

**通俗解释：** $\delta$ 为参数微扰向量，$F(\theta)$ 为 Fisher 信息矩阵，$ds^2$ 近似参数微扰导致的输出分布局部 KL 散度变化。归一化使 $F(\theta)$ 随权重范数变化而缩放，从而让相同欧氏步长在高范数下对应更小的输出分布变化，产生隐式学习率衰减效果。

归一化后，weight direction 对应的局部曲率会被 normalization scale $\sigma$ 调节。论文的直观结论是：当权重范数变大时，相同欧氏参数更新对模型输出造成的变化会相对变小，因此归一化产生一种**隐式学习率调节 / early-stopping-like effect**，让权重方向的更新更稳定。

> [!note] 概念补充（外部资料）
> 信息几何把一个参数化概率模型看成“概率分布组成的流形”，Fisher information 提供局部度量；natural gradient 就是在这个度量下定义最陡下降方向。可参考 Amari 等关于 Fisher information 与 natural gradient 的说明：<https://proceedings.mlr.press/v89/amari19a.html>。本文并没有实际使用 natural gradient，而是借这一几何视角解释归一化如何改变同样大小参数更新的有效尺度。

## 核心图片

### 论文中图2：RNN 阅读理解中的收敛

![[assets/Layer Normalization/论文中图2.png]]

图2比较普通 LSTM、两种 recurrent BN 与 LN-LSTM。LN 在验证误差上更快进入低误差区，并达到比基线和 BN 变体更好的验证结果。它直接支持论文最核心的应用动机：**对序列模型而言，LN 比依赖时间步统计的 BN 更自然。**

### 论文中图6：batch size 变化下 LN 与 BN 的差异

![[assets/Layer Normalization/论文中图6.png]]

图6在 permutation-invariant MNIST 上比较 batch size 128 与 4。小 batch 下 BN 明显变得不稳定，而 LN 的训练和测试曲线基本不依赖 batch 统计量，体现了其 batch-size robustness。

## 实验设置与结果

论文覆盖 6 类主要任务，重点验证 RNN 与小 batch / 长序列场景。

### 1. 图像-文本联合嵌入

- 数据：Microsoft Common Objects in Context（**MS COCO**）。
- 文本编码器：GRU；图像特征来自预训练 VGG ConvNet 的 10-crop 特征。
- 对比：原始 order-embedding 与加入 LN 的版本；优化器均为 Adam。
- 评估：5 个独立测试划分上的 Recall@K 与 mean rank。
- 结果：LN 版本在验证集上约用基线 **60% 的时间**到达自身最佳模型，并在多数最终检索指标上改善泛化。

### 2. CNN/Daily Mail 阅读理解

- 模型：单向 attentive reader，核心 recurrent module 为 LSTM。
- 数据预处理：采用 recurrent BN 工作中的版本，每个 passage 最多 4 个句子。
- LN 只加入 LSTM 内部，和 baseline、BN-LSTM、BN-everywhere 比较。
- 结果：LN 收敛更快，最终验证误差更低；作者还发现 LN 对 gain initialization 不像 recurrent BN 那么敏感。

### 3. Skip-thought 句子表示

- 数据：BookCorpus。
- 句子 encoder hidden size：2400。
- 比较有/无 LN，训练至 1M iterations，并周期性在语义相关性、情感、主客观性等下游任务评估。
- 结果：LN 不仅更快达到较好下游表现，1M iterations 后多数任务最终指标也更高；更长训练仍可继续提升。

### 4. DRAW 生成模型

- Deep Recurrent Attention Writer（**DRAW**）用于二值化 MNIST。
- 64 glimpses，256 LSTM hidden units，Adam，batch size 128。
- 结果：LN-DRAW 大约以接近两倍速度收敛；200 epochs 后 test variational negative log-likelihood 为 82.09 nats，baseline 为 82.36 nats。

### 5. 手写轨迹序列生成

- 数据：IAM Online Handwriting Database（IAM-OnDB）。
- 模型：3 层、每层 400 LSTM cells；输出 20 个二元高斯混合分量；总参数约 3.7M。
- batch size 8，训练序列长度 500，而原始轨迹平均长度约 700。
- 结果：在“小 batch + 超长序列”这一对 hidden dynamics 稳定性要求很高的设置中，LN 更快达到与 baseline 相当的 log-likelihood。

### 6. Permutation-invariant MNIST

- MLP：784-1000-1000-10。
- 优化器：Adam。
- 分别测试 batch size 128 与 4。
- LN 只作用于隐藏全连接层，不作用于最终 softmax logits。
- 结果：LN 对 batch size 很鲁棒，小 batch 下明显优于 BN 的训练稳定性。

### 7. 卷积网络的初步结果

作者也测试了卷积网络：LN 相比完全不归一化有一定加速，但**BN 更好**。作者认为卷积特征中不同空间位置的统计差异很大，而 LN 把一层里的 hidden units 一起统计，未必满足“各 hidden unit 贡献相近”的假设。

## 关键贡献

1. 把归一化统计从 batch 轴改为单样本的 layer / feature 轴，使归一化与 batch size 解耦。
2. 给出 RNN 中按时间步直接计算 LN 的机制，使变长序列无需时间步特定统计量。
3. 分析 LN 的 weight/data transformation invariance，并用 Fisher 几何解释其隐式学习率调节效应。
4. 在多类 RNN、生成模型和小 batch 前馈网络上证明收敛速度与稳定性收益。

## 局限与启发

- 论文最强的实验优势集中在 RNN 与小 batch；卷积网络实验反而显示 BN 更好，因此不能把“LN 优于 BN”理解为无条件结论。
- 几何理论主要在 GLM 以及 block-diagonal Fisher 近似框架下分析，作用是提供机制直觉，不是对任意深层网络训练动力学的完整证明。
- LN 同时做 **re-centering（减均值）** 与 **re-scaling（除标准差）**。后续 [[Root Mean Square Layer Normalization]] 正是从这里追问：真正必要的是两者都要，还是只保留 scale normalization 就够？
- LN 只规定“归一化算子本身”；它放在 residual block 的哪里仍是另一个独立问题，见 [[On Layer Normalization in the Transformer Architecture]]。

## 文献研究脉络（核心 3 篇）

1. **Ioffe & Szegedy, Batch Normalization（2015）**：提出利用 mini-batch 均值/方差稳定深网训练。本文直接从 BN 出发，把统计轴从 batch 转到 layer 内 feature。
2. **Salimans & Kingma, Weight Normalization（2016）**：通过重参数化 weight vector 的方向与长度改善优化。本文把它作为另一类“不依赖 batch 统计”的方法比较不变性与参数空间几何。
3. **Cooijmans 等, Recurrent Batch Normalization（2016）**：尝试把 BN 引入 RNN，需要处理不同时间步统计量。本文的 RNN 设计正是为了绕开这类时间步依赖。

## 关联

- [[Root Mean Square Layer Normalization]]：删除 LN 的均值中心化，只用 root mean square 控制尺度。
- [[On Layer Normalization in the Transformer Architecture]]：研究 LN 在 Transformer residual block 中放在前还是放在后，以及它对初始化梯度与 warm-up 的影响。
- [[Query-Key Normalization for Transformers]]：不替代整层 LN，而是专门对 attention 的 Query / Key 做向量归一化，控制 softmax logits 的尺度。
- [[归一化方法脉络与对比]]
- 所属专题：[[神经网络与物理场算子]]
