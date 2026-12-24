---
title: "The Impact of Positional Encoding on Length Generalization in Transformers"
authors:
  - Amirhossein Kazemnejad
  - Inkit Padhi
  - Karthikeyan Natesan Ramamurthy
  - Payel Das
  - Siva Reddy
year: 2023
venue: "Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Main Conference Track"
doi: "10.52202/075280-1082"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2305.19466"
arxiv: "2305.19466"
tags:
  - paper
  - transformer
  - positional-encoding
  - length-generalization
  - NoPE
status: read
---

> [!abstract] 摘要译文
> 长度泛化（length generalization），即模型从较短训练上下文推广到更长测试上下文的能力，是 Transformer 语言模型的重要难题。位置编码（Positional Encoding, PE）被认为是影响长度泛化的关键因素，但不同位置编码方案对下游任务外推能力的具体影响仍不清楚。本文系统比较仅解码器 Transformer 在五种设置下的长度泛化表现：绝对位置嵌入（Absolute Position Embedding, APE）、T5 相对位置编码、注意力线性偏置（Attention with Linear Biases, ALiBi）、旋转位置嵌入（Rotary Position Embedding, RoPE）以及完全不使用显式位置编码（No Positional Encoding, NoPE）。实验覆盖多种推理和数学任务。结果显示，ALiBi、RoPE 和 APE 等常用方法并不适合这些下游任务上的长度泛化；更重要的是，NoPE 在不增加额外计算的情况下优于所有显式位置编码。理论上，NoPE 可以表示绝对与相对位置编码；而在随机梯度下降（Stochastic Gradient Descent, SGD）训练后，其注意力模式更接近 T5 相对位置编码。本文还发现，scratchpad/思维链并不总能改善长度泛化，其格式对性能有显著影响。整体上，显式位置编码并不是仅解码器 Transformer 泛化到更长序列的必要条件。

# 一句话定位

**面向 decoder-only Transformer 在 train-short-test-long 条件下的长度泛化诊断，本文对比 APE、T5 相对位置偏置、ALiBi、RoPE 与无显式位置编码（NoPE）并给出因果掩码可构造绝对/相对位置的理论证明，在 10 项推理与算法任务上 NoPE 取得最高聚合 MRR（0.69，优于 T5 的 0.55、ALiBi 的 0.50、RoPE 的 0.33 与 APE 的 0.22）且其注意力模式最接近 T5 相对偏置，但主实验集中于 100M 级合成任务，且理论仅证存在性而非 SGD 收敛保证。**

## 问题与动机

本文问的不是“Transformer 在训练长度内能不能拟合”，而是更严格的 **train short, test long**：只让模型在长度不超过阈值 $L$ 的样本上训练，然后测试长度超过 $L$ 的样本。作者认为，仅看训练分布内的困惑度（Perplexity, PPL）很难区分位置编码优劣，因为不同方案在分布内往往都能拟合得很好；真正的差异会在超出训练长度后暴露。

核心问题有三个：

1. APE、T5 相对偏置、ALiBi、RoPE、NoPE 在下游推理任务上的长度外推谁更可靠？
2. NoPE 如果没有显式位置向量，为什么仍然能知道顺序和位置？
3. scratchpad/思维链（Chain-of-Thought, CoT）是否能让位置编码的选择变得不重要？

## 方法

### 1. 被比较的五种位置机制

设位置 $t$ 的 query 为 $q_t$，位置 $i$ 的 key 为 $k_i$。

#### APE：绝对位置嵌入

输入隐藏状态直接加位置向量：

$$
h_i^{(0)} = e_i + p_i.
$$

论文使用可外推到任意索引的正弦/余弦 APE，而不是只能覆盖训练过索引的可学习表。

#### T5 Relative PE：T5 相对位置偏置

在注意力 logit 上加入由相对距离决定的可学习标量偏置：

$$
\langle q_t,k_i\rangle = q_t^\top k_i + b_{\operatorname{bucket}(t-i)}.
$$

近距离使用更细的 bucket，远距离采用对数分桶；超过最大距离后共享同一参数，因此显式设计了“未见过更远距离时仍可工作”的机制。

#### ALiBi：Attention with Linear Biases

直接对远距离注意力施加线性惩罚：

$$
\langle q_t,k_i\rangle = q_t^\top k_i - (t-i)m_h,
$$

其中每个注意力头使用不同斜率 $m_h$。这等价于给模型很强的 **recency bias（近期偏置）**。

#### RoPE：Rotary Position Embedding

先按位置旋转 query/key，再点积。二维情况下：

$$
\langle R_{t\theta}q_t,R_{i\theta}k_i\rangle
= q_t^\top R_{(i-t)\theta}k_i,
$$

因此注意力分数显式依赖相对距离。其原理详见 [[RoFormer - Enhanced Transformer with Rotary Position Embedding]]。

#### NoPE：No Positional Encoding

完全不显式加入位置项：

$$
\langle q_t,k_i\rangle=q_t^\top k_i.
$$

**通俗解释：** 上述五式统一对比了位置信息注入注意力分数的不同路径：APE 在输入层相加绝对向量 $p_i$；T5 与 ALiBi 分别在 logit 上加分桶偏置 $b_{\operatorname{bucket}(t-i)}$ 或线性近期惩罚 $-(t-i)m_h$；RoPE 以正交旋转 $R_{t\theta}, R_{i\theta}$ 实现相对位移；NoPE 则不加任何显式项，仅依赖因果掩码破坏置换对称性。

但模型仍使用 **causal mask（因果掩码）**，位置 $t$ 只能访问前缀 $0,\ldots,t$。这使仅解码器 Transformer 本身并非置换不变。

![[assets/The Impact of Positional Encoding on Length Generalization in Transformers/论文中图1.png]]

*论文中图1：十个任务上的聚合排名，NoPE 的 Mean Reciprocal Rank（MRR，平均倒数排名）最高。*

### 2. 长度泛化实验设计

定义长度函数 $\lambda(d)$。训练集只包含

$$
\lambda(d)\le L,
$$

而泛化测试关注

$$
\lambda(d)>L.
$$

**通俗解释：** $\lambda(d)$ 度量样本 $d$ 的长度，$L$ 是训练长度上限（默认 $L=20$）。严格 train-short-test-long 要求训练集中绝不出现超出 $L$ 的样本，从而暴露各位置编码在分布外长度上的真实退化差异。

对于作者自行生成的任务，默认 $L=20$：训练时长度从 $U(1,L)$ 采样，测试时从 $U(1,2L)$ 采样，因此同一测试集同时覆盖训练长度内与训练长度外样本。评价指标是 **exact-match accuracy（完全匹配准确率）**。

#### 任务组

- **Primitive tasks**：Copy、Reverse。
- **Mathematical & reasoning**：Addition、Polynomial Evaluation、Sorting、Summation、Parity、LEGO。
- **Classical length-generalization datasets**：SCAN、PCFG。

每个 PE-任务组合使用 3 个随机种子。

#### 基础模型与训练

主实验使用约 $10^8$ 参数的 decoder-only Transformer：

| 超参数 | 设置 |
|---|---:|
| hidden dimension | 768 |
| Transformer layers | 12 |
| attention heads | 12 |
| optimizer | AdamW |
| learning rate | $3\times10^{-5}$ |
| weight decay | 0.05 |
| batch size | 64 |
| steps | 40k |
| warm-up | 训练步数的 6% |
| dropout | 0.1 |
| decoding | greedy，不采样 |

训练目标是标准自回归条件似然：

$$
\log p_\theta(y\mid x)=\sum_{t=1}^{T}\log p_\theta(y_t\mid x,y_{1:t-1}).
$$

**通俗解释：** $x$ 是输入提示，$y_{1:T}$ 是目标输出序列，$\theta$ 是仅解码器模型参数。该式为标准自回归最大似然目标，每步仅基于输入及已生成前缀预测下一 token 的条件对数概率。

![[assets/The Impact of Positional Encoding on Length Generalization in Transformers/论文中图3.png]]

*论文中图3：训练长度区间内各方法都接近满分，超过训练长度后差异迅速出现；NoPE/T5 Relative PE 通常衰减最慢。*

## NoPE 为什么能表示位置？

这是本文最重要的理论部分。

### 1. 第一层可从 causal mask 构造绝对位置

作者给出一个构造性证明。关键思路是：让某个注意力头对当前位置可见的所有 key 给出相同 logit，那么 softmax 后每个可见位置的权重就是 $1/t$；再让 value 只有序列开头的 BOS（Beginning of Sequence）位置非零，于是位置 $t$ 的注意力输出中会出现 $1/t$。

简化理解：

- 第 1 维恒为 1，使所有 key 相同；
- 第 2 维仅 BOS 为 1；
- causal mask 保证位置 $t$ 恰好只能看到长度为 $t$ 的前缀；
- 均匀 softmax 得到 $[1/t,\ldots,1/t]$；
- 只读取 BOS value 后，某个隐藏维写入 $1/t$；
- 后续前馈网络（Multi-Layer Perceptron, MLP）可把 $1/t$ 映射回 $t$。

因此 **causal mask 本身就是一种可学习利用的结构性位置信号**。

### 2. 有了绝对位置后，可构造相对位置项

若隐藏状态保留绝对位置 $t$ 和 $i$，作者构造

$$
q_t=[1,-t,q_3,\ldots,q_h]^\top,
$$

$$
k_i=[i,1,k_{3,i},\ldots,k_{h,i}]^\top.
$$

于是

$$
\langle q_t,k_i\rangle
=-(t-i)+\sum_{j=3}^{h}q_jk_{j,i}
=f_{\text{cnt}}(q_t,k_i)+f_{\text{rel}}(t-i).
$$

**通俗解释：** 将前两维分别设为 $[1, -t]$（query）与 $[i, 1]$（key），其余维度承载内容特征 $q_{3:h}, k_{3:h,i}$；点积后前两维恰好产生线性相对距离偏置 $-(t-i)$，其余维产生内容相似度。这证明 NoPE 的参数空间存在可同时实现内容匹配与相对位置偏置的解，但不保证 SGD 实际必收敛到此精确构造。

也就是说，NoPE 的参数空间里存在同时实现“内容相似度 + 相对距离偏置”的解。

> [!note] 理论结论的边界
> 这两个定理证明的是 **存在某种参数化** 可以恢复位置，不等于 SGD 一定会学到这套精确构造。作者因此又做了注意力模式的实证比较。

### 3. SGD 实际学到什么？

作者把同一个输入送入不同 PE 模型，比较对应层中各 attention head 的概率分布。两个 head 的距离使用 Jensen-Shannon Divergence（JSD，Jensen-Shannon 散度）在所有 query 位置上的平均值；两个模型在一层的距离则取所有 head 配对中的最小值。

![[assets/The Impact of Positional Encoding on Length Generalization in Transformers/论文中图4.png]]

*论文中图4：NoPE 与另一随机种子的 NoPE 最接近；在显式位置编码中，与 T5 Relative PE 的注意力模式最接近，而与 RoPE/APE 最远。*

因此作者认为：**NoPE 虽理论上可实现绝对或相对位置，但 SGD 实际更倾向学出类似 T5 相对偏置的行为。**

## Scratchpad / CoT 实验

作者把 scratchpad 的一步拆成五个组件：

1. Step Input；
2. Step Computation；
3. Step Output；
4. Intermediate Variable Updates；
5. Remaining Input。

然后系统删除不同组件，比较格式敏感性。由于 scratchpad 会显著拉长序列，相关实验把训练长度阈值改为 $L=8$。

结果并不是“有 CoT 就能外推”：在所测数学/推理任务中，scratchpad 对 **Addition** 有稳定帮助，但对其他任务并不普遍有效，而且最佳格式因任务和位置编码而异。

![[assets/The Impact of Positional Encoding on Length Generalization in Transformers/论文中图7.png]]

*论文中图7：Addition + full scratchpad 下的注意距离分布。NoPE 与 T5 Relative PE 呈明显双峰——同时保留短程与长程注意；ALiBi 强烈偏向近邻；RoPE 与 APE 更接近宽而平的分布。*

## 关键实验结果

1. **IID（Independent and Identically Distributed，训练长度分布内）几乎分不出位置编码优劣**：多数任务都能达到接近 100% 的准确率。
2. **真正超出训练长度时，NoPE 与 T5 Relative PE 最稳健**；ALiBi 居中，APE 与 RoPE 常较早崩溃。
3. 聚合十个任务后，NoPE 的 MRR 为 0.69，T5 Relative PE 为 0.55，ALiBi 为 0.50，RoPE 为 0.33，APE 为 0.22。
4. 注意力模式上，NoPE 最像 T5 Relative PE；这与其下游长度泛化排名一致。
5. scratchpad 不是通用补救措施，且格式非常重要。

### 1.3B 规模的补充实验

作者在投稿后又训练了 1.3B decoder-only 模型，训练上下文长度固定为 1024，只比较 NoPE、ALiBi、RoPE。模型使用 24 层、$d_{model}=1024$、32 heads，在 StarCoder 子集约 30B tokens 上训练。

- $\le1024$ 的 IID 区间三者困惑度相近；
- 超过 1024 后，RoPE 的困惑度很快爆炸；
- NoPE 与 ALiBi 可较稳定延伸到约 1800；
- 更长时 ALiBi 相对 NoPE 更稳定。

这组结果很重要，因为它说明主实验里“RoPE 长度泛化弱”并不只出现在 100M 级合成任务模型上；但作者也强调，**语言建模 PPL 与下游能力并不完全等价**。

## 关键贡献

- 用统一 decoder-only 架构和十个任务系统比较多种 PE 的 train-short-test-long 能力。
- 提出并验证一个反直觉结论：**显式 PE 并非 decoder-only Transformer 长度泛化的必要条件，NoPE 甚至可能更好。**
- 给出 NoPE 可恢复绝对位置并进一步构造相对位置的理论证明。
- 用 attention-distribution 距离说明实际训练后的 NoPE 行为更像 T5 相对位置编码。
- 证明 CoT/scratchpad 不能替代良好的位置机制设计。

## 局限与启发

### 局限

- 主实验主要是从头训练的合成/算法任务，和大型预训练语言模型的真实分布仍有距离。
- 没有在完全相同预训练数据和预算下比较所有五种 PE 的大模型；1.3B 补充实验只覆盖 NoPE、ALiBi、RoPE。
- “注意力模式相似”只能支持机制相近的证据，不能证明两种模型内部算法完全相同。
- 理论定理是存在性构造，不是 SGD 收敛到该构造的保证。

### 启发

- “位置编码能计算任意位置”与“模型能泛化到任意更长位置”是两件事。
- 对 decoder-only 模型，causal mask 自带强结构先验；显式位置编码可能反而让模型依赖训练长度特有的模式。
- 长上下文方法不应只报告 IID PPL，最好同时做真正的长度外推与下游任务验证。

## 概念补充（外部核对）

### causal mask 为什么能泄露位置？

Haviv 等人在 *Transformer Language Models without Positional Encodings Still Learn Positional Information* 中也观察到：没有显式位置编码的因果语言模型仍会形成可探测的绝对位置信息，并提出 causal mask 让位置 $t$ 拥有不同数量的可见前驱，从而隐式暴露位置。本文在此基础上进一步给出了构造性证明并考察长度泛化。

- 外部来源：https://aclanthology.org/2022.findings-emnlp.99/

## 关联文献脉络

1. **Haviv et al. — Transformer Language Models without Positional Encodings Still Learn Positional Information**：先证明 NoPos/NoPE 语言模型在常规语言建模中仍能形成隐式绝对位置；本文把问题推进到严格长度外推，并给出更强理论构造。
2. **Press et al. — Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation**：提出 ALiBi，用固定线性距离惩罚引入近期偏置；本文发现它在下游算法任务上不如 T5 Relative PE/NoPE，说明语言建模 PPL 的外推结论不能直接推广到所有下游任务。
3. **[[RoFormer - Enhanced Transformer with Rotary Position Embedding]]**：RoPE 从数学上把相对位置写进 query-key 点积；但本文指出“相对位置形式”并不自动保证 train-short-test-long。这个缺口正是 [[YaRN - Efficient Context Window Extension of Large Language Models]] 后来试图通过频率插值修补的问题。

- 所属专题：[[神经网络与物理场算子]]

## 一句话总结

**对 decoder-only Transformer 而言，causal mask 足以让模型隐式学习位置；在本文的严格长度外推任务中，NoPE 不仅可行，而且整体优于常用显式位置编码。**
