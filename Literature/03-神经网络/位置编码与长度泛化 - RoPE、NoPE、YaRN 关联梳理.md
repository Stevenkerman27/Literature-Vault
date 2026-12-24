---
title: "位置编码与长度泛化：RoPE、NoPE、YaRN 关联梳理"
type: synthesis
tags:
  - transformer
  - positional-encoding
  - length-generalization
  - long-context
status: curated
source: "专题综合笔记（关联原文见文中各节）"
---

# 一句话定位

**本文综合梳理 RoPE（表示机制）、NoPE（长度泛化诊断）与 YaRN（上下文窗口扩展修复）三篇核心工作，指出相对位置形式并不等价于 train-short-test-long 外推保证，而有效扩展已预训练 RoPE 模型需按频率/波长区分局部高频与易 OOD 的低频，且三者均不降低全注意力的 $O(N^2)$ 计算复杂度。**

## 三篇论文其实在回答三个不同层级的问题

| 层级 | 论文 | 核心问题 | 核心回答 |
|---|---|---|---|
| 表示机制 | [[RoFormer - Enhanced Transformer with Rotary Position Embedding]] | 怎样把位置优雅地写进 attention？ | 对 query/key 做分频率二维旋转，使点积只依赖相对距离。 |
| 泛化诊断 | [[The Impact of Positional Encoding on Length Generalization in Transformers]] | 有了显式位置机制后，模型是否真的能 train short, test long？ | 不一定；RoPE/APE 在严格长度外推中可能很差，NoPE/T5 Relative PE 反而更稳。 |
| 工程修复 | [[YaRN - Efficient Context Window Extension of Large Language Models]] | 已经用 RoPE 预训练好的 LLM 如何低成本扩展上下文？ | 按 RoPE 频率分段插值，再做 attention temperature scaling。 |

## 最重要的逻辑链

### 1. RoPE 解决的是“相对位置如何进入点积”

RoPE 的数学核心：

$$
(R_m q)^T(R_n k)=q^T R_{n-m}k.
$$

**通俗解释：** $q, k$ 为二维 query/key 向量，$R_m, R_n$ 为按绝对位置 $m, n$ 旋转的正交矩阵。点积利用正交性抵消绝对相位并只保留相对位置差 $n-m$，但这仅是函数表示形式，不代表模型在训练范围外仍能维持性能。

它确保 attention score 的位置部分只依赖 $n-m$。这是一个 **表示层面的结构性质**。

但这个等式本身没有说：模型训练只见到 $m\le L$ 后，在 $m\gg L$ 仍会保持相同功能。

### 2. NoPE 论文把“可表示”与“可外推”区分开了

在严格 train-short-test-long 任务上：

- IID 区域不同 PE 都能拟合；
- OOD 长度才真正区分模型；
- NoPE/T5 Relative PE 常比 RoPE/APE 更稳；
- 1.3B 补充实验里，训练 context 1024 的 RoPE 在超出窗口后 PPL 也会爆炸。

所以：

> **relative positional form ≠ guaranteed length extrapolation.**

同时，NoPE 的因果掩码自身可泄露位置：前缀长度就是一种结构信号。因此“没有显式 PE”也不等于“模型不知道位置”。

### 3. YaRN 解释了 RoPE 为什么在有限窗口外会出问题

RoPE 每个二维子空间都有波长

$$
\lambda_d=\frac{2\pi}{\theta_d}.
$$

在训练窗口 $L$ 内：

- 高频维度可能已经转了很多圈，主要用于局部相对关系；
- 低频维度可能连一圈都没转完，训练区间内相位几乎一一对应，因此模型可能把它当近似绝对位置。

一旦把上下文延长很多，后者进入未见相位区域。YaRN 的策略不是全维度等比例缩放，而是按

$$
r(d)=\frac{L}{\lambda_d}
$$

**通俗解释：** $\lambda_d$ 是角频率 $\theta_d$ 对应的旋转周期（转满一圈所需 token 数），比值 $r(d)=L/\lambda_d$ 表示该维度在原训练长度 $L$ 内转过的圈数。YaRN 据此决定保留高频（$r$ 大）以维持局部相对分辨力，只插值低频（$r$ 小）以规避相位分布外崩溃。

判断：

- $r$ 大：保留；
- $r$ 小：插值；
- 中间：混合。

这实际上是在尽量 **不破坏训练时已学到的局部相对位置结构，只修复真正 OOD 的低频维度**。

## 三篇论文并不矛盾

- RoFormer 所说的“sequence length flexibility”主要是：RoPE 公式本身可以为任意位置生成旋转，并且相对位置形式自然。
- NoPE 论文测的是：模型在没有见过更长训练长度时，功能是否外推。
- YaRN 测的是：对已经训练好的 RoPE LLM 做频率重标定 + 少量微调后，能否把有效上下文扩大到 64k/128k。

因此它们分别是 **表示 → 诊断 → 修复**。

## 方法对比

| 属性 | RoPE | NoPE | YaRN |
|---|---|---|---|
| 显式位置参数 | 有，固定频率 | 无 | 继承 RoPE，但重标定频率 |
| 位置进入 attention 的方式 | 旋转 query/key | causal mask 隐式提供前缀结构 | RoPE 分段频率插值 + logit 温度 |
| 是否针对预训练模型 retrofit | 否，通常从训练开始使用 | 否，架构选择 | 是，主要目标就是 retrofit |
| 严格 train-short-test-long 证据 | 原论文较弱 | 强，主实验核心 | 强，长上下文 PPL + retrieval + 少量微调 |
| 长上下文计算复杂度 | 仍 $O(N^2)$ | 仍 $O(N^2)$ | 仍 $O(N^2)$ |
| 主要风险 | 训练窗口外相位 OOD | 大模型/真实任务证据仍有限 | 超参数/公式主要在 LLaMA 系验证；KV cache 工程复杂 |

## 阅读时最容易混淆的三个概念

### “相对位置编码”不等于“长度外推”

RoPE 的点积依赖 $m-n$，这是函数形式；模型参数仍可能对训练时出现的相位范围过拟合。

### “NoPE”不等于“没有位置信息”

decoder-only causal mask 让每个位置能看到的前缀长度不同，本身就破坏了置换对称性。NoPE 只是 **没有显式位置 embedding/bias**。

### “扩展上下文”不等于“降低 attention 复杂度”

YaRN 让位置机制在 128k 更稳定，但 full attention 仍要处理 $128k^2$ 级 pairwise interaction；Flash Attention 降低常数和内存 IO，但没有把理论复杂度变成线性。

## 推荐阅读顺序

1. [[RoFormer - Enhanced Transformer with Rotary Position Embedding]]：先弄懂二维旋转和 $R_m^TR_n=R_{n-m}$。
2. [[The Impact of Positional Encoding on Length Generalization in Transformers]]：再看为什么“数学上是相对位置”仍不保证长度外推，以及 NoPE 如何从 causal mask 恢复位置。
3. [[YaRN - Efficient Context Window Extension of Large Language Models]]：最后看如何从 RoPE 的“频率/波长”角度针对性修改预训练模型。

## 结论

这三篇放在一起最值得记住的是：

> **位置编码首先是一个 inductive bias（归纳偏置），不是长度泛化保证。RoPE 给出了漂亮的相对位置表示；NoPE 证明显式位置甚至可能成为外推负担；YaRN 则说明对已有 RoPE 模型，真正有效的长上下文扩展需要尊重不同频率维度在训练窗口中承担的不同角色。**

- 所属专题：[[神经网络与物理场算子]]
