---
title: "Query-Key Normalization for Transformers"
authors:
  - "Alex Henry"
  - "Prudhvi Raj Dachapally"
  - "Shubham Shantaram Pawar"
  - "Yuxuan Chen"
year: 2020
venue: "Findings of the Association for Computational Linguistics: EMNLP 2020"
doi: "10.18653/v1/2020.findings-emnlp.379"
source: "未提供本地 PDF；原文 https://doi.org/10.18653/v1/2020.findings-emnlp.379"
tags:
  - normalization
  - attention
  - QKNorm
  - Transformer
  - low-resource-NMT
status: read
---

> [!abstract] 原文摘要翻译
> 低资源语言翻译具有数据稀缺带来的特殊困难。本文在已有 Transformer normalization 改进的基础上提出 Query-Key Normalization（**QKNorm**）：修改 attention mechanism，使 softmax 不容易因为任意大的 dot-product logits 而饱和，同时尽量保留表达能力。具体做法是在 Query 与 Key 相乘之前，沿每个 attention head 的 feature dimension 对 Q 和 K 做 $\ell_2$ normalization，再使用一个可学习缩放参数放大 cosine similarity，而不是使用标准 scaled dot-product attention 中的 $1/\sqrt d$。在 5 个 TED Talks / IWSLT'15 低资源双语翻译任务上，该设计相对此前强基线平均提升 0.928 BLEU。

# 一句话定位

**面向标准缩放点积注意力 $QK^T/\sqrt{d_h}$ 因 Query/Key 范数无界而易致 softmax 饱和的缺陷，QKNorm 在每个注意力头内部对 Q、K 执行 $\ell_2$ 归一化得到有界余弦相似度 $\hat Q\hat K^T$ 并引入可学习缩放因子 $g$（初始化为 $g_0=\log_2(L^2-L)$）恢复动态范围，在 5 组低资源翻译任务上相对强基线平均提升 0.928 BLEU（去掉 $g$ 则暴跌 8.71 BLEU），但验证范围限于低资源翻译且主对比同时将 ScaleNorm 换为 LayerNorm，不能将全部增益单纯归因于 QKNorm。**

## 问题与动机：scaled dot-product 为什么仍可能饱和

标准 attention：

$$
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_h}}\right)V,
$$

**通俗解释：** $Q, K, V$ 为当前注意力头的查询、键与值矩阵，$d_h$ 为单头维度。除以 $\sqrt{d_h}$ 仅在随机初始化阶段平衡方差，但训练中若 $Q, K$ 向量范数增大，logits 仍可无界膨胀并迫使 softmax 退化为近似独热的饱和分布。

其中 $d_h$ 是每个 attention head 的维度。

除以 $\sqrt{d_h}$ 能控制随机初始化下 dot product 的方差，但 $QK^T$ 仍然是**无界**的：query/key norm 增大时，logit 绝对差值也能持续增大。

softmax 只关心值之间的差。例如论文给出：

$$
\mathrm{softmax}([760,752,750])
=
\mathrm{softmax}([12,4,2])
\approx
[0.99962,0.00034,0.00005].
$$

即使 760 与 752 的相对比例差别并不夸张，softmax 仍会近乎 winner-take-all。作者猜测这种 saturation 会让某些 attention heads 难以学习更 diffuse 的连接模式。

## 方法

### 1. 对每个 head 内的 Q、K 向量做 $\ell_2$ normalization

对第 $i$ 个 query：

$$
\hat q_i=\frac{q_i}{\|q_i\|_2},
$$

Key 同理得到 $\hat k_j$。于是

$$
\hat q_i^T\hat k_j
$$

**通俗解释：** $q_i, k_j$ 是单个 query/key 向量，$\hat q_i, \hat k_j$ 是投影到单位球面上的方向向量，内积 $\hat q_i^T\hat k_j$ 即余弦相似度，严格有界于 $[-1, 1]$，彻底消除向量长度对注意力打分的干扰。

就是 cosine similarity，天然位于 $[-1,1]$。

因此 attention score 不再依赖 Query / Key 的向量长度，只依赖方向夹角。

### 2. 为什么不能直接 softmax cosine similarity

如果直接

$$
\mathrm{softmax}(\hat Q\hat K^T),
$$

所有 logits 都被限制在 $[-1,1]$，反过来可能**差异太小**：模型很难把确实不相关的 token attention weight 压到接近 0。

所以论文引入可学习标量 $g$：

$$
\mathrm{Attention}_{\mathrm{QKNorm}}(Q,K,V)
=
\mathrm{softmax}\left(g\,\hat Q\hat K^T\right)V.
$$

**通俗解释：** $\hat Q\hat K^T$ 仅表达单位方向夹角（范围 $[-1,1]$），标量 $g$ 是可学习的逆温度参数，用于把相似度放缩到足以驱动 softmax 区分相关与无关 token 的动态范围。两者解耦了“匹配方向”与“注意力尖锐度”；消融证明缺少 $g$ 时性能严重退化。

这相当于把“score 的方向信息”和“softmax temperature / sharpness”解耦：

- $\hat Q\hat K^T$ 决定谁更相似；
- $g$ 决定 attention distribution 要多尖锐。

### 3. $g$ 的初始化

作者用训练集 source/target sequence length 的 97.5th percentile $L$，设

$$
g_0=\log_2(L^2-L).
$$

**通俗解释：** $L$ 是训练集源/目标序列长度的 97.5% 分位数，$g_0$ 为经验初始化缩放值。直觉上序列越长候选注意力对越多，需要更大的初始逆温度维持合理峰值权重，但该公式属启发式经验规则而非理论最优。

这是一个经验 rule-of-thumb，不是理论最优解。直觉是序列越长，attention matrix 中候选 pair 越多，需要更大的 scale 才能让最相关位置在 softmax 中获得足够高的概率。

附录对不同 percentile 做了实验：97.5th percentile 在 en→vi 上最好；最大长度并不是最优。

### 4. QKNorm 与 LayerNorm / PreNorm / ScaleNorm 的关系

这篇论文明确强调：**QKNorm complements LayerNorm，而不是替换 LayerNorm。**

它建立在 Nguyen & Salazar 的低资源 Transformer 方案上。该基线包含：

- **FixNorm**：把 word embedding 固定到单位长度；
- **PreNorm**：把 normalization 放到每个 sublayer 之前，即 [[On Layer Normalization in the Transformer Architecture|Pre-LN]] 思路；
- **ScaleNorm**：对 residual representation 沿 embedding dimension 做 $\ell_2$ normalization，再乘一个可学习 scalar。

本文的主模型改成：**FixNorm + PreNorm + vanilla LayerNorm + QKNorm**。也就是说，QKNorm 处理 attention 内部 Q/K；LayerNorm 仍处理 Transformer hidden representation。

## 核心图片

### 论文中图1：标准 scaled dot-product attention

![[assets/Query-Key Normalization for Transformers/论文中图1.png]]

四个 attention heads 都呈现非常集中的亮点/亮线。作者把这种图像当作“softmax 可能过饱和”的直观证据，但也明确承认这不是系统性证明。

### 论文中图2：QKNorm attention

![[assets/Query-Key Normalization for Transformers/论文中图2.png]]

同一层的四个 heads 使用 QKNorm 后，attention mass 更分散，出现更多 diffuse pattern。该对比支持论文关于“限制 dot-product magnitude 可扩大可学习 attention pattern 类型”的机制猜想。

## 实验设置

### 1. 低资源翻译数据

5 个 translation pairs：

| 方向 | 训练样本 | Source + Target Tokens | 约参数量 | 训练 GPU | $L$（97.5% 长度） |
|---|---:|---:|---:|---|---:|
| gl→en | 10k | 0.37M | 31.1M | T4 | 79 |
| sk→en | 61k | 2.32M | 48.4M | T4 | 75 |
| en→vi | 133k | 5.99M | 48.4M | T4 | 72 |
| en→he | 212k | 7.88M | 48.4M | T4 | 72 |
| ar→en | 214k | 8.09M | 48.5M | P100 | 75 |

其中 4 组来自 TED Talks，en→vi 来自 International Workshop on Spoken Language Translation 2015（**IWSLT'15**）。

### 2. 预处理与评估

- 使用 Byte Pair Encoding（**BPE，字节对编码**），实现为 fastBPE；
- en→vi 可使用原基线提供的 tokenized text；其他 TED pairs 使用对应公开 preprocessing script；
- 主表沿用 Moses BLEU scoring scripts；同时用 SacreBLEU 复核；
- BLEU = **Bilingual Evaluation Understudy**，用于机器翻译 n-gram overlap 评估。

### 3. 优化设置

除 normalization / attention 修改外，大多数模型超参数遵循原低资源 Transformer 代码。论文额外指出：虽然 PreNorm 往往减轻 warm-up 需求，但 QKNorm 的最佳实验仍使用 **8000 steps linear warm-up**；作者把 QKNorm 为什么仍受 warm-up 影响列为后续问题。

## 主要结果

主比较如下：

| Pair | 强基线 BLEU | QKNorm + LayerNorm BLEU | 提升 |
|---|---:|---:|---:|
| en→vi | 32.79 | 33.24 | +0.45 |
| ar→en | 36.09 | 36.75 | +0.66 |
| en→he | 28.28 | 28.96 | +0.68 |
| gl→en | 22.01 | 24.21 | +2.20 |
| sk→en | 32.58 | 33.23 | +0.65 |

平均提升 **0.928 BLEU**。SacreBLEU 复核结果保持相同趋势。

在 Annotated Transformer 的 IWSLT 2016 de→en 演示实验中，标准 scaled dot-product 模型约 19.4 BLEU，QKNorm 约 24.33 BLEU；论文主要用它配合图1/图2展示机制直觉，而不是作为主 benchmark。

## 消融实验：哪些部分真正重要

在 en→vi 上：

| 消融 | Test BLEU |
|---|---:|
| 完整 QKNorm 系统 | 33.24 |
| **Without $g$** | **24.53** |
| Without LayerNorm | 31.56 |
| Without FixNorm | 32.63 |
| Without FixNorm or PreNorm | 32.20 |
| 同时对 V 做 $\ell_2$ normalization | 32.34 |

最关键结论是：**可学习 $g$ 不是装饰，而是 QKNorm 的必要组成。** 如果没有 $g$，cosine similarity 只在 $[-1,1]$，softmax 过于平坦，BLEU 大幅下降。

此外，对 attention head 数量的测试显示：2/4/8/16/32 heads 都能训练，8 heads 最好（33.24）；32 heads、head dimension 仅 16 时仍未崩溃，说明方法对较小 head dimension 有一定鲁棒性。

## 关键贡献

1. 把 attention logit 的 norm sensitivity 明确视为一个 normalization 问题。
2. 用 per-head $\ell_2$ normalization 将 dot product 改造成 cosine similarity，从机制上限制 logits 范围。
3. 用 learnable scale $g$ 重新赋予 softmax 可学习的尖锐度，避免“单位球面导致 logits 动态范围过小”。
4. 在 5 组低资源翻译上取得一致提升，并通过 attention heatmap、$g$ 消融、head-number 与 initialization-percentile 实验提供支持。

## 局限与启发

- 论文主要验证低资源 bilingual translation，没有证明高资源、大模型或其他模态必然受益；作者也把 high-resource setting 作为后续工作。
- “softmax saturation 限制 attention pattern”仍主要是机制猜想；论文明确说图1/图2只是 plausible intuition，不是系统性因果分析。
- $g_0=\log_2(L^2-L)$ 是经验启发式，并非由 softmax 最优性严格推导。
- 主对比不仅加入 QKNorm，也把原方案的 ScaleNorm 换成 vanilla LayerNorm；虽然附录做了多项消融，但主表的全部增益不能简单解释为“只由 QKNorm 单因素产生”。
- QKNorm 和 [[Root Mean Square Layer Normalization]] 都利用“去掉向量 magnitude 信息”这一思路，但归一化对象不同：前者控制 **attention similarity geometry**，后者控制 **layer activation magnitude**。

## 文献研究脉络（核心 3 篇）

1. **Nguyen & Salazar, Transformers without Tears（2019）**：提供 FixNorm + PreNorm + ScaleNorm 的低资源 Transformer 强基线。QKNorm 直接在这条 normalization 设计路线之上继续优化 attention score。
2. **Luo 等, Cosine Normalization（2018）**：在 fully connected network 中用 cosine similarity 替换 raw dot product，提供“方向而非 norm 决定匹配”的相关思路。
3. **Richter & Wattenhofer, Normalized Attention Without Probability Cage（2020）**：从另一个角度质疑标准 softmax attention 的表达限制；本文则保留 softmax，只规范其输入 logits 的尺度。

## 关联

- [[Layer Normalization]]：主模型仍保留 vanilla LayerNorm；QKNorm 是额外 attention normalization。
- [[On Layer Normalization in the Transformer Architecture]]：本文采用的 PreNorm 与该论文讨论的 Pre-LN 属于同一结构思想。
- [[Root Mean Square Layer Normalization]]：都强调 norm / scale 的可控性，但作用位置不同。
- [[归一化方法脉络与对比]]
- 所属专题：[[神经网络与物理场算子]]
