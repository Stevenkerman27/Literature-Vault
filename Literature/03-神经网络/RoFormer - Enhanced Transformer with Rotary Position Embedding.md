---
title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
authors:
  - Jianlin Su
  - Yu Lu
  - Shengfeng Pan
  - Ahmed Murtadha
  - Bo Wen
  - Yunfeng Liu
year: 2024
venue: "Neurocomputing, Volume 568, Article 127063"
doi: "10.1016/j.neucom.2023.127063"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2104.09864"
arxiv: "2104.09864"
tags:
  - paper
  - transformer
  - positional-encoding
  - RoPE
  - RoFormer
status: read
---

> [!abstract] 摘要译文
> 位置编码已经被证明对 Transformer 架构有效，它为序列中不同位置元素之间的依赖建模提供了重要监督。本文首先考察多种把位置信息融入 Transformer 语言模型的方法，然后提出旋转位置嵌入（Rotary Position Embedding, RoPE）。RoPE 用旋转矩阵编码绝对位置，同时在自注意力公式中显式引入相对位置依赖。作者强调 RoPE 具有多项性质：可灵活处理不同序列长度、token 间依赖会随相对距离增加而衰减，并且能够给线性自注意力引入相对位置编码。基于 RoPE 的模型称为 RoFormer。作者在多种长文本分类和语言建模任务上实验，结果整体优于若干替代方法，并给出理论分析解释部分现象。

# 一句话定位

**面向自注意力需同时编码绝对位置与相对距离且兼容线性注意力的需求，RoFormer 将 query/key 向量按每两维子空间施加不同频率的二维旋转矩阵（利用 $R_m^T R_n = R_{n-m}$ 使内积仅依赖相对位移），在 WMT14 英德翻译（BLEU 27.5）、MLM 收敛速度、Performer 线性注意力与中文长文本匹配（RoFormer-1024 达 69.79%）上取得提升，但相对内积形式本身不保证训练窗口外的长度外推，也不改变全注意力的 $O(N^2)$ 复杂度。**

## 问题与动机

标准 Transformer 自注意力只看 token 内容；若不加入位置结构，双向 self-attention 对输入排列本身没有顺序感。早期做法通常把绝对位置向量直接加到 token embedding 上，而相对位置方法则进一步修改 attention score。

本文希望得到一种位置机制，同时满足：

1. 在每个位置都能编码“绝对位置”；
2. query-key 点积最终只通过 $m-n$ 依赖相对位置；
3. 不需要给 attention score 额外增加大块位置相关参数；
4. 能兼容线性注意力（linear attention），而不是只能用于 softmax attention。

作者的核心想法是：**把位置从“加法向量”改成“对 query/key 做旋转”。**

## 方法

### 1. 先写出目标约束

设 token embedding 为 $x_m,x_n$，位置分别是 $m,n$。作者要求 position-aware query/key 满足

$$
\left\langle f_q(x_m,m),f_k(x_n,n)\right\rangle
=g(x_m,x_n,m-n).
$$

**通俗解释：** $x_m, x_n$ 为位于索引 $m, n$ 的 token 嵌入，$f_q, f_k$ 分别为注入位置后的 query 和 key 映射。该约束要求两个向量的内积 $g$ 仅通过相对位置差 $m-n$ 依赖位置信息，而非单独依赖绝对坐标 $m$ 或 $n$，是推导旋转位置编码的出发点。

也就是：单个 query/key 可以知道自己的绝对位置，但它们做内积以后，位置相关部分只剩下相对距离。

### 2. 二维情形：位置就是复平面上的相位旋转

把二维向量视为一个复数。先做内容投影 $W_qx_m$、$W_kx_n$，然后按位置乘复相位：

$$
f_q(x_m,m)=(W_qx_m)e^{im\theta},
$$

$$
f_k(x_n,n)=(W_kx_n)e^{in\theta}.
$$

它等价于二维旋转矩阵

$$
R_{m\theta}=
\begin{bmatrix}
\cos m\theta & -\sin m\theta\\
\sin m\theta & \cos m\theta
\end{bmatrix}.
$$

于是

$$
(R_{m\theta}q)^T(R_{n\theta}k)
=q^TR_{(n-m)\theta}k.
$$

关键性质来自正交旋转：

$$
R_m^TR_n=R_{n-m}.
$$

**通俗解释：** $W_q x_m, W_k x_n$（简写为 $q, k$）是内容投影后的二维向量，$\theta$ 是预设角频率，$R_{m\theta}$ 为角度 $m\theta$ 的正交旋转矩阵。由于旋转矩阵正交满足 $R_m^T R_n = R_{n-m}$，对 $q, k$ 各自施加绝对角度旋转后，点积中绝对相位相互抵消，仅留下相对角度差 $(n-m)\theta$，且保持向量范数不变。

所以虽然 query 和 key 各自旋转了“绝对角度” $m\theta,n\theta$，点积只剩“相对角度” $(n-m)\theta$。

### 3. 高维 RoPE：每两维组成一个独立旋转平面

若 hidden dimension $d$ 为偶数，把它切成 $d/2$ 个二维子空间，每个子空间使用不同频率

$$
\theta_i=10000^{-2(i-1)/d}.
$$

定义 block-diagonal 旋转矩阵 $R^d_{\Theta,m}$，每个 $2\times2$ block 都是 $m\theta_i$ 的旋转。于是

$$
q_m=R^d_{\Theta,m}W_qx_m,
\qquad
k_n=R^d_{\Theta,n}W_kx_n.
$$

点积可安全写成

$$
q_m^Tk_n
=(W_qx_m)^T R^d_{\Theta,n-m}(W_kx_n),
$$

**通俗解释：** $d$ 为偶数隐藏维度，被划分为 $d/2$ 个二维平面，第 $i$ 个平面以几何递减频率 $\theta_i$ 旋转（低维高频捕捉近邻位置，高维低频捕捉长程相对位移）。块对角矩阵 $R^d_{\Theta,m}$ 分别旋转高维 $q_m$ 和 $k_n$，点积中自动汇聚各频率的相对位移 $n-m$；但该式要求 $d$ 为偶数，且低频维度在有限训练窗口内可能出现未覆盖相位。

因此相对位置自然进入 attention score。

![[assets/RoFormer - Enhanced Transformer with Rotary Position Embedding/论文中图1.png]]

*论文中图1：RoPE 把每两维 query/key 看成二维向量，根据 token 位置乘以不同角度的旋转；不同频率维度共同形成位置编码。*

### 4. 为什么这种实现计算便宜？

不需要真的构造 $d\times d$ 旋转矩阵。每两维 $(x_{2i},x_{2i+1})$ 只需做

$$
\begin{bmatrix}
x'_{2i}\\x'_{2i+1}
\end{bmatrix}
=
\begin{bmatrix}
\cos(m\theta_i)&-\sin(m\theta_i)\\
\sin(m\theta_i)&\cos(m\theta_i)
\end{bmatrix}
\begin{bmatrix}
x_{2i}\\x_{2i+1}
\end{bmatrix}.
$$

**通俗解释：** $(x_{2i}, x_{2i+1})$ 是第 $i$ 对相邻特征通道，变换只需查表预计算的 $\cos(m\theta_i), \sin(m\theta_i)$ 并执行逐元素乘加，复杂度仅 $O(d)$，完全无需显式构造或乘以 $d\times d$ 稀疏旋转矩阵。

工程上就是对向量做 pairwise rotate + sin/cos elementwise multiplication。

### 5. “长程衰减”性质

作者把所有二维对的贡献写成复数和：

$$
\operatorname{Re}\left[
\sum_{i=0}^{d/2-1}
q_{[2i:2i+1]}k^*_{[2i:2i+1]}
 e^{i(m-n)\theta_i}
\right].
$$

**通俗解释：** $q_{[2i:2i+1]}$ 与 $k^*_{[2i:2i+1]}$ 是第 $i$ 对特征组成的复数及其共轭，求和取实部即还原完整高维点积。由于各频率相位 $e^{i(m-n)\theta_i}$ 在相对距离 $|m-n|$ 增大时易于发生相消干涉，内积上界整体呈振荡衰减趋势；但这仅为理论包络性质，不等同于模型在训练分布外具有稳健的长度外推能力。

利用 Abel transformation（阿贝尔变换）给出一个上界，并指出在 $\theta_i=10000^{-2i/d}$ 时，这个上界随 $|m-n|$ 整体下降。直觉上，不同频率的复相位在距离大时更容易互相抵消，因此远距离 token 的相关性上界下降。

![[assets/RoFormer - Enhanced Transformer with Rotary Position Embedding/论文中图2.png]]

*论文中图2：作者画出的相对内积上界随相对距离增加整体衰减，但带有明显振荡。*

> [!note] 这个性质不等于“RoPE 一定能长度外推”
> 它是注意力内积结构的理论性质，不是对训练分布外上下文性能的保证。后续 [[The Impact of Positional Encoding on Length Generalization in Transformers]] 在严格 train-short-test-long 实验中发现，原始 RoPE 仍可能比 T5 Relative PE/NoPE 更早失效。

### 6. 与 linear attention 的结合

普通 softmax attention 是 $O(N^2)$。线性注意力把相似度写成 feature map 内积：

$$
\operatorname{sim}(q,k)=\phi(q)^T\varphi(k),
$$

再利用矩阵乘法结合律先聚合 $K^TV$，从而把对序列长度 $N$ 的复杂度降为线性。

RoPE 不需要直接向每个 $(m,n)$ attention score 加一个位置表，因此作者可以旋转 feature maps：

$$
\frac{
\sum_n (R_m\phi(q_m))^T(R_n\varphi(k_n))v_n
}{
\sum_n \phi(q_m)^T\varphi(k_n)
}.
$$

**通俗解释：** $\phi, \varphi$ 是线性注意力的非负特征映射，$v_n$ 为第 $n$ 个 value 向量。分子中直接对 $\phi(q_m)$ 与 $\varphi(k_n)$ 施加旋转 $R_m, R_n$ 而不破坏核分解结合律，从而以 $O(N)$ 复杂度引入相对位置；分母刻意不加旋转以避免正负抵消导致除零，代价是权重不再严格构成归一化概率分布。

论文特意保持分母不旋转，以避免出现除零风险；因此此时权重不再严格是概率归一化，但仍可作为加权聚合。

## 实验设置

### 1. WMT 2014 English→German 翻译

- 约 4.5M 句对；
- joint BPE（Byte Pair Encoding，字节对编码）词表约 37k；
- baseline 为标准 Transformer-base；
- beam size = 4，length penalty = 0.6；
- 最后 5 个 checkpoint 平均；
- Adam，$\beta_1=0.9,\beta_2=0.98$；
- learning rate 从 $10^{-7}$ 线性升到 $5\times10^{-4}$，之后按 inverse-square-root decay；
- label smoothing = 0.1。

结果：BLEU（Bilingual Evaluation Understudy）27.5，对照 Transformer-base 为 27.3。

### 2. BERT 风格预训练

用 BookCorpus + Wikipedia，8:2 切分训练/验证；把 baseline 的位置编码替换为 RoPE。

- batch size = 64；
- max sequence length = 512；
- 100k steps；
- AdamW，learning rate $10^{-5}$；
- 指标：Masked Language Modeling（MLM，掩码语言模型）loss。

作者报告 RoFormer 收敛更快。

![[assets/RoFormer - Enhanced Transformer with Rotary Position Embedding/论文中图3.png]]

*论文中图3：左图中 RoFormer 的 MLM loss 比 BERT 更快下降；右图中加入 RoPE 的 Performer 也比不加 RoPE 的版本更快收敛并达到更低 loss。*

### 3. GLUE 下游微调

任务：MRPC、SST-2、QNLI、STS-B、QQP、MNLI。

- 3 epochs；
- max sequence length = 512；
- batch size = 32；
- learning rate 在 $2,3,4,5\times10^{-5}$ 中选择；
- MRPC/QQP 用 F1，STS-B 用 Spearman correlation，其余用 accuracy。

论文表 2 的实际结果并不是全面领先：RoFormer 在 MRPC、STS-B、QQP 上高于 BERT，但在 SST-2、QNLI、MNLI 上更低。

### 4. Performer + RoPE

用 Enwik8 字符级数据验证 RoPE 是否能兼容 linear attention：

- 12-layer Performer；
- hidden dimension 768；
- 12 heads；
- max sequence length = 1024；
- batch size = 128；
- learning rate $10^{-4}$。

加入 RoPE 后训练 loss 更低，收敛更快。

### 5. 中文长文本

作者在约 34GB 中文 Wikipedia、新闻和论坛数据上多阶段预训练，训练长度在 128、256、512、1536 间切换；随后在 CAIL2019-SCM 相似案例匹配上测试。

测试准确率：

| 模型 | Test |
|---|---:|
| BERT-512 | 67.77% |
| WoBERT-512 | 68.10% |
| RoFormer-512 | 68.29% |
| RoFormer-1024 | 69.79% |

这里体现的是 **训练/使用更长输入带来的长文本效果**，而不是严格意义上“只训练 512、零微调测试 1024+”的长度外推实验。

## 关键贡献

- 从“内积只依赖 $m-n$”的约束出发，用二维复数/旋转矩阵推导 RoPE，而不是经验式拼接位置项。
- 通过 $R_m^TR_n=R_{n-m}$，同时实现“单 token 的绝对旋转 + attention 中的相对位置”。
- 位置注入是乘法式的，保持向量范数，且实现简单。
- 给出长程衰减分析，并展示 RoPE 可与 linear attention 结合。
- 在翻译、MLM 预训练、GLUE、Performer、中文长文本任务上进行多组实验。

## 局限与启发

### 论文明确承认的局限

- 缺少对“为什么 RoPE 比其它位置编码收敛更快”的完整理论解释。
- 虽证明了长程衰减上界，但并没有忠实解释为何长文本任务性能更好。
- 仍建立在 Transformer 预训练上，算力成本高。

### 结合后续工作得到的边界

- **sequence-length flexibility（公式可生成任意位置旋转）≠ length extrapolation（模型对未训练长度保持能力）**。
- RoPE 的低频维度在有限训练窗口内甚至可能没有完整转一圈，因此模型可把它当作近似绝对位置使用；到更长上下文时会遇到 OOD 相位。这正是 [[YaRN - Efficient Context Window Extension of Large Language Models]] 用波长分段插值解决的问题。
- 旋转位置编码解决的是“位置表示”，并没有解决 full self-attention 的 $O(N^2)$ 长序列成本。

## 概念补充（外部核对）

### Linear Attention 为什么能从 $O(N^2)$ 变成 $O(N)$？

Katharopoulos 等把 attention kernel 写成 feature-map dot product，并利用结合律把

$$
\phi(Q)(\phi(K)^TV)
$$

**通俗解释：** 通过先计算 $\phi(K)^T V$（仅依赖于特征维度而非序列长度平方）再左乘 $\phi(Q)$，避免了显式构造 $N\times N$ 注意力矩阵，使计算量关于序列长度 $N$ 降至线性。

而不是先显式形成 $QK^T$。这样不需要构造 $N\times N$ attention matrix，序列长度维的复杂度可降到线性。RoFormer 的价值在于：RoPE 直接旋转 query/key feature，因此可以不破坏这种分解结构。

- 外部来源：https://proceedings.mlr.press/v119/katharopoulos20a.html

## 关联文献脉络

1. **Vaswani et al. — Attention Is All You Need**：用正弦/余弦绝对位置向量直接加到 token embedding，是 RoPE 的频率设计来源之一，但位置进入模型的方式是 additive。
2. **Shaw et al. — Self-Attention with Relative Position Representations**：把相对距离直接写进 attention；RoPE 延续“相对位置应影响 query-key 关系”的方向，但改成乘法旋转，因此更紧凑。
3. **Katharopoulos et al. — Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention**：说明为什么“位置机制能否保持 kernel factorization”是一个实际工程约束；RoPE 的乘法结构正好可以嵌入 linear attention。

后续两篇形成一条很清楚的路线：[[The Impact of Positional Encoding on Length Generalization in Transformers]] 说明原始 RoPE 仍缺乏严格长度外推；[[YaRN - Efficient Context Window Extension of Large Language Models]] 则从 RoPE 的多频率结构出发做有针对性的上下文扩展。

- 所属专题：[[神经网络与物理场算子]]

## 一句话总结

**RoPE 把每两维 query/key 当成一个二维向量，按位置旋转；由于两个旋转的点积只剩角度差，它用极简的乘法操作把相对位置自然写进 self-attention。**
