---
title: "YaRN: Efficient Context Window Extension of Large Language Models"
authors:
  - Bowen Peng
  - Jeffrey Quesnelle
  - Honglu Fan
  - Enrico Shippole
year: 2024
venue: "International Conference on Learning Representations (ICLR 2024)"
doi: "10.48550/arXiv.2309.00071"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2309.00071"
arxiv: "2309.00071"
tags:
  - paper
  - transformer
  - RoPE
  - long-context
  - context-extension
  - YaRN
status: read
---

> [!abstract] 摘要译文
> 旋转位置嵌入（Rotary Position Embedding, RoPE）能够有效编码 Transformer 语言模型中的位置信息，但这些模型通常无法泛化到训练序列长度之外。本文提出 YaRN（Yet another RoPE extensioN），一种计算高效的上下文窗口扩展方法，相比此前方案可使用约 10 倍更少的训练 token 和 2.5 倍更少的训练步数。使用 YaRN 后，LLaMA 系列模型能够有效利用并外推到远长于原始预训练上下文的序列，同时在上下文扩展上超过此前方法。作者还证明，YaRN 能够外推到比微调数据本身更长的上下文。

# 一句话定位

**面向已预训练 RoPE 大语言模型的低成本长上下文扩展，YaRN 按各频率维度在原训练窗口内完成的旋转圈数 $r(d)=L/\lambda_d$ 分段插值（保留高频局部关系、插值低频防 OOD）并叠加注意力温度缩放，仅用 64k 微调数据继续训练 200 步即让 Llama 2 7B/13B 在 128k 上实现约 99.4% 的 passkey 检索准确率且短上下文平均降幅仅约 0.49%，但阈值 $\alpha,\beta$ 与温度公式为 LLaMA 系经验拟合，且不降低全注意力的 $O(N^2)$ 计算成本。**

## 问题与动机

[[RoFormer - Enhanced Transformer with Rotary Position Embedding]] 给出了 RoPE 的核心形式：不同维度对应不同旋转频率，query/key 的点积最终依赖相对距离。然而，“公式可以计算任意位置”并不等于模型在训练范围之外仍能稳定工作。[[The Impact of Positional Encoding on Length Generalization in Transformers]] 甚至直接观察到 RoPE 在超出训练上下文后可能快速失效。

YaRN 的问题因此很明确：**已经有一个用 RoPE 预训练好的大语言模型（Large Language Model, LLM），怎样用尽量少的再训练成本把上下文窗口扩展数倍乃至数十倍？**

论文把方法演化总结为：RoPE → Position Interpolation / NTK-aware → NTK-by-parts → 再加 attention temperature scaling → YaRN。

![[assets/YaRN - Efficient Context Window Extension of Large Language Models/论文中图1.png]]

*论文中图1：YaRN 的方法谱系。核心不是替换 Transformer，而是重新设计 RoPE 各频率维度的缩放方式，并对 attention logits 做温度校正。*

## 背景：把 RoPE 写成“位置函数 + 频率函数”

设隐藏维度集合大小为 $|D|$，RoPE 把实数向量按两维一组看成复数。第 $d$ 个复维度的基础频率为

$$
\theta_d=b^{-2d/|D|},\qquad b=10000.
$$

位置 $m$ 的旋转可写成

$$
f_W(x_m,m,\theta)=e^{im\theta}Wx_m.
$$

YaRN 统一把各种上下文扩展方法写成

$$
f'_W(x_m,m,\theta)=f_W(x_m,g(m),h(\theta)),
$$

其中：

- $g(m)$ 改位置索引；
- $h(\theta)$ 改各 RoPE 频率。

若原始最大上下文为 $L$，目标上下文为 $L'>L$，定义扩展倍率

$$
s=\frac{L'}{L}.
$$

第 $d$ 个 RoPE 维度的波长（完成一次 $2\pi$ 旋转需要的 token 数）为

$$
\lambda_d=\frac{2\pi}{\theta_d}=2\pi b^{2d/|D|}.
$$

**通俗解释：** 上述公式将所有 RoPE 扩展方案统一为“位置映射 $g(m)$ + 频率映射 $h(\theta)$”的框架：$|D|$ 为头维度，$b=10000$ 为 RoPE 基数，$s=L'/L$ 为上下文扩展倍率，$\lambda_d$ 表示第 $d$ 个复维度转满一圈所需的 token 数（高频维度 $\lambda_d$ 短，低频维度 $\lambda_d$ 长）。该视角揭示了不同频率在有限训练窗口中承担的几何角色差异。

这套“频率/波长视角”是整篇论文的核心。

## 方法

### 1. Position Interpolation（PI，位置插值）

标准 PI 的直觉是：如果模型只见过 $[0,L]$，那么测试长度变成 $L'=sL$ 时，不直接把位置推到 $L'$，而是把新位置压回训练范围：

$$
m\mapsto \frac{m}{s}=m\frac{L}{L'}.
$$

**通俗解释：** 将超出训练上限 $L$ 的位置索引 $m$ 线性压缩 $s$ 倍以落回 $[0,L]$ 内，避免直接外推到未见相位，但同时压缩了高频局部维度，损害近邻分辨率。

等价于把所有 RoPE 频率统一除以 $s$。

> [!warning] 论文内部的公式不一致
> 本文正文 2.3 的 Eq. 9 写成 $g(m)=s\cdot m$，但附录 A.1 的 Eq. 16 明确写成 $mL/L'=m/s$。外部原始 PI 论文也明确采用“down-scale position indices”，即 $m/s$。因此正文 Eq. 9 应视为排版/笔误；这里按附录和原始 PI 定义解释，而不是静默沿用正文错误。

PI 的问题是 **所有频率一刀切地一起降频**。随着 $s$ 增大，高频分量也被大幅压低，模型失去区分局部相对距离所需的高频信息。

### 2. NTK-aware：不要等比例缩放所有频率

论文借用 Neural Tangent Kernel（NTK，神经切线核）与 Fourier Features（傅里叶特征）的直觉：低维输入上的普通 MLP 往往具有 spectral bias（频谱偏置），高频函数学得慢；若位置编码把高频成分压掉，网络对局部变化会更难建模。

“NTK-aware”方法因此改变 RoPE 的基数 $b$，让：

- 最高频维度几乎不变；
- 最低频维度接近 PI 的缩放幅度；
- 中间频率逐渐过渡。

附录给出的基数变化为

$$
b'=b\cdot s^{|D|/(|D|-2)}.
$$

**通俗解释：** 通过按扩展倍率 $s$ 与头维度 $|D|$ 增大 RoPE 基数 $b$，使最低频维度的旋转速率恰好按约 $1/s$ 放慢而最高频维度保持几乎不变，缓解均匀插值抹平局部细节的问题，但仍会导致部分中间频率略微外推。

它通常比 PI 的零微调外推更好，但会让部分维度出现轻微 extrapolation（超出训练时的旋转范围），而且最优基数较依赖经验调参。

### 3. NTK-by-parts：按“一个维度在训练窗口里转了几圈”决定是否插值

作者进一步定义

$$
r(d)=\frac{L}{\lambda_d}
=\frac{L}{2\pi b^{2d/|D|}},
$$

它表示第 $d$ 个 RoPE 频率在原训练上下文 $L$ 内完成了多少次旋转。

直觉：

- **$r$ 很大（高频，转很多圈）**：训练时已经多次周期重复，只能可靠表达局部/相对关系；不要动它。
- **$r$ 很小（低频，连一圈都没转完）**：训练范围内不同绝对位置几乎唯一；扩展时最容易遇到未见状态，应强制插值。
- 中间频率平滑过渡。

定义 ramp：

$$
\gamma(r)=
\begin{cases}
0, & r<\alpha,\\
1, & r>\beta,\\
\dfrac{r-\alpha}{\beta-\alpha}, & \text{otherwise}.
\end{cases}
$$

然后频率变成

$$
h(\theta_d)
=\left(1-\gamma(r(d))\right)\frac{\theta_d}{s}
+\gamma(r(d))\theta_d.
$$

对 LLaMA 家族，论文经验推荐

$$
\alpha=1,\qquad \beta=32.
$$

**通俗解释：** $r(d)$ 度量第 $d$ 个频率维度在原上下文 $L$ 内旋转的圈数；斜坡函数 $\gamma(r)$ 在阈值 $\alpha$（少于 1 圈的低频）与 $\beta$（多于 32 圈的高频）之间从 0 平滑过渡到 1，使新频率 $h(\theta_d)$ 对低频完全做 PI 降频、对高频完全保持原样、中间频段线性插值。这精准保护了局部位置分辨力同时避免低频相位越界，但 $\alpha,\beta$ 为针对 LLaMA 的经验值。

因此：长波长/低频维度做完整 PI，短波长/高频维度完全保留，中间做线性混合。

### 4. YaRN = NTK-by-parts + attention temperature scaling

作者发现，扩展上下文后，即使频率处理正确，attention logits 的统计尺度也会改变。于是把注意力从

$$
\operatorname{softmax}\left(\frac{q_m^Tk_n}{\sqrt{|D|}}\right)
$$

改为

$$
\operatorname{softmax}\left(\frac{q_m^Tk_n}{t\sqrt{|D|}}\right).
$$

实现上不必改 attention kernel：只要把 RoPE 后的 query 和 key 都乘上 $\sqrt{1/t}$，点积自然获得 $1/t$ 的缩放。

对 LLaMA/Llama 2，作者拟合得到推荐式：

$$
\sqrt{\frac1t}=0.1\ln(s)+1.
$$

**通俗解释：** $t$ 为注意力温度系数，经验上按扩展倍率 $s$ 的对数调节 $\sqrt{1/t}$ 并直接乘到旋转后的 $q_m$ 与 $k_n$ 上（无需改动底层 Flash Attention kernel），用来补偿上下文变长后 softmax 注意力分布被稀释导致的熵增问题。

因此完整 YaRN 可以理解为：

> **频率轴上做分段插值，注意力分数上再做一个与扩展倍率相关的温度校正。**

由于 RoPE cos/sin 通常可预计算并缓存，这些变换在固定上下文设置下几乎不增加训练或推理的额外 FLOPs/显存开销。

### 5. Dynamic Scaling：推理时让 $s$ 随当前序列长度变化

固定目标上下文 $L'$ 时，可以始终使用常数 $s=L'/L$；但这样会让原本很短的序列也被过度压缩，而且一旦超过 $L'$ 又会突然失效。

Dynamic Scaling 改成每次 forward pass 使用

$$
s=\max\left(1,\frac{l'}{L}\right),
$$

**通俗解释：** $l'$ 为当前前向推理的实际序列长度。短于原窗口 $L$ 时保持 $s=1$ 无损兼容原模型，超过后动态按比例增大 $s$ 实现平滑退化；代价是在 KV cache 实现中必须缓存施加 RoPE 之前的原始 Key 并在 $s$ 变化时按当前倍率重算旋转。

其中 $l'$ 是当前实际序列长度。

这样：

- $l'\le L$ 时完全保留原模型；
- 超过 $L$ 后才逐步增加缩放；
- 超过预设扩展长度时表现更“平滑退化”。

> [!important] KV cache 实现细节
> KV cache（Key-Value Cache）若缓存的是已经应用 RoPE 的 key，那么每当动态 $s$ 改变，历史 token 的旋转也应该随之改变，旧缓存就不再一致。论文因此强调：Dynamic Scaling 下应缓存 **应用 RoPE 之前** 的 key/value，或确保历史 key 能按当前 $s$ 重算。

![[assets/YaRN - Efficient Context Window Extension of Large Language Models/论文中图8.png]]

*论文中图8：未做长上下文微调的 Llama 2 上，原始 RoPE 在约 4k 训练窗口后 PPL 爆炸；Dynamic-PI 与 Dynamic-YaRN 避免立即崩溃，Dynamic-YaRN 更优。*

## 实验设置

### 1. 64k/128k Llama 2 微调

目标模型：Llama 2 7B 和 13B，原始预训练上下文为 4k。

#### $s=16$：4k → 64k

- PG19 长文本数据集，切成 64k token 片段；
- AdamW，$\beta_1=0.9,\beta_2=0.95$；
- learning rate $2\times10^{-5}$；
- weight decay = 0；
- 20-step linear warm-up；
- global batch size = 64；
- Fully Sharded Data Parallelism（FSDP，全分片数据并行）；
- Flash Attention 2；
- 400 steps。

#### $s=32$：4k → 128k

受算力限制，作者从已经训练好的 $s=16$ checkpoint 出发，再训练 **200 steps**。关键点是：这一步仍然只用 **64k 上下文训练数据**，但测试时外推到 128k。

这正是论文强调的“train shorter, test longer”。

### 2. LLaMA 7B 消融

原始 LLaMA 7B 预训练上下文为 2k。作者把 PG19 切成 32k，使用 $s=16$，统一训练 400 steps，对比：

- PI；
- NTK-aware；
- NTK-by-parts；
- YaRN。

![[assets/YaRN - Efficient Context Window Extension of Large Language Models/论文中图2.png]]

*论文中图2：在同样 400-step 预算下，YaRN 与 NTK-by-parts 收敛最快，NTK-aware 最慢且最终 loss 较高。*

### 3. 长序列语言建模

数据集：GovReport 与 Proof-pile。主要指标是 sliding-window perplexity，窗口步长 $S=256$，从而让整篇长文档的 token 都计入困惑度。

对 Proof-pile：随机选 10 个至少 128k token 的样本，在 2k 到 128k 的不同截断长度上评估。

### 4. Passkey Retrieval

在大量无关文本中埋一个五位数字 passkey，要求模型取回它：

- LLaMA 7B 32k 消融：50 次随机位置实验，prompt 长度 2k–32k；
- 64k/128k Llama 2：10 次实验，长度 8k–128k。

这项任务测试的是“模型是否真的能访问远处 token”，而不是只看整体 PPL。

### 5. 短上下文能力保真

使用 Hugging Face Open LLM Leaderboard 的：

- 25-shot ARC-Challenge；
- 10-shot HellaSwag；
- 5-shot MMLU（Massive Multitask Language Understanding）；
- 0-shot TruthfulQA。

目的是确认扩展上下文没有显著破坏原始短上下文能力。

## 关键实验结果

![[assets/YaRN - Efficient Context Window Extension of Large Language Models/论文中图3.png]]

*论文中图3：同样微调 400 steps 到 32k，YaRN 在长序列 PPL 与 passkey retrieval 上整体优于 PI、NTK-aware、NTK-by-parts。*

1. **128k 可用**：Llama 2 7B/13B 的 $s=32$ 模型只用 64k 数据继续训练 200 steps，却能在 128k Proof-pile 上保持约 2.37/2.24 的 sliding-window PPL。
2. **passkey retrieval**：7B 和 13B 的 128k YaRN 模型在测试到 128k 的范围内平均准确率均约 99.4%。
3. **短上下文退化小**：扩到 64k/128k 后，ARC-c、HellaSwag、MMLU、TruthfulQA 与原始 Llama 2 大体接近；$s=16$ 到 $s=32$ 的平均分数下降约 0.49%。
4. **训练成本低**：Llama 2 7B 的 4k→64k YaRN 约 256 A100 GPU-hours；4k→128k 是 256+128 A100 GPU-hours。论文把它与需要更多训练步/数据的 PI 或其他 NTK 方案对比，强调更高的样本与步数效率。
5. **PPL 不是完整的有效上下文指标**：有些模型在超长上下文 PPL 已开始上升，但 passkey 仍可成功；作者据此强调至少要同时看生成质量与远程检索能力。

## 关键贡献

- 把 RoPE 扩展问题统一成位置映射 $g(m)$ 与频率映射 $h(\theta)$。
- 提出 NTK-by-parts：按每个 RoPE 频率在原训练窗口中的旋转次数，决定“保留、插值还是混合”。
- 在此基础上加入 attention temperature scaling，形成完整 YaRN。
- 提出 Dynamic Scaling，使无微调模型也能在推理时更平滑地越过原始上下文长度。
- 证明可以只用 64k 微调数据得到可工作到 128k 的模型，并保持较好的短上下文性能。

## 局限与启发

### 局限

- 最优 $\alpha,\beta$ 和温度公式是以 LLaMA/Llama 2 为主经验拟合，跨架构是否同样最优并没有理论保证。
- “NTK-aware”命名主要来自 Fourier feature / spectral-bias 的启发，并不是对完整大模型训练动力学的严格 NTK 推导。
- 长上下文实验重点是语言建模 PPL 和 passkey retrieval；复杂多跳推理、长文档结构理解等能力并未被充分覆盖。
- Dynamic Scaling 与 KV cache 的兼容需要额外工程处理。
- 扩展位置编码只解决“模型能否在更长索引范围稳定注意”的一部分问题；标准 attention 的 $O(N^2)$ 计算/显存成本仍然存在。

### 启发

- RoPE 的不同维度承担的功能并不对称：高频更像局部相对位置，低频更容易携带训练窗口内近似绝对位置。
- 长度扩展的关键不是简单“缩小所有位置”，而是 **保留局部几何、只改真正 OOD 的低频维度**。
- 有效上下文长度应至少同时用 PPL、retrieval 与下游任务来测量。

## 概念补充（外部核对）

### 1. Position Interpolation 的原始定义

Chen 等的 PI 论文明确采用 **linear down-scaling of position indices**，即把新位置压回原预训练窗口，而不是向外 extrapolate。这支持本文附录 Eq. 16 的 $m/s$，也进一步确认正文 Eq. 9 的 $s\cdot m$ 是不一致之处。

- 外部来源：https://arxiv.org/abs/2306.15595

### 2. NTK / Fourier Features 为什么与高频有关？

Tancik 等指出，普通 MLP 在低维输入上对高频信号存在明显 spectral bias；Fourier feature mapping 可以改变其有效 Neural Tangent Kernel 的频谱，使高频函数更容易学习。YaRN/NTK-aware 并不是直接复现该理论，而是借用同一设计直觉：**如果统一位置插值把 RoPE 的高频成分压掉，模型会丧失高分辨率局部位置信号。**

- 外部来源：https://arxiv.org/abs/2006.10739

## 关联文献脉络

1. **[[RoFormer - Enhanced Transformer with Rotary Position Embedding]]**：给出 RoPE 的旋转频率结构，是 YaRN 所有插值方法的数学起点。
2. **Chen et al. — Extending Context Window of Large Language Models via Positional Interpolation**：首次系统证明“把超长位置压回原训练范围 + 少量微调”可以显著扩展 RoPE LLM；YaRN 的 NTK-by-parts 可以看成“只对需要的频率做 PI”。
3. **Tancik et al. — Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains**：提供频谱偏置/高频学习困难的理论直觉，启发 NTK-aware 系列方法不要均匀抹掉 RoPE 高频。

与 [[The Impact of Positional Encoding on Length Generalization in Transformers]] 的关系尤其重要：后者说明原始 RoPE 的“相对位置形式”并不自动带来长度外推；YaRN 则是一个专门针对这个缺口的工程化修复方案。

- 所属专题：[[神经网络与物理场算子]]

## 一句话总结

**YaRN 不重新训练一个长上下文模型，而是把 RoPE 各频率按“该维度在原窗口里是否已经充分旋转”分段缩放，再校正 attention 温度，从而用很少的微调成本把已有 LLaMA 的上下文窗口扩到 64k/128k。**
