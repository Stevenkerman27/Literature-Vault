---
title: "PDE-Transformer: Efficient and Versatile Transformers for Physics Simulations"
authors:
  - Benjamin Holzschuh
  - Qiang Liu
  - Georg Kohl
  - Nils Thuerey
year: 2025
venue: "Proceedings of the 42nd International Conference on Machine Learning (ICML 2025), PMLR 267"
doi: "10.48550/arXiv.2505.24717"
doi_note: "PMLR正式条目未列出版商DOI；此处记录arXiv/DataCite DOI"
source: "未提供本地 PDF；原文 https://doi.org/10.48550/arXiv.2505.24717"
tags:
  - PDE
  - Transformer
  - Scientific-Machine-Learning
  - Surrogate-Model
  - Foundation-Model
  - Diffusion-Model
status: read
---

> [!abstract] 摘要（原文翻译）
> 本文提出 **PDE-Transformer**，一种面向规则网格物理模拟代理建模的改进型 Transformer 架构。作者将扩散 Transformer（Diffusion Transformer, **DiT**）中的近期架构改进，与大规模物理模拟的特定需求结合，得到一个更可扩展、更通用的物理科学 Transformer 骨干，可作为大规模物理基础模型的基础。该模型在包含 16 类不同偏微分方程（Partial Differential Equation, **PDE**）的大型数据集上优于多种先进视觉 Transformer。论文进一步提出将不同物理通道分别嵌入为时空 token，并通过通道维自注意力交互，以便在同时学习不同 PDE 时维持更一致的 token 信息密度。预训练模型在多个高难度下游任务中比从头训练取得更好结果，并优于其他面向物理模拟的基础模型架构。

# 一句话定位

**面向二维规则网格大规模 PDE 代理建模中全局注意力平方开销与跨物理通道泛化难题，PDE-Transformer 将 U 形多尺度移位窗口注意力、adaLN-Zero 条件调制与物理通道独立 token 化（Separate Channel + 通道轴向注意力）整合于统一骨干，在 3 项 The Well 下游跨边界/跨形状迁移任务上相比次优模型平均降低 nRMSE 约 42%（且 SC 预训练增益为 MC 的 2.7–4.4 倍），但目前仅限二维规则网格自回归预测，尚未支持非结构网格与三维场。**

## 问题与动机

传统 Transformer 直接处理高分辨率 PDE 场时有三个主要困难：

1. **全局自注意力计算量随 token 数平方增长。** 对 $H\times W$ 网格，若 token 数随分辨率增长，标准全局多头自注意力（Multi-Head Self-Attention, **MHSA**）很快成为瓶颈。
2. **物理场天然是多尺度的。** 湍流、反应扩散、边界层等现象往往同时包含大尺度结构与小尺度细节，而普通平坦 ViT/DiT 缺乏明确的层级归纳偏置。
3. **不同 PDE 的物理通道数和通道语义不同。** 例如某些任务只有涡量，另一些包含密度、压力和二维速度。简单把所有通道塞进同一个 token，会让 token 的信息压缩率随通道数变化，也会把语义完全不同的物理量过早混合。

论文的目标因此是：在**规则二维网格**上构建一个既能高效扩展到高分辨率，又能跨 PDE、跨分辨率、跨边界条件和跨物理通道迁移的统一 Transformer 骨干。

## 方法

### 1. 任务定义与输入输出

作者把一个时空系统记为 $S$，包含 $n$ 个物理量

$$
\mathbf{u}(\mathbf{x},t):\Omega_S\times[0,T]\rightarrow\mathbb{R}^n.
$$

离散后得到时间序列

$$
[\mathbf{u}_0^S,\mathbf{u}_{\Delta t}^S,\ldots,\mathbf{u}_T^S].
$$

对于自回归预测，模型用前 $T_p$ 个快照预测下一帧：

$$
\mathbf{u}_{\mathrm{in}}=
[\mathbf{u}_{t-T_p\Delta t}^S,\ldots,\mathbf{u}_{t-\Delta t}^S],
\qquad
\mathbf{u}_{\mathrm{out}}=[\mathbf{u}_t^S].
$$

**通俗解释：** $\Omega_S$ 是系统 $S$ 的空间域，$\mathbf{u}(\mathbf{x},t)$ 表示位置 $\mathbf{x}$ 与时刻 $t$ 处的 $n$ 个物理场分量；离散后按步长 $\Delta t$ 取历史 $T_p$ 帧作为输入 $\mathbf{u}_{\mathrm{in}}$、下一帧作为输出 $\mathbf{u}_{\mathrm{out}}$（本文默认 $T_p=1$）。该定义把 PDE 求解转化为条件时序场到场映射，仅覆盖规则网格上的离散快照推进。

本文实验统一使用 **$T_p=1$**，即只根据前一帧预测下一帧，然后滚动（rollout）生成后续轨迹。

额外条件信息记为 $\mathbf{c}$。实际实验中最主要的是 **PDE 类型标签**；Separate Channel 版本还给每个通道加入**物理通道类型标签**，如 density、vorticity 等。预训练数据中随机变化的黏度、域尺度等连续物理参数并未直接提供给模型，模型需要从观测场中自行推断。

### 2. Patching：把时空局部块变成 token

对于单物理通道数据，输入尺寸为 $T\times H\times W$。给定 patch size $p$，空间被分成

$$
\frac{H}{p}\times\frac{W}{p}
$$

个 patch，每个 patch 包含 $T\times p\times p$ 个标量，并通过线性层映射到 $d$ 维 token。

作者定义 token 的**扩展率**：

$$
E(p)=\frac{d}{p^2T}.
$$

**通俗解释：** $d$ 是单个 token 的嵌入维度，$p$ 是空间 patch 边长，$T$ 是输入时间步数，$p^2T$ 即单个时空块内的标量元素总数。扩展率 $E(p)$ 衡量 token 对局部物理信息的压缩/展开程度：$p$ 越小细节保留越好但计算成本平方级上升；论文默认取 $p=4$ 平衡精度与算力。

直觉上：

- $p$ 越小，token 越多，局部细节保留更充分，但注意力与 MLP 计算更贵；
- $p$ 越大，token 数更少，更省算力，但每个 token 压缩的信息更多，精度会下降。

本文默认选择 **$p=4$**。

### 3. U 形多尺度 token 架构

PDE-Transformer 不采用原始 DiT 的平坦层堆叠，而采用 **U-shaped / U 形多尺度架构**：

- 编码路径逐级降低 token 的空间分辨率；
- 中间层在更低分辨率上处理大尺度信息；
- 解码路径逐级恢复分辨率；
- 相同分辨率的 stage 之间加入 skip connection。

论文用 **PixelUnshuffle** 做 token 下采样，用 **PixelShuffle** 做上采样。它们本质上是张量重排：把空间分辨率与通道维互相转换，而不是像普通卷积那样通过核进行局部加权。

默认 7 个 Transformer stage 的 block 深度为：

```text
[2, 4, 4, 6, 4, 4, 2]
```

这种设计给模型显式加入多尺度归纳偏置，同时把大量计算转移到更低空间分辨率的 token 上。

### 4. Shifted Window MHSA：局部注意力替代全局注意力

全局自注意力对 token 数是平方复杂度。PDE-Transformer采用 Swin Transformer 的 **Shifted Window Multi-Head Self-Attention（移位窗口多头自注意力）**：

- 每个 block 只在局部 $w\times w$ token 窗口内做注意力；
- 相邻 block 把窗口平移 $w/2$ 个 token；
- 这样下一层的窗口会跨越上一层的窗口边界，从而逐层建立跨窗口信息传播。

本文默认 **window size $w=8$**。

与经典 ViT 不同，模型**不加绝对位置编码**；它使用基于 Swin V2 思路的**对数间隔相对位置**，并通过小型前馈网络把相对位置映射到注意力偏置。这一设计更符合平移不变的 PDE 场，也更容易跨分辨率泛化。

### 5. Mixed Channel 与 Separate Channel：论文最关键的物理通道设计

![[assets/PDE-Transformer - Efficient and Versatile Transformers for Physics Simulations/论文中图2.png]]

*论文中图2：PDE-Transformer 总体架构、Mixed Channel（MC）与 Separate Channel（SC）两种物理通道表示，以及 shifted-window attention 和 channel-wise attention。*

论文比较了两种多物理量表示方式。

#### 5.1 Mixed Channel（MC）

先规定最大物理通道数 $C_{\max}$，把输入 patch 写成

$$
T\times C_{\max}\times p\times p,
$$

不足的通道用 0 padding，再一次性映射成一个 $d$ 维 token。

问题是：随着 $C_{\max}$ 增大，同一个 $d$ 维 token 被迫压缩更多物理量，等效扩展率变为原来的约 $1/C_{\max}$。密度、速度、压力等语义不同的量也会在最开始就被混合。

#### 5.2 Separate Channel（SC）

SC 对每个物理通道**独立 patchify 和 embedding**。因此：

- 每个通道的 token 仍保持相近的信息密度；
- token 数随物理通道数线性增长；
- 不同通道不在空间 shifted-window attention 中直接混在一起；
- 每个 block 额外加入一次**沿 channel 轴的 axial MHSA（轴向多头自注意力）**，使同一时空位置的不同物理量能够交换信息；
- 每个通道还带有自己的 channel-type embedding。

这相当于把“**空间传播**”与“**物理变量之间的耦合**”拆成两种注意力：

```text
同一物理通道内：局部空间 shifted-window MHSA
不同物理通道间：channel-wise axial MHSA
```

预训练阶段 MC 与 SC 的纯预测精度接近，但 **SC 的迁移收益显著更高**，这是论文最有价值的实验发现之一。

### 6. 条件注入：adaLN-Zero

模型沿用 DiT 的 **Adaptive Layer Normalization Zero（自适应层归一化零初始化，adaLN-Zero）**。

所有条件 embedding 相加形成条件向量，再通过 MLP 回归每个 block 的调制参数，用于：

- 对 LayerNorm 输出逐 hidden channel 做 scale；
- 做 shift；
- 对注意力分支和 MLP 分支的残差输出再做一个可学习 scale/gate。

其作用可以理解为：**条件并不作为额外 token 参与注意力，而是直接改变每个 Transformer block 的归一化和残差强度。**

“Zero” 指调制网络被初始化为使残差分支在训练开始时近似关闭，因此 block 初始接近恒等映射，减小深层网络训练初期的不稳定。

本文使用的条件包括：

- PDE 类型；
- SC 版本中的物理通道类型；
- 作为扩散/Flow Matching 模型训练时的扩散时间 $t$。

标签以 10% 概率 dropout，因此同一模型可以兼容 conditional 与 unconditional 使用方式。

### 7. 边界条件处理

移位窗口需要对 token 网格进行 roll：

- 对周期边界，这种 roll 天然对应跨边界连接；
- 对非周期边界，则通过 attention mask 禁止跨越真实边界的 token 互相注意。

因此同一个架构可以处理 periodic 和 non-periodic 边界条件。

### 8. Q/K 的 RMSNorm 与训练稳定性

作者发现直接照搬 DiT 训练 PDE 数据会出现 loss spike。为此做了两类稳定化修改：

1. **对 attention 的 Query 和 Key 做 RMSNorm（Root Mean Square Layer Normalization）**，避免 Q/K 范数持续增大导致注意力分布失控；
2. 训练层面降低学习率，并采用动态的 **EMA（Exponential Moving Average，指数移动平均）gradient clipping**。

预训练主要设置：

| 项目 | 设置 |
|---|---|
| optimizer | AdamW |
| effective batch size | 256 |
| learning rate | $4\times10^{-5}$ |
| epochs | 100 |
| mixed precision | bf16 |
| weight decay | $10^{-15}$ |
| 模型权重 EMA | decay = 0.999 |
| gradient clipping | 基于梯度范数双 EMA 的动态阈值 |

附录给出的动态梯度裁剪参数为：$\beta_1=0.99$、$\beta_2=0.999$、阈值系数 $\alpha=2$、裁剪目标系数 $\kappa=1.1$。

### 9. 两种训练方式：监督回归与 Flow Matching

#### 9.1 监督训练

对于确定性 PDE 代理模型，直接用均方误差（Mean Squared Error, **MSE**）：

$$
\mathcal L_S=
\mathbb E\left[
\left\|M_\Theta(\mathbf u_{\mathrm{in}},\mathbf c)-\mathbf u_{\mathrm{out}}\right\|_2^2
\right].
$$

**通俗解释：** $M_\Theta$ 是参数为 $\Theta$ 的 PDE-Transformer 网络，$\mathbf u_{\mathrm{in}}$ 与 $\mathbf c$ 分别是输入物理场与条件标签（PDE/通道类型），$\mathbf u_{\mathrm{out}}$ 是真实下一帧。该式直接以均方误差回归确定性单步预测，推理只需一次前向，但在多解或强不确定性后验场景下容易产生平均化模糊。

优点是一次前向即可得到预测，推理快。

#### 9.2 Flow Matching 训练

对于后验具有多解或不确定性的任务，模型也可以作为生成式模型训练。作者采用 **Flow Matching（流匹配）**。

从噪声

$$
\mathbf x_0\sim\mathcal N(0,I)
$$

到真实输出 $\mathbf x_1=\mathbf u_{\mathrm{out}}$ 构造概率路径：

$$
\mathbf x_t
=t\mathbf u_{\mathrm{out}}
+\left[1-(1-\sigma_{\min})t\right]\epsilon,
\quad
\epsilon\sim\mathcal N(0,I),
$$

其中 $\sigma_{\min}=10^{-4}$。

把 $\mathbf x_t$ 拼接到输入中：

$$
\mathbf u^t_{\mathrm{in}}=[\mathbf u_{\mathrm{in}},\mathbf x_t],
\qquad
\mathbf c^t=[\mathbf c,t].
$$

训练网络拟合对应的速度场：

$$
\mathcal L_{FM}
=
\mathbb E\left[
\left\|
M_\Theta(\mathbf u^t_{\mathrm{in}},\mathbf c^t)
-\mathbf u_{\mathrm{out}}+(1-\sigma_{\min})\epsilon
\right\|_2^2
\right].
$$

采样时从高斯噪声开始，求解

$$
\frac{d\mathbf x_t}{dt}=M_\Theta(\mathbf u^t_{\mathrm{in}},\mathbf c^t)
$$

直到 $t=1$。本文使用 explicit Euler（显式欧拉）积分。

**通俗解释：** 上述四式构成条件 Flow Matching 训练与采样流程：$\mathbf x_t$ 在 $t\in[0,1]$ 上将高斯噪声 $\epsilon$ 线性插值到目标物理场 $\mathbf u_{\mathrm{out}}$（$\sigma_{\min}$ 留出极小终值平滑方差），网络 $M_\Theta$ 以拼入 $\mathbf x_t$ 与时间 $t$ 的输入直接回归该路径的恒定速度方向 $\mathbf u_{\mathrm{out}}-(1-\sigma_{\min})\epsilon$。采样时沿学到的速度场积分 ODE 从噪声搬运出样本，可表达后验分布，但单样本确定性指标与推理速度不如一步 MSE 回归。

![[assets/PDE-Transformer - Efficient and Versatile Transformers for Physics Simulations/论文中图4.png]]

*论文中图4：上图比较监督训练和 Flow Matching；下图比较 MC 与 SC。监督模型在单样本 nRMSE 指标下更优，而 SC 与 MC 在预训练预测误差上接近。*

对于本文的确定性测试集，用单个生成样本计算 nRMSE 时，监督训练明显优于 Flow Matching；Flow Matching 的意义主要在于能够表达**完整后验分布**。附录显示采样积分步数超过约 20 步后误差趋于稳定，但增加步数仍有持续收益。

## 外部概念补充（非本文原文）

> [!info] 为什么这些模块这样设计？
> 以下解释来自论文引用的原始方法和官方文档，用于补足本文默认读者已经知道的概念。

### Shifted Window Attention

Swin Transformer 的关键点是把标准全局 self-attention 改成固定大小窗口内的 self-attention。固定窗口大小时，注意力计算对图像面积近似线性增长；但单纯固定窗口会割裂窗口间通信，因此相邻 block 把窗口平移半个窗口，从而建立跨窗口连接。

PDE-Transformer 直接利用了这一机制解决高分辨率 PDE token 的平方复杂度问题。

### Axial Attention

Axial Attention（轴向注意力）不是把一个多维张量完全 flatten 后一次性做全局注意力，而是一次只沿一个轴做 attention。例如二维网格可以先沿行，再沿列；PDE-Transformer 的 SC 版本则把它应用在**物理通道轴**上。这样不同物理变量可以相互耦合，但不会让空间窗口注意力的计算量再乘上通道数的平方。

### PixelShuffle / PixelUnshuffle

PixelShuffle 和 PixelUnshuffle 是可逆的张量重排。以 downscale factor $r$ 为例，PixelUnshuffle 把

$$
(C,Hr,Wr)\rightarrow(Cr^2,H,W).
$$

**通俗解释：** $C$ 为通道数，$H, W$ 为目标空间尺寸，$r$ 为降尺度因子。该重排把每个 $r\times r$ 空间邻域无参数地折叠进通道维，实现可逆下采样（PixelShuffle 则逆向恢复空间分辨率），避免传统卷积下采样引入额外参数与平滑损失，仅适用于规则网格张量。

也就是把空间上的 $r\times r$ 邻域搬到 channel 维中。PixelShuffle 做相反操作。PDE-Transformer 用它们在 U 形结构中改变 token 网格尺度，避免在每次上下采样时引入较重的卷积模块。

### adaLN-Zero

DiT 中的 adaLN-Zero 把 diffusion timestep / class condition 先映射成 LayerNorm 的 scale、shift 和残差 gate。最后一层调制线性层用零初始化，使 gate 初始为 0，因此每个 residual block 一开始接近恒等映射。PDE-Transformer沿用这一思想，把 PDE 类型、channel 类型和 flow time 作为条件。

### Flow Matching

Flow Matching 的本质是：不通过逐步模拟扩散前向过程来训练，而是直接回归一条预先定义的概率路径上的**速度场**。训练完成后，通过常微分方程（Ordinary Differential Equation, **ODE**）积分，把简单噪声分布连续搬运到数据分布。因此它既能作为生成模型表达后验，又能使用标准 ODE 求解器采样。

### RMSNorm 用在 Q/K 上是什么意思？

RMSNorm 本身只按向量的均方根做 rescale，不做去均值。PDE-Transformer 不是用它替代所有 LayerNorm，而是额外用它规范 attention 的 Q/K 尺度。这样可以避免 Q/K 范数增大后 $QK^\top$ logits 过大，导致 softmax 过早极端化，从而提高训练稳定性。

## 实验设置

### 1. 预训练数据集：16 类 PDE

所有预训练数据最初以 **$2048\times2048$** 分辨率由谱方法生成，再下采样到 **$256\times256$**。每条训练轨迹包含 30 个时间步，物理通道数为 1 或 2。

| 类别 | 数据集 | 主要变化因素 / 物理特征 |
|---|---|---|
| 线性 | Diffusion | 各向异性黏性/扩散系数 |
| 反应扩散 | Fisher-KPP | diffusivity、reactivity |
| 反应扩散 | Swift-Hohenberg | reactivity、critical number |
| 反应扩散 | Gray-Scott × 8 | 8 组稳态/非稳态 feed-rate 与 kill-rate 配置 |
| 非线性 | Burgers | 黏性；二维速度场 |
| 非线性 | Korteweg-de-Vries | 域尺度、黏性/色散行为 |
| 非线性 | Kuramoto-Sivashinsky | 域尺度；混沌动力学 |
| Navier-Stokes | Decaying Turbulence | 黏性；衰减涡量场 |
| Navier-Stokes | Kolmogorov Flow | 黏性；外力维持的时空混沌 |

大多数数据集包含 600 条轨迹；8 个 Gray-Scott 子集各 100 条轨迹。部分混沌数据集另外建立更长的 rollout 测试集。

### 2. 模型规模

S/B/L 三个版本保持整体拓扑不变，只增加 token embedding dimension $d$：

| 配置 | $d$ | 1-step nRMSE | 100 epoch 训练时间（4×H100） | 推理 GFLOPs |
|---|---:|---:|---:|---:|
| S | 96 | 0.045 | 7h 42m | 19.62 |
| B | 192 | 0.038 | 10h 40m | 76.55 |
| L | 384 | 0.035 | 20h 08m | 302.34 |

共同架构超参数：

| 参数 | 值 |
|---|---:|
| window size | 8 |
| stage depth | [2, 4, 4, 6, 4, 4, 2] |
| num heads | 16 |
| MLP ratio | 4.0 |
| class dropout | 0.1 |
| QKV bias | True |
| activation | GELU |

### 3. 评价指标

论文用 normalized Root Mean Squared Error（归一化均方根误差，**nRMSE**）：

$$
\mathrm{nRMSE}
=
\frac1M\sum_{i=1}^M
\sqrt{
\frac{\mathrm{MSE}(\hat{\mathbf u}_{\mathrm{out}},\mathbf u_{\mathrm{out}})}
{\mathrm{MSE}(0,\mathbf u_{\mathrm{out}})}
}.
$$

**通俗解释：** $M$ 是测试样本数，$\hat{\mathbf u}_{\mathrm{out}}$ 与 $\mathbf u_{\mathrm{out}}$ 分别为预测场与真实场，分母 $\mathrm{MSE}(0,\mathbf u_{\mathrm{out}})$ 是真实场的均方能量。该指标对不同量纲、不同幅值的 PDE 场进行无量纲相对误差归一化，便于跨任务横向平均，但在场值接近零的样本上会放大误差敏感性。

既报告单步误差，也报告自回归 rollout 后的误差，以衡量误差累积和长期稳定性。

### 4. 预训练主对比

对比模型包括：DiT-S、U-DiT-S、scOT-S、FactFormer、UNet 和 PDE-S。

| 模型 | nRMSE$_1$ | nRMSE$_{10}$ | 100 epoch 时间 | 参数量（该表对应默认 MC 设定） |
|---|---:|---:|---:|---:|
| DiT-S | 0.066 | 0.78 | 13h 04m | 39.8M |
| UDiT-S | **0.042** | 0.39 | 18h 30m | 58.9M |
| scOT-S | 0.051 | 0.59 | 21h 11m | 39.8M |
| FactFormer | 0.069 | 0.65 | 12h 25m | 3.8M |
| UNet | 0.075 | 0.68 | 48h 00m | 35.7M |
| PDE-S | 0.044 | **0.36** | **7h 42m** | 33.2M |

关键信息：

- UDiT-S 的单步误差略低于 PDE-S；
- PDE-S 的 10-step rollout 最好；
- PDE-S 同时是这些大模型里训练最快的；
- 原始 DiT 在 PDE 数据上出现反复 loss spike，进一步说明针对 PDE 的稳定化和局部注意力并非纯工程细节。

### 5. Patch size 与 window size 消融

![[assets/PDE-Transformer - Efficient and Versatile Transformers for Physics Simulations/论文中图5.png]]

*论文中图5：window size 与 patch size 对 nRMSE、训练损失和 GFLOPs 的影响。*

消融结论非常明确：

- 固定 $p=4$ 增大 $w$：训练 loss 会下降，但测试 nRMSE 几乎不改善，且算力明显增加，作者将其解释为更大窗口带来过拟合；
- 保持物理感受野 $p\cdot w=32$ 不变：减小 patch size 会提高精度，但计算成本急剧上升；
- 最终的 accuracy-compute sweet spot 为 **$p=4,w=8$**。

这说明高分辨率 PDE 并不一定需要每层全局 attention；局部窗口 + 多尺度路径已经能有效传递长程信息。

## 下游迁移实验

下游任务来自 The Well 数据集，均比预训练 PDE 更复杂，并故意测试预训练分布之外的条件。

| 任务 | 分辨率 | 边界条件 | 使用字段 |
|---|---:|---|---|
| Active Matter | $256\times256$ | periodic | concentration, velocity x/y |
| Rayleigh-Bénard Convection（RBC） | $512\times128$ | x periodic, y wall | buoyancy, pressure, velocity x/y |
| Shear Flow | $512\times256$ | periodic | density, pressure, velocity x/y |

每个任务从 The Well 已有 split 中随机取：

- 42 条训练轨迹；
- 8 条验证轨迹；
- 10 条测试轨迹；
- 每条轨迹随机截取到 30 帧。

下游训练使用 2000 epochs、effective batch size 256、AdamW；Active Matter 与 RBC 学习率 $10^{-4}$，Shear Flow 为 $4\times10^{-5}$。

对比包括 FNO（Fourier Neural Operator，傅里叶神经算子）、scOT、Galerkin Transformer、OFormer，以及 PDE-S 从头训练 / 预训练后微调。scOT 和 Galerkin Transformer 受实现限制只能处理方形域，因此不能用于 RBC 和 Shear Flow。

![[assets/PDE-Transformer - Efficient and Versatile Transformers for Physics Simulations/论文中图6.png]]

*论文中图6：三个下游任务的平均 rollout nRMSE；斜线柱为预训练 PDE-S。*

### 下游数值结果

| 模型 | Active Matter | RBC | Shear Flow |
|---|---:|---:|---:|
| FNO | 0.509 | 0.269 | 0.274 |
| OFormer | 0.752 | 0.520 | 0.780 |
| scOT-S | 0.546 | - | - |
| Galerkin | 0.638 | - | - |
| PDE-S scratch | 0.494 | 0.155 | 0.199 |
| PDE-S pretrained | **0.455** | **0.104** | **0.125** |

论文报告：预训练 PDE-S 相比每个任务中的第二优模型，三项任务平均 nRMSE 改善约 **42%**。

尤其值得注意的是：预训练只见过**周期、方形、较理想化的谱方法数据**，但仍能迁移到：

- 非周期边界（RBC）；
- 非方形域（RBC、Shear Flow）；
- 新的物理变量组合；
- 更复杂的动力学。

### SC 为什么对预训练特别重要？

| 任务 | 表示 | scratch | pretrained | 预训练改善 |
|---|---|---:|---:|---:|
| Active Matter | SC | 0.494 | 0.455 | 7.89% |
| Active Matter | MC | 0.493 | 0.479 | 2.84% |
| RBC | SC | 0.155 | 0.104 | 32.90% |
| RBC | MC | 0.147 | 0.130 | 11.56% |
| Shear Flow | SC | 0.199 | 0.125 | 37.19% |
| Shear Flow | MC | 0.178 | 0.163 | 8.43% |

从头训练时 MC 与 SC 相近，但使用预训练权重后，SC 的改善幅度是 MC 的 **约 2.7–4.4 倍**。

这说明 SC 的价值不是“同分布拟合更准”，而是**让各物理变量形成更可迁移、更少耦合到特定 PDE 输入格式的表征**。

### 与 Poseidon / scOT-B 的预训练比较

作者还用规模相近的 PDE-B 与 Poseidon 的预训练 scOT-B 比较。两者在 rollout 开始几帧接近，但 scOT-B 误差快速累积，而 PDE-B 长时间保持较低误差。论文报告在该比较中，PDE-B 的累计 nRMSE 相比 Poseidon scOT-B 降低约 **75%**。

## LoRA 附加实验

附录还初步测试了 **Low-Rank Adaptation（低秩适配，LoRA）**：

- 在 PDE-B 上使用 rank $r=96$；
- $\alpha=r$；
- 对线性层和卷积层加入 LoRA，bias 等其余参数保持完整；
- 最终可训练参数约 42.06M，与 S 级模型规模相近。

结果：Active Matter 上 LoRA-B 能获得明显预训练收益；RBC 上则只接近同规模 scratch 模型，仍不及完整预训练模型。论文因此没有把 LoRA 作为主结论，而是把它视作尚需进一步研究的参数高效微调方向。

## 关键贡献

1. **把现代 DiT 改造成适合高分辨率 PDE 的高效骨干。** 通过 U 形 token 多尺度、shifted-window attention、相对位置编码等手段，显著改善精度-算力权衡。
2. **提出 Separate Channel 物理通道 token 化。** 不同物理量独立 token 化，只通过 channel-wise axial attention 耦合，避免固定通道数和过度压缩。
3. **验证了“通道解耦”对基础模型迁移比对同分布误差更重要。** SC 与 MC 在预训练误差上接近，但 SC 在下游迁移中明显更有效。
4. **统一支持监督代理模型和概率生成模型。** 同一骨干既可用 MSE 做一步确定性预测，也可用 Flow Matching 学后验分布。
5. **实验证明预训练能跨边界条件、域形状、分辨率和物理变量迁移。** 这是其作为 PDE foundation model backbone 的核心论据。

## 局限

论文明确承认：

- 当前只支持 **二维规则网格**；
- 主要实验集中在**自回归时间预测**；
- 尚未系统研究 noisy / partially observed data；
- data assimilation、inverse problem 等任务仍是未来工作；
- 3D 模拟尚未实现。

对于非结构网格，作者提出两条可能路线：

1. 在前后端加入 Graph Neural Operator（图神经算子，GNO）编码/解码，把不规则几何映射到规则 latent grid；
2. 把 attention window 改成图上的局部邻域，同时用 graph pooling / upsampling 替代 PixelShuffle 体系。

因此，PDE-Transformer 当前的优势来自对规则网格的强结构假设；它不是直接面向任意点云/网格几何的通用神经算子。

## 启发

### 1. “可迁移表征”与“单任务最小误差”不是同一目标

SC 在预训练阶段并没有显著降低误差，但在下游迁移上明显更强。这说明设计物理基础模型时，不能只看预训练 benchmark；**变量语义是否被保持、输入格式是否被解耦**可能更决定迁移能力。

### 2. 高分辨率物理场不一定需要全局 self-attention

论文的 patch/window 消融说明：更大的窗口能继续降低训练误差，却没有带来测试收益。配合 U 形多尺度路径，小窗口本身已经足够。这为高分辨率物理 Transformer 提供了很实用的计算设计原则。

### 3. 多物理量最好显式保留“物理变量轴”

把所有 channel 当普通图像通道混进同一个 patch token 很方便，但会让 token 信息密度和变量语义都依赖任务。SC 的做法等于把“空间位置轴”和“物理变量轴”都保留到 Transformer 内部，再分别做注意力，是一种更适合跨 PDE 学习的归纳偏置。

### 4. 基础模型能力来自“架构 + 预训练数据 + 微调方式”的组合

论文并没有只靠更大模型取胜：

- S/B/L 放大有收益；
- 但 SC 比 MC 更能保留预训练知识；
- 更大窗口不一定更好；
- LoRA 也并不总能复现完整微调的收益。

因此 foundation model 的迁移能力不能简单等价为参数量。

## 关联：三篇最关键的前序工作

### 1. DiT：Scalable Diffusion Models with Transformers

**脉络：** DiT 把 Vision Transformer 直接用作扩散模型的去噪骨干，并系统比较条件注入方式，最终采用 adaLN-Zero。PDE-Transformer 的 block 调制机制、监督/扩散双用途设计，都直接沿用了这条路线。

**PDE-Transformer 的推进：** 不再在 VAE latent image 上工作，而是在原始物理场上工作，并针对 PDE 加入多尺度 token、局部窗口、边界条件和多物理通道机制。

### 2. Swin Transformer：Hierarchical Vision Transformer using Shifted Windows

**脉络：** Swin 用层级表示 + shifted window attention，把视觉 Transformer 的注意力复杂度从全局平方增长改造成固定窗口下随图像面积近似线性增长，同时通过窗口平移实现跨窗口通信。

**PDE-Transformer 的推进：** 将其局部窗口思想移植到 PDE 时空 token，并结合 U 形下采样/上采样，使物理场能够在不同尺度之间传播信息；同时改用适合跨分辨率的相对位置机制。

### 3. Poseidon / scOT：Efficient Foundation Models for PDEs

**脉络：** Poseidon 使用多尺度 operator transformer（scOT）做 PDE 基础模型预训练，强调少量预训练 PDE 对大量下游 PDE 的迁移能力。

**PDE-Transformer 的推进：** 同样追求 PDE foundation model，但更直接从 DiT/Swin 的高效视觉 Transformer 路线出发，并把 Separate Channel 表示作为跨不同物理字段迁移的关键设计。论文的下游实验也把预训练 PDE-B 与 Poseidon/scOT-B 做了直接比较。

## 方法流程速记

```text
前一时刻物理场 u(t-Δt)
        │
        ├─ MC：所有物理通道一起 patchify
        │
        └─ SC：每个物理通道独立 patchify + channel type embedding
                         │
                         ▼
                   d维时空 token
                         │
             ┌───────────┴───────────┐
             │  Shifted-window MHSA  │  ← 同通道的局部空间交互
             │  + adaLN-Zero         │
             │  + MLP                │
             │  + channel MHSA (SC)  │  ← 不同物理通道交互
             └───────────┬───────────┘
                         │
             PixelUnshuffle 下采样
                         │
                 多尺度 U 形 bottleneck
                         │
              PixelShuffle 上采样
                         │
                   skip connection
                         │
                         ▼
                 Projection → u(t)
                         │
                         └─ autoregressive rollout
```

## 外部资料来源

以下仅用于解释本文默认未展开的关键概念：

- DiT / adaLN-Zero: Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023. https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf
- Swin / shifted-window attention: Liu et al., *Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows*, ICCV 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html
- Axial Attention: Ho et al., *Axial Attention in Multidimensional Transformers*. https://arxiv.org/abs/1912.12180
- Flow Matching: Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023. https://openreview.net/forum?id=PqvMRDCJT9t
- PixelUnshuffle / PixelShuffle tensor rearrangement: PyTorch documentation. https://docs.pytorch.org/docs/main/generated/torch.nn.modules.pixelshuffle.PixelUnshuffle.html
- RMSNorm: Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. https://mlanthology.org/neurips/2019/zhang2019neurips-root/
- Poseidon: Herde et al., *Poseidon: Efficient Foundation Models for PDEs*, NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/84e1b1ec17bb11c57234e96433022a9a-Abstract-Conference.html
- 所属专题：[[神经网络与物理场算子]]
