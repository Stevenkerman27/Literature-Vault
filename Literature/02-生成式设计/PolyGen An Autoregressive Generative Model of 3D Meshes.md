---
title: "PolyGen: An Autoregressive Generative Model of 3D Meshes"
authors:
  - Charlie Nash
  - Yaroslav Ganin
  - S. M. Ali Eslami
  - Peter Battaglia
year: 2020
venue: "Proceedings of the 37th International Conference on Machine Learning (ICML 2020), PMLR 119"
doi: null
arxiv: "2002.10880"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2002.10880"
tags:
  - 3D-generation
  - autoregressive-model
  - transformer
  - mesh
  - pointer-network
status: read
---

> [!abstract] 摘要
> 多边形网格是高效的三维几何表示，在计算机图形学、机器人和游戏开发中十分重要。此前的学习式三维生成方法往往避开直接建模网格，而改用体素、点云、隐式函数或参数化表面，因为网格包含无序顶点与离散拓扑，较难直接套用神经网络。本文提出 **PolyGen**：把网格直接拆成“顶点序列”和“面序列”，用基于 Transformer 的自回归模型依次生成。模型既能无条件生成，也能以类别、图像或体素作为条件；由于生成过程显式建模概率分布，因此可在输入存在歧义时产生多种合理网格。实验表明，PolyGen 能生成可直接用于图形应用的高质量网格，并为直接网格概率建模建立对数似然基准；在图像/体素条件重建上，即便并未直接以重建误差训练，也能达到有竞争力的结果。

# 一句话定位

**面向直接生成变长、离散拓扑三维多边形网格的难题，PolyGen 按规范排序将网格分解为顶点生成与基于 Pointer Network 的面生成两个自回归 Transformer 模型（$p(V,F)=p(F\mid V)p(V)$），在 ShapeNet Core V2 上取得约 4.26 bits/vertex 的无条件建模似然并在多次采样下超越 AtlasNet 的 Chamfer 距离，但受限于 8-bit 量化精度、$O(N^2)$ 自回归长度以及不超过 800 顶点 / 2800 面索引的网格规模边界。**

## 1. 问题与动机

PolyGen 试图解决一个当时较少被直接处理的问题：**不要先生成体素、点云或隐式场再后处理成网格，而是直接学习人类建模软件中的网格表示本身。**

直接建模网格有三个主要难点：

- **顶点本身没有天然顺序**，同一几何可以被任意重排；
- **面是离散拓扑结构**，每个面的顶点数还可以变化；
- 顶点数量和面数量都是**变长**的，因此输出空间不是固定维度。

作者的核心思想是先人为建立一个确定的序列化规则，把网格转写成自回归模型可以处理的序列，然后利用 Transformer 的长程依赖建模能力学习这些序列。

其概率分解为：

$$
p(M)=p(V,F)=p(F\mid V)p(V),
$$

**通俗解释：** $M$ 表示完整三维多边形网格，$V$ 为顶点集合，$F$ 为面连接拓扑。该式利用概率链式法则把联合生成拆为“先生成顶点几何 $p(V)$，再在给定顶点条件下生成面拓扑 $p(F\mid V)$”两步，降低直接联合建模离散几何与拓扑的难度，但要求顶点必须先被确定后才能生成面。

其中 $V$ 是顶点，$F$ 是面。生成时先采样顶点，再在顶点条件下采样面。

**论文中图 2：PolyGen 的两阶段生成流程。**

![[assets/PolyGen - An Autoregressive Generative Model of 3D Meshes/figure_2.png]]

## 2. 方法

### 2.1 网格表示：使用 n-gon 而不是强制三角网格

论文优先建模 **n-gon mesh（可变边数多边形网格）**，即一个面可以有不同数量的顶点。这样做有两个原因：

1. 大片平面可以用一个多边形表示，序列更短；
2. 同一个大平面存在多种三角剖分方式，若直接学习三角网格，会把“任意三角化差异”也当作需要学习的数据变化。

缺点是当 $n>3$ 且顶点不共面时，n-gon 并不唯一确定曲面；实际渲染仍需三角化。作者观察到生成的 n-gon 大多接近平面，因此该问题在实验中较轻。

### 2.2 顶点模型：把连续三维坐标变成离散自回归序列

#### 2.2.1 规范排序与序列化

为了消除顶点排列的任意性，作者按以下优先级排序：

1. $z$ 坐标从小到大；
2. $z$ 相同时按 $y$；
3. $z,y$ 都相同时按 $x$。

每个顶点写成 $(z_i,y_i,x_i)$，随后把所有坐标展平：

$$
V^{seq}=(z_1,y_1,x_1,z_2,y_2,x_2,\ldots,s),
$$

$s$ 是停止 token（stopping token），用于表示变长序列结束。

联合分布按自回归方式分解：

$$
p(V^{seq};\theta)=\prod_{n=1}^{N_V}p(v_n\mid v_{<n};\theta).
$$

**通俗解释：** $(z_i,y_i,x_i)$ 是按 $z\rightarrow y\rightarrow x$ 规范排序后的第 $i$ 个量化顶点坐标，$s$ 是序列结束符，$v_n$ 是展平序列中的第 $n$ 个坐标 token，$N_V$ 为总长度，$\theta$ 为顶点模型参数。两式将无序变长顶点集合转为标准因果自回归分类序列，使 Transformer 能逐坐标生成任意数量顶点；缺点是人为排序打破了三维几何的置换对称性。

#### 2.2.2 8-bit 坐标量化

每个坐标做 **8-bit uniform quantization（8 位均匀量化）**，因此每一步不是回归一个实数，而是在离散坐标桶以及停止 token 上输出分类分布。

这样做的好处是：

- 可直接使用 Categorical distribution（分类分布）和交叉熵/最大似然训练；
- 不需要预设高斯、Logistic 等连续分布的形状；
- 对强多峰、强对称的顶点位置分布更灵活。

代价是几何分辨率有限。作者明确指出，实际有损网格压缩通常使用 14 bit 或更高精度，因此 PolyGen 的 8 bit 更像是当时计算约束下的折中。

#### 2.2.3 输入嵌入

每个坐标 token 的表示由三类可学习 embedding 相加：

- **coordinate embedding**：当前 token 是 $x/y/z$ 中哪一维；
- **position embedding**：属于第几个顶点；
- **value embedding**：量化后的坐标值。

骨干是 masked Transformer decoder（带因果掩码的 Transformer 解码器），只能利用之前的坐标预测下一个坐标。

### 2.3 面模型：Transformer + Pointer Network

顶点已经生成后，需要预测“哪些顶点组成哪些面”。

作者首先规范面顺序：

- 一个面内部先循环置换，使最小顶点索引排在第一位；
- 面之间按最低顶点索引、第二低顶点索引等进行字典序排序；
- 不同面之间插入 **new-face token $n$**；整体结束时使用 **stop token $s$**。

因此面序列本质上是“顶点索引 + 分隔符”的自回归序列：

$$
p(F^{seq}\mid V;\theta)=\prod_{n=1}^{N_F}p(f_n\mid f_{<n},V;\theta).
$$

**通俗解释：** $F^{seq}$ 是包含顶点索引、新面分隔符与结束符的面序列，$f_n$ 是第 $n$ 个面 token，$N_F$ 为总长度。该式在给定全部生成顶点 $V$ 的条件下自回归预测面的离散连接关系，使面生成只需关注拓扑一致性。

真正困难之处是：网格有多少个顶点并不固定，所以输出类别数也是变化的。PolyGen 用 **Pointer Network（指针网络）** 解决：

1. 用 Transformer encoder 对全部顶点以及 $n,s$ 两个特殊 token 编码，得到上下文化向量 $e_k$；
2. face Transformer decoder 根据已经生成的面序列输出 pointer vector $p_n$；
3. 用点积作为对每个候选顶点的打分：

$$
P(f_n=k\mid f_{<n},V)=\mathrm{softmax}_k(p_n^T e_k).
$$

**通俗解释：** $e_k$ 是第 $k$ 个候选顶点（或特殊分隔符）的编码向量，$p_n$ 是解码器在第 $n$ 步输出的指针查询向量。点积后经 softmax 得到动态词表上的选择概率，使输出类别数随输入顶点数自适应变化；其计算成本随候选顶点数线性增长，且在解码时需依赖非法掩码避免重复引用顶点或破坏排序。

也就是说，最后的“分类器权重”不是固定参数矩阵，而是**当前输入顶点集合自身的 embedding**。

**论文中图 13：完整的面生成网络。**

![[assets/PolyGen - An Autoregressive Generative Model of 3D Meshes/figure_13.png]]

### 2.4 合法性约束：训练时不 mask，推理/评估时 mask

网格序列存在许多硬约束，例如：

- 停止 token 只能出现在一个完整 $(z,y,x)$ 顶点之后；
- $z$ 必须非递减；相同 $z$ 下 $y$ 非递减；相同 $z,y$ 下 $x$ 递增；
- 一个面内不能重复引用同一顶点；
- 新面的第一个顶点索引不能比前一个面更小；
- 每个顶点最终都应至少被一个面引用。

作者在**评估与采样时**把非法 logits 设为不可选，并把概率质量重新归一化到合法区域。一个有意思的实验结论是：**训练时也加合法性 mask 反而略微变差**，因此最终训练不使用 mask。

### 2.5 条件生成

PolyGen 支持三种上下文：类别、图像和体素。

- **类别条件**：学习类别 embedding，并在每个 Transformer block 的 self-attention 后投影并广播相加；
- **图像条件**：2D residual encoder 把 $256\times256\times3$ 图像下采样为 $16\times16\times E$ 的空间特征序列，decoder 用 cross-attention（交叉注意力）读取；
- **体素条件**：3D residual encoder 把 $28^3$ 体素编码为 $7\times7\times7\times E$ 特征序列，再做 cross-attention。

值得注意的是，**face model 额外使用条件 cross-attention 并没有改善结果**。论文解释为面拓扑已经主要由给定顶点确定，额外条件信息贡献很小，还可能加重过拟合。

## 3. 训练与实现细节

### 3.1 数据

- 数据集：ShapeNet Core V2；
- 划分：92.5% 训练、2.5% 验证、5% 测试；
- 为控制 Transformer 序列长度，过滤：
  - 顶点数 $>800$ 的网格；
  - 预处理后 face-index 数 $>2800$ 的网格。

### 3.2 数据增强

由于 ShapeNet 在过滤长网格后规模较小，作者观察到明显过拟合，因此为**每个原始网格创建 50 个增强版本**：

- 三轴独立缩放，比例从 $[0.75,1.25]$ 采样；
- 每个轴施加随机分段线性 warp；
- 改变 Blender planar decimation 的角度阈值，在 $[1^\circ,20^\circ]$ 内采样，从而生成不同 n-gon 拓扑。

所有增强在 8-bit 量化前完成。

### 3.3 网络与优化

基准设置：

- embedding 维度：256；
- Transformer 中全连接层：1024；
- vertex model：18 个 Transformer block；
- face model：12 个 Transformer block；
- vertex model 训练 $10^6$ 次参数更新；
- face model 训练 $5\times10^5$ 次参数更新；
- 4 张 V100，总 batch size 16；
- Adam；
- gradient clipping norm = 1.0；
- learning rate 最大 $3\times10^{-4}$，5000 step 线性 warmup 后 cosine annealing；
- dropout = 0.2。

Transformer 使用 Pre-LN 风格：LayerNorm 放在 attention / MLP 子层之前并通过残差连接返回。

### 3.4 采样

主要可视化结果采用 **nucleus sampling（核采样，top-$p$）**，$p=0.9$。作者发现它比直接从完整模型分布采样更少出现退化网格，同时能保留生成多样性。

## 4. 实验设置

论文主要从三类角度评估。

### 4.1 概率建模质量

指标：

- **bits per vertex**：按顶点归一化的负对数似然；越低越好；
- 下一步预测准确率：
  - vertex model 预测下一个量化坐标；
  - face model 预测下一个顶点索引或特殊 token。

比较了：

- uniform baseline；
- 仅在合法区域上的 uniform baseline；
- Draco 网格压缩率作为粗略参照；
- 不同 embedding、数据增强、cross-attention 和高效 vertex variant。

### 4.2 无条件样本分布

从模型采样 1055 个网格，并比较真实 ShapeNet 测试集的：

- 顶点数量；
- 面数量；
- 顶点 degree；
- 平均面面积；
- 平均边长。

目的是检查生成分布是否只“长得像”，还是连网格统计量也接近真实数据。

### 4.3 条件重建

图像/体素条件模型用 **symmetric Chamfer distance（对称 Chamfer 距离）** 衡量预测网格与目标网格的表面距离。每个网格均匀采样 2500 个表面点后计算距离。

对比 AtlasNet。AtlasNet 直接最小化 Chamfer distance，而 PolyGen 仍以自回归似然训练，因此该实验更像“生成模型是否自然获得重建能力”的测试。

## 5. 关键实验结果

### 5.1 无条件建模

最佳基准模型：

| 项目 | Vertex model | Face model |
|---|---:|---:|
| bits per vertex | 2.46 | 1.79 |
| next-step accuracy | 0.851 | 0.900 |

总负对数似然约 **4.26 bits/vertex**。

重要消融结论：

- 离散 coordinate embedding 优于连续 embedding：vertex bits/vertex 从 2.56 降至 2.46；
- **数据增强非常关键**：不增强时平均损失恶化约 1.64 bits/vertex；
- face model 加 cross-attention 略微变差；
- 推理时合法性 mask 有小幅正收益；训练时 mask 反而略差；
- 更高效的 vertex variants 可以提升约 1.5 倍训练速度，但会有轻微似然损失。

### 5.2 条件模型

总 bits/vertex：

| 条件 | Total bits/vertex |
|---|---:|
| 无条件 | 4.26 |
| 类别 | 4.24 |
| 图像 | 4.11 |
| 体素 | 4.01 |

信息越完整，vertex model 的似然越好：体素优于图像，图像优于类别。face model 则基本不受益，进一步支持“顶点已经决定大部分拓扑”的解释。

### 5.3 网格重建

单次采样时，PolyGen 的 Chamfer distance 劣于直接为该指标训练的 AtlasNet；但允许从条件分布采样约 10 次并取最佳样本后，PolyGen 略优于 AtlasNet。这个结果强调了：**概率生成模型的优势不是保证一次输出均值最优，而是能够表示多解，并通过多次采样覆盖合理解。**

## 6. 关键贡献

1. **把完整多边形网格直接转化成可训练的自回归序列问题**，而不是依赖后处理把其他三维表示转成 mesh。
2. 把网格生成明确拆成 $p(V)$ 与 $p(F\mid V)$，分别处理几何和拓扑。
3. 用 Pointer Network 解决 face 输出词表随顶点数变化的问题。
4. 给出了类别、图像、体素三种条件注入方式，并量化了上下文信息对顶点/面建模的不同作用。
5. 展示了生成模型直接产出紧凑 n-gon 网格的可行性。

## 7. 局限与启发

### 7.1 局限

- 8-bit 量化限制几何精度，论文自己也指出这低于常见网格压缩精度；
- 标准 Transformer attention 对序列长度为 $O(N^2)$，网格分辨率一高就很昂贵，因此论文必须过滤大网格；
- 生成速度是逐 token 的，自回归推理会随网格规模显著变慢；
- 人工规定 $z\rightarrow y\rightarrow x$ 排序只是消除置换的一种办法，并不是三维几何本身的自然对称表示；
- 直接序列建模容易出现提前停止、断裂组件等 failure case；
- 实验集中于 ShapeNet 中较规则的物体，不代表能直接扩展到工程级高分辨率曲面网格。

### 7.2 启发

- **低维参数或几何对象只要能确定一个稳定的 canonical order（规范顺序），就可以用序列模型处理变长结构。**
- 拆分“连续几何”和“离散连接关系”是非常有效的设计；当下游只需要几何而不需要自由拓扑时，可以省掉整个 face decoder。
- Pointer Network 的思想不仅适用于网格：凡是输出需要“从当前输入集合中选一个元素”，而输入集合大小可变，都可以用指针分布替代固定类别头。
- 论文中“训练不强制硬约束、推理再 mask”的结果说明：**把所有工程规则都塞进训练图并不总是必要**；有些严格约束更适合在解码器端处理。

## 8. 关键概念补充（联网核验）

### 8.1 Pointer Network（指针网络）

Pointer Network 的原始目标就是解决“输出类别集合大小由输入长度决定”的任务。普通分类层的类别数固定，而 Ptr-Net 直接把 attention score 当成对输入位置的概率，因此输入有 $N$ 个元素时自然得到 $N$ 个候选输出。PolyGen 的 face model 正是把“每个候选顶点”当成动态词表。

- Vinyals, Fortunato, Jaitly, *Pointer Networks*, NeurIPS 2015: https://arxiv.org/abs/1506.03134

### 8.2 Nucleus Sampling / top-$p$（核采样）

Top-$p$ 不是固定取前 $k$ 个 token，而是找到**累计概率首次达到 $p$ 的最小候选集合**，然后只在这个动态集合中重新归一化采样。它会自动缩小低熵位置的候选集、放宽高熵位置的候选集。PolyGen 使用 $p=0.9$ 来减少低概率尾部导致的结构退化。

- Holtzman et al., *The Curious Case of Neural Text Degeneration*, 2019: https://arxiv.org/abs/1904.09751

## 9. 关联与研究脉络

### PointGrow

PointGrow 先把三维**点云**看作自回归点序列，并通过 self-attention 捕获远距离点关系。PolyGen 与它共享“把三维几何改写成自回归生成”的思想，但进一步显式建模了面拓扑，因此输出是可直接使用的 polygon mesh，而不是无连接点集。

- Sun et al., *PointGrow: Autoregressively Learned Point Cloud Generation with Self-Attention*, WACV 2020, DOI: 10.1109/WACV45572.2020.9093430

### AtlasNet

AtlasNet 把曲面表示为若干可学习参数化 patch，由二维域映射到三维空间，避免体素分辨率问题，但它生成的是“参数化曲面”，而不是直接学习人工建模网格的顶点/面离散结构。PolyGen 在条件重建实验中用 AtlasNet 作为强基线。

- Groueix et al., *A Papier-Mâché Approach to Learning 3D Surface Generation*, CVPR 2018: https://openaccess.thecvf.com/content_cvpr_2018/html/Groueix_A_Papier-Mache_Approach_CVPR_2018_paper.html

### Occupancy Networks

Occupancy Networks 用连续隐式函数表示三维几何，查询任意空间位置是否位于物体内部，从而获得连续高分辨率形状；最终 mesh 需要再经过等值面提取。PolyGen 的立场正好相反：**直接把 mesh 当作学习对象**，希望绕开“先隐式表示、再网格化”的后处理。

因此可以把这一时期的路线理解为：

> 点云/隐式函数追求表示与学习便利性；PolyGen 则尝试把生成模型直接推到最终工程表示——网格——上。

- 所属专题：[[生成式设计]]
