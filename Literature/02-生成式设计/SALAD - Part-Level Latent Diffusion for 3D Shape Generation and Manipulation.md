---
title: "SALAD: Part-Level Latent Diffusion for 3D Shape Generation and Manipulation"
authors:
  - Juil Koo
  - Seungwoo Yoo
  - Minh Hieu Nguyen
  - Minhyuk Sung
year: 2023
venue: "IEEE/CVF International Conference on Computer Vision (ICCV 2023)"
doi: "10.1109/ICCV51070.2023.01328"
arxiv: "2303.12236"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2303.12236"
tags:
  - 3D-generation
  - diffusion
  - latent-diffusion
  - part-representation
  - transformer
  - implicit-representation
status: read
---

> [!abstract] 摘要
> 本文提出 **SALAD（Shape PArt-Level LAtent Diffusion Model）**，一种基于部件级三维隐式表示的级联扩散模型。模型既追求高质量三维形状生成，又希望在不为每个编辑任务单独训练条件模型的情况下，实现部件级补全、替换与编辑。传统三维扩散模型常用点云、体素或整体 latent，虽然能生成形状，但这些表示通常缺乏明确的结构/部件信息，因此很难在逆扩散过程中精准指定“只修改某个部件”。SALAD 采用 SPAGHETTI 的部件级隐式表示，把每个部件拆成低维的外在参数与高维的内在几何 latent，并用两阶段级联扩散：先生成部件的外在结构，再在其条件下生成局部几何细节。实验显示，该方法在三维生成指标上达到或接近当时最佳结果，并且无条件训练的模型可以通过 guided reverse process（引导逆扩散）完成部件补全、部件混合修复和文本引导编辑。

# 一句话定位

**面向三维形状生成与免重训练部件级编辑的耦合难题，SALAD 基于 SPAGHETTI 的部件解耦表示设计两阶段级联 Transformer 扩散模型（先扩散 16 维外在结构参数 $e_i$，再以其为条件扩散 512 维内在几何 latent $s_i$），在 ShapeNet 上大幅领先补全与文本生成 FPD（文本任务降至 4.043，对比 AutoSDF 的 31.53）并支持 token 掩码引导逆扩散编辑，但强依赖预训练 SPAGHETTI 解码器、按类别独立训练且训练阶段未在 $O(3)$ 流形上严格建模旋转。**

## 1. 问题与动机

论文的核心判断是：**三维扩散模型能否被有效编辑，首先取决于三维表示是否把“可编辑对象”显式暴露出来。**

如果在体素空间扩散，用户只能指定一个空间盒子；如果在整体 latent 中扩散，一个 latent 维度通常没有清晰的空间或语义对应关系；即使生成质量很高，也难以说“把椅背替换掉，但保持座椅和腿不变”。

作者希望同时满足：

1. 高质量、细节丰富的三维生成；
2. 能直接定位部件；
3. 无需针对补全/编辑任务重新训练条件模型，就能利用 diffusion 的 reverse process 做编辑。

因此 SALAD 的关键不是单纯换一个 diffusion backbone，而是先选择了**可分解、可定位、又能表达细节的部件级隐式表示**。

## 2. 基础三维表示：SPAGHETTI 的外在/内在解耦

SALAD 建立在 SPAGHETTI 的 part-level implicit representation（部件级隐式表示）上。

一个形状先被编码为整体 latent $z\in\mathbb{R}^{512}$，再得到 $N$ 个部件向量 $p_i$。每个 $p_i$ 又拆成：

- **extrinsic vector $e_i$（外在参数）**：低维，描述部件大致位于哪里、朝向如何、占多大范围；
- **intrinsic latent $s_i$（内在 latent）**：高维，补充局部精细几何。

其中

$$
e_i=\{c_i,\Sigma_i,\pi_i\},
$$

**通俗解释：** $e_i$ 是第 $i$ 个部件的 16 维外在参数，包含三维中心 $c_i$、表示朝向与尺度的协方差 $\Sigma_i$（以 3 个特征值与 3 个特征向量存储）以及高斯混合权重 $\pi_i$。它将每个部件的粗粒度空间布局显式参数化，为第一阶段结构扩散和部件级掩码编辑提供定位依据；但特征向量矩阵的正交约束在扩散训练中并未严格执行。

可视作一个三维 Gaussian（高斯）部件：

- $c_i\in\mathbb{R}^3$：中心；
- $\Sigma_i\in\mathbb{R}^{3\times3}$：协方差，表达方向和尺度；
- $\pi_i$：Gaussian mixture（高斯混合）权重。

实际将 $\Sigma_i$ 写成特征值与特征向量，所以 $e_i$ 是 **16 维**：

- 中心 3 维；
- 三个特征值 3 维；
- 三个三维特征向量 9 维；
- 混合权重 1 维。

而 $s_i$ 是 **512 维**。

最终 occupancy decoder（占据函数解码器）接受空间查询点 $x$ 以及所有 $(e_i,s_i)$，预测该点是否位于形状内部：

$$
o=\mathcal D\left(x\mid\{e_i\}_{i=1}^N,\{s_i\}_{i=1}^N\right).
$$

**通俗解释：** $x$ 是三维查询点坐标，$\mathcal D$ 是预训练的 SPAGHETTI 隐式占据解码器，输入全部 $N$ 个部件的外在参数 $e_i$ 与内在几何特征 $s_i$，输出该点处于形状内部的占据概率 $o$。该式将“部件摆在哪”与“局部表面长什么样”分离，同时使渲染网格仍需后处理提取等值面。

这样，低维 $e_i$ 负责“结构骨架”，高维 $s_i$ 负责“细节”。这正是 SALAD 做两阶段 diffusion 的依据。

## 3. 方法：级联部件级扩散

### 3.1 为什么不直接对整体 latent $z$ 做 diffusion

最简单的做法是对 $z\in\mathbb{R}^{512}$ 做 latent diffusion，noise-prediction network 用 MLP 即可。作者确实做了该基线：它比直接从 SPAGHETTI 预设的单位高斯采样更好，因为 diffusion 能学习真实的 $z$ 分布。

但整体 $z$ 仍然不显式对应部件，因此：

- 生成质量提升有限；
- 无法自然地只编辑一个部件。

### 3.2 为什么不直接扩散所有部件 latent $p_i$

下一步可以在集合 $\{p_i\}_{i=1}^N$ 上做 diffusion。这里有两个问题：

- 每个 $p_i$ 维度高，全部部件拼接后非常高维；
- 部件是 set（集合），应具有 permutation invariance（置换不敏感），不能依赖任意排列。

作者因此使用 Transformer：self-attention 能在部件之间全局通信，而且如果不给固定位置编码，就适合处理集合。

但单阶段直接在高维部件 latent 上扩散仍难训练，于是得到最终方案：**先低维结构，后高维细节。**

### 3.3 Phase 1：扩散外在参数 $\{e_i\}$

第一阶段学习：

$$
p(\{e_i\}_{i=1}^N).
$$

对每个 $e_i$ 加高斯噪声，Transformer 预测噪声。训练目标是标准 DDPM（Denoising Diffusion Probabilistic Model，去噪扩散概率模型）的噪声均方误差：

$$
\mathcal L_e(\theta)=
\mathbb E\left[
\|\epsilon-\epsilon_\theta(\{e_i^{(t)}\},\gamma(t))\|^2
\right].
$$

**通俗解释：** $\{e_i^{(t)}\}$ 是第 $t$ 扩散步加噪后的部件外在参数集合，$\epsilon$ 是注入的高斯噪声，$\epsilon_\theta$ 是由参数 $\theta$ 定义的噪声预测 Transformer，$\gamma(t)$ 是时间步编码。该均方误差目标学习部件布局骨架的先验分布 $p(\{e_i\})$，将低维结构与高维局部细节解耦以降低训练难度。

$\gamma(t)$ 是 timestep $t$ 的 positional encoding（时间步位置编码）。

### 3.4 Phase 2：在外在结构条件下扩散内在 latent $\{s_i\}$

第二阶段学习：

$$
p(\{s_i\}_{i=1}^N\mid\{e_i\}_{i=1}^N).
$$

目标：

$$
\mathcal L_s(\phi)=
\mathbb E\left[
\|\epsilon-\epsilon_\phi(\{s_i^{(t)}\},\gamma(t),\{e_i^{(0)}\})\|^2
\right].
$$

**通俗解释：** $\{s_i^{(t)}\}$ 是加噪后的内在几何 latent 集合，$\{e_i^{(0)}\}$ 是无噪声的干净外在结构条件，$\epsilon_\phi$ 是第二阶段去噪 Transformer。该条件扩散目标在布局已确定的前提下逐部件补全高维几何细节，避免了单阶段直接联合扩散高维集合的训练困难，但推理阶段若第一阶段外在参数有误，误差会向第二阶段传递。

重要点是：第二阶段的条件使用**无噪声的外在参数 $e_i^{(0)}$**，即先把部件布局/尺度确定下来，再补足局部细节。

**论文中图 3：级联生成过程，先从噪声恢复 $e$，再恢复 $s$。**

![[assets/SALAD - Part-Level Latent Diffusion for 3D Shape Generation and Manipulation/figure_3.png]]

### 3.5 Time-Conditioned Transformer

SALAD 的噪声预测网络把每个部件当成一个 token，用 self-attention 在部件之间交换信息。

补充材料给出的实现：

- 输入先映射到 512 维 embedding；
- 6 个 Transformer block；
- 每个 block 由 self-attention + MLP 组成；
- 时间编码 $\gamma(t)$ 的维度为 128；
- 自适应归一化层用时间与条件生成 affine modulation（仿射调制）。

主文图 4 把调制层写作 **AdaIN（Adaptive Instance Normalization，自适应实例归一化）**；补充材料实现细节写作 **AdaLN（Adaptive Layer Normalization，自适应层归一化）**。两处命名存在不一致，但核心作用一致：由时间步/条件向量产生 scale 与 shift 来调制中间特征。

在第二阶段，$e_i$ 还会经过额外 self-attention 编码为 $E(e_i)$，然后与 $\gamma(t)$ 拼接，用于调制对应的 $s_i$。

**论文中图 4：从整体 latent diffusion 到部件集合 diffusion，再到 SALAD 两级条件 diffusion。**

![[assets/SALAD - Part-Level Latent Diffusion for 3D Shape Generation and Manipulation/figure_4.png]]

### 3.6 外在参数的几何约束如何处理

$e_i$ 中的特征向量应组成正交矩阵，即属于 $O(3)$，特征值还必须为正。严格来说，这不是普通欧氏空间 diffusion。

作者没有在训练阶段构造 Lie group / Riemannian diffusion，而是采用工程化处理：

- 直接把这些参数当作欧氏向量做 Gaussian diffusion；
- 推理后对生成的特征向量矩阵做 SVD，并投影回 $O(3)$；
- 负特征值截断到 $10^{-4}$，保证协方差正定；
- 对 $\pi_i$ 和特征值做训练集均值/标准差归一化。

这是论文中一个很重要的实现选择：**先让生成模型简单可训练，再在输出端投影满足严格几何约束。**

## 4. Guided Reverse Process：为什么无条件模型也能做补全

SALAD 的编辑能力来自 diffusion 的 guided reverse process（引导逆扩散），论文采用与 SDEdit 类似的思路。

假设某些部件需要保留、某些需要重新生成。逆扩散的每一步：

- 保留部分：从已知干净数据 $x^{(0)}$ 加到当前噪声等级，得到与当前 $t$ 一致的 noised observation；
- 待生成部分：使用网络预测的 reverse transition；
- 再用二值 mask 合并两者。

论文写作：

$$
\begin{aligned}
x^{(t-1)}_{\text{unmasked}} &\sim \mathcal N(\sqrt{\bar\alpha^{(t)}}x^{(0)},(1-\bar\alpha^{(t)})I),\\
x^{(t-1)}_{\text{masked}} &\sim \mathcal N(\mu_\theta(x^{(t)},t),\beta^{(t)}I),\\
x^{(t-1)} &=m\odot x^{(t-1)}_{\text{unmasked}}+(1-m)\odot x^{(t-1)}_{\text{masked}}.
\end{aligned}
$$

**通俗解释：** $x^{(0)}$ 为待保留部件的干净表示，$\bar\alpha^{(t)}$ 和 $\beta^{(t)}$ 为扩散噪声调度系数，$\mu_\theta$ 为反向去噪均值，二值掩码 $m$ 定义在部件 token 粒度（1 表示保留，0 表示重生成）。每步反向扩散将已知部件的前向加噪结果与待生成部件的模型预测按掩码拼接，从而无需重新训练条件模型即可完成免重训练的部件补全与融合编辑。

SALAD 的优势在于 mask 直接定义在部件 token 上，不必在三维体素空间猜一个 bounding box。

## 5. 训练与实现细节

### 5.1 主要配置

- 主实验每个形状用 $N=16$ 个 part；补充材料也展示 $N=8$ 与 $24$；
- Transformer embedding：512；
- Transformer block：6；
- timestep positional encoding：128；
- 两个 diffusion model 各训练 5000 epochs；
- batch size = 64；
- 初始 learning rate = $10^{-4}$；
- polynomial decay scheduler，power = 0.999；
- diffusion steps $T=1000$；
- $\beta^{(1)}=10^{-4}$；
- $\beta^{(T)}=0.05$。

## 6. 实验设置

### 6.1 Shape generation

数据：ShapeNet 的 chair 与 airplane，沿用 Chen et al. 的 train/test split；每个类别单独训练模型。

推理：每个类别采样 2000 个形状。

指标：

- **COV（Coverage，覆盖率）**：生成集合覆盖测试集不同模式的程度，越高越好；
- **MMD（Minimum Matching Distance，最小匹配距离）**：生成集到真实集的几何距离，越低越好；
- **1-NNA（1-Nearest Neighbor Accuracy，1 近邻分类准确率）**：真实/生成两集合越难被 1-NN 区分越好，因此越接近 50% 越理想，论文按“越低越好”比较；
- 距离分别使用 **CD（Chamfer Distance）** 与 **EMD（Earth Mover's Distance，地球搬运距离）**。

对比 IM-NET、Voxel-GAN、DPM、SPAGHETTI、Neural Wavelet 等。

### 6.2 Part completion

- 从训练集随机选 100 个形状；
- 每个形状随机移除一个 semantic part；
- 每个输入生成 5 个不同补全；
- 对比 ShapeFormer 与 Neural Wavelet；
- 指标：reverse-MMD、reconstruction CD/EMD、FPD（Fréchet PointNet Distance）。

### 6.3 Part mixing + refinement

- 从测试集随机抽 100 对形状；
- 对双方共有的 semantic part 做交换；
- 交换后用 guided reverse process 进行 refinement；
- refinement timestep 设为 $t=10$；
- chair / airplane / table 最终分别得到 606 / 670 / 400 个混合形状。

### 6.4 文本条件生成与文本部件编辑

文本条件版本在 AdaLN/AdaIN condition 中拼接语言特征，并采用 classifier-free guidance（无分类器引导）。文本编码器是 LSTM（Long Short-Term Memory，长短期记忆网络）。

文本到形状使用 ShapeGlot 数据，与 AutoSDF 比较：

- CLIP-Similarity；
- NEP（Neural Evaluator Preference，神经评价器偏好率）；
- FPD。

此外，作者构造 GAUSSGLOT，根据文本从 Gaussian parts 中定位语义部件，再交给 SALAD 的 guided reverse process 重生成。

## 7. 关键实验结果

### 7.1 Shape generation

SALAD 在主表中达到或接近当时最佳结果。核心数值：

| 类别 | COV-CD ↑ | COV-EMD ↑ | MMD-CD ↓ | MMD-EMD ↓ | 1-NNA-CD ↓ | 1-NNA-EMD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Chair | 56.42 | 55.16 | 11.69 | 14.29 | 57.82 | 58.41 |
| Airplane | 63.16 | 65.39 | 3.636 | 8.238 | 73.92 | 71.08 |

消融尤其说明：

- 只对 $z$ 做 diffusion 有提升，但有限；
- 直接对 $\{p_i\}$ 做 Transformer diffusion 并没有解决高维 latent 难训练问题；
- **拆成 $e\rightarrow s$ 的级联方式是主要增益来源。**

### 7.2 Part completion

论文报告 SALAD 在大部分指标上优于对比方法，尤其重建与 FPD。

例如：

| 类别 | Reconstruction CD ↓ | Reconstruction EMD ↓ | FPD ↓ |
|---|---:|---:|---:|
| Chair | 5.45 | 9.22 | 16.75 |
| Airplane | 2.12 | 6.53 | 29.44 |

定性上，ShapeFormer 有时会改坏未 mask 区域；Neural Wavelet 使用 bounding box mask 容易在盒子边界出现 seam；SALAD 因为 mask 在 part token 上，可以更明确地保留其他部件。

**论文中图 6：部件补全的定性比较。**

![[assets/SALAD - Part-Level Latent Diffusion for 3D Shape Generation and Manipulation/figure_6.png]]

### 7.3 Part mixing

SALAD 在直接拼接 SPAGHETTI parts 后再做逆扩散 refinement，可减少连接缝隙与不协调。Table 3 中三类物体的 1-NNA 均明显改善；例如 table 的 CD 1-NNA 从 86.62 降到 66.25。

### 7.4 文本生成

与 AutoSDF 相比：

| 方法 | CLIP-S ↑ | NEP ↑ | FPD ↓ |
|---|---:|---:|---:|
| AutoSDF | 30.98 | 38.98 | 31.53 |
| SALAD | 30.92 | 42.22 | 4.043 |

CLIP-S 基本持平，但 FPD 大幅降低，NEP 更高，说明生成形状本身更 plausible。

## 8. 关键贡献

1. **把“可编辑性”前置到表示设计**：每个 token 就是一个部件，而不是事后再从整体 latent 猜局部区域。
2. 把部件 latent 再分成低维 extrinsic structure 与高维 intrinsic detail，并提出两阶段级联 diffusion。
3. 用 Transformer 处理 part set，既实现部件之间全局通信，又避免依赖固定部件顺序。
4. 证明无条件训练的 diffusion，只要表示具有清晰部件局部性，就可以通过 guided reverse process 做 zero-shot completion/editing。
5. 给出对非欧式几何约束的一种务实处理：训练先在欧氏空间进行，推理时再投影回合法流形。

## 9. 局限与启发

### 9.1 局限

从论文实验范围与实现可以看到：

- 模型强依赖预训练 SPAGHETTI 的表示质量；SALAD 并没有与 implicit decoder 一起端到端学习表示；
- 主量化实验主要是 ShapeNet chair / airplane，其他类别更多是定性展示；
- 主实验按类别分别训练，跨类别统一建模不是论文主设置；
- part Gaussian 是自监督得到的几何部件，并不天然保证语义一致，语义 part label 在补全实验中还需要后处理匹配；
- 外在旋转参数理论上处于 $O(3)$ 流形，但训练仍按欧氏 Gaussian diffusion 处理，仅在推理后投影，方法上并不严格；
- 512 维 intrinsic latent 每个部件仍然很高维，级联只是缓解而不是消除 latent 可解释性问题。

### 9.2 启发

- **先生成低维结构，再生成高维细节**是一条非常通用的生成策略：当变量可以天然分成“结构/布局”和“局部细节”时，没必要一次性在全维空间学习联合分布。
- set Transformer 适合“部件数量固定或可变、顺序不重要、但全局存在耦合”的设计变量集合。
- 如果工程变量本身有严格约束（正定、正交、归一化等），可以考虑“生成 + 可微投影/后投影”而不是让网络从数据中自行学会所有硬约束。
- 扩散模型的编辑能力不仅来自 diffusion 本身，还高度依赖 latent 是否具有**局部可定位性**。

## 10. 关键概念补充（联网核验）

### 10.1 SPAGHETTI

SPAGHETTI 的目标是让 neural implicit shape（神经隐式形状）具备部件级可编辑性。其关键是把每个局部区域绑定到一个 Gaussian primitive（高斯基元）和一个局部 latent，使空间变换和局部几何可以解耦控制。SALAD 并未重新设计 3D decoder，而是直接在这一表示上学习 diffusion prior。

- Hertz et al., *SPAGHETTI: Editing Implicit Shapes Through Part Aware Generation*, ACM TOG 2022, DOI: https://doi.org/10.1145/3528223.3530084

### 10.2 Guided reverse / SDEdit

SDEdit 的基本操作是：先把用户给定的部分结果加噪到某个噪声等级，再用预训练 diffusion/score model 逐步去噪；在过程中不断把观测部分重新注入，从而在“保持输入约束”和“回到真实数据流形”之间取得平衡。SALAD 把同一思想从像素区域换成了**部件 token mask**。

- Meng et al., *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations*, ICLR 2022: https://sde-image-editing.github.io/

## 11. 关联与研究脉络

### SPAGHETTI → SALAD

SPAGHETTI 先解决“隐式三维形状如何拆成可编辑部件”的表示问题；SALAD 在其上再学习一个更真实的生成先验，并利用 diffusion 的条件反演能力，把原本主要依靠 latent sampling / 手工混合的表示变成可生成、可补全、可修复的概率模型。

### Neural Wavelet → SALAD

Neural Wavelet 通过在 TSDF（Truncated Signed Distance Function，截断有符号距离函数）的 wavelet domain（小波域）做 diffusion，提高了三维生成的分辨率和效率。但 wavelet coefficient 并不直接对应“椅背/机翼/腿”等语义部件，因此局部编辑仍需要构造空间 bounding box，再映射到 wavelet mask。SALAD 的卖点就是把“局部性”从空间区域升级为部件级结构。

### ShapeFormer → SALAD

ShapeFormer 把三维补全编码成稀疏离散序列并用 Transformer 生成多种 plausible completion，是强有监督/条件补全基线；SALAD 则强调：**一个只做无条件生成训练的 diffusion，也能在测试时利用逆扩散完成补全。**二者反映两种不同思路：专门训练 conditional completion model，或训练通用 generative prior 后在 inference 阶段施加约束。

- ShapeFormer: https://openaccess.thecvf.com/content/CVPR2022/html/Yan_ShapeFormer_Transformer-Based_Shape_Completion_via_Sparse_Representation_CVPR_2022_paper.html
- 所属专题：[[生成式设计]]
