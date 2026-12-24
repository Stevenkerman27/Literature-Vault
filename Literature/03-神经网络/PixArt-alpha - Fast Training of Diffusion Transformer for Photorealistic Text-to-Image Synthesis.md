---
title: "PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis"
authors:
  - Junsong Chen
  - Jincheng Yu
  - Chongjian Ge
  - Lewei Yao
  - Enze Xie
  - Yue Wu
  - Zhongdao Wang
  - James Kwok
  - Ping Luo
  - Huchuan Lu
  - Zhenguo Li
year: 2024
venue: "International Conference on Learning Representations (ICLR 2024), Spotlight"
doi: null
arxiv: "2310.00426"
source: "未提供本地 PDF；原文 https://arxiv.org/abs/2310.00426"
tags:
  - diffusion
  - diffusion-transformer
  - text-to-image
  - cross-attention
  - adaptive-layernorm
  - training-efficiency
status: read
---

> [!abstract] 摘要
> 先进的 text-to-image（T2I，文本到图像）模型通常需要极高训练成本，阻碍研究迭代并带来大量能源消耗。本文提出 **PixArt-α**：一种基于 Transformer 的 T2I diffusion 模型，在显著降低训练成本的同时达到与当时大型图像生成器接近的生成质量，并支持最高 $1024\times1024$ 分辨率。论文的三个核心设计是：第一，把复杂的 T2I 训练拆成“像素分布学习、文本-图像对齐、高审美高分辨率微调”三个阶段；第二，在 Diffusion Transformer（DiT）上加入 cross-attention 处理文本，并把原 DiT 中昂贵的 class-condition adaptive LayerNorm 简化成共享的 adaLN-single；第三，用大型视觉语言模型自动生成高信息密度 caption，使每个训练样本包含更多有效概念。上传版本报告总训练成本约 753 A100 GPU days、约 2.84 万美元，并在 FID、T2I-CompBench 与用户偏好实验上取得有竞争力的结果。

# 一句话定位

**面向大规模文本到图像 Diffusion Transformer 训练昂贵且网页弱标注低效的问题，PixArt-α 将训练解耦为“像素先验→高概念密度图文对齐→高审美多尺度微调”三阶段，并在 DiT 中引入零初始化文本 cross-attention 与共享参数化的 adaLN-single（参数从 833M 降至 611M、显存降约 21%），以约 753 A100 GPU days 实现 COCO FID-30K 7.32 并支持 1024×1024 生成，但成本口径不含 VAE/T5/LLaVA 离线开销，且在精确计数、人手与文字生成上仍存短板。**

## 1. 问题与动机

论文不是简单追求“更大的模型”，而是追问：**为什么 T2I 模型必须训练得这么贵？哪些能力其实可以分阶段学习，哪些参数其实没必要重复？**

作者把训练困难拆成两类：

1. **任务耦合**：从零开始同时学习自然图像像素统计、文字语义对齐、审美与高分辨率细节；
2. **数据低效**：大规模网页 caption 往往描述不完整、与图像错配、长尾词过多，导致每一步反向传播吸收的有效概念很少。

因此 PixArt-α 的主线是：

> 用已有 class-conditional DiT 学到的图像先验作为起点；用高信息密度 caption 高效补上文本语义；最后再用高审美数据做分辨率与风格适配。

## 2. 训练策略分解：三阶段而不是从零一锅端

### Stage 1：Pixel dependency learning

目标：先学会“自然图像本身长什么样”，即像素/latent 的统计依赖。

作者从 ImageNet class-conditional DiT 路线出发，因为类别条件生成比开放文本条件简单得多，而且已有成熟模型/权重可以利用。PixArt-α 的网络结构刻意设计成能加载这一预训练参数。

### Stage 2：Text-image alignment learning

从类别条件迁移到开放文本条件，真正困难的是文本概念数量从有限类别骤增到自然语言。

论文认为训练效率取决于每个 image-caption pair 的 **concept density（概念密度）**：一条 caption 如果只写“a photo”或商品标题，图里几十个物体和属性都没有被监督；反之，详细 caption 能让一次迭代同时学习更多实体、属性、关系与风格。

因此第二阶段重点不是高分辨率，而是在 256 px 上先把文本和视觉 latent 对齐。

### Stage 3：High-resolution and aesthetic image generation

前两阶段已经学会图像分布和文本对齐后，再用高审美数据做：

- 更高视觉质量；
- 512 / 1024 分辨率；
- 多宽高比。

作者观察到这一阶段收敛显著更快，认为原因是前两个阶段已经提供强先验。

## 3. 模型结构：从 DiT 改造成高效 T2I Transformer

### 3.1 总体数据流

- 图像先通过冻结的 VAE（Variational Autoencoder，变分自编码器）压缩到 latent space；
- 在 latent 上加扩散噪声得到 $z_t$；
- DiT-style Transformer 预测噪声；
- 文本由冻结的 T5 编码器产生 token feature；
- 每个 Transformer block 用 cross-attention 读取文本特征。

**论文中图 4：PixArt-α 的 T2I DiT block。**

![[assets/PixArt-alpha - Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis/figure_4.png]]

### 3.2 Cross-Attention：文本不再和时间/类别混在一起

作者在 self-attention 与 pointwise feed-forward 之间加入 multi-head cross-attention：

- query 来自图像 latent token；
- key/value 来自 T5 文本 token；
- 因此每个视觉 token 可以主动读取与自己相关的文本概念。

为了兼容已有 DiT 权重，cross-attention 的 output projection **初始化为 0**。这样刚开始训练时，该分支等价于不产生额外输出，整个 block 初始行为基本保持预训练 DiT 不变；之后再逐渐学会文本条件。

这是一种典型的“新增分支零初始化以保持函数不变”的迁移策略。

### 3.3 adaLN-single：把每层独立条件 MLP 改成共享时间 MLP

DiT 中每个 block 都有 adaptive LayerNorm（adaLN，自适应层归一化），根据条件生成：

- 两组 shift $\beta$；
- 两组 scale $\gamma$；
- 两组 residual gate $\alpha$。

原 DiT 可写成：

$$
S^{(i)}=f^{(i)}(c+t),
$$

其中 $c$ 是 class condition，$t$ 是 timestep embedding，且**每一层有自己的 MLP $f^{(i)}$**。

PixArt-α 在 T2I 中不再需要 class embedding 通过 adaLN 注入，因为文本已经由 cross-attention 单独处理。于是改成：

$$
S=f(t),
$$

只用一个全局 MLP 处理时间；每层再用一个可学习 embedding $E^{(i)}$ 做小幅修正：

$$
S^{(i)}=g(S,E^{(i)}),
$$

**通俗解释：** $S^{(i)}$ 是第 $i$ 个 Transformer block 的自适应归一化调制参数（两组 shift、scale 和残差 gate），$c$ 为类别条件，$t$ 为扩散时间步嵌入。原 DiT 每层维护独立 MLP $f^{(i)}$ 带来大量冗余参数；adaLN-single 将其合并为全网络共享的时间 MLP $f(t)$，再以轻量层专属偏置 $E^{(i)}$ 相加修正，在保持时间条件表达力的同时将参数减少约 26%、显存减少约 21%，前提是高维语义条件已改由 cross-attention 独立注入。

论文中 $g$ 直接是加法。

这就是 **adaLN-single**：时间条件的主要投影参数在所有 block 间共享，只保留轻量 layer-specific embedding。

论文报告：

- 参数从约 833M 降到 611M，减少约 26%；
- GPU memory 从 29 GB 降到 23 GB，减少约 21%。

### 3.4 Re-parameterization：让新结构直接继承旧 DiT

如果简单把每层独立 MLP 换成全局 MLP，预训练权重无法直接对齐。论文因此用一个选定时间步 $t=500$，初始化每层 $E^{(i)}$，使新结构产生的 $S^{(i)}$ 与原 DiT 在该时间步的输出一致。

这个操作本质上是在**改变参数化形式，但尽量保持网络初始函数**，从而避免从零适应新条件结构。

### 3.5 基础模型规模

论文最终使用：

- DiT-XL/2；
- 28 个 Transformer block；
- patch size = 2；
- 文本编码器：4.3B Flan-T5-XXL；
- caption token length 从常见的 77 提高到 120，以容纳更密集描述；
- VAE 使用 Latent Diffusion Model（LDM）预训练并冻结的编码器。

## 4. 高信息密度数据：LLaVA 自动重写 caption

作者认为 LAION 式网页 caption 存在：

- text-image misalignment（文本-图像错配）；
- deficient description（只描述局部内容）；
- vocabulary long-tail（大量极低频词）；
- 一部分低质量图像。

他们用 LLaVA（Large Language and Vision Assistant，大型语言与视觉助手）自动生成详细描述，并特别选择 SAM（Segment Anything Model）数据集的图像，因为其中常包含丰富多物体场景。

提示词类似：

> Describe this image and its style in a very detailed manner.

论文统计：

| 数据 | 有效 distinct noun / 总 distinct noun | noun 总量 | 平均 noun/图 |
|---|---:|---:|---:|
| LAION | 8.5% | 72.0M | 6.4 |
| LAION-LLaVA | 13.3% | 233.9M | 20.9 |
| SAM-LLaVA | 18.6% | 327.9M | 29.3 |
| Internal | 26.1% | 136.6M | 12.2 |

这里“有效 noun”定义为在数据集中出现超过 10 次的 noun。作者用这些统计支撑“详细 caption 可以提高每步训练的信息密度”。

## 5. 完整训练设置

### 5.1 优化器与基础设置

- AdamW；
- weight decay = 0.03；
- constant learning rate = $2\times10^{-5}$；
- 最终训练使用 64 张 V100，约 26 天；
- VAE feature 与 T5 text feature 预先离线提取，不计入主训练时长；
- 多宽高比训练只在高审美阶段使用。

### 5.2 各阶段数据与计算量

论文附录 Table 4 给出：

| 阶段 | 分辨率 | 数据 | Steps | Batch | V100 GPU days |
|---|---|---|---:|---:|---:|
| Pixel dependency | 256 | 1M ImageNet | 300K | $128\times8$ | 88 |
| Text-image align | 256 | 10M SAM | 150K | $178\times64$ | 672 |
| High aesthetics | 256 | 14M HQ | 90K | $178\times64$ | 416 |
| High aesthetics | 512 | 14M HQ | 100K | $40\times64$ | 320 |
| High aesthetics | 1024 | 14M HQ | 16K | $12\times32$ | 160 |

其中 HQ 数据由约 4M JourneyDB + 10M internal data 构成。

上传版本把总训练成本折算为约 **753 A100 GPU days**，约 **$28,400**。

**论文中图 2：作者对数据量、训练时间、成本和 CO₂ 排放的比较。**

![[assets/PixArt-alpha - Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis/figure_2.png]]

### 5.3 多尺度训练

高审美阶段使用类似 SDXL 的 aspect-ratio bucketing：

- 共 40 个宽高比 bucket；
- aspect ratio 从 0.25 到 4；
- 每个 batch 内图像来自同一个 bucket；
- 每步更换 bucket；
- 只在固定 256 px 预训练完成后启用。

### 5.4 推理

论文比较 iDDPM、DPM-Solver 与 SA-Solver，认为语义控制相近，最终为效率采用 **DPM-Solver，20 inference steps**。

## 6. 实验设置

### 6.1 Fidelity

使用 MSCOCO zero-shot FID-30K（Fréchet Inception Distance）评价生成分布与真实图像分布差异。

### 6.2 Text-image alignment / compositionality

使用 T2I-CompBench，检查：

- color binding；
- shape binding；
- texture binding；
- spatial relationship；
- non-spatial relationship；
- complex composition。

### 6.3 User study

- 固定 300 个 prompts；
- 50 名参与者；
- 比较 DALL·E 2、SDv2、SDXL、DeepFloyd 等；
- 分别评价 perceptual quality 和 prompt-image alignment。

### 6.4 Ablation

重点比较：

- 无 re-parameterization、从头训练；
- 原始 adaLN；
- adaLN-single；
- 更长训练的 adaLN-single-L。

指标包括 SAM 上 zero-shot FID、显存，以及定性图像质量。

## 7. 关键实验结果

### 7.1 训练效率与 FID

论文 Table 2：

- PixArt-α：0.6B 参数；
- 总训练图像量约 25M；
- COCO FID-30K = **7.32**；
- 折算训练成本 **753 A100 GPU days**。

作者强调，相比 SD v1.5 的 6250 A100 GPU days，训练时间约为其 12%；相比更大模型 RAPHAEL，训练计算量更低一个数量级以上。

需要注意：这些比较来自论文当时公开/估计的训练配置，不同团队的硬件、数据处理和统计口径并不完全一致。

### 7.2 T2I-CompBench

| 指标 | PixArt-α |
|---|---:|
| Color ↑ | 0.6886 |
| Shape ↑ | 0.5582 |
| Texture ↑ | 0.7044 |
| Spatial ↑ | 0.2082 |
| Non-Spatial ↑ | 0.3179 |
| Complex ↑ | 0.4117 |

在论文所列模型中，PixArt-α 在 6 项中 5 项达到最高值，作者将这一结果归因于第二阶段的高信息密度 text-image alignment 训练与 Transformer 的跨模态 attention。

### 7.3 adaLN-single 消融

- 原始 adaLN：约 833M 参数、29 GB GPU memory；
- adaLN-single：约 611M、23 GB；
- 参数减少约 26%，显存减少约 21%；
- 视觉质量与原 adaLN 接近；
- 没有 re-parameterization 的模型即使补额外训练 step，也更容易产生结构畸变或缺失细节。

因此论文最终选择较长训练的 adaLN-single-L。

### 7.4 高分辨率与扩展

论文展示：

- 最高 1024×1024；
- 任意宽高比；
- 文本风格控制；
- DreamBooth 微调；
- 类 ControlNet 的结构条件扩展。

## 8. 关键贡献

1. **把大规模 T2I 训练拆成能力递进的 curriculum**：先图像先验、再语义、再审美/分辨率。
2. 在 DiT 中明确分离两类条件：
   - timestep 用共享 adaLN-single；
   - 文本用 cross-attention。
3. 用零初始化 cross-attention 和 re-parameterization 最大程度保留 class-conditional DiT 的预训练函数。
4. 把数据效率提升作为核心设计问题，用 VLM 自动生成高概念密度 caption，而不是只扩大样本数量。
5. 证明 Transformer diffusion 也能用相对可控的成本从预训练逐步迁移到高质量 T2I。

## 9. 局限与启发

### 9.1 论文明确展示的 failure cases

- 精确计数较弱；
- 人手/四肢细节容易出错；
- 文字/字体生成能力较弱。

### 9.2 训练成本统计的边界

论文主训练时间**不包含**：

- VAE 的训练；
- T5 的训练；
- VAE/T5 feature extraction；
- LLaVA 自动 caption 的主要开销。

附录补充：

- 作者自己尝试训练 VAE 约需 64 V100 × 25 小时；
- LLaVA 给 SAM 标注约需 64 V100 × 24 小时。

因此“753 A100 GPU days”应理解为**PixArt 主 diffusion 训练过程的口径**，而不是从原始数据到最终系统的全部生命周期成本。

另外，高审美阶段包含 10M internal dataset，完整复现实验数据并非全部公开。

### 9.3 启发

- **条件不要都塞进同一种调制机制。**全局低维条件（如 timestep）适合 AdaLN，结构化高维条件（如文本 token）适合 cross-attention。
- 新增模块若要继承预训练网络，零初始化或函数保持式 re-parameterization 往往比随机插层更稳定。
- 当最终任务复杂时，可以把预训练拆成“先学 domain prior，再学 condition alignment，再学高质量偏好”，而不是一开始联合优化所有目标。
- 数据效率不等于数据量小；关键是每个训练样本能提供多少**有效监督信息**。

## 10. 关键概念补充（联网核验）

### 10.1 DiT（Diffusion Transformer）

DiT 的核心是把 diffusion denoiser 从 U-Net 换成 Transformer。图像先经 VAE 进入 latent，再把 latent 切成 patch token，用 Transformer 预测噪声。原论文系统研究了深度、宽度、token 数和计算量，发现增加 Transformer 的 Gflops 能稳定改善 FID。

PixArt-α 不是重新发明 diffusion Transformer，而是在 **DiT 上增加文本 cross-attention，并重新设计条件归一化参数共享方式**。

- Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023, DOI: https://doi.org/10.1109/ICCV51070.2023.00387

### 10.2 LDM（Latent Diffusion Model）

LDM 的关键是先用 autoencoder 把像素压缩到 latent，再在 latent 中做 diffusion，从而把昂贵的像素空间去噪转化为低维表示上的去噪；同时用 cross-attention 注入文本等条件。PixArt-α 沿用这套 VAE latent 空间，但把 U-Net denoiser 换成 DiT。

- Rombach et al., *High-Resolution Image Synthesis With Latent Diffusion Models*, CVPR 2022, DOI: https://doi.org/10.1109/CVPR52688.2022.01042

### 10.3 LLaVA 自动 caption 的角色

LLaVA 是视觉语言模型，可根据图像和自然语言指令输出详细描述。PixArt-α 不把它放进生成模型推理链，而是把它当作**离线数据清洗/增强器**：先把原始图像转成信息更密的 caption，再用这些 text-image pairs 训练生成模型。

- Liu et al., *Visual Instruction Tuning*, 2023: https://arxiv.org/abs/2304.08485

## 11. 关联与研究脉络

### Latent Diffusion → DiT → PixArt-α

可以把结构演化概括为：

1. **Latent Diffusion**：把 diffusion 从像素空间搬到 VAE latent，显著降算力，并用 cross-attention 做文本条件；
2. **DiT**：保留 latent diffusion 框架，但把 U-Net denoiser 换成可扩展 Transformer；
3. **PixArt-α**：把 class-conditional DiT 改成高效 text-conditional DiT，并重点优化迁移初始化、条件注入和数据效率。

因此 PixArt-α 的核心创新更偏向**系统训练策略和条件架构重构**，而不是新的 diffusion 数学过程。

### 大规模弱 caption → VLM 重标注

早期 T2I 依赖海量网页 image-text pairs；PixArt-α 的数据路线强调“caption 内容密度”而不是单纯数据规模。使用 LLaVA 重标注 SAM 的思路代表一种重要趋势：用强 VLM 生成更完整的监督，再训练下游生成模型。

### 与 SALAD 的联系

[[SALAD - Part-Level Latent Diffusion for 3D Shape Generation and Manipulation]] 与 PixArt-α 都使用 Transformer 作为 diffusion 的核心网络，但两篇论文解决的瓶颈不同：

- SALAD：**表示空间是否具有部件结构，能否被局部编辑**；
- PixArt-α：**条件注入、预训练迁移和训练数据如何提高大模型训练效率**。

二者共同说明，diffusion 的性能并不只由噪声过程决定，**表示、条件注入与训练 curriculum 往往同样关键。**

- 所属专题：[[神经网络与物理场算子]]
