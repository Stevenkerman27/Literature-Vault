---
title: "deepSPACE: Generative AI for Configuration Design Space Exploration"
authors: [Emilio M. Botero, Jordan T. Smart]
year: 2024
venue: "AIAA Aviation Forum and ASCEND 2024"
doi: "10.2514/6.2024-4665"
url: "https://doi.org/10.2514/6.2024-4665"
source: "D:/3D/Projects/Papers/02-生成式设计/Botero2024_deepSPACE.pdf"
status: read
tags: [literature, deepSPACE, configuration-design, design-space-exploration, mixed-integer-optimization, generative-design, design-style]
---

> [!abstract] 摘要译述
> 本文提出 deepSPACE，一种通用的构型设计空间探索方法。它使用生成式人工智能把不同类型的候选解组织到统一设计空间中，试图突破传统构型设计对头脑风暴、历史方案和设计师直觉的依赖。其核心是一个生成式 AI 混合整数约束求解器：学习设计规格（部件、尺寸等）与性能/需求之间的联合概率关系，再根据需求生成多个可行构型，并同步提供 2D/3D CAD 模型和性能评价。方法最重要的思想是引入 Design Style 变量，把高维混合整数构型搜索转化为固定需求下沿低维连续 style 维度的探索。

# 一句话定位

**deepSPACE 的核心贡献是把“需求—构型”关系扩展为“需求—设计风格—构型”的概率映射，并在固定需求下沿低维 Design Style 维度探索多种离散构型。** 它是一套架构无关的生成式设计方法论，论文没有指定唯一的 GAN、VAE 或扩散网络实现。

## 1. 构型设计为何不等同于普通优化

作者把构型设计视为：给定需求集合 $R$，寻找满足需求的构型集合 $C$。一个构型是否可行，需要同时考虑：

- 组件类别：机翼、尾翼、发动机、机身、结构材料等；
- 连续尺寸：跨度、弦长、位置、厚度等；
- 多学科性能：气动、重量、成本、稳定性、任务能力；
- 离散与连续变量的耦合，以及可能不可微的黑箱分析程序。

作者将可行关系定义为构型与需求笛卡尔积中的一个子集：

$$
\mathcal F
=
\{(c,r)\in C\times R\mid(c,r)\text{ 满足可行性条件}\}.
$$

因此，满足同一需求的构型可能不止一个；反过来，一个设计变量向量也不能脱离对应需求而单独称为“可行”。

论文指出，直接将问题写成混合整数非线性规划（MINLP）有两类问题：

1. **技术问题：** 设计变量包含类别选择和连续尺寸；很多分析是 black-box，没有梯度，也不能合理地对离散变量做连续松弛。对黑箱 MINLP 做全局优化是 NP-hard。
2. **设计过程问题：** 优化器只给出当前目标下的候选结果，设计师难以获得完整 trade-off 图景。需求中途改变时，已有函数评价可能成为沉没成本，也难以帮助团队重新协商需求。

deepSPACE 因而不把目标限定为求某一个最优构型，而是学习更广泛的设计空间，使设计者可以观察同一需求下的多种构型及其性能变化。

## 2. 核心表示：Design Style 变量

传统设计通常直接在构型参数 $C$ 与性能/需求 $R$ 的关系中搜索。对于同一个需求值，性能曲线可能与目标线多次相交，对应多个离散构型。

deepSPACE 引入 Design Style 变量 $Z$：

- $R$：需求或性能目标；
- $C$：构型参数，包括离散组件类别与连续尺寸；
- $Z$：低维、连续的设计风格坐标。

生成模型学习在给定需求和风格下的构型概率分布：

$$
P(C\mid R,Z).
$$

设计者通常查看该分布的最大似然构型：

$$
C^*=\arg\max_C P(C\mid R,Z).
$$

这不是把离散变量简单放松成连续变量。作者特别强调，$Z$ 是一个新的低维设计空间坐标，而不是对混合整数变量的 convex relaxation。直观上，style 像一把“钥匙”：给定需求 $R$，改变 $Z$ 可以切换到不同设计风格；同一风格在需求变化时又可以对应尺寸相近、类别相同的一组构型。

### 2.1 固定需求切片

固定一个需求值 $R_1$，沿 $Z$ 方向取样，就得到满足同一需求的多个设计风格。沿 style 方向移动时，连续尺寸通常在局部平滑变化；当离散构型发生变化时，设计参数可能出现跳变。

这形成两种不同的探索方式：

- **固定需求、扫 style：** 看同一需求下有哪些不同的构型解；
- **固定 style、扫需求：** 看同一类构型如何随需求变化而缩放或调整。

因此，style 轴既帮助发现多种离散构型，也把高维混合整数设计空间压缩成设计者可以理解和可视化的低维路径。

## 3. 沿 Style 维度进行优化

对固定需求 $R_1$，可以沿 style 维度查询生成器，并把每个 style 对应构型的性能评价连成一条目标函数曲线。这样，原本高维、混合整数的搜索被转化为一个一维或低维搜索问题。

论文给出的操作方式：

1. 固定需求 $R_1$；
2. 在 style 空间取一组点；
3. 对每个 style 生成构型，并通过分析模块评价目标函数；
4. 根据性能曲线选出最优或次优候选；
5. 继续查看附近或其他 style 的构型，理解 trade-off。

作者在论文演示中均匀采样 style 维度，再选择性能最高的候选。对于事先不知道目标函数形态的情况，作者建议考虑单变量模拟退火。若目标函数单峰且表现良好，可以考虑梯度型一维搜索；若多峰，局部梯度搜索不一定找到全局最优。

**重要边界：** deepSPACE 不对所有问题承诺全局最优。其效果取决于生成模型是否学到足够准确、覆盖充分的设计空间，以及 style 维度上的目标函数是否易于搜索。

## 4. 生成模型并非论文的固定贡献

作者没有在论文中指定一个唯一的生成模型，而是指出多种模型可以适配 deepSPACE：

- Generative Adversarial Networks（GAN）；
- Variational Autoencoders（VAE）；
- Graph Generators；
- Generative Bayesian Networks（GBN）。

共同要求是能够在给定条件下从概率分布中采样。deepSPACE 关心的是“需求与 style 如何映射到构型分布”，而不是某个特定网络层数、损失函数或去噪算法。

论文还强调生成模型存在 bias-variance trade-off：生成范围越广，模型误差可能越大。对于概念设计，作者认为一定程度的误差可以接受，但模型仍需训练到可接受的精度水平。

## 5. 分析模块与可行性处理

deepSPACE 需要集成工程分析模块。作者列举了 SUAVE、有限元分析（FEA）、计算流体力学（CFD）、手册估算和传统 MDO 工具等。

与部分优化器不同，deepSPACE 被设计为能够容纳不可行的分析结果，例如 NaN 和 infinity。训练数据可以来自稀疏随机采样或已有设计数据；作者把这类过程类比为工程师绘制 carpet plots，但希望在较少样本下更有效地覆盖设计空间。

## 6. 四类示例

### 6.1 梁结构设计

- 分析：Euler–Bernoulli 梁弯曲方程；
- 支承方式：悬臂梁与简支梁；
- 材料：钢、铝和一种黑色碳纤维增强复合材料；
- 截面：空心椭圆、实心椭圆、工字梁、空心矩形、实心矩形；
- 组合：30 种基本材料/截面/支承类别组合，另有宽度、长度、高度、厚度等尺寸变量；
- 需求范围：屈服载荷从 10 N 到 1 GN，屈服时挠度从 100 nm 到 10 m；
- 初始训练：76 个样本。

作者固定屈服载荷为 5,000 lb、最大挠度为 1 mm，沿 style 维度观察多种满足相同需求的梁结构；再固定一个 style 改变需求，观察相同类别梁如何随需求缩放。图 7 展示了不同材料、截面和支承方式的组合。

### 6.2 汽车轮毂设计

- 设计变量包括轮毂覆盖面积、盖板距离/深度/角度、中心深度、drop angle、辐条窗口宽度、材料与辐条数量；
- 气动阻力来自已有 CFD/风洞研究的回归模型；
- 重量通过轮毂厚度和材料强度估算；
- 制造成本由材料、切削量和材料用量估算；
- 总计 10,000 个样本，重量约 3–17 kg，成本约 3–10,000 美元。

作者固定重量为 5 kg、制造成本为 80 美元，沿 style 维度观察多种轮毂形状，再比较其相对基准轮毂的阻力。不同材料、辐条和开口形式产生了不同风格；作者指出局部变化较平滑，但大型拓扑变化处会出现跳变。

### 6.3 飞机概念构型

这是与航空构型设计最相关的案例。

**初始参考构型：**

- Boeing 737 类；
- Boeing 777 类；
- Embraer E-190 类；
- 450 座 BWB；
- Concorde 类超声速飞机。

作者强调这些初始构型并不包含后续生成的所有新布局。系统通过 SUAVE 进行重量估算、重心估算、Vorlax-port VLM、全任务剖面与储备航段仿真、起降距离、工业成本和初始巡航静稳定裕度计算。单次分析约 4 秒（旧款笔记本、并行批次），在 5 个初始飞机样本之外，另使用 204 个可行函数评价训练/探索。

指定需求为：

- 航程 3,000 statute miles，另加 45 min IFR reserve；
- 巡航 Mach 0.88；
- 静稳定裕度 20%；
- 爬升顶点油门 0.9；
- 初始巡航 $C_L=0.3$；
- 起飞场长 1,000 m；
- 载荷 20 t；
- 货舱体积 200 m³。

沿 style 维度采样后，结果从接近传统客机的构型逐步变化为带鸭翼、不同机身长度和高度、简单大后掠机翼及嵌入式发动机等方案。作者同时比较阻力系数与工业成本，并指出二者不一定同步变化。

**论文主动暴露的需求缺口：** 第一个看起来较传统的飞机满足静稳定裕度，但由于问题定义中没有机动性约束，进一步检查发现它稳定但不可机动。作者建议未来将 maneuvering requirement 加入需求集合。这说明生成器只能保证模型明确表达并评价的约束，不能自动补足遗漏的工程需求。

作者在这一案例中明确把目标放在生成多样性，而不是证明某个特定构型的工程可行性或性能最优。

### 6.4 物流网络设计

作者将同一方法扩展到非传统物理系统。案例是美国 hub-and-spoke 物流网络：选择服务城市并决定向各城市分配的运输单元数量。

每个城市的需求因子定义为 $d_i=n_i/P_i$，单位价格按 S 形函数变化：

$$
U_i=\frac{U_{\max}}{2}
\left[1-\tanh\left(10(d_i-0.5)\right)\right].
$$

网络收入由各目标城市的 $U_i n_i$ 求和；空运成本与运输机型、燃油消耗和 TEU 体积/重量相关。作者固定收入为 100 万美元、成本为 50 万美元，展示不同 style 对应的不同网络布局。

该例的意义在于说明 style-space 设计方法并不局限于 CAD 几何，也可用于运营系统的组合设计。

## 7. 与传统优化算法的比较

论文表 1 的定性比较可概括如下：

| 能力 | deepSPACE | 遗传算法 | 模拟退火 | 梯度下降 | MINLP |
|---|---|---|---|---|---|
| 混合整数 | 是 | 是 | 是 | 否 | 是 |
| 黑箱分析 | 是 | 是 | 是 | 是 | 否（按作者表格） |
| 等式约束 | 原生 | 惩罚函数 | 惩罚函数 | 原生 | 原生 |
| 不等式约束 | 惩罚函数 | 惩罚函数 | 惩罚函数 | 原生 | 原生 |
| 全局搜索 | 潜在 | 潜在 | 是 | 仅凸问题 | 是 |
| 设计空间直觉 | 是 | 否 | 否 | 否 | 否 |
| 目标变化后的即时重启 | 是 | 否 | 否 | 否 | 否 |

该表是作者对方法能力的归纳，不应理解为在所有任务和实现下的严格算法复杂度或性能证明。

## 8. 局限与证据边界

1. **不保证全局最优。** style-space 搜索是否可靠取决于模型质量和目标函数形态。
2. **低维 style 的结构需要学习。** 若生成模型未能把相近风格组织到局部连续区域，沿 style 搜索可能不平滑或遗漏重要模式。
3. **概念级误差仍存在。** 作者明确承认生成模型的 bias-variance trade-off，且航空案例更关注多样性，不是某个构型的工程认证。
4. **需求遗漏会生成错误的“可行解”。** 稳定但不可机动的飞机示例说明，未写入需求的约束不会被生成器自动发现。
5. **模型实现未被固定。** 论文没有提供可直接复现的唯一网络结构或统一训练配置；其贡献主要是表示与搜索范式。

## 9. 与 EDEN、BWB DDPM 和 DiffGeo 的区别

| 维度 | EDEN（2023） | deepSPACE（2024） | BWB DDPM（2025） | DiffGeo（2026） |
|---|---|---|---|---|
| 核心表示 | 离散选择树叶节点向量 | 构型 $C$ + 需求 $R$ + style $Z$ | 24 维 BWB 连续几何向量 | 模板网格形变 latent |
| 学习目标 | 性能加权构型概率 | 需求与 style 条件下的构型分布 | 气动系数条件下的几何分布 | 有效几何 latent 分布 |
| 条件机制 | 性能权重进入训练分布 | style 与需求共同索引构型 | $(C_L,C_D,C_M)$ 作为网络条件 | 可微能量梯度在采样时引导 |
| 论文固定架构 | VAE 示例 | 否，架构无关 | 1D U-Net DDPM | LSM + MLP latent diffusion |
| 主要验证对象 | 旋翼材料选择 | 梁、轮毂、飞机、物流 | BWB 几何 | 翼型与压气机叶片几何 |

## 10. 核心图片定位

- **论文中图 1（PDF 第 4 页）**：传统构型参数与需求曲线相交，说明同一需求可能对应多个构型。
- **论文中图 2–4（PDF 第 5–6 页）**：引入 style 维度并建立 $P(C\mid R,Z)$ 的概率映射。
- **论文中图 5–6（PDF 第 7 页）**：固定需求切片和沿 style 维度进行优化的示意。
- **论文中图 9（PDF 第 11 页）**：飞机构型沿 style 变化，同时比较阻力与工业成本。
- **论文中图 11（PDF 第 13 页）**：物流网络在不同 style 下的布局。

## 11. 关联

- [[Configuration Selection via Self-Supervised Performance-Weighted Generative Neural Networks|EDEN]]：性能加权构型分布与 style-space 生成搜索的前后对照。
- [[AI-Based Generative Algorithms applied to the design of Blended Wing Body Aircraft|BWB 条件 DDPM]]：固定 BWB 参数空间中的目标气动条件生成。
- [[Aerodynamic Shape Design Space Exploration with Deep Latent Diffusion Model|DiffGeo]]：可微能量引导的几何潜空间采样。
- [[传统飞行器设计与优化]]。
- [[生成式设计]]。


## 13. 裁切图示（原论文关键页面）

以下图片由上传的论文 PDF 对应页面裁切，保留在 vault 的 `assets` 目录中。

### 图 2–3：Design Style 表示与映射（PDF 第 5 页）

![[assets/deepSPACE Generative AI for Configuration Design Space Exploration/Figure 02-03 - Design Style.png]]

### 图 4：Style-space 设计示意（PDF 第 6 页）

![[assets/deepSPACE Generative AI for Configuration Design Space Exploration/Figure 04 - Style Space.png]]

### 图 5–6：固定需求切片与 style 维度优化（PDF 第 7 页）

![[assets/deepSPACE Generative AI for Configuration Design Space Exploration/Figure 05-06 - Fixed Requirement Optimization.png]]

### 图 9：飞机构型与性能变化（PDF 第 11 页）

![[assets/deepSPACE Generative AI for Configuration Design Space Exploration/Figure 09 - Aircraft Configuration and Performance.png]]

### 图 11：物流网络构型变化（PDF 第 13 页）

![[assets/deepSPACE Generative AI for Configuration Design Space Exploration/Figure 11 - Logistics Network Configuration.png]]
