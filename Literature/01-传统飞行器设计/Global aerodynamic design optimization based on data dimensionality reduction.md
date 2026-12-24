---
title: "Global aerodynamic design optimization based on data dimensionality reduction"
authors:
  - Yasong Qiu
  - Junqiang Bai
  - Nan Liu
  - Chen Wang
year: 2018
venue: "Chinese Journal of Aeronautics, 31(4): 643-659"
doi: "10.1016/j.cja.2018.02.005"
source: "未提供本地 PDF；原文 https://doi.org/10.1016/j.cja.2018.02.005"
tags:
  - aerodynamic-shape-optimization
  - dimensionality-reduction
  - POD
  - surrogate-model
  - genetic-algorithm
aliases:
  - 基于数据降维的全局气动设计优化
status: read
---

> [!abstract] 摘要翻译
> 在气动优化中，遗传算法等全局优化方法因更有机会获得全局最优解而受到重视。然而，当复杂问题需要大量设计变量时，其计算代价会变得难以承受，因此需要新的全局优化策略。本文将数据降维方法与全局优化相结合，构建一种新的优化系统，以提高传统全局优化的效率。该系统使用**本征正交分解**（Proper Orthogonal Decomposition, POD）降低设计空间维数，同时尽量保留原始设计空间的通用性；还提出一种代理模型样本计算加速方法，在保证足够精度的同时缩短计算时间。作者通过跨声速 RAE2822 翼型和 ONERA M6 机翼优化验证方法：设计变量分别由 20 个降至 10 个、由 42 个降至 20 个。新系统收敛更快，在约为传统方法三分之一的总时间内得到更优设计，显著降低了全局气动设计优化的总体成本。

# 一句话定位

**本文面向跨声速翼型（RAE2822）与三维机翼（ONERA M6）的高维无梯度全局减阻优化，以 FFD 控制点位移为原始输入，双重利用本征正交分解（POD）：在几何侧按约 99% 能量将设计变量压缩为模态系数训练 Kriging+GA 代理闭环，在流场侧用最相似样本流场与 POD-Kriging 预测提供更优 RANS 初场以加速收敛而不替代高保真终值。** **设计变量分别由 `20` 降至 `10` 与由 `42` 降至 `20`，减阻约 `11.2%` 与 `18.2%`，总耗时约缩短 `69.6%`（`6 h 16 min` vs `20 h 35 min`）与 `70.4%`（`71 h` vs `240 h`），但无监督 POD 按几何方差而非气动敏感度排序、超矩形模态界不等价于原可行域且新旧方案未严格控制相同样本数做独立消融。**

## 一句话结论

本文的核心不是单独提出一种新优化器，而是用 POD 同时压缩**几何设计空间**和加速**高保真样本流场求解**，从而让基于 Kriging 代理模型与遗传算法的全局优化在固定计算预算下更快收敛，并得到略优于传统高维优化的结果。

## 问题与动机

气动外形优化的主要矛盾是：

1. **全局搜索能力与计算成本冲突**：遗传算法（Genetic Algorithm, GA）不依赖梯度，更适合多峰问题，但维数增加后种群规模、迭代次数和有效探索难度迅速上升。
2. **高保真评估昂贵**：基于雷诺平均 Navier-Stokes 方程（Reynolds-Averaged Navier-Stokes, RANS）的 CFD 求解占据优化时间的大部分。
3. **代理模型也受维数灾难影响**：设计变量越多，为训练 Kriging 所需的样本数越大，而每个样本仍需 CFD 计算。

论文用 Ackley 多峰函数做先导实验：同一 GA 设置下，5 维约需 1000 次评估接近全局最小值，10 维约需 4000 次；20 维在 10000 次评估后仍难收敛。这一实验用于说明：即使单次函数评估很便宜，维数本身也会显著削弱全局优化效率。

## 方法总览

作者以典型的**基于代理模型的优化**（Surrogate-Based Optimization, SBO）为骨架，加入两个 POD 模块：

- **几何侧降维**：将原始 FFD 控制点变量转换为少量 POD 模态系数；
- **流场侧加速**：使用相似样本流场或 POD-Kriging 降阶模型生成更接近收敛解的 CFD 初场。

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图7_新优化系统流程图.png]]

*论文中图7：新优化系统由设计空间降维、代理建模和遗传算法优化三部分组成。POD 在前两部分承担不同功能。*

### 1. 基础优化系统

典型 SBO 的流程如下：

1. 用**拉丁超立方采样**（Latin Hypercube Sampling, LHS）在设计空间生成初始样本；
2. 对每个样本运行高保真 CFD，得到阻力、俯仰力矩等响应；
3. 训练 Kriging 代理模型，并用独立测试样本计算误差；
4. 在代理模型上运行 GA；
5. 每代将当前最优个体用高保真 CFD 复算，加入训练集以修正代理模型；
6. 直到收敛或性能长期不再改善。

Kriging 将真实响应写成确定性回归项与零均值随机过程之和：

$$
y(\mathbf{x})=f(\mathbf{x})+z(\mathbf{x}),
$$

并通过样本间的相关函数预测未采样点。本文使用**相对均方根误差**（Relative Root Mean Square Error, RRMSE）评价代理模型精度。

### 2. 用 POD 压缩几何设计空间

几何由**自由形变**（Free-Form Deformation, FFD）控制点参数化。对由 LHS 生成的几何快照 $V_i$，先减去均值：

$$
V'_i=V_i-\bar V.
$$

对快照协方差矩阵求特征值与特征向量，得到按能量从高到低排列的 POD 基：

$$
\phi_j=\sum_{i=1}^{N}a_i^{(j)}V'_i.
$$

新的几何由均值形状和前 $M$ 个模态线性组合重构：

$$
V\approx \bar V+\sum_{j=1}^{M}b_j\phi_j,
$$

其中 $b_j$ 取代原 FFD 控制点位移，成为新的设计变量。$M$ 按累计特征值占比选择，论文采用约 99% 的能量阈值。

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图10_前10个POD模态.png]]

*论文中图10：RAE2822 翼型的前 10 个 POD 模态及均值形状。低阶模态表现为较平滑、全局性的厚度或弯度变化，高阶模态包含更多局部起伏。*

#### 模态变量的边界

作者将原始快照投影到 POD 基上，统计每个模态系数在快照集中的最小值和最大值，并把该区间作为 $b_j$ 的优化边界。这样可在降维空间中直接使用 LHS 和 GA。

### 3. 用近似初场加速 CFD 样本计算

这一模块不直接用降阶模型代替最终 CFD，而是只预测一个较好的**初始流场**；随后仍运行完整 RANS 迭代到同一收敛阈值，因此最终输出保持高保真求解器的一致性。

在 RAE2822 的 300 个训练样本中，作者分三阶段计算：

1. **第 1-10 个样本**：从常规初场运行完整 CFD；
2. **第 11-100 个样本**：计算当前翼型与已收敛翼型之间的欧氏距离，选择几何最相似样本的收敛流场作为初场；
3. **第 101-300 个样本**：以前 100 个流场为快照，分别对密度、速度分量和压力做 POD，再用 Kriging 建立“几何参数 → 模态系数”的映射，重构目标样本的近似初场。

流场变量量级不同，因此论文不是将 $\{\rho,u,v,w,p\}$ 拼成一个统一快照，而是对每个物理变量分别提取 POD 模态。

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图12_相似性度量加速残差收敛.png]]

*论文中图12：使用相似样本流场作为初场后，残差约在 400 次迭代达到目标水平，而常规 CFD 约需 3000 次。*

### 4. 遗传算法设置

GA 使用选择、交叉、变异和锦标赛筛选。主要参数为：

- 交叉概率：0.9；
- 变异概率：0.1；
- 翼型算例：种群规模为设计变量数的 5 倍，迭代 50 代；
- 机翼算例：种群 100，迭代 100 代。

因此，几何降维不仅减少代理模型样本需求，也直接减少翼型算例中的种群规模，并提高有限代数内的搜索密度。

## 实验设置与结果

### 1. CFD 与基线验证

- 有限体积 RANS 求解；
- 湍流模型：$k$-$\omega$ **剪切应力输运模型**（Shear Stress Transport, SST）；
- 多重网格加速收敛；
- RAE2822 网格约 83,000 单元；
- ONERA M6 网格约 $6\times10^5$ 单元；
- 计算平台：2 个节点，每节点 12 核 Intel Xeon E5-2620 v3 @ 2.40 GHz。

RAE2822 的 CFD 方法先在 AGARD Case 10 上验证：$Ma=0.75$、$Re=6.2\times10^6$、攻角 $2.72^\circ$，计算压力系数与实验数据吻合，并能捕捉激波位置。

### 2. RAE2822 跨声速翼型优化

#### 优化问题

$$
\min C_D
$$

约束为：

$$
C_L=0.68,\qquad |C_m|\le |C_{m0}|,\qquad t/c\ge 0.1212.
$$

**通俗解释：** 目标是减小阻力系数 $C_D$，同时必须保住指定升力、不能让俯仰力矩超出基准，还要保证翼型厚度至少为弦长的 12.12%；不是单纯把翼型做得越薄越好。

工况：$Ma=0.73$，$Re=6.5\times10^6$。

#### 几何与样本

- 传统空间：20 个可沿 $y$ 方向移动的 FFD 控制点，范围均为 $[-0.02,0.02]$；
- 400 个几何快照用于 POD；
- 前 10 个模态保留超过 99% 的几何能量，设计变量由 20 降至 10；
- 新方法：300 个训练样本、50 个测试样本；
- 传统方法：600 个训练样本、50 个测试样本。

#### 流场加速效果

| 初场方法 | 迭代数 | 时间 | $C_D$ | $|C_m|$ |
|---|---:|---:|---:|---:|
| 常规 CFD | 3000 | 67 s | 0.01369 | 0.08113 |
| 相似样本初场 | 400 | 16 s | 0.01368 | 0.08113 |
| 常规 CFD（另一测试样本） | 3000 | 67 s | 0.01542 | 0.05167 |
| POD-Kriging 初场 | 500 | 20 s | 0.01542 | 0.05167 |

300 个训练样本的总流场计算时间由 6 h 降至 2 h 11 min。POD-Kriging 重构初场本身约需 2.5 s。

#### 代理模型精度

- 10 维 POD 空间：$C_D$ RRMSE 为 2.31%，$C_m$ RRMSE 为 3.16%；
- 20 维 FFD 空间：$C_D$ RRMSE 为 2.14%，$C_m$ RRMSE 为 2.82%。

传统空间的误差略低，但使用了两倍训练样本；新方法以较少样本达到相近精度。

#### 优化结果

| 方法 | $C_L$ | $C_D$ | $|C_m|$ |
|---|---:|---:|---:|
| 基线翼型 | 0.68000 | 0.01169 | 0.09311 |
| 20 个 FFD 变量 | 0.68000 | 0.01040 | 0.08541 |
| 10 个 POD 系数 | 0.68000 | **0.01038** | 0.08802 |

POD 方案相对基线减阻约 11.2%，并在固定 50 代预算内比传统 20 维方案得到略低阻力。其最优翼型前缘半径更小、上表面更平坦，设计工况下上表面激波基本消失。

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图20_RAE2822优化收敛.png]]

*论文中图20：POD 低维空间的代际最优值更早进入稳定区间；高维 FFD 空间中的个体分布更分散。*

#### 计算成本

| 阶段 | 传统 SBO | 新系统 |
|---|---:|---:|
| 代理建模 | 11 h | 2 h 11 min |
| GA 优化 | 9 h 35 min | 4 h 5 min |
| 总时间 | 20 h 35 min | **6 h 16 min** |

总时间降低约 69.6%，约为传统方案的 30%。

### 3. ONERA M6 跨声速机翼优化

#### 优化问题

$$
\min C_D,\qquad C_L=0.271537,\qquad V\ge V_0.
$$

**通俗解释：** 优化 ONERA M6 机翼时，在升力保持指定值且体积不能小于原机翼的前提下，寻找阻力更低的外形。

工况：$Ma=0.8395$，$Re=18.14\times10^6$。

#### 几何与样本

- FFD 体共有 66 个控制点；固定前缘和后缘相关控制点后，剩余 42 个点仅沿 $z$ 方向移动，范围 $[-0.01,0.01]$；
- 1000 个几何快照用于 POD；
- 前 20 个模态保留 99.6% 能量，设计变量由 42 降至 20；
- 传统 SBO：800 个训练样本；
- 新系统：600 个训练样本并使用初场加速；
- 两者各使用 50 个测试样本，阻力预测平均误差在 1 count 内。

#### 优化结果

| 方法 | $C_L$ | $C_D$ |
|---|---:|---:|
| 基线机翼 | 0.271537 | 0.0188853 |
| 42 个 FFD 变量 | 0.271537 | 0.0156268 |
| 20 个 POD 系数 | 0.271537 | **0.0154548** |

POD 方案相对基线减阻约 18.2%，传统方案约 17.3%。截面压力分布显示两种优化均显著削弱激波，而 POD 方案几乎消除了基线上的 $\lambda$ 激波结构。

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图28_ONERA_M6优化收敛.png]]

*论文中图28：在相同 100 代预算下，20 维 POD 空间比 42 维 FFD 空间更快达到更低阻力。*

![[assets/Global aerodynamic design optimization based on data dimensionality reduction/论文中图30_ONERA_M6激波对比.png]]

*论文中图30：基线机翼存在明显激波；FFD 优化后激波减弱；POD 优化后的激波最弱。*

#### 计算成本

| 阶段 | 传统 SBO | 新系统 |
|---|---:|---:|
| 代理建模 | 225 h | 60 h |
| GA 优化 | 15 h | 11 h |
| 总时间 | 240 h | **71 h** |

总时间降低约 70.4%，约为传统方案的 29.6%。节省主要来自代理模型训练样本减少以及样本 CFD 的初场加速，而不是 GA 本身。

## 关键贡献

1. **双重使用 POD**：同一类降维工具分别用于几何变量压缩和流场初值重构，覆盖了 SBO 中“搜索维数高”和“样本评估贵”两个主要瓶颈。
2. **保持高保真终值**：POD-Kriging 只提供初场，不替代最终 RANS 收敛解，使降阶误差不会直接成为气动力输出误差。
3. **完整的全局优化闭环**：将 FFD、LHS、Kriging、GA、在线高保真校正与初场加速组合成可执行流程，并在二维与三维跨声速问题上验证。
4. **固定预算下的搜索优势**：实验显示降维不仅减少样本数，还使 GA 在有限种群与代数内更容易找到低阻力区域。

## 局限与需要谨慎理解的地方

1. **POD 优化的是几何方差，不是气动目标相关性**。模态按快照几何能量排序，不能自动保证低能量模态对阻力不重要。论文由奇偶模态特征值进一步推断“上表面对目标函数贡献更大”，但该结论仅由几何协方差并不能严格推出，除非快照分布或响应信息被显式纳入。
2. **99% 能量阈值是经验选择**。论文没有系统比较不同模态数对可达最优值、代理精度和鲁棒性的影响，也没有验证被截断模态是否包含关键局部激波控制形变。
3. **降维空间与原始可行域并非严格等价**。各模态系数分别取训练快照中的最小/最大值后形成超矩形，组合出的系数向量可能未在原始快照中共同出现；论文没有给出重构形状始终满足原 FFD 边界和几何光顺性的严格证明。
4. **几何相似不等于流场相似**。欧氏距离没有显式考虑激波拓扑、边界层状态或气动力敏感区；在跨流态或几何差异较大时，选出的“最近”流场可能反而导致收敛变慢。论文通过第三阶段 POD 初场缓解，但未提供失败率统计。
5. **测试规模有限**。验证集中在单设计工况的 RAE2822 和 ONERA M6，未考察多工况、鲁棒优化、分离流、非定常流或更复杂约束。
6. **公平性仍有讨论空间**。新旧方法使用不同的训练样本数和翼型种群规模；这符合“总体效率”比较目标，但难以单独分离降维、样本数减少、初场加速各自贡献。

## 启发

- **对高维气动优化，先压缩可搜索的几何自由度，再设计代理模型，通常比直接在原变量上堆样本更有效。**
- **ROM 作为求解器预条件器或初值生成器**，比完全替代高保真模型更稳健：它将数据驱动模型的任务从“精确预测最终解”降低为“进入正确吸引域并减少迭代”。
- 可将无监督 POD 替换或增强为带目标信息的降维，例如主动子空间、偏最小二乘、监督式自编码器或基于气动力梯度的子空间，以避免“高几何能量但低气动价值”的模态排序问题。
- 对含激波问题，可按流态聚类后建立局部 POD 基，或使用非线性流形方法，减少单一线性子空间对移动间断的表示困难。
- 更严格的消融实验应分别固定样本数、GA 评估预算与初场策略，以量化“降维”“代理训练样本减少”“CFD 初场加速”的独立收益。

## 文献脉络

1. **Ghisu 等：用主成分分析压缩设计变量**  
   该工作将主成分分析（Principal Component Analysis, PCA）用于设计优化加速，代表了“从已有设计数据中寻找主导变化方向，再在低维空间优化”的路线。本文延续这一思想，但把 POD 应用于气动几何快照，并在二维和三维外形上构造显式模态变量。[^ghisu]

2. **Toal 等：用 POD 做几何过滤**  
   Toal 等不是简单保留所有低阶模态，而是用 POD/Kriging 识别并过滤性能较差的几何，从而缩小需要探索的区域。该路线强调“利用数据塑造设计空间”。本文则强调“保持原设计空间主要几何变化的同时减少坐标维数”，目标更偏向提高 GA 与代理模型的计算效率。[^toal]

3. **Qiu 与 Bai：POD-Kriging 预测变几何稳态流场**  
   该前期工作用 POD 基线性叠加流场，并用 Kriging 从几何参数预测模态系数，避免直接做传统 POD-Galerkin 投影。本文将这一模型从“独立的流场预测器”改造成 CFD 初场生成器：即使近似流场在激波位置上不完全准确，后续完整 CFD 仍可收敛到高保真解。[^qiubai]

**作者方法脉络**：设计空间 PCA/POD 降维 → POD 几何筛选与低维搜索 → POD-Kriging 流场重构 → 本文把几何降维和流场初值加速统一进同一个全局 SBO 闭环。

## 关联

- [[Aerodynamic design via control theory]]：梯度/伴随方法在大量设计变量下计算梯度高效，但更偏局部优化；本文代表无梯度全局优化通过降维降低成本的另一条路线。
- [[High-dimensional efficient global optimization using both random and supervised embeddings]]：后续高维全局优化会进一步使用随机或监督嵌入；与本文无监督 POD 相比，监督嵌入可直接利用目标函数信息。
- 气动外形优化
- 本征正交分解
- Kriging代理模型
- 降阶模型
- 遗传算法
- 自由形变参数化

[^ghisu]: T. Ghisu, G. Parks, J. Jarrett, P. Clarkson, *Accelerating Design Optimization Via Principal Components Analysis*, DOI: 10.2514/6.2008-5855.
[^toal]: D. J. J. Toal, N. W. Bressloff, A. J. Keane, C. M. E. Holden, *Geometric Filtration Using Proper Orthogonal Decomposition for Aerodynamic Design Optimization*, DOI: 10.2514/1.41420.
[^qiubai]: Y. Qiu, J. Bai, *Stationary flow fields prediction of variable physical domain based on proper orthogonal decomposition and kriging surrogate model*, DOI: 10.1016/j.cja.2014.12.017.

## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|气动优化与设计空间探索]] · [[生成式设计|几何表示与性能条件生成]]

**重点关联**：

- **搜索降维**：[[SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN|SURROOPT A GENERIC SURROGATE-BASED OPTIMIZATION CODE FOR AERODYNAMIC AND MULTIDISCIPLINARY DESIGN]] — 优化算法闭环与设计空间降维可以互补。
- **几何降维对照**：[[Data-driven surrogate model for aerodynamic design using separable shape tensor method|Data-driven surrogate model for aerodynamic design using separable shape tensor method]] — 线性 POD 基底与 Grassmann/仿射解耦参数化。
- **优化降维对照**：[[High-dimensional efficient global optimization using both random and supervised embeddings|High-dimensional efficient global optimization using both random and supervised embeddings]] — 物理形状 POD 与高维黑箱随机/监督嵌入不同。
