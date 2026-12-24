---
title: "ShapeAssembly: Learning to Generate Programs for 3D Shape Structure Synthesis"
type: literature-note
status: abstract-reviewed
created: 2026-11-11
updated: 2026-11-11
tags: [program-generation, hierarchical-generation, assembly, 3d-shape, latent-variable-model]
source: "未提供本地 PDF"
---

# ShapeAssembly: Learning to Generate Programs for 3D Shape Structure Synthesis

- **Authors:** R. Jones et al.
- **Venue:** ACM Transactions on Graphics 39(6), 2020
- **Source:** https://doi.org/10.1145/3414685.3417812
- **Evidence:** publisher abstract checked; full paper and supplementary material not yet audited.

# 一句话定位

**[摘要级核查] ShapeAssembly 将三维形状表示为声明长方体部件代理（cuboid proxy）及连接/对称关系的领域专用装配程序（离散操作结构+连续几何变量），在 PartNet 提取的程序上训练层级序列 VAE 并结合可微程序解释器支持点云拟合。摘要报告生成结构具有较好合理性与任务内物理有效性，但长方体代理程序不等同于光滑气动曲面或工程适航约束满足，且摘要未给出跨未见部件拓扑外推保证，全文与补充材料尚未核验。**

## 中文摘要

ShapeAssembly 将三维结构表示为领域专用的装配程序。程序通过声明部件代理并描述部件之间的连接/对称关系来构造形状；程序结构包含离散操作，连续自由变量控制具体几何。作者从 PartNet 数据中提取程序，并训练层级序列 VAE 生成新的装配程序。论文报告生成结构具有较好的合理性和物理有效性，并可通过可微程序解释器拟合点云。

## 方法核心

与直接生成点云或网格不同，模型生成的是“如何组装形状”的程序。可以将其抽象为：

$$
p(\tau,\theta\mid c)=p(\tau\mid c)\,p(\theta\mid \tau,c),
$$

**通俗解释：** 先生成离散装配程序/拓扑结构 $\tau$，再在该拓扑条件下生成程序中的连续几何参数 $\theta$；该分解是对论文方法的概括表达，不应视为论文逐字给出的概率公式。

## 可支持的结论

- 离散结构程序与连续几何参数可以共同描述复杂形状族。
- 层级序列 VAE 可以学习生成结构程序。
- 可微程序解释器使结构程序能够与几何拟合任务连接。

## 局限与不可推出结论

- ShapeAssembly 的 cuboid proxy 与其领域程序不等于飞机气动几何。
- “物理有效”是论文任务与数据集定义下的结论，不等于满足航空器结构、气动、稳定性或适航要求。
- 摘要未给出跨未见部件拓扑外推的理论或实证保证。

## 相关文献

- [[生成式设计]]
- [[GraphRNN Generating Realistic Graphs with Deep Auto-regressive Models|GraphRNN]]
- [[PolyGen An Autoregressive Generative Model of 3D Meshes|PolyGen]]
