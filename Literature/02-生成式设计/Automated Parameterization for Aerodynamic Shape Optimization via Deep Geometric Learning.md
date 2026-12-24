---
title: "Automated Parameterization for Aerodynamic Shape Optimization via Deep Geometric Learning"
authors: [Zhen Wei, Aobo Yang, Jichao Li, Michaël Bauerheim, Rhea P. Liem, Pascal Fua]
year: 2025
venue: "AIAA Journal, 63(12), 5430–5447"
doi: "10.2514/1.J065203"
url: "https://doi.org/10.2514/1.J065203"
source: "未提供本地 PDF；作者接受稿：https://spiral.imperial.ac.uk/entities/publication/0edd6ce1-6083-4066-a8d5-2a677383f74a"
status: abstract-reviewed
tags: [literature, deep-geometric-learning, geometric-parameterization, aerodynamic-shape-optimization, mesh-deformation]
---

> [!abstract] 摘要译述
> 本文提出 DeepGeo，一种基于神经网络的深度几何映射方法，用于自动建立气动形状优化参数化。它希望减少传统参数化对人工调参和专业经验的依赖，同时允许较大形状变形并保持全局表面平滑。该方法集成 CFD 网格变形，在二维圆形、CRM 机翼和 BWB 飞机案例中验证，取得与先进自由形变方法相当的优化结果。

# 一句话定位

**[摘要级核查] 本文提出深度几何映射方法 DeepGeo，面向气动外形优化与 CFD 网格变形自动构建允许大变形且保持全局表面平滑的连续几何参数化，在二维圆形、CRM 机翼和 BWB 飞机三类案例上取得与先进自由形变方法相当的优化效果；但仅限于固定拓扑下的连续形状修改（不含可变部件离散拓扑生成），且具体网络结构、网格规模与耗时尚未审计全文。**

# 方法与实验（公开摘要范围）

DeepGeo 的目标不是从飞机任务条件直接生成任意布局，而是自动学习一种可用于形状修改的几何参数化，并把几何变形传递给 CFD 网格。公开摘要列出的三个案例分别为二维圆形、CRM 机翼和 BWB 外形，使用相同参数化设置验证适用性。

# 局限与证据边界

当前依据期刊摘要和机构库元数据建立，尚未在本笔记中逐页核对作者接受稿的完整公式和实验表。因此具体网络结构、网格节点数和优化耗时不作推断。其多案例验证的是同一连续参数化框架在多种给定外形上的适用性，不涉及可变部件拓扑的离散生成。

# 关联

- [[生成式设计]]
- [[Scalable Parameterization of Aerodynamic Shapes Using Deep-Learning-Based Geometric Compression]]
