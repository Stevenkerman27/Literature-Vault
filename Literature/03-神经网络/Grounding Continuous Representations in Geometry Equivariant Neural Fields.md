---
title: "Grounding Continuous Representations in Geometry: Equivariant Neural Fields"
type: literature-note
status: abstract-reviewed
created: 2026-11-11
updated: 2026-11-11
tags: [equivariance, neural-fields, geometry, conditional-generation, latent-representation]
source: "未提供本地 PDF"
---

# Grounding Continuous Representations in Geometry: Equivariant Neural Fields

- **Authors:** David Wessels, David Knigge, Riccardo Valperga, Samuele Papa, Sharvaree Vadgama, Efstratios Gavves, Erik Bekkers
- **Venue:** ICLR 2025
- **Source:** https://proceedings.iclr.cc/paper_files/paper/2025/hash/95a704bd2fdf8ef8242b4adcc7ce3c93-Abstract-Conference.html
- **arXiv:** https://arxiv.org/abs/2406.05753
- **Evidence:** publisher abstract and arXiv abstract checked; full mathematical construction not yet audited.

# 一句话定位

**[摘要级核查] Equivariant Neural Fields（ENFs）用带空间位置与方向的几何特征点集替代条件神经场的单一全局潜向量，并通过几何感知 cross-attention 强制潜表示与连续场满足一致的空间变换等变规律，以弥补全局潜变量缺乏局部性与方向推理能力的缺陷并在分类、重建与生成等任务上报告改进。** **边界前提：全文群作用、特征表示类型与理论误差界尚未审计；等变性仅保证指定几何对称性（不自动保障物理/装配合法性），在存在重力或来流方向等固定外部坐标语义的问题中不能直接套用无限制 $\mathrm{SE}(3)$ 等变假设。**

## 中文摘要

本文提出 Equivariant Neural Fields（ENFs），针对条件神经场中 latent 缺少显式几何结构的问题，引入几何感知的 cross-attention，使潜变量成为带空间位置和方向信息的特征点集。其目标是让潜表示与连续场之间具有一致的变换规律：几何场发生变换时，latent 也按相应规律变换，反之亦然。作者将这种结构用于分类、分割、预测、重建和生成等任务。

## 方法核心

传统 conditional neural field 通常用一个全局 latent 向共享 neural field 解码器提供条件。ENF 则让 latent 本身带有几何位置/方向，使用 geometry-informed cross-attention 将 latent 点集映射到连续场。其核心不是单纯增加注意力层，而是明确规定 latent 与空间变换之间的关系。

## 可支持的结论

- 纯全局 latent 可能缺少精细几何推理所需的局部性与方向信息。
- 几何等变 latent 可以在表示中保留局部几何模式。
- 作者报告了跨多个任务的实验改进，包括生成建模。

## 局限与不可推出结论

- 摘要不提供完整群作用、特征表示类型、定理假设或具体误差界。
- 等变性只保证对指定变换的结构一致性，不自动保证物理、结构或装配合法。
- 对于存在外部方向场或固定坐标系语义（如重力、来流方向）的问题，不能直接套用无限制的 SE(3) 等变假设。

## 相关文献

- [[神经网络与物理场算子]]
- [[Neural Operator Learning Maps Between Function Spaces|Neural Operator]]
