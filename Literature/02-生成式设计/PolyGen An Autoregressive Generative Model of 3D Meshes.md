---
title: "PolyGen: An Autoregressive Generative Model of 3D Meshes"
type: literature-note
status: abstract-reviewed
created: 2026-11-11
updated: 2026-11-11
tags: [autoregressive-generation, 3d-mesh, vertices, faces, transformer]
---

# PolyGen: An Autoregressive Generative Model of 3D Meshes

- **Authors:** Charlie Nash, Yaroslav Ganin, S. M. Ali Eslami, Peter Battaglia
- **Venue:** ICML 2020, PMLR 119:7220–7229
- **Source:** https://proceedings.mlr.press/v119/nash20a.html
- **Evidence:** publisher abstract checked; detailed tokenization, factorization and experiment tables not yet audited.

## 中文摘要

PolyGen 直接对三维多边形网格建模，使用自回归 Transformer 依次生成顶点和面，而不是先生成体素或隐式形状。模型支持类别、体素、图像等条件，并通过概率生成表达不确定性。

## 方法核心

将网格写成离散序列，按顺序生成顶点，再生成面连接。概率分解让每一步都依赖之前已生成的几何/拓扑信息。其优势是直接建模 mesh 的连接结构，而不仅是连续坐标。

## 可支持的结论

- 顶点和面连接可以作为自回归生成对象。
- 概率序列建模能够表达多种可能的三维网格。
- 论文报告了可用网格生成和条件重建实验。

## 局限与不可推出结论

- 摘要不足以说明顶点排序、面序列化和网格合法性的全部处理细节。
- 自回归生成不自动保证水密、流形、CAD 可编辑或工程约束。
- 逐顶点与面连接的离散序列化主要面向通用多边形网格，不直接等同于工程参数化曲面表示。

## 相关文献

- [[生成式设计]]
- [[GraphRNN Generating Realistic Graphs with Deep Auto-regressive Models|GraphRNN]]
- [[ShapeAssembly Learning to Generate Programs for 3D Shape Structure Synthesis|ShapeAssembly]]
