---
title: "Universal Invariant and Equivariant Graph Neural Networks"
type: literature-note
status: abstract-reviewed
created: 2026-11-11
updated: 2026-11-11
tags: [graph-neural-network, permutation-equivariance, universal-approximation, variable-size-graphs]
source: "未提供本地 PDF"
---

# Universal Invariant and Equivariant Graph Neural Networks

- **Authors:** Nicolas Keriven, Gabriel Peyré
- **Venue:** NeurIPS 2019
- **Source:** https://proceedings.neurips.cc/paper/2019/hash/ea9268cb43f55d1d12380fb6ea5bf572-Abstract.html
- **arXiv:** https://arxiv.org/abs/1905.04943
- **Evidence:** abstract and publisher summary checked; theorem hypotheses and proof not yet independently audited.

# 一句话定位

**[摘要级核查] 本文研究图神经网络在节点重标号对称下的置换不变（图级）与置换等变（节点级）通用逼近理论，通过等变线性算子、逐点非线性与高阶张量化构造出可跨变规模图共享参数的通用逼近网络族。** **边界前提：全文定理的图类别、连续性、紧集、张量阶数及宽度条件尚未独立审计；高阶张量表示复杂度随阶数剧增，且通用函数逼近不自动保证有限样本泛化、图拓扑分布生成质量或工程约束可行性。**

## 中文摘要

本文研究图神经网络的置换不变与置换等变表达能力，并给出相应的通用逼近定理。置换不变表示节点重排不改变图级输出；置换等变表示节点重排时，节点级输出按同样方式重排。作者指出，通过适当的等变线性算子、逐点非线性和输出线性算子，可以构造具有通用逼近性质的网络；论文还讨论了不同于固定节点数设置的变规模图，并报告单一参数集可以对不同规模图上的目标函数进行一致逼近。

## 方法与理论对象

目标不是普通的序列函数，而是图输入上的函数，并要求其尊重节点重标号对称性。网络由等变线性变换、逐点非线性以及不变或等变输出映射组合而成。论文摘要特别指出，高阶张量化是获得某些通用性结果的重要路线；作者进一步给出等变情形的扩展。

## 可支持的结论

- 图级预测应对节点编号置换不变。
- 节点级预测应对节点编号置换等变。
- 在论文规定的网络类别和假设下，存在通用逼近结果。
- 论文报告了跨不同图规模共享参数的逼近结论。

## 局限与不可推出结论

- 摘要不足以复述完整定理的图类别、连续性、紧集、张量阶数及宽度条件；这些必须在精读正文后补齐。
- 通用逼近不等于有限样本泛化、优化可训练性或工程约束可行。
- 变规模图的函数逼近不自动意味着模型能生成正确的图拓扑或正确的图分布。
- 高阶张量表示在理论上具有充分性，但其计算与内存复杂度随阶数快速增长。

## 相关文献

- [[神经网络与物理场算子]]
- [[Universal Approximation of Functions on Sets|Deep Sets 集合逼近]]
- [[GraphRNN Generating Realistic Graphs with Deep Auto-regressive Models|GraphRNN]]
