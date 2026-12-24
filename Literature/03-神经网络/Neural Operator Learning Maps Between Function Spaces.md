---
title: "Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs"
type: literature-note
status: abstract-reviewed
created: 2026-11-11
updated: 2026-11-11
tags: [neural-operator, universal-approximation, function-spaces, discretization-invariance, PDE]
source: "未提供本地 PDF"
---

# Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs

- **Authors:** Nikola Kovachki, Zongyi Li, Burigede Liu, Kamyar Azizzadenesheli, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar
- **Venue:** JMLR 24(89), 2023
- **Source:** https://jmlr.org/papers/v24/21-1524.html
- **Evidence:** journal abstract checked; full 97-page paper is available but theorem details have not yet been independently audited.

# 一句话定位

**[摘要级核查] Neural Operator 将神经网络推广为函数空间间的算子映射 $\mathcal{G}:\mathcal{X}\to\mathcal{Y}$，通过组合线性积分算子（图、多极图、低秩或 Fourier 参数化）与非线性激活实现离散化不变的参数共享，并证明了连续非线性算子的通用逼近定理。** **边界前提：97 页全文定理假设与误差界细节尚未独立审计；连续算子通用逼近不等价于离散拓扑生成通用逼近、分布外几何泛化或有限样本真实 CFD 精度保证。**

## 中文摘要

本文将神经网络从有限维向量映射推广到函数空间之间的映射，提出 Neural Operator。其结构由线性积分算子和非线性激活组合而成，并证明在论文条件下可以逼近连续非线性算子。论文还强调离散化不变性：同一组参数可以作用于不同离散分辨率的函数表示。

## 数学对象

传统网络学习 $f:\mathbb{R}^n \to \mathbb{R}^m$。神经算子学习的是函数空间到函数空间的映射：

$$
\mathcal{G}:\mathcal{X}\to\mathcal{Y},\qquad u(\cdot)\mapsto v(\cdot).
$$

**通俗解释：** 神经算子把输入函数（例如几何形状、边界条件或初始场）直接映射到输出函数（例如空间物理场），从而可在不同离散网格分辨率上共用同一套网络参数。

## 可支持的结论

- Neural Operator 框架具有连续算子通用逼近定理。
- 论文提出图、多极图、低秩和 Fourier 等参数化。
- 参数共享的算子形式旨在跨不同离散分辨率工作。

## 局限与不可推出结论

- 算子通用逼近不是离散拓扑生成的通用逼近。
- 不同网格上的离散化不变性不等于跨离散结构或分布外几何的泛化。
- 定理不保证有限训练样本下的精度、训练收敛、稳定性或真实 CFD 精度。

## 与 Transolver 的联系

[[Does Transolver really need a Transformer|Does Transolver Really Need a Transformer?]] 把 slice-deslice 看作低秩非局部积分算子，并使用 averaging neural operator 的理论解释其通用性。该结论针对连续物理场算子，而非离散拓扑或条件生成分布。

## 相关文献

- [[神经网络与物理场算子]]
- [[Does Transolver really need a Transformer|Does Transolver Really Need a Transformer?]]
