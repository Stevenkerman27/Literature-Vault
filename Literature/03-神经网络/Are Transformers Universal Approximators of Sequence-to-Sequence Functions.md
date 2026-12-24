---
title: "Are Transformers Universal Approximators of Sequence-to-Sequence Functions?"
authors: ["Chulhee Yun", "Srinadh Bhojanapalli", "Ankit Singh Rawat", "Sashank J. Reddi", "Sanjiv Kumar"]
year: 2020
venue: "International Conference on Learning Representations (ICLR)"
doi: ""
tags: [transformer, universal-approximation, permutation-equivariance, sequence-modeling]
status: abstract-reviewed
source: "未提供本地 PDF；https://openreview.net/forum?id=ByxRM0Ntvr"
url: "https://research.google/pubs/are-transformers-universal-approximators-of-sequence-to-sequence-functions/"
---

# 核心摘要

> [!abstract] 原文摘要翻译
> 尽管 Transformer 已广泛用于自然语言处理，其表达能力仍需要理论刻画。作者证明：Transformer 能通用逼近具有紧支撑的连续排列等变序列到序列函数。进一步加入位置编码后，模型可在紧致域上通用逼近任意连续序列到序列函数。证明还揭示 self-attention 与逐位置前馈网络在通用逼近中的不同作用：固定宽度的 self-attention 层能够计算上下文映射，是通用逼近的重要组成。

# 一句话定位

**[摘要级核查] 本文从表达能力理论刻画了 Transformer 架构（固定宽度 self-attention 构造上下文映射 + 逐位置 FFN 执行非线性变换）的通用逼近边界：无位置编码时可通用逼近紧支撑连续排列等变序列到序列函数，加入位置编码后可扩展至紧致域上的任意连续序列到序列映射。** **边界前提：全文证明中的层数、宽度、头数与激活函数技术假设尚未独立审计，且存在性通用逼近不保证有限样本可训练性、组合泛化或无序集合下绝对位置编码的置换不变性。**

## 1. 问题与动机

Transformer 的经验成功并不自动说明它适合任意结构化生成任务。本文研究的是给定序列输入、输出同长度序列的连续映射，以及在置换输入时输出相应置换的等变性质。

## 2. 方法与理论结论（摘要级）

论文给出 Transformer 的通用逼近结论：
- 无位置编码时，模型对应排列等变的序列到序列映射；
- 使用位置编码后，可解除该结构限制，在紧致输入域上逼近一般连续序列映射；
- self-attention 负责构造上下文相关映射，FFN 负责逐位置非线性变换，两者作用不同。

本笔记目前只核对了公开摘要和论文元数据，尚未核对完整证明中的层数、宽度、头数、激活函数等技术假设，因此不把摘要结论扩写成更强的无条件定理。

## 3. 实验与证据边界

公开摘要将贡献定位为表达能力理论分析，并提及基于证明启发的替代架构实验；当前尚未核验论文全文中的具体实验设置与数字。

## 4. 局限

- 该定理说明在特定假设下存在足够强的 Transformer，不说明常用小模型在有限数据下容易训练。
- 位置编码会把排列等变问题变成顺序敏感问题；对无天然顺序的集合元素，引入绝对位置编码会带来编号依赖。
- 通用逼近不保证对未见组合结构的组合泛化（compositional generalization）。

## 5. 关联

- [[Universal Approximation of Functions on Sets]]
- [[神经网络与物理场算子]]
- [[GraphRNN Generating Realistic Graphs with Deep Auto-regressive Models]]
