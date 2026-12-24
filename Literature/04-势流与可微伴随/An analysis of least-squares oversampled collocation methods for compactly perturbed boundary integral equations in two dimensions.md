---
title: "An analysis of least-squares oversampled collocation methods for compactly perturbed boundary integral equations in two dimensions"
authors:
  - "Georg Maierhofer"
  - "Daan Huybrechs"
year: 2022
venue: "Journal of Computational and Applied Mathematics, 416, 114500"
doi: "10.1016/j.cam.2022.114500"
url: "https://doi.org/10.1016/j.cam.2022.114500"
source: "D:/3D/Projects/Papers/04-势流与可微伴随/Maierhofer2022_LeastSquaresOversampledCollocationBIE.pdf"
status: read
tags:
  - boundary-integral-equations
  - boundary-element-method
  - oversampled-collocation
  - least-squares
  - galerkin-method
  - potential-flow
  - convergence-analysis
---

> [!abstract] 摘要译述
> 在先前研究（Maierhofer & Huybrechs, 2022, *Adv. Comput. Math.*）中，作者证明了最小二乘过采样能够改善特定伪微分形式边界积分方程配置法的收敛性，其核心机制是该离散方法在适当意义下近似于 Bubnov–Galerkin 方法。本文将该收敛性分析推广到积分算子受到紧算子 $\mathcal{K}$ 扰动的情形，其中 $\mathcal{K}: H^p \to H^q$ 对任意 $p, q \in \mathbb{R}$ 均为周期 Sobolev 空间上的连续映射。相较未扰动情形，离散 Bubnov–Galerkin 正交条件中的检验函数与试探函数同时被扰动，导致分析显著复杂化。作者建立的新微扰分析证明，先前的最优收敛阶与充分过采样率结论在更一般的紧扰动情形下依然成立。由此，该分析首次完整解释了二维任意光滑 Jordan 曲线上 Laplace 方程间接边界积分公式采用最小二乘过采样配置法的优势，并得到了数值实验的精确验证。

# 一句话定位

**本文把二维边界积分方程（BIE）最小二乘过采样配置法的超收敛误差估计从“纯常系数伪微分算子 $V_0$”推广到“紧扰动算子 $V = V_0 + \mathcal{K}$”，从而严格覆盖了二维任意光滑闭合曲线上的 Laplace 内/外问题（含不可压势流绕流与定常热传导）。**

## 1. 问题与动机

求解边界积分方程（Boundary Integral Equations，BIE）的数值方法主要分为两类：

- **Galerkin 方法**：在弱形式下将残差投影到试探空间正交，具有优异的鲁棒性与超收敛（负 Sobolev 范数高阶收敛）特性，但需要双重积分装配，计算与实现成本较高。
- **配置法（Collocation Method）**：仅在有限个配置点上强行满足方程，积分评估次数显著更少、实现简单，但传统等点数配置（$M = N$）往往伴随鲁棒性下降与收敛阶损失。

近年来，**最小二乘过采样配置法（Least-Squares Oversampled Collocation）**通过在边界上布置比自由度数 $N$ 更多的配置点 $M \ge N$，形成超定矩形线性系统并在最小二乘意义下求解，兼具配置法的简单性与类似 Galerkin 的高阶收敛性质。然而，作者先前发表在 *Adv. Comput. Math.*（2022）的理论仅覆盖具有精确傅里叶对角形式的伪微分算子 $V_0$（等价于圆周上的模型算子），无法直接解释工程上更常见的**任意光滑闭合曲线上的边界积分算子** $V = V_0 + \mathcal{K}$。

此外，传统用于 Galerkin/qualocation（拟配置法）的 Arnold–Wendland 标准紧扰动论证仅处理右端试探算子扰动，无法直接适用于**检验函数与试探函数同时出现扰动**的离散最小二乘正交条件。本文的核心任务就是填补这一理论缺口。

## 2. 数学模型与过采样配置离散

### 2.1 算子与周期 Sobolev 空间设定

考虑单位周期区间 $I = [0, 1)$ 上的积分方程：

$$
Vu = f,
$$

**通俗解释：** 给定边界上的已知右端函数 $f$（例如边界温度或法向速度条件），求解未知的边界密度函数 $u$（例如单层源汇或偶极子密度），$V$ 是将未知密度映射为边界响应的积分算子。

其中 $V: H^{p+\alpha}([0,1)) \to H^{p-\alpha}([0,1))$ 对给定阶数 $\alpha \in \mathbb{R}$ 及任意 $p \in \mathbb{R}$ 为连续同构。周期 Sobolev 空间 $H^s$ 的范数通过傅里叶系数 $\hat{g}_m = \int_0^1 e^{-2\pi i m t} g(t)\,dt$ 定义：

$$
\|g\|_s^2 = \sum_{m\in\mathbb{Z}} [m]^{2s} |\hat{g}_m|^2, \qquad [m] := \begin{cases} 1, & m = 0, \\ |m|, & m \neq 0. \end{cases}
$$

**通俗解释：** $H^s$ 范数按频率对函数的傅里叶分量加权。$s > 0$ 时惩罚高频分量（衡量光滑性）；$s < 0$ 时压低高频权重（负 Sobolev 范数），常用于衡量积分后的宏观物理量或远场势函数的误差。

试探空间 $S_N$ 取均匀网格 $\{0, 1/N, \dots, (N-1)/N\}$ 上 $1$-周期、$d-1$ 次连续可微的 $d$ 次最光滑周期 B 样条空间（smoothest splines），自由度为 $N$，并满足相容性条件 $d > 2\alpha$（保证基函数作用后在配置节点处无奇异发散）。

### 2.2 过采样最小二乘形式与离散内积

在 $M \ge N$ 个等距配置点 $\{m/M\}_{m=0}^{M-1}$ 上组装超定系统 $A\mathbf{x} = \mathbf{b}$，其中 $A_{i,j} = (V\chi_j)(i/M)$、$b_i = f(i/M)$。引入离散双线性形式：

$$
\langle f, g \rangle_M := \frac{1}{M}\sum_{m=0}^{M-1} \overline{f\!\left(\frac{m}{M}\right)}\, g\!\left(\frac{m}{M}\right).
$$

**通俗解释：** 这相当于用 $M$ 点梯形数值求积去近似连续的 $L^2$ 内积 $\int_0^1 \overline{f(t)}g(t)\,dt$。点越多，它越接近真正的连续内积。

最小二乘解 $u_N^{(M)} \in S_N$ 等价于满足如下离散正交条件：

$$
\left\langle V\chi_N,\, V u_N^{(M)} \right\rangle_M = \langle V\chi_N,\, V u \rangle_M, \qquad \forall \chi_N \in S_N.
$$

**通俗解释：** 最小二乘解要求离散残差 $V(u_N^{(M)} - u)$ 在 $M$ 个采样点上与所有基函数经 $V$ 映射后的像 $V\chi_N$ 正交，相当于把常规配置法转写成了带数值求积的离散 Bubnov–Galerkin 弱形式。

### 2.3 两类典型 $V = V_0 + \mathcal{K}$ 边界积分算子

对任意 $C^\infty$ 闭合 Jordan 曲线 $\partial\Omega$（参数化 $z: [0,1) \to \mathbb{R}^2$，且 $z'(t)\neq 0$），Laplace 方程的两类经典边值问题均可化为 $V = V_0 + \mathcal{K}$：

1. **内部 Dirichlet 问题（单层势算子 $\mathcal{S}$，阶数 $2\alpha = -1$）**：
   $$
   \mathcal{S}u(s) = \int_0^1 \frac{1}{2\pi}\log|z(t)-z(s)|\,u(t)\,dt = f(z(s)),
   $$
   **通俗解释：** 在边界上分布未知单层密度 $u$，使其诱导的势函数在边界上恰好等于给定值 $f$；提取出与圆周相同的对数弱奇异主部 $\mathcal{S}_0$ 后，剩余核函数光滑（$C^\infty$），构成紧扰动 $\mathcal{K}_1$。
2. **外部 Neumann 问题（伴随双层算子 $-\frac{1}{2}\mathcal{I} + \mathcal{D}^*$，阶数 $2\alpha = 0$）**：
   $$
   -\frac{1}{2}v(s) + \frac{1}{2\pi}\int_0^1 \frac{n(s)\cdot(z(t)-z(s))}{|z(t)-z(s)|^2}\,v(t)|z'(t)|\,dt = g(z(s)),
   $$
   **通俗解释：** 对应不可压无旋势流绕过闭合障碍物时的法向无穿透边界条件（$g = -n \cdot U_\infty$）。利用法向量与切向量正交（$n(s)\cdot z'(s) = 0$）做泰勒展开，可见核函数在 $s=t$ 处分子分母的 $(t-s)^2$ 消去，核函数全局 $C^\infty$ 光滑，因此 $\mathcal{D}^*$ 本身就是紧算子，主部为 $-\frac{1}{2}\mathcal{I}$。

## 3. 核心理论方法与收敛定理

### 3.1 紧扰动的双侧耦合难点

将 $V = V_0 + \mathcal{K}$ 改写为 $V = (\mathcal{I} + \tilde{\mathcal{K}})V_0$（其中 $\tilde{\mathcal{K}} := \mathcal{K}V_0^{-1}$ 依然将任意 $H^p$ 连续映射到 $H^q$）。代入离散正交条件后得到：

$$
\left\langle (\mathcal{I}+\mathcal{K})V_0\chi_N,\, (\mathcal{I}+\mathcal{K})V_0 u_N^{(M)} \right\rangle_M = \left\langle (\mathcal{I}+\mathcal{K})V_0\chi_N,\, (\mathcal{I}+\mathcal{K})V_0 u \right\rangle_M.
$$

**通俗解释：** 与经典的单侧扰动不同，因为最小二乘需要把 $V$ 同时作用在检验函数（内积左侧）和试探解（内积右侧），扰动项 $\mathcal{K}$ 同时出现在内积两端。

为把左侧的 $\mathcal{K}$ 转移到右侧以便复用无扰动结果，作者引入衡量“离散伴随偏差”的双线性误差泛函 $\epsilon$：

$$
\epsilon(\chi_N, \tilde{b}) := \left\langle V_0\chi_N,\, \mathcal{K}^* V_0 \tilde{b} \right\rangle_M - \left\langle \mathcal{K} V_0\chi_N,\, V_0 \tilde{b} \right\rangle_M.
$$

**通俗解释：** 在连续 $L^2$ 内积下，根据伴随算子定义 $\mathcal{K}^*$ 可无损从左侧移到右侧，此时 $\epsilon \equiv 0$；但在 $M$ 点离散采样下会产生高频混叠（aliasing），$\epsilon$ 精确刻画了离散伴随与连续伴随的差值。

### 3.2 主定理（Theorem 2）

通过把傅里叶级数拆分为低频（与精确 $L^2$ 内积严格抵消）与高频混叠余项（由 $\mathcal{K}$ 的任意阶光滑化性质压制），作者首先建立先验微扰估计（Proposition 1），再分两步（先扰动检验函数 Claim 1，再扰动右端算子）证明了主定理：

$$
\left\| u_N^{(M)} - u \right\|_{4\alpha - (d+1)} \le C \left( M^{2\alpha - (d+1)} + N^{4\alpha - 2(d+1)} \right) \|u\|_{d+1}, \qquad \forall M \ge N \ge N_0.
$$

**通俗解释：** 这条核心不等式完整刻画了自由度数 $N$ 与过采样点数 $M$ 对误差的协同控制：
- **不显著过采样（$M = JN$，线性过采样）**：收敛阶由前一项主导，为 $\mathcal{O}(N^{2\alpha - (d+1)})$；但只要 $1 \le J \lesssim N$，增大线性过采样倍数 $J$ 会使误差常数以 **$J^{2\alpha - (d+1)}$ 的高次幂快速下降**，而计算成本仅随 $J$ 线性增加。
- **二次过采样（$M = N^2$）**：两项同阶，达到最快收敛阶 $\mathcal{O}(N^{4\alpha - 2(d+1)})$，与（甚至优于）传统 Galerkin 方法的负范数超收敛阶一致。

## 4. 实验设置与数值验证

所有数值实验使用 Julia 包 `IntegralEquations2D.jl`（v0.3.0）实现，采用**线性周期样条基（$d = 1$）**，以 $N = 4096$ 均匀网格上的 Galerkin 解作为高精度参考真值，考察标准配置（$M = N$）、线性过采样（$M = 5N$）、二次过采样（$M = N^2$）及同基函数 Galerkin 方法的误差表现。

### 4.1 算例一：二维椭圆不可压无旋势流绕流（外部 Neumann 问题）

- **问题设置**：无穷远来流 $U = -1$ 绕过光滑椭圆障碍物 $\Omega$，求解扰动势 $\varphi$ 的边界积分方程（算子 $V = -\frac{1}{2}\mathcal{I} + \mathcal{D}^*$，$\alpha = 0, d = 1$）。
- **理论预测**：Theorem 2 预测在 $H^{-2}$ 范数下满足 $\|u_N^{(M)} - u\|_{-2} \le C(M^{-2} + N^{-4})\|u\|_2$。
- **实验结果**：
  - $M = N$ 与 $M = 5N$ 均呈现 $\mathcal{O}(N^{-2})$ 收敛，但 $M = 5N$ 的误差曲线整体下移约 25 倍；
  - 固定 $N \in \{256, 384, 512\}$ 扫描线性过采样比 $J = M/N$ 时，误差精确按 $J^{-2}$ 衰减（平方级降误差，仅付出线性计算代价）；
  - $M = N^2$ 达到 $\mathcal{O}(N^{-4})$ 收敛，与 Galerkin 方法曲线重合。

![[assets/maierhofer-2022-oversampled-collocation/论文中图1_椭圆势流速度场.png]]

![[assets/maierhofer-2022-oversampled-collocation/论文中图2_势流问题H负2收敛率.png]]

![[assets/maierhofer-2022-oversampled-collocation/论文中图3_势流问题线性过采样常数收敛.png]]

### 4.2 算例二：风筝形区域内部定常热传导（内部 Dirichlet 问题）

- **问题设置**：光滑风筝形（kite）闭合区域内部求解 Laplace 方程 $\Delta\phi = 0$，边界条件 $f(x) = \cos(5x_1/\sqrt{2} + 5x_2/\sqrt{2})$，采用单层势方程（算子 $V = \mathcal{S}$，$\alpha = -1/2, d = 1$）。
- **理论预测**：Theorem 2 预测在 $H^{-4}$ 范数下满足 $\|u_N^{(M)} - u\|_{-4} \le C(M^{-3} + N^{-6})\|u\|_2$。
- **实验结果**：
  - 线性过采样（$M = N, 5N$）呈现 $\mathcal{O}(N^{-3})$ 收敛；
  - 固定 $N$ 扫描 $J = M/N$ 时，误差常数在 $1 \le J \lesssim N$ 区间内按 $J^{-3}$ **立方级下降**，当 $J$ 过大触及 $N^{-6}$ 误差底板后趋于平缓；
  - 二次过采样（$M = N^2$）呈现 $\mathcal{O}(N^{-6})$ 收敛，在该算例的 $H^{-4}$ 范数下甚至快于传统 Galerkin 方法。

![[assets/maierhofer-2022-oversampled-collocation/论文中图5_热方程H负4收敛率.png]]

![[assets/maierhofer-2022-oversampled-collocation/论文中图6_热方程线性过采样常数收敛.png]]

## 5. 局限与适用边界

1. **几何光滑性与二维限制**：证明要求边界为二维 $C^\infty$ 光滑封闭 Jordan 曲线、等距周期 B 样条网格及平滑解 $u \in H^{d+1}$；带有尖角（如翼型尖锐后缘）或三维三角面片网格的情形无法直接套用本定理的傅里叶混叠推导。
2. **紧扰动的光滑度要求较强**：Theorem 2 假设 $\mathcal{K}: H^p \to H^q$ 对任意 $p, q \in \mathbb{R}$ 连续（无限光滑化核）。作者在结论中指出，Helmholtz 单层算子等仅满足有限阶光滑化（如 $\mathcal{K}: H^p \to H^{p+3}$）的问题在数值上也表现出相同收敛率，但理论放宽尚待后续工作。
3. **二次过采样的计算代价**：虽然 $M = N^2$ 在理论上可达到与 Galerkin 相当甚至更快的超收敛阶，但超定矩阵维度变为 $N^2 \times N$，在工程中成本过高；实践中最有价值的区间是**温和线性过采样（$M = JN$，$J$ 取较小常数）**，用线性开销换取 $J^{2\alpha-(d+1)}$ 倍的误差常数压缩。
4. **单层势的透射直径条件**：二维单层势算子 $\mathcal{S}$ 成为同构需要曲线的跨限直径（transfinite diameter / logarithmic capacity）不等于 1，数值算例中需确保几何尺度满足该条件。

## 6. 核心相关脉络

- **Maierhofer & Huybrechs (2022, *Adv. Comput. Math.*, 48(2):1–39)**：本文直接前作，针对纯伪微分形式 $V = V_0$ 建立了二维过采样配置边界元法的傅里叶误差分析（即本文 Theorem 1）。
- **Sloan (1988) / Chandler & Sloan (1990)**：开创了通过傅里叶分析研究边界积分方程求积规则与拟配置法（qualocation）收敛阶的分析框架，是本文证明技术的重要来源。
- **Arnold & Wendland (1985, *Numer. Math.*)**：建立了强椭圆边界积分方程样条配置法的标准紧扰动收敛传递论证，本文将其从单侧扰动推广至最小二乘双侧扰动。

## 7. 关键术语与缩写

| 术语/缩写 | 英文全称 | 含义 |
|---|---|---|
| BIE | Boundary Integral Equation | 边界积分方程，将偏微分方程转化为边界上的积分方程 |
| BEM | Boundary Element Method | 边界元法，在边界网格上离散求解 BIE 的数值方法（气动领域常称面元法） |
| Bubnov–Galerkin | Bubnov–Galerkin Method | 检验函数空间与试探函数空间相同的加权余量法 |
| Sobolev 空间 $H^s$ | Periodic Sobolev Space | 通过傅里叶系数加权范数刻画周期函数光滑度（$s>0$）或弱范数精度（$s<0$）的函数空间 |
| Qualocation | Quadrature-based Collocation | 拟配置法，用特定数值求积规则近似 Galerkin 弱形式以保留超收敛性的离散方法 |

## 关联

- [[On the Variational Theory of Lift|On the Variational Theory of Lift]]
- [[Aerodynamic Design via Control Theory|Aerodynamic Design via Control Theory]]
- [[势流面元法与可微伴随]]
