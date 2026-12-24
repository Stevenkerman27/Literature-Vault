---
title: "Learning to soar in turbulent environments"
authors:
  - Gautam Reddy
  - Antonio Celani
  - Terrence J. Sejnowski
  - Massimo Vergassola
year: 2016
venue: "Proceedings of the National Academy of Sciences of the United States of America (PNAS)"
doi: "10.1073/pnas.1606075113"
source: "未提供本地 PDF；原文 https://doi.org/10.1073/pnas.1606075113"
tags:
  - reinforcement-learning
  - turbulent-flow
  - thermal-soaring
  - autonomous-glider
  - flow-navigation
status: read
---

> [!abstract] 摘要翻译
> 鸟类和滑翔机利用温暖的上升大气气流（thermals，热气流）以较低能量消耗爬升到接近低层云底的高度，这种热气流滑翔（thermal soaring）尤其常见于迁徙鸟类。有效利用上升热气流需要长期决策，而热气流形成又不可避免地伴随强烈湍流，因此滑翔本质上是在复杂、强波动环境中的导航问题。本文用湍流对流的数值模型模拟大气边界层，并结合无模型、基于经验的强化学习训练滑翔机。学习得到的策略在中等和强湍流下仍能有效工作；随着湍流增强，滑翔机采用越来越保守的策略，从而定量体现高不确定性环境中可承受风险的变化。强化学习同时揭示了在湍流环境中实现有效滑翔控制所需的关键感觉—运动线索。

# 一句话定位

**本文面向三维 Rayleigh–Bénard 湍流对流（$Ra=10^8, Pr=0.7$）及运动学湍流场中无动力滑翔机的单热气流盘旋爬升控制，以 3 档离散化的局部观测量（最优组合为垂直风加速度 $a_z$ 与左右翼垂直风差力矩代理 $\tau$）为输入，采用表格式同策略 SARSA（退火 softmax 探索）配合局部塑形奖励 `R=u_z+Ca_z` 控制离散坡度角变化并学习长期回报（等效视野约 `100 s`）。** **仅约 `250` 个训练 episode 即收敛，`a_z+τ` 显著优于单独垂直风速 $u_z$ 或温度 $\theta$，且强湍流下策略自动提高触发门槛以过滤小尺度波动；但模拟瑞利数远低于真实大气（$10^{15}$–$10^{20}$），局限于单热气流粗离散坡度角控制、人工塑形奖励且尚无实飞验证。**

## 一句话结论

把热气流滑翔视为一个**在真实湍流中依靠局部传感、长期回报和在线试错学习的控制问题**后，表格式 SARSA（State–Action–Reward–State–Action）能够学到稳定的盘旋上升策略；最有用的局部观测不是“当前上升气流有多强”，而是**垂直风加速度 $a_z$ 与左右翼垂直风差形成的力矩代理量 $\tau$**。湍流越强，策略越倾向于忽略小尺度瞬态波动，只对足够显著的信号采取大坡度动作。

## 问题与动机

热气流滑翔的核心任务不是简单“找到上升速度最大的点”，而是：

1. 在背景湍流中分辨**持续的大尺度上升热羽流**与短时、局部的随机波动；
2. 在利用当前上升气流爬升的同时，持续获取信息以判断热气流核心方向，即典型的 exploration–exploitation（探索–利用）权衡；
3. 使用尽可能少、尽可能局部的传感信息完成闭环控制，从而既贴近鸟类可能采用的感觉线索，也便于在自主滑翔机上实现。

此前的自主热气流滑翔研究大多采用无湍流、静态热气流，或把扰动简化为高斯白噪声；但自然热气流本身由对流不稳定性产生，强湍流不是可忽略的附加项，而是问题的一部分。因此本文重点不是“在理想热柱里居中”，而是**在多尺度、长相关的湍流中学习何时相信局部信号、何时忽略它**。

## 方法

### 1. 湍流环境：Rayleigh–Bénard 对流直接数值模拟

主模型使用三维 Rayleigh–Bénard（RB）对流近似晴天大气对流边界层。无量纲方程写为

$$
\frac{\partial \mathbf u}{\partial t}+\mathbf u\cdot\nabla\mathbf u
=-\nabla P+\left(\frac{Pr}{Ra}\right)^{1/2}\nabla^2\mathbf u+\theta\hat{\mathbf z},
$$

$$
\frac{\partial \theta}{\partial t}+\mathbf u\cdot\nabla\theta
=\frac{1}{(PrRa)^{1/2}}\nabla^2\theta,
$$

其中 $\mathbf u$、$\theta$、$P$ 分别为速度、温度和压力场，$Ra$ 为 Rayleigh number（瑞利数），$Pr$ 为 Prandtl number（普朗特数）。温度通过浮力项驱动垂直运动。

**数值设置：**

- $Ra=10^8$，$Pr=0.7$；
- 物理尺度为边长 $1\,\mathrm{km}$ 的三维立方体；
- 横向边界采用周期边界；顶部与底部速度为 no-slip（无滑移）；
- 底板温度归一化为 $\theta=1$，顶板为 $\theta=0$；
- 使用 Gerris Flow Solver 做直接数值模拟；
- 从小随机扰动出发，流场发展到统计稳定态后出现相干上升/下降热羽流及多尺度湍流涡。

大气中的 $Ra$ 可达到约 $10^{15}\!\sim\!10^{20}$，因此这里的 $Ra=10^8$ 仍远低于真实大气，但已经处于强湍流对流区间，且作者用统计量与既有 RB 数值结果进行了核对。

### 论文中图1：湍流环境、滑翔机力学与迎角作用

![[assets/Learning to soar in turbulent environments/论文中图1.png]]

论文中图1的 A/B 给出垂直速度场和温度场，显示热区与上升支、冷区与下降支的对应关系；C 是无推力滑翔机受力与三个关键姿态角；D 显示迎角改变会同时改变水平速度与下沉率，约 $16^\circ$ 后进入失速区。

### 2. 滑翔机动力学与控制量

滑翔机无发动机推力。速度为 $v$ 时，升力和阻力分别为

$$
L=\frac12\rho Sv^2C_L(\alpha),\qquad
D=\frac12\rho Sv^2C_D(\alpha),
$$

其中 $\alpha$ 是 angle of attack（迎角）。在力平衡并考虑转弯向心加速度后，滑翔角 $\gamma$、bank angle（坡度角）$\mu$ 与速度满足

$$
\tan\gamma=\frac{C_D(\alpha)}{C_L(\alpha)\cos\mu},
$$

$$
\ddot y=g\cos\gamma\tan\mu,\qquad
v^2=\frac{2mg\sin\gamma}{\rho S C_D(\alpha)}.
$$

因此两个主要控制自由度具有不同作用：

- **坡度角 $\mu$**：主要改变转弯方向与转弯强度，是单个热气流内部“找核心、留在核心”最重要的控制量；
- **迎角 $\alpha$**：改变速度与下沉率之间的折中，对单个热气流内盘旋的收益较小，但在热气流之间的越野滑翔中很重要。

补充材料给出的基准滑翔机参数为：wing loading（翼载）$mg/S=10\,\mathrm{N/m^2}$、翼展 $l=10\,\mathrm m$；多数单热气流实验固定 $\alpha=9^\circ$，对应典型空速约 $v_{\text{glider}}=4\,\mathrm{m/s}$。

### 3. 强化学习：表格式 SARSA

问题按 Markov decision process（MDP，马尔可夫决策过程）形式处理。SARSA 为 on-policy temporal-difference control（同策略时序差分控制）：它学习当前实际策略下每个状态—动作对的动作价值函数 $Q(s,a)$。

单步更新为

$$
Q(s,a)\leftarrow Q(s,a)+\eta\big[r+\beta Q(s',a')-Q(s,a)\big],
$$

其中：

- $\eta$：学习率；
- $\beta$：时间折扣因子；
- $r$：当前转移获得的奖励；
- $a'$：在下一状态 $s'$ 下按当前策略实际选出的动作。

动作选择采用类似 Boltzmann/softmax 的概率策略。作者先用较高 softmax temperature（温度参数）增强探索，再降低温度让策略趋向贪心，实现退火式 exploration → exploitation 过渡。

> [!info] 补充材料中的训练超参数
> 上传的 8 页主文只指向 Table S1，并未直接列出数值。该文公开 Supporting Information 的 Table S1 给出：$\eta=0.1$、$\beta=0.98$、softmax 温度由 2.0 降至 0.2、奖励常数 $C=5$、$\Delta t=1\,\mathrm s$、$a_z^{\text{thresh}}=0.05\,\mathrm{m/s^2}$、$\tau^{\text{thresh}}=1\,\mathrm{m^2/s}$。

### 4. 状态：尽量少的局部感觉—运动线索

作者测试四类局部观测及其 16 种组合：

- 垂直风速 $u_z$；
- 垂直风加速度
  $$
  a_z=\frac{u_z^{(t)}-u_z^{(t-1)}}{\Delta t};
  $$

  **通俗解释：** 相邻两次测到的垂直风速之差除以时间间隔，得到上升气流是在增强还是减弱。
- “力矩”代理量
  $$
  \tau=(u_{z+}-u_{z-})l,
  $$

  **通俗解释：** 左右翼感受到的上升气流速度差乘以翼展，作为驱动机体转动趋势的局部线索。
  其中 $u_{z+}$、$u_{z-}$ 是左右翼处垂直风速，$l$ 为翼展；
- 局部温度 $\theta$。

每个连续观测被粗量化为 **3 个离散状态**：显著正、显著负、接近零。对最终最有效的 $(a_z,\tau)$ 组合，传感部分因此只有 $3\times3=9$ 种离散组合。

这个设计非常关键：作者不是给智能体整个流场，也不是输入热气流中心位置，而是只给滑翔机在当前位置能够局部测到的量。

### 5. 动作空间

初始实验允许同时调节迎角和坡度角：

- 对每个角度分别执行 **增加 / 保持 / 减小**；
- 迎角每次变化 $2.5^\circ$；
- 坡度角每次变化 $5^\circ$，范围 $[-15^\circ,15^\circ]$；
- 两个自由度组合后是 $3^2=9$ 种联合动作，而不是 32 种。

在后续“单个热气流内盘旋”实验中，迎角固定为约 $9^\circ$，主要学习坡度角的增加、保持或减小。

### 6. 奖励函数

只在一个 episode 结束时给全局高度奖励时，早期状态—动作对很难获得有效 credit assignment（信用分配）；eligibility traces（资格迹）也未解决这一问题。因此作者最终采用局部即时奖励：

$$
R=u_z+C a_z,
$$

即奖励下一时刻处在强上升气流中，同时奖励“正在进入更强上升区”的趋势。若滑翔机触地，则给予大的负奖励。

这意味着策略优化目标并非直接写成“最大最终高度”的稀疏奖励，而是用与热气流结构相关的局部 shaping reward（塑形奖励）辅助学习；最终性能仍用 episode 的实际爬升高度评估。

### 7. 训练、测试与湍流强度

- 控制离散时间步：$\Delta t=1\,\mathrm s$；
- 每个 episode：$2.5\,\mathrm{min}=150\,\mathrm s$；
- 每次 episode 使用独立的湍流流场统计实现；
- 训练后在 **500 个测试 episode** 上评估；
- 主文用
  $$
  \hat u_{\mathrm{rms}}=\frac{u_{\mathrm{rms}}}{v_{\text{glider}}}
  $$

  **通俗解释：** 把湍流速度的典型幅度除以滑翔机空速；这个比值越高，流场越容易左右滑翔机的运动。
  衡量流场均方根速度相对于滑翔机空速的强弱。

当 $\hat u_{\mathrm{rms}}$ 小时，滑翔机相对“快”，能及时纠正；当该比值接近或超过 1 时，流场波动与自身空速同量级，滑翔机更容易被流带走，控制权下降。

### 8. 性能指标

主要指标是单次试验净爬升高度 $\Delta h$。为了剥离“更强流场本来就有更大上升速度”的影响，作者还定义 soaring efficiency（滑翔效率）

$$
\chi=\frac{\Delta h(\hat u_{\mathrm{rms}})-\Delta h(0)}{w_{\mathrm{rms}}\Delta T},
$$

其中 $w_{\mathrm{rms}}$ 是垂直速度的均方根，$\Delta T=150\,\mathrm s$。

- $\chi=0$：滑翔机并未选择性捕获上升气流；
- $\chi=1$：理想化地完全捕获可用垂直上升流。

### 9. 第二套湍流模型：稳健性验证

作者还构造了一个 kinematic turbulence model（运动学湍流模型）验证结论是否依赖 RB 流场：

- 将速度场分解为多个积分尺度的 Fourier（傅里叶）模态；
- 令空间能谱满足 Kolmogorov $E(k)\sim k^{-5/3}$；
- 每个 Fourier 模态随时间按 Ornstein–Uhlenbeck（OU）过程演化，使波动具有有限相关时间；
- 模态松弛时间按 $\tau_k\sim k^{-2/3}$ 缩放；
- 在随机波动之上叠加一个横向为 Gaussian（高斯）形状的平均上升热气流核心。

这一模型还能重现自由对流层/混合层的速度统计，以及 Richardson 相对扩散标度。使用同一强化学习架构后，最佳感觉线索与“强湍流下更保守”的策略结构保持一致。

## 实验结果

### 论文中图2：从随机下沉到热气流核心盘旋

![[assets/Learning to soar in turbulent environments/论文中图2.png]]

未训练策略的轨迹近似随机并总体下沉；训练后轨迹会在强上升区形成持续螺旋盘旋。这一点很重要：**螺旋并非人工编码的“热气流规则”，而是仅由局部观测和奖励学习出来的闭环行为。**

### 论文中图3：学习曲线、湍流强度、传感消融与时间视野

![[assets/Learning to soar in turbulent environments/论文中图3.png]]

图3给出论文最核心的四组定量结果：

| 子图 | 实验设置 | 主要结果 | 解释 |
|---|---|---|---|
| A | $\hat u_{\mathrm{rms}}=0.5$ 与 1.5，不同训练 episode 数 | 约 **250 次训练** 后平均爬升高度基本饱和；增加训练集没有明显过拟合 | 表格式策略在几百个 episode 内可收敛 |
| B | 扫描不同 $\hat u_{\mathrm{rms}}$ | 绝对爬升高度随流速整体增加，但 $\chi$ 在达到峰值后随湍流增强而下降 | 更强湍流提供更强上升流，同时显著增加控制难度 |
| C | 不同传感组合 | **$a_z+\tau$ 最好**；仅 $\tau$ 或仅 $a_z$ 次之；$u_z$ 与温度贡献较小；加入迎角控制对单热气流爬升几乎无增益，且使有限训练下收敛更慢 | 导航到热气流核心需要“梯度/变化趋势”信息，而不是只知道当前上升有多强 |
| D | 改变折扣因子，等效时间视野 $(1-\beta)^{-1}$ | 相对贪心策略，非零长期视野显著提高性能；最优约 **100 s** | 单热气流滑翔需要与大尺度流动时间尺度相当的长期规划 |

另外，个体 episode 结果波动很大：在 $\hat u_{\mathrm{rms}}\approx1$ 时，最终高度的标准差可与平均最终高度同量级。但随着训练增加，“触地失败”的次数快速下降到接近零。这说明学习首先获得的是**可靠生存/保守策略**，而单次能爬多高仍受随机湍流强烈影响。

### 为什么 $a_z+\tau$ 比 $u_z$ 更有用？

- $u_z$ 只说明“现在这里是否在上升”，却不能直接告诉滑翔机热气流核心在哪个方向；
- $a_z$ 描述沿当前飞行轨迹上升速度是变强还是变弱，相当于一个**纵向梯度/趋势线索**；
- $\tau$ 来自左右翼的垂直风差，相当于一个**横向梯度线索**；
- 两者结合后，滑翔机可判断应继续直飞、向哪侧转弯，以及何时已经接近热气流边缘。

温度对性能帮助很小。论文解释为：湍流中的温度场高度间歇，且与速度场之间关系复杂，因此“局部温度高”不是一个稳定、直接的导航核心信号。

### 迎角的作用：单热气流内不重要，热气流之间重要

在单热气流中，增加迎角控制几乎不提高爬升，后续实验因此固定 $\alpha\approx9^\circ$。

但在一个简化的二维“热气流间飞行”测试中，航迹上交替出现上升/下降空气柱并叠加湍流；滑翔机不能转弯，只能调迎角。训练后它学到：

- 下降气流中提高速度，尽快穿越；
- 上升气流中减速，延长受益时间。

因此论文区分了两个控制层次：**热气流内部主要靠坡度角找核心；跨热气流迁移时迎角/速度调节才成为关键。**

### 论文中图4：湍流越强，最优策略越保守

![[assets/Learning to soar in turbulent environments/论文中图4.png]]

图4比较低湍流 $\hat u_{\mathrm{rms}}=0.5$ 和高湍流 $\hat u_{\mathrm{rms}}=1.5$ 下的坡度角策略。主要现象是：

- 遇到负的垂直风加速度时，策略倾向于朝“另一侧翼获得更大升力”的方向快速倾斜，以离开恶化区域；
- 大的正加速度且横向力矩接近零时，继续当前路径；
- **高湍流下偏好的坡度角整体更小**，不会因为短时信号就轻易完成大转弯；
- 作者用 $12.5^\circ$ 的坡度角阈值把动作分为“强反应”和“弱反应”，由此得到一个 fluctuation filter（波动滤波器）：只有 $|a_z|$ 足够大时才认为当前信号代表大尺度对流结构，较小波动直接忽略。

随着 $\hat u_{\mathrm{rms}}$ 增大，要触发同样的大坡度动作，需要更显著的负加速度。也就是说，环境越噪，控制器对局部证据的**置信门槛越高**。

## 关键贡献

1. **把真实湍流作为任务本体而不是噪声修正项。** 使用三维 RB 湍流和第二套具有 Kolmogorov 统计的运动学湍流模型，而不是只在静态热柱或高斯白噪声里测试。
2. **用强化学习从局部感觉线索中自动发现热气流导航策略。** 训练出的螺旋盘旋并非手工规则，且在强波动下仍能显著提高爬升高度、降低触地失败。
3. **识别出有效传感量：垂直风加速度 $a_z$ + 左右翼垂直风差力矩 $\tau$。** 它们比垂直风速和温度更能提供“热气流核心往哪边”的梯度信息。
4. **定量揭示湍流诱导的风险规避。** 湍流增强时，最优策略提高动作触发阈值、减小典型坡度角，形成对小尺度瞬态波动的自适应滤波。
5. **说明长期规划是必要的。** 最优有效时间视野约为 $100\,\mathrm s$，与所利用的大尺度流动时间尺度相当；纯贪心即时控制明显较差。

## 关键概念补充（联网资料）

### Rayleigh–Bénard 对流与 Boussinesq approximation（布辛涅斯克近似）

Rayleigh–Bénard 对流是“下热上冷”的经典浮力对流模型：当温差引起的浮力超过粘性和热扩散的稳定作用后，静止导热态失稳，出现大尺度对流胞；继续增大 $Ra$ 后进入湍流对流。它被广泛用作研究热驱动湍流的最小模型。

Boussinesq approximation 的核心是：**除重力浮力项外忽略密度变化**，从而仍可用近似不可压缩流方程描述温差驱动的自然对流。这样既保留“热空气更轻会向上”的主要效应，又显著简化方程。本文的 RB 方程正是在这一近似下得到。

### SARSA 为什么是“同策略”算法？

SARSA 的名字来自一次更新所用的五元组 $(S,A,R,S',A')$。它的 bootstrap target 是 $r+\beta Q(s',a')$，其中 $a'$ 是**当前行为策略真实会选择的动作**，所以学习目标和采样策略一致，即 on-policy。与之对照，标准 Q-learning 用 $r+\beta\max_{a'}Q(s',a')$，学习的是贪心目标策略，即 off-policy。

在本文中，这一点很契合“探索本身有风险”的场景：早期 softmax 策略较随机时，SARSA 评估的就是这种实际带探索的行为后果；随着 temperature 下降，学到的策略逐渐转向利用。

### Ornstein–Uhlenbeck（OU）过程为什么适合造“有时间相关”的湍流模态？

OU 过程是一个 stationary Gaussian Markov process（平稳高斯马尔可夫过程），其自相关随时间差指数衰减。与每个时刻完全独立的白噪声不同，它具有有限记忆/相关时间，同时又能回归统计均值。作者让每个 Fourier 模态服从 OU 演化，再给不同波数设置 Kolmogorov 时间尺度，因此可以构造出“不同尺度有不同相关时间”的随机速度场，而不是没有物理时间结构的白噪声扰动。

## 文献研究脉络

论文给出的核心前序工作可以压缩成如下三步：

1. **Wharington & Herszberg (1998)**：研究静止、无湍流热气流的居中控制，用神经网络式学习恢复 Reichmann 的经验热气流居中规则。重点是“学会找热柱中心”，环境几乎确定。
2. **Woodbury, Dunn & Valasek (2014)**（论文同时提到 Lawrance 等的类似路线）：将 Q-learning / neural-network 方法用于自主热气流滑翔，但仍主要在无湍流或高度简化环境中学习居中策略。相比纯经验规则，引入了强化学习，但环境复杂度仍不足。
3. **Akos et al. (2010)**：说明经典简单规则在加入即使是较温和的高斯白噪声速度扰动后也会失效，直接提出需要能应对真实波动流场的策略。

由此形成本文的研究逻辑：**经验规则/静态热柱 → 强化学习/简化热柱 → 噪声下规则失效 → 在具有真实多尺度统计的湍流中学习可解释策略。**

## 局限

### 论文明确讨论或由实验设置直接可见的局限

- **真实大气与 RB 数值尺度仍有数量级差距。** 模拟采用 $Ra=10^8$，而真实大气可达 $10^{15}\!\sim\!10^{20}$；强度和尺度覆盖仍受直接数值模拟成本限制。
- **主要任务是单个热气流内部的盘旋爬升。** 跨多个热气流的长距离迁移/竞赛只用一个非常简化的二维测试验证迎角价值，尚未形成完整越野策略。
- **策略和状态做了很粗的离散化。** 每个观测只有 3 个区间，动作也是离散的 $5^\circ$ 坡度角步进；优点是可解释、易实现，但无法表达更细的连续控制。
- **奖励函数有明显人工设计。** $R=u_z+Ca_z$ 是经过多种方案试验后得到的启发式局部奖励，并不是直接从最终高度、能量或迁移时间目标自动推导。
- **缺少真实飞行验证。** 论文提出可以在遥控滑翔机和鸟类行为数据上检验，但本文结果仍来自数值模拟。
- **滑翔机模型简化。** 固定伸展机翼，除转弯向心力外近似准稳态力平衡；实际传感噪声、执行器滞后、姿态动力学和阵风载荷等没有进入主控制问题。

### 对后续工作的启发

1. **局部流动“导数/梯度”特征可能比绝对流速更适合作为策略输入。** 对流导航中，$u_z$ 是“值”，而 $a_z$ 与左右翼差分更接近“沿轨迹/横向梯度”；这与现代控制中用局部变化率估计流场结构的思路一致。
2. **强湍流下的最优策略天然具有 risk-sensitive / uncertainty-aware 特征。** 虽然本文没有显式建模风险函数或不确定度，但学到的阈值策略实际上在做“证据不足时不动作”。现代方法可进一步用 distributional RL（分布式强化学习）、CVaR（Conditional Value at Risk，条件风险价值）或显式 belief state 表达这种风险权衡。
3. **局部观测并不真正保证完整 Markov 性。** 热气流结构具有时间相关，本文通过 $a_z$ 这个一阶时间差分和长期折扣部分弥补记忆不足。后续可考虑 recurrent policy（循环策略）或 state estimator（状态估计器）显式保留历史。
4. **单热气流内控制和跨热气流任务应分层建模。** 论文已经显示坡度角与迎角在两个尺度上作用不同，很自然可扩展为 hierarchical RL（分层强化学习）：低层负责热气流内盘旋，高层负责何时离开、选下一个热气流与速度规划。
5. **适合做“可解释策略蒸馏”。** 由于最终策略可概括为若干基于 $a_z$、$\tau$ 和湍流强度的阈值规则，可把强化学习作为策略发现器，再蒸馏成简单、可验证、可上机的控制律。

## 关联

- 强化学习
- SARSA
- 马尔可夫决策过程
- 湍流
- Rayleigh–Bénard 对流
- Boussinesq approximation
- Kolmogorov turbulence
- Ornstein–Uhlenbeck process
- 热气流滑翔
- 自主滑翔机
- 流动导航
- 风险敏感控制
- 分层强化学习

## 外部概念与补充材料来源

- 论文公开全文与 Supporting Information / Table S1：<https://pmc.ncbi.nlm.nih.gov/articles/PMC4995969/>
- Sutton & Barto, *Reinforcement Learning: An Introduction*，Sarsa: On-policy TD Control：<https://www.incompleteideas.net/book/bookdraft2018mar21.pdf>
- Scholarpedia, *Turbulent Thermal Convection*（Rayleigh–Bénard 对流）：<https://www.scholarpedia.org/article/Turbulent_Thermal_Convection>
- ScienceDirect, *The Boussinesq approximation for buoyant flows*：<https://www.sciencedirect.com/science/article/pii/S0093641322000842>
- Encyclopedia of Mathematics, *Ornstein–Uhlenbeck process*：<https://encyclopediaofmath.org/wiki/Ornstein%E2%80%93Uhlenbeck_process>

## 跨文献关联导航（2026-10-15 整理）

> [!note] 文献关系标注
> “方法承接”或“研究延展”表示现有笔记可支持的脉络；“比较”“互补”“类比”仅用于研究组织，不声称作者直接引用或实验证实联合方案。

**总览**：[[文献关系总览|文献关系总览]]

**所属主题**：[[传统飞行器设计与优化|流场导航与强化学习]]

**重点关联**：

- **研究延展**：[[Glider soaring via reinforcement learning in the field|Glider soaring via reinforcement learning in the field]] — 仿真热气流学习向真实滑翔机热气流飞行验证演进。
- **控制任务比较**：[[Controlled gliding and perching through deep-reinforcement-learning|Controlled gliding and perching through deep-reinforcement-learning]] — 热气流翱翔与固定目标栖停的奖励、动力学不同。
- **流动感知对照**：[[Flow Navigation by Smart Microswimmers via Reinforcement Learning|Flow Navigation by Smart Microswimmers via Reinforcement Learning]] — 利用部分流动线索的 RL，运动器物理机制不同。
