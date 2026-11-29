# 最新文献、灵波启示与本项目的方法定位

核查日期：**2026-11-29（Asia/Shanghai）**。本文围绕“真实场景 → 接受动作的对象世界 → 随交互修订 → 生成有效训练数据”筛选 **13 项直接相关工作**。采用作者论文、官方项目与官方代码；阅读范围、公开范围和本项目实际执行范围分别标明。本文不把论文数字写成本项目成绩，也不把代码可下载等同于已经复现。

配套：[当前实验审计](README.md) · [第二轮执行计划](../../../docs/18_interactive_world_v2_plan.md) · [KnockGS 本次复现回执](knockgs/reproduction_report.json)。

## 一、这些论文怎样改变下一步判断

**下一轮应检验的假设是：用带来源与风险的观测证据，决定何时修订对象几何、碰撞与持久世界状态；在同一对象上让修订被真实消费者使用，并验证它是否改善未见动作下的预测与生成数据效用。** “有记忆”“能回滚”“视觉反馈校准”已经分别或共同出现在已有研究中，不能单独当作本项目创新。

灵波仍然是主线的一部分。Depth 给我们两类可检验资源：条件深度候选，以及 RGB 与剩余有效深度共同形成的空间表征；Map 给我们有时间顺序的几何上下文，以及“修订后继续使用被修订记忆”的设计目标。它们支持我们研究哪些证据足以改变世界，而不是只增加点云密度。上述定位来自对 [LingBot-Depth](https://arxiv.org/html/2601.17895v1)、[Map2 官方项目](https://technology.robbyant.com/lingbot-map-v2)、[GaussTwin](https://arxiv.org/html/2603.05108v1)、[SMORE](https://arxiv.org/html/2610.19674v1) 和 [ReScene](https://arxiv.org/abs/2611.20433v2) 的方法比较；具体研究假设仍待实验支持。

| 我们必须解决的问题 | 最直接的参考 | 下一轮应落下的证据 |
|---|---|---|
| 灵波究竟通过深度值还是表征起作用 | LingBot-Depth、MonoCal | 固定来源/预算的深度与特征消融，分层风险及独立审核 |
| 位姿错误会不会被误当成物体变化 | LingBot-Map2、SMORE | 独立回访核验、相机/对象错误归因、修订前后正常段负迁移 |
| 可视几何怎样成为可碰撞几何 | Clutter Real2Sim、CRISP | 支撑、接触、非穿透和未知面的独立检查 |
| 如何把同一物体的外观、碰撞和状态连接 | GaussTwin、PhysTwin | 对象局部坐标与真实 renderer/physics 消费者 |
| 遮挡、重访和错误修改之后怎样保留可用状态 | 4DPM、ReScene、M2R、SMORE | 对象身份、持久表面、真实版本恢复及后续重放 |
| 校准是否只是在跟随观测 | KnockGS、Few-Shot Simulator、GaussTwin | 参数冻结后、停止新观测的未见动作预测 |
| 生成数据到底有没有用 | Few-Shot Simulator | 配对生成器、失败率、真实留出任务与样本暴露对照 |

## 二、13 项方法逐项分析

### 1. LingBot-Depth：Masked Depth Modeling for Spatial Perception

**来源与时间。** [论文 v1，2026-01-25](https://arxiv.org/html/2601.17895v1)；[官方代码与模型说明](https://github.com/robbyant/lingbot-depth)。官方仓库声明 ECCV 2026 接收并推荐 v0.5。本次读了论文方法与官方发布说明；本项目已经实际使用 v0.5，不应把再次下载相同模型算成新实验。

**方法。** RGB 和深度分别嵌入，完整 RGB 与未被屏蔽的有效深度联合建模，再解码缺失深度。训练关注传感器自然缺测的模式；论文也把联合 RGB-D 表征用于其他空间任务。因此，完成深度只是可直接读取的一种输出，内部表征也有独立研究价值。依据：[论文第 2 节及第 5 节](https://arxiv.org/html/2601.17895v1)。

**对应我们的瓶颈。** 第一轮把 MDM 供值、MDM 特征、接受量和来源混合到部分实验里，难以归因。最新计划用 G/GD/GDF 区分传统候选、加入深度输出路径、再加入冻结空间表征；再控制来源配额与有效监督预算。这比继续比较两张深度颜色图更接近研究问题。

**具体借鉴与边界。** 原始测量保留来源；模型补值先是待核验假设。按原生观测源删除而不是在投影图随意擦像素，检测输入变化时的深度/特征敏感性；低敏感性仍需独立观测审核。人工遮挡结果不能直接给自然孔洞或新设备提供错误率保证。方法借鉴已进入 A/C/D，完整模型预训练不在本轮范围。

### 2. LingBot-Map 2.0：Reconsolidatable Streaming 3D Reconstruction

**来源与时间。** [2026-11 官方项目与技术报告入口](https://technology.robbyant.com/lingbot-map-v2)；[官方代码](https://github.com/Robbyant/lingbot-map-v2)。背景参照为 [LingBot-Map 1.0 v3，2026-09](https://arxiv.org/html/2604.14141v3)。本次核对了官方方法介绍与发布范围。

**方法。** Map1 分开维护初始锚点、近邻位姿窗口与压缩轨迹记忆；Map2 的研究方案进一步修订历史几何上下文，并让后续流式推理读取修订后的缓存。当前官方仓库明确发布的是 **without GCR 的 causal streaming base**。依据：[Map1 方法](https://arxiv.org/html/2604.14141v3)、[Map2 项目](https://technology.robbyant.com/lingbot-map-v2)、[发布声明](https://github.com/Robbyant/lingbot-map-v2)。

**对应我们的瓶颈。** 我们已经有全序列结果，但跨视图一致性和局部位姿修改仍未通过；外部 M2 历史 pose 查询也没有影响真实几何消费者。这里最重要的启示是：修订必须进入以后继续使用的状态，不能只修改最终展示轨迹。

**具体借鉴与边界。** B 线分开尺度、窗口位姿和锚点可观测性；D 线以显式事务修订对象状态，并记录证据何时可用。尚未确认旧/新推理数值可互换时保留旧流为主参考；计时单列编译、冷启动和热复用。现有公开 base 可继续复用，不能写成已经复现 GCR；本项目的外部状态修订也不冒称原作者内部缓存算法。

### 3. GaussTwin：Unified Simulation and Correction with Gaussian Splatting for Robotic Digital Twins

**来源与时间。** [论文，2026-03-05](https://arxiv.org/html/2603.05108v1)；[官方项目](https://6cyc6.github.io/gstwin/)；[已核验代码版本](https://github.com/6cyc6/gausstwin/tree/353949a6d31cb9194eb7991935cb375e28613550)；[官方数据](https://huggingface.co/datasets/6cyc6/gausstwin_dataset)。仓库声明 ICRA 2026。本次读了方法、评价设置与代码 README，尚未在本项目完成官方跟踪复现。

**方法。** 把 Gaussians 绑定到刚体或绳段等物理单元，用 PBD 与杆模型推进，再依据渲染误差和分割作视觉纠正；相同物体的高斯以一致 SE(3) 更新。它已经直接研究“统一仿真与纠正”，因此这一大方向本身不能成为我们的新颖性声明。依据：[方法与实验](https://arxiv.org/html/2603.05108v1)。

**对应我们的瓶颈。** 第一轮的大厅画面、合成碰撞体和真实交互评价没有组成同一对象闭环。GaussTwin 是本轮最值得优先接入的真实对象/跟踪基线：共享 object-local geometry、明确相机与单位、将视觉表示真正绑定到物理状态。

**具体借鉴与边界。** 官方 PBD 跟踪作独立基准；本项目刚体闭环用 MuJoCo 是另一个实现分支，须明说。Isaac 相关展示/机器人资产依赖可按官方建议隔离，不污染 DN 环境。数据需逐字段核验控制、时间戳、独立参考与跟踪代理；作者估计轨迹或多相机本身不自动成为 GT。在线纠正后的准确度与停止观测后的预测分表；缺独立真值不造 ATE，缺真实动作不造动力学辨识结论。

### 4. Few-Shot Neural Differentiable Simulator：Real-to-Sim Rigid-Contact Modeling

**来源与时间。** [论文 v2，2026-05-25](https://arxiv.org/html/2603.06218v2)。本次读了接触辨识、数据扩展和 GNN 方法；尚未核验到可直接运行的官方完整复现包。

**方法。** 先从少量真实刚体轨迹估计初始速度，通过无梯度 CMA-ES 拟合 MuJoCo 的摩擦及 solimp/solref；冻结这些接触参数后扩展合成接触数据，再训练带碰撞梯度处理的 mesh GNN。其链条明确包含“真实辨识 → 合成数据 → 学习器”。依据：[论文 III-A 至 III-C](https://arxiv.org/html/2603.06218v2)。

**对应我们的瓶颈。** 第一轮合成数据相对某个 RGB 标签有预测器改善，尚不能证明校准后的生成器更有用；持续注入观测还可能掩盖错误动力学。应分别比较原几何/修订几何与固定/拟合参数，并在相同动作、初态和真实训练曝光下检验增强效用。

**具体借鉴与边界。** E1 优先识别控制器延时与接触有效参数，E3 再做配对生成器。因果速度估计、接触丰富度和初态一致是必要合同。MuJoCo 参数不能机械搬到 GaussTwin PBD 或 PhysTwin Warp；本轮先验证小预测器的数据效用，不自动开启完整 GNN 或 RL 训练。无已知力时不把有效接触拟合称为绝对质量/惯量识别。

### 5. Real-to-Sim for Highly Cluttered Environments via Physics-Consistent Inter-Object Reasoning

**来源与时间。** [论文 v2，2026-05-17](https://arxiv.org/html/2602.12633v2)；[RA-L 2026 官方项目](https://physics-constrained-real2sim.github.io/)。本次读了初始化、接触图与两阶段优化；官方有代码入口，本项目未执行。

**方法。** 单视图 RGB-D 的 SAM3D+ICP 初态经支撑/邻近接触图组织，先以 SDF 等几何约束修正非穿透与接触，再分层用可微仿真约束重力下的静态稳定，最后优化纹理。其主要优化证据包括静态场景零速度先验。依据：[论文 IV 节](https://arxiv.org/html/2602.12633v2)、[官方流程](https://physics-constrained-real2sim.github.io/)。

**对应我们的瓶颈。** 外观接近真实，不保证物体坐稳、没有穿透或能正确受推。第一轮生成轨迹中的穿透使“生成量”不能直接当作“有效训练量”；几何更改之后还需要重新验证接触可行性。

**具体借鉴与边界。** D 的 collider 更新先核对支撑、非穿透、质量/惯量约定和状态投影；不可行就拒绝事务，保留旧世界。E 的生成前初态检查与生成后失效分层也直接受益。满足重力稳定约束并不唯一确定真实摩擦/质量；它是可行世界约束，仍需留出动作检验动态真实性。先借鉴接触约束模块，不把整套拥挤场景恢复塞进本轮主矩阵。

### 6. CRISP：Contact-guided Real2Sim from Monocular Video with Planar Scene Primitives

**来源与时间。** [ICLR 2026 官方项目](https://crisp-real2sim.github.io/CRISP-Real2Sim/)；[论文](https://arxiv.org/abs/2512.14696)；[官方代码](https://github.com/Z1hanW/CRISP-Real2Sim)。本次读了官方方法和代码概览，未执行其人体跟踪/RL 系统。

**方法。** 从单目视频恢复人体及静态场景，利用深度、法线、运动信息拟合干净的平面/凸几何，并以人与场景接触推断被遮挡的支撑区域，例如座面。论文通过人体运动跟踪检验场景的可仿真性。依据：[项目方法](https://crisp-real2sim.github.io/CRISP-Real2Sim/)、[官方实现范围](https://github.com/Z1hanW/CRISP-Real2Sim)。

**对应我们的瓶颈。** 大厅桌面可优先用有独立证据的有限平面和边界形成稳定碰撞体，而不是直接把嘈杂点云全部交给碰撞器。薄结构和未知背面则需要更严格证据，不能靠视觉平滑补成确定实体。

**具体借鉴与边界。** 按用途保留“外观 GS + 可信碰撞代理”，通过真实支撑/接触观测修订。推断接触仍带不确定性，不能把姿态推测当力传感器读数。CRISP 主要针对静态刚性场景与人体接触，不直接解决可移动物体的物性辨识；本轮不重跑整套人形 RL，也不把其 RL 吞吐数字当本设备预测。

### 7. KnockGS：Interaction-Grounded Calibration of Physical Gaussian Representations

**来源与时间。** [论文，2026-08-27](https://arxiv.org/abs/2608.27365)；[固定官方版本](https://github.com/TuojingAI/KnockGS/tree/d922f0c8cd8d63de87e5c4812362c7a835b41a4a)；[官方公开范围说明](https://github.com/TuojingAI/KnockGS/blob/d922f0c8cd8d63de87e5c4812362c7a835b41a4a/CODE_RELEASE.md)。

**方法。** 已知 Probe A 交互产生的响应被压缩成描述子，利用对象专属候选库与局部回归估计材料尺度；参数冻结并写回同一个仿真器后，使用不同 Probe B 检验预测。这个 A→冻结→B 合同比单纯在线贴合更符合我们的目标。依据：[官方方法说明](https://github.com/TuojingAI/KnockGS/tree/d922f0c8cd8d63de87e5c4812362c7a835b41a4a)。

**本次已实际做的部分。** 使用官方固定源码和预计算 Ficus fixture 在 CPU 上执行 CLI 与回归测试：54 条候选、5 条不含目标参数标签的 query；local ridge 的平均联合相对参数误差为 **0.62909%**。12 个来源文件的 Git blob 身份全部一致，官方 2 项测试通过；完整结果见[本项目回执](knockgs/reproduction_report.json)、[预测](knockgs/predictions.json)与[来源清单](knockgs/upstream_manifest.json)。

**对应瓶颈与具体借鉴。** E 中先用 fit 交互辨识，冻结后再评未见动作；分开“观测使状态更近”和“参数使未来更准”。校准候选库应在当前对象、尺度和控制合同下建立，不能任意跨对象挪用。

**复现边界。** 此次成功范围是官方 **partial feature→parameter** 包；没有运行 MPM、Gaussian 资产重建、真实机器人、物理响应生成或 Probe B。Ficus 数字也不是论文 Pillow 主表。本轮已得到的是一个可复用校准模块与明确评测范式，不能写成已完成物理世界复现。

### 8. SMORE：Remember, Revisit, Revise — Scaffold Memory for Long-Horizon 3D Geometry

**来源与时间。** [论文 v1，2026-10-14](https://arxiv.org/html/2610.19674v1)。本次已取得官方全文，重点读主文 2/2.2 与附录 F/G/M；论文仍说明代码、数据、模型计划公开，本项目未取得官方可执行复现包。

**方法。** 冻结几何基础模型外加关联记忆，检索历史帧后用不同来源窗口的几何一致性核验，再修订窗口的全局 Sim(3) 放置，使局部相机与点图一起移动；在线修订与序列结束后的全局优化分开。依据：[2.2、附录 F/G](https://arxiv.org/html/2610.19674v1)。

**对应我们的瓶颈。** 这与“冻结模型外加可修订记忆”高度重合。我们不能只把已有 pose 列表包装成 memory；需要解决证据不可靠时的误更新，并把修订作用追到碰撞、未来动作和数据效用。

**最值得借鉴的细节。** 附录 F/M 提醒：联合处理检索帧可能先改变当前窗口的局部预测；之后拒绝回访，并不自动恢复原始局部预测。对本项目的实施建议是将 propose 分支和 committed world 隔离，审核失败不污染缓存；分别消融“局部重预测变化”和“持久资产写回”。其一致性检查也不是正确性证明，阈值不可直接照抄为我们的厘米级碰撞保证。官方全文已读，算法实现与新实验仍属于下一轮任务。

### 9. ReScene：Incremental Scene Chronology from Sparse Revisits

**来源与时间。** [论文 v2，2026-11-17](https://arxiv.org/abs/2611.20433v2)；[官方项目](https://waychin-weiqin.github.io/ReScene/)；[官方代码](https://github.com/waychin-weiqin/ReScene)。本次读了官方摘要、项目与 README；代码已开放，尚未执行复现。

**方法。** 把每次重访保存为不可变的增量，根据 Gaussian 对图像差异的贡献处理旧表面、持久表面与新增表面，从而恢复较早访问的场景。官方入口包含 real/synthetic 两条流程；首次访问使用全部训练图，后续每次最多 24 图、5,000 次优化、最多新增 60,000 个 Gaussians。依据：[官方 README](https://github.com/waychin-weiqin/ReScene)。

**对应我们的瓶颈。** 第一轮 M2 只查询 pose 历史，没有恢复真实几何。ReScene 为“真正保存并恢复 GS 状态”提供更强的版本基线，也说明仅实现版本化本身已经不足以声称新颖。

**具体借鉴与边界。** 借鉴不可变 delta 与确定性历史恢复；本项目还要把 collider、引擎状态、控制 lag 和证据视图纳入一致版本，并保留原错误/撤销事件。ReScene 处理离散重访的场景变更，不提供本项目的动作/物性验证闭环。先隔离环境核验一个官方场景的恢复路径，再决定是否扩展；不可因 README 可读就标为复现成功。

### 10. M2R：A Mesh to Remember — Persistent Appearance for Interactive Video Worlds

**来源与时间。** [NVIDIA 官方项目，2026-11](https://research.nvidia.com/labs/sil/projects/m2r/)；[论文](https://arxiv.org/abs/2611.32445)。本次已读官方方法与演示说明，未确认完整训练/推理资产的可运行状态，未执行该生成模型。

**方法。** 用 mesh 表面作为生成特征的地址，在对象局部坐标系记录并重新读取；同一对象移动或被遮挡后，其外观记忆仍可被不同相机共享。依据：[官方 Method](https://research.nvidia.com/labs/sil/projects/m2r/)。

**对应我们的瓶颈。** 如果对象运动只改 mask 或 world-space 点的位置，重访时就容易出现身份、外观和几何不一致。对象局部 surface ID 能将不随相机变化的东西与随时间变化的 pose 分开。

**具体借鉴与边界。** D 的 GS/mesh/collider 使用同一对象坐标与版本，遮挡重现时读回同一表面。当前先用显式渲染证明一致性；没有必要为这一接口训练一个视频基础模型。外观保持和可生成逼真画面仍需另加真实动作、接触和数据效用实验，不能由视觉一致性直接推断动力学正确。

### 11. MonoCal：Calibrating the Uncertainty of Self-Supervised Monocular Depth without Labels

**来源与时间。** [官方摘要，2026-11-14](https://arxiv.org/abs/2611.19188)。本次读取官方摘要，未完成全文方法/代码审核；摘要写代码将公开。

**方法。** 研究深度不确定性的排序、尺度和形状校准差别；用 stereo 信息校准整体尺度，再借第二个自监督深度网络的分歧学习不同位置的不确定性变化。依据：[官方摘要](https://arxiv.org/abs/2611.19188)。

**对应我们的瓶颈。** Q1 可以提高风险—覆盖排序，却仍未在边界组满足预设风险目标；置信分数还会在距离、来源和设备变化时失准。我们需要知道“接受的误差比例究竟有多大”，而不只是 AUC 或某个排序更好。

**具体借鉴与边界。** A/F 按来源、缺失类型、边界、深度区间报告风险与独立采集组区间；将模型选择与阈值校准分开。MonoCal 是单目/立体条件下的不确定性研究，本项目采用 RGB-D 条件输入与人工隐藏量测，不能照搬其无标签结论，更不能声称对自然孔洞有分布外保证。先借鉴评估问题，不建立未经核验的代码依赖。

### 12. 4D Primitive-Mâché：Glueing Primitives for Persistent 4D Scene Reconstruction

**来源与时间。** [CVPR 2026 官方项目](https://makezur.github.io/4DPM/)；[官方代码](https://github.com/makezur/4D_PM)；[论文页面](https://openaccess.thecvf.com/content/CVPR2026/html/Mazur_4D_Primitive-Mache_Glueing_Primitives_for_Persistent_4D_Scene_Reconstruction_CVPR_2026_paper.html)。本次读了项目方法与代码入口，未运行。

**方法。** 将动态场景拆成刚性运动的 3D primitives，利用密集二维对应共同推断其运动，并保留已看见但目前不可见的内容，形成可回放的完整时序重建。依据：[官方方法](https://makezur.github.io/4DPM/)。

**对应我们的瓶颈。** 目前世界坐标 voxel 更新很容易把物体移动、前景遮挡和相机漂移混在一起；对象身份和局部形状没有可靠分开。该工作的对象持续性结构比不断累加旧世界点更适合我们的记忆接口。

**具体借鉴与边界。** 先实现刚体对象局部表面与时变 pose、遮挡期的不确定状态、重现后的关联；对动态对象和静态背景使用不同更新规则。时序重建或运动外推不等于已知动作下的物理预测。它可用于 D 的表示和关联对照，不能代替 E 的参数冻结和留出交互验证。

### 13. PhysTwin：Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos

**来源与时间。** [论文，2025-03-23](https://arxiv.org/abs/2503.17973)；[官方项目](https://jianghanxiao.github.io/PhysTwin/)；[本项目固定官方代码](https://github.com/Jianghanxiao/PhysTwin/tree/81c718790a37e5e0102eb77af2c6edd34a9db25f)。它早于本文多数工作，但与已有两条真实绳子实验直接相连，因此保留为核心基线。

**方法。** 用 spring–mass 物理表示、几何先验和 Gaussian 外观，通过分阶段逆问题优化，从稀疏交互视频恢复可仿真的可变形对象，并评价新交互响应。依据：[作者论文](https://arxiv.org/abs/2503.17973)。

**对应我们的瓶颈。** 第一轮已经调用并核对了部分官方 Warp kernel，但没有完整复现材料/拓扑/逆建模过程；两例不同方向的 LingBot 效果不足以解释为统一的模型优劣。几何初始化、点对应、弹簧拓扑和控制轨迹都会影响后续误差。

**具体借鉴与边界。** E2 先分开起始几何误差与随后漂移，统一初态/动作/观测量，再做三几何×两参数×两更新的受控对照。官方核心 kernel 调用、我们改造的校准实验、完整论文复现须分别命名。没有完整材料辨识就不宣称已恢复真实物性；未来实测控制若用于回放，明确为离线 realized-control-conditioned 评价。

## 三、该复用什么，哪些只借鉴方法

“能立即推进”指已经有资产或明确可核验的入口，不意味着允许跳过环境、数据与结果审核。

| 层级 | 对象 | 这一轮处理 |
|---|---|---|
| 已有正式实验资产 | LingBot-Depth v0.5、Map2 base；部分 PhysTwin kernel | 复用已有身份与缓存，执行新的因果对照，不重复旧结果 |
| 本次确实跑通的官方子集 | KnockGS CPU Ficus feature→parameter | 回执已发布；继续作为校准协议与估计器参考，范围不扩写 |
| 有官方代码、应优先建立强基线 | GaussTwin | 先原作者真实对象/跟踪路径，再接本项目独立 MuJoCo 闭环 |
| 有代码、适合有边界地验证 | ReScene、CRISP、4DPM | 分别验证真实历史恢复、干净碰撞代理、对象持续性；不同时启动各自完整大系统 |
| 本次以方法设计为主 | Few-Shot Simulator、Clutter Real2Sim、M2R | 将辨识→生成→效用、接触可行性、表面外观记忆落实到已有栈 |
| 官方内容已读，完整实现发布/可运行性未落实 | SMORE、MonoCal | 作为创新定位与方法审核依据，不写成已复现的依赖 |
| 研究版与当前公开模型有差别 | LingBot-Map2 GCR | 只能参照其修订思想；当前 base 实验不带 GCR |

该优先级旨在让多条实验线回答不同缺口。十二组 DN、B 的局部几何、D/E 的同对象闭环、CPU 校准和评估可以依赖就绪即并行；无需为了“看了十三篇”同时安装十三套系统。

## 四、假定贡献应当怎样与这些工作区分

### 4.1 不再把已有能力重新命名为创新

GaussTwin 已经连接仿真与视觉纠正；SMORE 已经为冻结几何模型提供可修订外部记忆；ReScene 已经让历史 GS 可恢复；KnockGS 已经采用校准后冻结、预测未见交互；M2R 已经把外观记忆绑定到对象表面。以上原始来源分别见各节，足以排除“统一接口、版本号或状态校准本身就是贡献”的宽泛表述。

### 4.2 需要用本项目实验支持的更窄假设

我们拟验证的是：**当深度模型、相机与交互观测都可能出错时，带证据来源与风险的修订机制，能否选择正确的修订对象和范围，持久改变同一对象的 geometry/collision/state，并提高未见动作和下游真实数据效用。**

这可以拆成四个可被推翻的问题：

1. **证据选择是否有效？** 在相同来源配额与监督预算下，冻结灵波表征是否比传统几何/仅深度输出更能识别可接受候选；自然未知区域仍保持未知。
2. **错误归因是否有效？** 相机漂移、对象真实移动、遮挡和坏深度分别出现时，是否减少错误几何修订；拒绝候选后 committed world 是否保持干净。
3. **持久修订是否产生因果作用？** 同状态、同动作下，改变可复用几何/碰撞资产是否改变该变的渲染、接触和未来轨迹；实际回滚后能否恢复并重放，而不是只换版本号。
4. **更好的世界是否带来有效数据？** 几何与物性因子分开，停止新观测后生成配对数据，检查失败率，并在独立真实 episode 上检验训练效用；控制真实曝光、标签质量、初态和动作信息。

这些问题共同形成研究方向，尚不保证论文创新成立。若灵波只帮助视觉而没有带来可确认的碰撞变化，或校准只改善当下追踪，或合成增强不优于简单基线，都应保留为明确负结果。

### 4.3 下一轮最应防止的三种“看起来闭环”

- 拒绝一条错误观测，但候选推理已污染当前几何缓存；最终日志写了“拒绝”，未来状态仍被改变。
- 渲染、collider 和物理参数使用不同资产版本；一段好看的视频无法对应生成数据里的真实状态。
- 新轨迹与旧轨迹实际相同，或纠正/测试时用了未来观测，再把在线贴合与重复数据量写成生成能力。

针对它们，[v2 计划](../../../docs/18_interactive_world_v2_plan.md)要求输入与消费者身份、不可变证据、真实错误干预、停止观测后的预测、严格的数据角色和完整失败回执。上述要求是下一轮实验的可检验合同，执行状态与科学成功分别报告。

