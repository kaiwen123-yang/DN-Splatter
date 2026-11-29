# 每日研究与执行记录

本文件是 `kaiwen123-yang/DN-Splatter` 的长期研究日志入口。后续按 **Asia/Shanghai** 日期在同一个文件中追加条目；同一天补充新阶段，不另造多个互相矛盾的“最终日志”。长期目标是：从真实场景建立有来源、可接受动作、能随观测和交互校准、并能生成经验证训练数据的世界。

入口：[当前完整计划](docs/17_interactive_world_plan.md) · [完整 Codex 执行提示词](prompts/interactive_world_20261128.md) · [机器可读协议](configs/interactive_world_protocol.json) · [2026-11-28 现状复核](reports/interactive-world-review/2026-11-28/README.md) · [文献与借鉴范围](reports/interactive-world-review/2026-11-28/literature.md)。

## 记录规则

1. **区分计划、已启动、已完成、已验证。** 只有计划就记录计划；只有启动日志不能写完成；完成推理不等于质量通过；本日零训练、零仿真也如实填写。历史结果另标“历史回执复核”，不得冒充当日新结果。
2. **单一协调者写入。** 各 lane/worker 将事件、PID、指标和产物写到自己的 run/lane 日志或结构化 `events.jsonl`；协调者汇总后更新本文件并统一提交，避免多个 writer 同时覆盖 Markdown 或 push。跨日长任务按实际事件时间归档，保留原始时间戳及其时区。
3. **每个阶段都有身份与证据。** 记录源码 commit、run ID、输入/划分/模型/补丁身份、实际入口、累计样本或更新步数、状态、退出码、关键产物路径/字节数/SHA-256。未取得的值写“未取得”或 `null`，不填估计成功指标；日志不包含凭据、完整 SSH 参数或其他敏感信息。
4. **指标必须带分母和比较口径。** 明确单位、有效参考 mask、无效预测处理、逐帧/逐组/像素池化、拟合/校准/评价角色；记录负结果、被拒候选、未覆盖样本和未知区域。相同来源派生出的两个结果不能自动算独立证据。
5. **资源与偏差同样是结果。** 记录当前实际 quota/affinity、RSS、CUDA allocated/reserved、整卡占用、CPU 线程和 I/O，并注明哪个组合正在并行。实现或协议改变时保留原版本，说明原因及是否影响可比性。不要以“显存占满”代替有效实验吞吐。
6. **保留持续执行入口。** 每天结尾列仍在运行的任务、PID/锁、最近合法 checkpoint、剩余更新量和可恢复命令。尚未实现的命令只能标为待实现接口，不能伪装成已存在入口。某 lane 真实阻塞不应让其他独立 lane 一起停下。
7. **没有墙钟完成 deadline。** 不为训练、推理、网格或仿真设 timeout/watchdog 强杀，不自动关机；实验更新数、数据集长度和 episode 模拟时长是任务定义，不是墙钟 deadline。只读连接检查可有短连接超时。
8. **发布与保存边界。** 小代码、协议、脱敏报告和预览推本仓库；大模型、数据、完整视频和轨迹留项目服务器并登记清单。允许按哈希读取既有电脑/外置盘归档恢复原资产；不新建用户电脑归档，不删除服务器数据，不 force push。提交哈希以真实 Git 历史为准，不为日志自引用循环提交。

### 后续每日条目的固定内容

每一天至少填写以下各项，可按实际工作合并段落，但不能略去失败和未完成事项：

- 当日目标、授权变化和任务边界。
- 输入 commit、run、资产/模型 revision 与当前恢复状态。
- 实际执行的操作、入口、开始/结束与累计计数。
- 解决了什么，依据哪些代码、数值、日志、图片或视频。
- 未解决问题、负结果、拒绝原因、缺失证据和真实阻塞。
- 指标及完整分母、单位、划分、与基线的可比条件。
- 实际资源、并行组合、等待/OOM/编译/I/O 情况。
- 偏离原协议的内容、原因和修复验证范围。
- 产物路径、字节数、SHA-256、报告/视频/固定帧链接。
- GitHub 提交与远端核验结果；未推送就明确未确认。
- 仍在运行的任务及恢复入口、下一步和待新采集的数据。

---

## 2026-11-28｜建立新研究阶段的计划、证据复核与每日记录

**条目性质：已发布历史结果的复核、本地只读诊断、新执行计划的制定。此条目没有新增 GPU 模型推理、DN 训练、物理仿真或实机动作。** 下文 A 是已有结果，B 是本次实际复核，C 是尚待执行的新计划，三者不能混写。

### 1. 当日目标与范围

用户希望下一步不只展示静态重建和模型 demo，而要解释并实施有实质增量的算法实验，增加并行工作、日志与视频评估，最终走向可校准的交互世界。本次据此复核现状，形成新的完整计划和 Codex 提示词，并建立本文件。

研究主线仍为 LingBot-Depth 的有测量条件几何推断，以及 LingBot-Map 的几何上下文与记忆更新启示。新的候选质量校准、对象证据状态和物理桥梁属于本项目拟实施内容；不能写成官方已交付的功能。本阶段继续暂缓 VLA/VA 与 LingBot-World 大模型训练。

### 2. 输入身份与现有资源的证据边界

本次主要算法审阅固定在 [`ffc157fe30b01796f12e41361c6b2d3ace33521e`](https://github.com/kaiwen123-yang/DN-Splatter/commit/ffc157fe30b01796f12e41361c6b2d3ace33521e)。发布前另发现并读取同日并发执行器已推送的 [`94d17e968ec65854d616f2215bca5135b9d5d905`](https://github.com/kaiwen123-yang/DN-Splatter/commit/94d17e968ec65854d616f2215bca5135b9d5d905) 录屏回执；其新增录屏脚本/清单和 execution 补充保留，原 B2/B3、Depth、Map 指标没有改变。本次计划发布以该更新为基础，不覆盖并发成果。

主要历史 run 为 `lingbot-depth-map-20261128-v1`，其执行清单中的任务 commit 为 `aa979aea18d4e7ac492ef60b6c8449b4b5516f49`。大厅划分保持 **1,478 train / 184 val / 184 development-test**；该 test 已用于开发，不改称盲测。

固定官方源码与权重身份来自 [sources.json](reports/lingbot-depth-map/20261128-v1/sources.json)：

| 模型 | 已执行版本 | 固定官方源码 | 已执行权重 SHA-256 |
|---|---|---|---|
| LingBot-Depth | `lingbot-depth-pretrain-vitl-14-v0.5` | `f3a237e434ae987bc38281476d6cfb5df3e4d739` | `b60cf27ddbd0e51e9b59b03475c0d39d02d2e48ecf8dbb5866f04d46802b3c23` |
| LingBot-Map 2 | `lingbot-map-v2-base-streaming`，公开 base，GCR=false | `078b54485830c74ab1d3797667073e3e8353f3b9` | `d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27` |

[上轮执行记录](reports/lingbot-depth-map/20261128-v1/execution.md)明确说明新实例数据盘原为空：从 11 月 25 日 H 盘既有归档恢复了 B2 相机、划分、标定、1,846 张 RGB 和 1,846 张全距离配准 Z，重建两个 LingBot 专属环境。按 B2 历史规则生成的 1,846 个区间深度文件与旧 SHA-256 全部一致。

本轮恢复白名单不含 native depth packet、B2/B3 checkpoint、DN 训练环境或 VR/Faro 数据。它们有些具备历史 receipt，但**不能据历史路径就宣称现在都在服务器上**。新的执行入口必须先做实际库存与哈希核验；本条目不代替该远程库存检查。需要时读取已有归档恢复，不创建新的电脑归档。

### 3. A｜已有回执支持的历史结果，今日没有重跑

#### A1. B2/B3 已完整完成，不能退回“只有早期 30k”的叙述

来源：[B3 总报告](reports/capture-full-quality-v3/20261122-v1/overview.md)、[完整视频与指标对比](reports/capture-full-quality-v3/20261122-v1/B3_完整视频与指标对比.md)。两组已训练至 240k，验证选择为 210k；冻结推荐为 B2 210k 渲染、B3 210k supported Poisson 网格。

| 历史 210k 节点，development-test | B2 | B3 |
|---|---:|---:|
| PSNR | 24.6807 dB | 24.8184 dB |
| 模型深度 MAE | 12.36 cm | 13.06 cm |
| 模型深度 P95 | 44.13 cm | 41.61 cm |
| supported Poisson 的 10 cm 正确覆盖 | 61.95% | 62.84% |
| supported Poisson 的前方冲突 | 22.26% | 20.73% |

正确覆盖以全部 **29,100,252 个有效参考像素**为分母，未命中同样进入分母。参考来自同次采集的 sensor Z，不是大厅独立 GT。B3 已有独立观测组支持/冲突权重 `(1+S)/(1+S+C)`；已接受位姿改动为 0。新计划不能把重复实现这条权重公式当成创新。

#### A2. 已执行 LingBot-Depth 的全量计数与负结果

已有 **1,478 张无人工遮挡推理 + 60 次固定人工遮挡推理，共 1,538 次正式调用**。来源：[LingBot 总报告](reports/lingbot-depth-map/20261128-v1/README.md)、[metrics.json](reports/lingbot-depth-map/20261128-v1/metrics.json)。

| 固定隐藏任务 | 全部计分像素 | LingBot 10 cm 正确覆盖 | 同输入 NN | LingBot / NN 条件 MAE |
|---|---:|---:|---:|---:|
| 10% 散点 | 488,533 | 76.03% | 99.34% | 25.46 / 1.02 cm |
| 64×64 连续块 | 991,427 | 74.92% | 78.77% | 30.15 / 17.44 cm |

覆盖率分母固定，无效预测是 miss；MAE 则在正有限预测上计算。散点逐帧为 NN 30/30 胜出；块遮挡 LingBot 的 10 cm 正确覆盖在 8/30 帧较高。因此目前不支持整图替换，局部选择有待后续对照验证。

全训练原孔洞 **901,836,249**；其中模型产生正有限值 **896,873,869**，即 **99.4497%**。这些已填值里 **462,513,769** 落在 0.3–6 m 外，占已填值 **51.5695%**；在主评测区间内的正预测占原孔洞 **48.1640%**。区间外不一定错，但不能把正数覆盖称为准确几何覆盖。

64 个诊断目标帧共有 **39,277,863** 个孔洞，其中 **737,442** 个有两个其他视角的传感器共同支持，占 **1.8775%**；其中 **737,428** 个有有效预测，**627,139** 个与支持表面相符，即 **85.0441%**。其余缺少两视角证据的位置不是已判错；64 帧里也只有 53 帧取得两个选定邻居。这些证据仍依赖 B2 位姿和当前投影方式。

#### A3. 已执行 Map，当前只把它当独立候选

已完成 256、1,478、1,846 帧三个独立序列；完整训练序列保留 302 个持久关键帧。1,846 帧序列含 val/test RGB，只作探索，不得回流为严格 train-only 先验。

在原 32 帧定尺度/刚体对齐协议下，1,478 帧训练序列相对 B2 的相机中心差异中位/P95 为 **0.82654 / 1.62161 m**，旋转差中位/P95 为 **0.56153 / 1.47527°**；固定尺度深度与 sensor Z 的像素池化 MAE 为 **0.47332 m**。这些是与估计参考的差异，不能称为独立 GT 的轨迹误差。

#### A4. 同日并发任务新增完整录屏回执，本次只读未完整观看

北京时间 16:34 发布的 `94d17e9…` 新增 [hall_recording.json](reports/lingbot-depth-map/20261128-v1/hall_recording.json) 与 [录屏脚本](scripts/lingbot_record_hall.py)，并追加执行记录。其回执记录 **1,846 个探索序列时间位置 + 250 个 orbit 帧 = 2,096 个解码帧**，逐帧 PTS 核对 2,096 项；分辨率 1920×1080，时长 **379.074973 秒**。沿用 30 个既有遮挡位置，因此 `source_frames_displayed=1816`；显示点数 **4,266,403**，置信阈值 1.5，采样 stride 为 6。

此完整视频使用 `full_all_1846_exploratory`，含 train/val/development-test RGB，不能倒流成严格训练先验。PyAV 15.1.0 已在该录屏任务成功使用 H.264/NVENC；这是新增录屏链的结果，不能被旧 FFmpeg 编码限制掩盖。按用户要求，16:33 已关闭当时的 viewer/replay 服务和端口转发，不能继续把旧服务写成当前运行中。

**本次仅阅读该回执，没有下载解码或完整观看这个 379 秒视频；实际画面复核仍仅限后述原 12/16 秒预览及静态图。** 录屏与任何既有用户电脑副本属于另一个并发执行任务，本次计划/审阅没有创建或验证 Windows 副本，也没有开展新的电脑归档。

### 4. B｜本次实际完成的复核与本地分析

#### B1. 仓库、实现与数据恢复审计

本次阅读了已发布 README、execution、metrics、timing、sources、decision、artifact 清单，以及 prepare、Depth/Map 推理与评价、媒体生成和 B3 深度权重/局部位姿实现。重点确认了以下内容：

- 人工隐藏在模型推理前置零，NN 使用同一隐藏输入，主计分 mask 固定；没有发现把隐藏答案回灌模型的明显实现问题。现有米制 NPY、RGB 通道和 K_cv 约定与协议吻合。
- 配准采用 native 点到 RGB 单像素前投影、最近 Z 的 z-buffer。848×480 到 1280×720 即使所有源点有效且无碰撞，单点占用上限也仅 **44.1667%**；实际全距离空值为 **66.2080%**。规则黑孔有明确采样链来源，但不能据此断言全部都是栅格洞或这是模型长尾的唯一成因。
- 原生无效射线没有深度，无法仅用标定唯一归因到一个 RGB 空洞；新的来源记录必须允许 unknown。需要 native packet 的工作与仅依赖现有 RGB-Z 的工作分开恢复。
- B3 已经实施独立组、源组排除、支持/冲突权重和留组核验，新算法应改变候选、学习目标和缺失位置监督，而非重复命名已有可靠性权重。
- VR Room/iPhone/Faro 有真实历史数据哈希、划分与执行 receipt；可以建立第二场景验证，但当前恢复状态还需核查。旧 Faro 指标中 MSE 与 RMSE 的有效区域、旧 log 指标定义等需版本化说明，不覆盖旧结果。

#### B2. 图片与已发布短视频复核

实际下载并解码 [Depth 预览](reports/lingbot-depth-map/20261128-v1/previews/depth_preview.mp4)和 [Map 预览](reports/lingbot-depth-map/20261128-v1/previews/map_preview.mp4)，按约两秒间隔检查画面；前者为 **12 秒、60 帧、5 Hz**，后者为 **16 秒、80 帧、5 Hz**。并查看 depth_structures、map_difficult、全训练轨迹，以及 B3 桌沿、椅腿、泡沫齿边、柱面的同相机对照。

Depth 节选约覆盖采集 20–32 秒，Map 节选约为 252–268 秒，包含 frame_01304 附近。观察支持“主体布局/部分结构可见、薄结构与接触面仍有明显不确定性”，不支持物体直径、闭合碰撞体或物理材质已经正确。

没有访问用户电脑的 `127.0.0.1` 查看器，也没有将完整视频清单当作已经看完六分钟全程视频。后续执行者仍需生成并审阅完整时间段异常索引。图像着色、点云抽样和不同色标会影响观感，数值与来源证据必须同时保留。

#### B3. 本地 Map Sim(3) 诊断：只有参考拟合，没有新模型推理

实际对已提交的 `full_train_1478/trajectory.json` 与 `alignment.json` 做 NumPy/SVD 相机中心对齐复算，记录在 [map_alignment_diagnostic.json](reports/interactive-world-review/2026-11-28/map_alignment_diagnostic.json)。输入共 1,478 个相机中心，前段使用原冻结的 32 个 fit IDs。下表的米单位属于 B2 参考坐标。

| 本地只读诊断 | 尺度 | 全 1,478 中心差异中位 | P95 | 解释 |
|---|---:|---:|---:|---|
| 复算原固定尺度 + 前段刚体对齐 | 8.0477147 | 0.826540 m | 1.621608 m | 与原发布结果吻合 |
| 仅用原 32 个中心拟合 Sim(3) | 8.3201199 | 0.586327 m | 1.249863 m | 仍以 B2 作为估计参考 |
| 用全部 1,478 中心拟合，再在同样中心计分 | 9.1032523 | 0.114385 m | 0.397663 m | 乐观的同参考拟合诊断，不是精度提升 |

前段 Sim(3) 在 32 个 fit IDs 之外的中位/P95 为 0.605941/1.251034 m；虽然没有在这些中心上直接拟合，它们仍来自同一相关训练序列和相同 B2 参考，不是独立 benchmark。这个诊断说明需拆开尺度、姿态、局部几何问题，**没有生成一条更准确的新轨迹，没有修复 B2，也没有运行 Map 新实验**。

#### B4. 执行前发现的具体风险，尚不是运行时修复成果

本次交叉审查提出并纳入新计划修订的约束包括：outer fold 内另分 fit/calibration；新 mask 的预测与 MDM 特征不得复用未遮挡缓存；边界任务不能继续与旧 `primary & ~band` 参考相交而得到空分母；hole mask 必须从全距离 Z 定义；`inf` 候选需先过滤再计算损失，不能用 `0×inf` 掩掉；R1–R5 的共同预算及历史 R0 可比性必须明确；VR 不能沿用大厅固定分辨率/尺度接口。

上述是计划与实现要求，不是“已经修复并跑通”的声明。真正执行后须在后续条目补实际代码、输入、结果与失败记录。

### 5. C｜下一阶段已明确的工作，当前尚未执行

六条 lane 形成流水线，而非同时启动六个大训练进程：A 为 Depth/来源/质量学习，B 为 Map/独立尺度与位姿候选，C 为 DN/薄结构，D 为对象与碰撞世界接口，E 为真实交互与校准/数据有效性，F 为独立几何评价、视频、资源调度和发布。

A 线拟真正训练质量头：**Q0 不使用 MDM 特征，Q1 使用冻结 MDM 特征**，保持可审计的共同接口、训练预算和对照容量；结合结构化隐藏与 out-of-fold 预测，比较固定规则和经验风险。另做主距离外置零与 footprint 输入表示消融。模型输出的 validity mask 不叫“正确概率”；训练过质量头也不等于微调了整个 LingBot。

C 线拟完成下列五组必做 240k，并根据真实改动执行两个条件组。这是**下一阶段预算**，不计入当日已完成步数：

| 组 | 拟比较的变化 | 当前状态 |
|---|---|---|
| R1 | B3 共同基线 + sensor-only 保守缺失监督 | 未启动，目标 240k |
| R2 | 同候选体系增加冻结 LingBot，以独立证据硬规则选择 | 未启动，目标 240k |
| R3 | 与 R2 相同候选，使用 out-of-fold 质量头及拒绝规则 | 未启动，目标 240k |
| R4 | R3 + 同预算边界容量分配 | 未启动，目标 240k |
| R5 | R3 仅关闭 normal TV | 未启动，目标 240k |
| R6 | R3 + 独立核验通过、确实变化的局部位姿 | 条件未判定；触发后 240k |
| R7 | 已分别验证的边界与位姿模块组合 | 条件未判定；触发后 240k |

原 sensor 数值/B3 权重只读；缺失监督单独归一化，不能让约 9 亿缺失位置的伪标签数量压倒约 2.35 亿主距离内测量。零候选只有在文件和损失/梯度等价证据齐全时才能作数值等价注释，五个必做组仍保留完整预算；未实施、失败或缺资产不等于等价。历史 R0 不符合新共同协议时另加 R0C。

D/E 线拟实现局部对象、碰撞代理、reset/step/observe、动作与观测时间对齐、可见性与对象版本更新。**PhysTwin 的公开真实 RGB-D 交互数据支线将开展来源/标定/动作接口审计及后续实验，当前未执行该数据恢复、训练或物理校准。** 公开真实动作与受控合成数据的角色必须分开；大厅静态采集本身不能辨识质量、摩擦或接触响应。模型生成画面不自动等于可用真实训练标签。

F 线拟恢复 VR/Faro 做第二场景验证，Faro 仅供评价；同时交付固定视角、全时间段、失败片段与数据有效性评估。新协议不以表现差为由偷偷缩短完整训练，不设墙钟 deadline。各 lane 缺失资源时分别标真实阻塞，并继续其他可执行工作。

### 6. 当日实际完成计数与资源

| 项目 | 本次复核/计划阶段新增量 |
|---|---:|
| GPU Depth 推理 | 0 |
| GPU Map 推理 | 0 |
| DN 训练更新 | 0 |
| 质量头训练 epoch | 0 |
| 物理 rollout / 实机动作 | 0 / 0 |
| 本地已发布轨迹对齐诊断 | 1 组，含 3 种对齐口径、1,478 个中心 |
| 解码并分时段检查的已发布预览视频 | 2 段，共 28 秒；不是新生成的模型视频 |

本次由多个审阅分支并行完成 Depth/数据、Map/轨迹、交互/文献工作，协调者汇总计划与报告；没有在 AutoDL 上并行启动这些新实验。当前记录不提供虚构 GPU 利用率、训练 PID 或远程任务完成时间。

历史 LingBot 运行使用 RTX PRO 6000 Blackwell Server 96 GB；Depth 稳定 GPU 段中位约 55.1 ms，端到端约 96.2 ms。历史 DN 峰 RSS 约 79 GiB。这些是后续调度的参考值，**不是今日资源采样**。下轮需依据实际 25 CPU/120 GB RAM/96 GB VRAM 的可用配额、RSS 与 reserved 实测安排重任务；共享缓存、有限预取与 CPU 评价可并行，不能默认六个 79 GiB 训练进程同时运行。

### 7. 未解决问题、负结果与本阶段偏差

- LingBot 在当前固定人工隐藏任务整体落后 NN，现阶段未证明自然孔洞的净新增几何价值；候选质量头、输入表示和独立几何评价均待执行。
- 原孔洞的完整来源比例还没有测量；native packet 未获当前恢复 receipt，不能将未知 RGB 空洞强行标成传感器失效。
- B2 仍不是 GT，可疑局部姿态尚未由本次诊断修复；全轨迹 Sim(3) 的较低差异只是参考拟合结果。
- 当前外观改善不能认证薄杆直径、接触表面或碰撞闭合性；物理对象资产、质量/摩擦识别、动作响应与合成数据增益尚无新完成结果。
- VR/Faro、B2/B3 checkpoint 和 DN 环境的当前服务器可用性需先核实；PhysTwin 实际数据条件与可用动作/观测证据也需核查。
- 本次新增范围是更完整的算法与交互执行计划；没有改变已发布 v1 的输出、阈值或分母来美化旧结果。新风险判断和输入消融应产生新版本，不能覆盖原失败证据。

### 8. 产物与身份清单

本次新增或更新的发布内容包括 [现状复核](reports/interactive-world-review/2026-11-28/README.md)、[完整计划](docs/17_interactive_world_plan.md)、[执行提示词](prompts/interactive_world_20261128.md)、[协议](configs/interactive_world_protocol.json)、[文献说明](reports/interactive-world-review/2026-11-28/literature.md)、[本地对齐诊断](reports/interactive-world-review/2026-11-28/map_alignment_diagnostic.json)和本日志。计划/提示词/协议的最终文件身份随所在 Git 提交固定，不在写作中预填可能失效的哈希，也不计算日志自身的递归哈希。

本次实际读取或生成并核对过的稳定证据身份如下：

| 仓库相对路径 | 字节数 | SHA-256 |
|---|---:|---|
| `reports/lingbot-depth-map/20261128-v1/previews/depth_preview.mp4` | 638426 | `d911ecc1290af0fdb629800bb8334085b5296443ef53df3d8baca28304ff213c` |
| `reports/lingbot-depth-map/20261128-v1/previews/map_preview.mp4` | 869517 | `5123ab92d26d5c370cfe9831f98db264b8d0cfd92c7bffe966dcd30dab4bc126` |
| `reports/interactive-world-review/2026-11-28/map_alignment_diagnostic.json` | 5503 | `b624461c4c9f100c643533d2c0e7cc505819078bd252b7134dd4ac0b34e0ee7f` |

诊断输入哈希已记录在 JSON 中：`trajectory.json` 为 `961ae9c7008e5c99f9826b411205b34216e085c3f37a2176ff7f4e80c8d97103`；`alignment.json` 为 `eecb6524d019bfb2ba6583dc4c50fb28cc4586404012586488c552d9694b3821`。二者均来自审阅的 `ffc157fe…`，不是新采集数据。

同日并发录屏另有已核对的 receipt：`/root/autodl-tmp/DN-Splatter/.local/runs/lingbot-depth-map-20261128-v1/media/hall-recording/hall_rgb_sensor_map_cloud_1080p.mp4`，**169,046,476 bytes**，SHA-256 `2aa994e60386b39ab4501bb7b34783dafb6be898ed38489809c163366a88b864`。这里登记的是 [hall_recording.json](reports/lingbot-depth-map/20261128-v1/hall_recording.json) 的服务器产物身份，不表示本次已经取得并观看该文件。

其他历史大产物仍以 [LingBot artifacts.json](reports/lingbot-depth-map/20261128-v1/artifacts.json)、[B3 video.json](reports/capture-full-quality-v3/20261122-v1/video.json)及相应训练清单为准。本次计划/审阅自身没有新增服务器 checkpoint、完整模型视频或物理轨迹，不能将并发录屏成果计作本次模型实验。

### 9. GitHub 发布、恢复入口与下一步

**GitHub 提交：本条目随所在提交发布，以 Git 历史为准。** 历史算法结果审阅基线为 `ffc157fe30b01796f12e41361c6b2d3ace33521e`；同日录屏回执追加于 `94d17e968ec65854d616f2215bca5135b9d5d905`。新的计划提交应保留并基于该更新；本条目不预编一个未来推送 SHA。协调者推送后读取远端核验真实提交和文件，后续日条目可引用该实际 commit。

新阶段恢复/启动的规范入口是 [完整 Codex 提示词](prompts/interactive_world_20261128.md)与 [机器协议](configs/interactive_world_protocol.json)。当前尚未启动新阶段，不存在可填的运行 PID、已完成更新或最新新 checkpoint。执行者先检查现有进程/锁和资产，实施所需脚本，再以真实入口记录启动；不能仅因为计划列出脚本名称就声称命令已经可运行。

下一步先完成新阶段实际 inventory、恢复所需旧资产并冻结输入/划分；A/B/F 的独立准备并行，C 在各对照输入就绪后进入完整训练，D/E 按各自数据与接口进度推进。Nerfstudio 恢复应读取本 run 的实际 `saved_step`，大厅剩余量为 `240000-(saved_step+1)`，保留调度、优化器、采样/RNG 与初始化身份；不加载历史 B2 checkpoint 后宣称从头公平对照。

真正需要新的实机数据时，另列所需对象、动作、观测、标定和授权，不能用大厅静态序列假装已取得交互真值。后续每天继续在本文件记录实际完成、负结果、资源和可恢复状态。

## 2026-11-28｜新服务器正式执行与 tmux 交接

用户指定本项目专用实例，授权在 tmux 稳定、任务可以脱离聊天后交接。运行 ID 为 `interactive-world-20261128-v1`。核对工作区、origin、旧任务锁后，本地 main 确认包含 `f10e91805877b197d49107347844b675df856d3f`，服务器 main 从 `94d17e9` 快进至该版本。初次盘点为 25 核 cgroup 配额、208 个可见逻辑 CPU、120 GiB 主存上限、97,887 MiB GPU 显存和约 507 GiB 可用项目盘。历史五个 LingBot 锁文件属于旧 run；本轮用不同目录和内核锁。

**恢复。** 读取既有 H 盘归档，封存输入索引 SHA-256 为 `a33d58c5e9dfd725cf2536bbd0e95a33c6268a01c39086f7581af5239bc6de97`。服务器逐文件校验了环境与固定源码 94,445 个文件、1,399 个链接，大厅输入和权重 7,026 个文件，VR/Faro 2,437 个文件，以及 B2/B3 两个 210k checkpoint 及配置共 4 个文件。原生 packet 校验 3,696 个成员、714,380,816 B。恢复器首轮将空文件误作有内容的分块，改在目标创建并核验空文件。R0C 首次准备时 LPIPS 重复下载，在零更新时保留下载部分，接入从归档恢复的 244,408,911 B 正确权重。两条 gsplat CUDA 后端均在真实 VR 帧上通过梯度检查。[恢复收据与哈希](reports/interactive-world/20261128-v1/inventory.json) · [Blackwell 核验](reports/interactive-world/20261128-v1/dn_blackwell.json)

**A、B。** 全 1,478 帧完成 4,434 个遮挡组合、13,302 个条件输入。原生足迹、连续块、几何边界单种输入表示的计分分母为 5,959,722、4,220,696、23,316,483。首次多进程继承 OpenCV 线程锁，改用 spawn 后，3 个 CPU worker 用 428.08 s 完成 R1 监督。R1 在 901,836,249 个自然孔洞中接受 509,421 个候选，R2 接受 761,830 个，其中 379,369 个选择 MDM。五折收益以外折评分为准。B 线 840 帧拟合和 558 帧审计得到全局尺度 9.23860；在 12,333,809 个有效审计像素上，MAE 从历史前缀尺度的 0.4880 m 降至 0.4010 m，跨视角条件 MAE 升至 1.1022 m。有序预取流实际处理 1,478 帧，流式 24.59 帧/s，含冷启动 5.75 帧/s。全部 653,819,904 个 CPU 输入标量逐位相等，输出从首个八帧块已有差异，具体 GPU 环节待定位。三个预注册疑难帧的候选均未通过单帧验收，其他时间段继续计算。[Map 计时](reports/interactive-world/20261128-v1/map_ordered_stream.json) · [输入核验](reports/interactive-world/20261128-v1/map_cpu_equivalence.json)

**C、F。** B3 真实曲线给出统一高斯上限 2,071,347，触发 R0C。R0C 首个正式 batch 与历史 B3 的帧 01584、loss 0.3945617676、122,209,473 个梯度一致。R0C、R1 首次实际改变容量均在 step 5600。北京时间 19:14:31，R0C 至少 43,000 步，R1 至少 37,800 步，VR0C 完成 30,000 步，三个已校验恢复点分别为 40k、30k、30k，均含 7 个优化器、调度器、采样队列及 RNG。大厅 30k 全 184 张验证图、29,222,080 个参考像素中，R0C/R1 MAE 为 0.14210/0.14429 m，10 cm 正确覆盖为 71.7965%/71.8428%。VR 实际宽 738、高 994，原计划文字对调 H/W。全 376 训练帧无自然缺测，VR1/VR2 两组预算均保留。VR0C 的 42 帧同采集、186 帧异采集 Faro MAE 为 3.420、4.319 cm，分母 26,525,046、114,993,165；已完成 418 视角裁剪，严格 376 视角另记。[首个验证节点、Faro 与条件位姿](reports/interactive-world/20261128-v1/first_validation_summary.json)

**D、E。** 大厅首次单中心选面失败，固定桌面 ROI 重建后，0.247 × 0.1365 m 支撑区内部 75/75 个原始点位于 35 mm 带内，另有 9 个训练时组支持。插入合成刚体的 90 步回放重复一致，51 步出现接触，最大穿透 0.767 mm。PushT 真实 60 条按组冻结 36/12/12，测试集 10,082 帧中有 9,778 个有效对象标签。C0/C1/C2/C3 开环位置误差分别为 36.19、38.07、35.50、35.50 mm。512 组相同初态与动作生成 1,536 条、230,400 步，每个版本均有 148/512 条发生 >5 mm 穿透，均已保留。15 个小预测器各完成 20k；C0 增强在三个种子的真实 2 秒任务上都优于 RealOnly，C2、C3 的 512 条对象轨迹完全相同。PhysTwin 两例在 0.5 s 末帧的 G-NN→G-LingBot 跟踪误差为 17.31→21.47 cm（8 点）、21.43→15.02 cm（9 点），G-Q1 依赖折 0 校准。真实机器人策略成功率未评测。[完整数据和探针结果](reports/interactive-world/20261128-v1/pusht_results.json) · [推绳](reports/interactive-world/20261128-v1/phystwin_results.json) · [留出视频](reports/interactive-world/20261128-v1/previews/pusht_heldout_60s.mp4)

**资源与发布。** DN 共享只读 mmap 并预取下一帧，调度依据实际 cgroup 可回收文件页、增量工作集、PSS/USS、CUDA reserved。18:14:12–19:14:11 的 180 次采样平均 GPU 利用率为 99.36%，R0C、R1、VR0C 分别推进 21,700、19,600、5,500 步，cgroup OOM 与 OOM kill 为零。19:10 起另用 4 个 CPU worker 拟合已落盘的匹配。项目根目录执行 `bash scripts/launch_interactive_world.sh status`，总调度在 `dn-interactive` socket 的 `interactive-world` 会话，A 线使用 `iw-a` 的 `iw-a-coordinator`。PushT 窗口已以退出码 0 收尾。服务器自身的 GitHub 写入探测未获确认，发布使用本机现有 GitHub 身份；训练、评价、每日日志在服务器独立执行。首次执行提交哈希以本条所在 Git 历史及远端回读为准。[试验总表](reports/interactive-world/20261128-v1/README.md) · [实测状态、产物路径与哈希](reports/interactive-world/latest.json)

### 19:21｜VR0C 与两例真实 RGB-D 完成评价

首次执行提交 `7872b084574844c7c4802324236694afc002768d` 已分别从 GitHub、本机和指定服务器读回。该提交含完整代码、分支回执、留出视频和复现入口。此后 VR0C 的严格 376 视角裁剪完成，F-score 为 0.868006，accuracy 0.028940 m，completeness 0.022032 m。调度器已释放其评价槽并启动 VR1。大厅第 0 折在 39,950,843 个校准候选上选择 Q0 的第 20 个、Q1 的第 22 个 epoch。两例 PhysTwin 均完成 G-Q1，0.5 秒末帧跟踪误差为粗绳 17.46 cm（8 点）、细绳 17.59 cm（9 点）。G-Q1 在粗绳减轻直接补全的误差，在细绳介于 NN 和直接补全之间。[质量头选点](reports/interactive-world/20261128-v1/q_fold0_epoch_selection.json) · [Faro 完成清单](reports/interactive-world/20261128-v1/vr0c_complete.json) · [推绳三路结果](reports/interactive-world/20261128-v1/phystwin_results.json)

19:24 补充。全 1,846 个大厅时刻已作为独立静态诊断运行，沿用 30 个遮挡位置、3 个困难位姿，37 组共 472 个背景锚点。实测 259 帧支持充分、1,553 帧证据弱。可更新的 11,084 个跨组比较含 9,017 次前方遮挡，未因此撤回旧表面；1,324 次可靠看穿中，M1/M2 各新撤回 233 次。静止假设下记疑似误更新，未获得独立运动标签。结果 SHA-256 为 `844befa4593b3f3f078015014553a3ed7cb0ba1d21fef36623dd4485fb409966`。[静态全厅审计](reports/interactive-world/20261128-v1/hall_static_memory.json)


### 2026-11-28T19:24:35+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 121,800 步，其中可从已落盘 checkpoint 恢复 110,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 47,900 | 40,000 | 15993 | running |
| R1 | train | 42,300 | 40,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 1,600 | 0 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 16.72 GiB，cgroup 总用量 99.25 GiB，清洁非活跃文件页 24.65 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 6c2c480859bcd096 -->


### 2026-11-28T19:27:35+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 127,300 步，其中可从已落盘 checkpoint 恢复 110,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 49,700 | 40,000 | 15993 | running |
| R1 | train | 44,000 | 40,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 3,600 | 0 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 17.36 GiB，cgroup 总用量 98.43 GiB，清洁非活跃文件页 24.85 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 5efbd8169ede1248 -->


### 2026-11-28T19:28:36+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 129,200 步，其中可从已落盘 checkpoint 恢复 120,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 50,300 | 50,000 | 15993 | running |
| R1 | train | 44,600 | 40,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 4,300 | 0 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 17.38 GiB，cgroup 总用量 100.88 GiB，清洁非活跃文件页 25.53 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence cae91e96f179375f -->


### 2026-11-28T19:38:39+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 146,400 步，其中可从已落盘 checkpoint 恢复 130,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 56,100 | 50,000 | 15993 | running |
| R1 | train | 49,800 | 40,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 10,500 | 10,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 17.07 GiB，cgroup 总用量 101.84 GiB，清洁非活跃文件页 26.25 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 88b364e1b9f4d815 -->


### 2026-11-28T19:39:40+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 148,200 步，其中可从已落盘 checkpoint 恢复 140,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 56,700 | 50,000 | 15993 | running |
| R1 | train | 50,300 | 50,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 11,200 | 10,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 17.28 GiB，cgroup 总用量 102.58 GiB，清洁非活跃文件页 26.91 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 36749b6e4909dbe8 -->


### 2026-11-28T19:45:41+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 159,200 步，其中可从已落盘 checkpoint 恢复 150,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 60,100 | 60,000 | 15993 | running |
| R1 | train | 53,700 | 50,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 15,400 | 10,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 16.48 GiB，cgroup 总用量 104.87 GiB，清洁非活跃文件页 27.18 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 5156aff84375afec -->


### 2026-11-28T19:47:42+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 163,200 步，其中可从已落盘 checkpoint 恢复 150,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 61,300 | 60,000 | 15993 | running |
| R1 | train | 54,900 | 50,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 17,000 | 10,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 16.07 GiB，cgroup 总用量 103.65 GiB，清洁非活跃文件页 27.23 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence b18a53dc5a161cb8 -->


### 2026-11-28T19:51:43+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 170,800 步，其中可从已落盘 checkpoint 恢复 160,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 63,700 | 60,000 | 15993 | running |
| R1 | train | 57,100 | 50,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 20,000 | 20,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 16.63 GiB，cgroup 总用量 106.19 GiB，清洁非活跃文件页 27.34 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 4900f0347d743177 -->


### 2026-11-28T19:57:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 181,800 步，其中可从已落盘 checkpoint 恢复 170,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 67,200 | 60,000 | 15993 | running |
| R1 | train | 60,100 | 60,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 24,500 | 20,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 16.51 GiB，cgroup 总用量 105.57 GiB，清洁非活跃文件页 27.94 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence ceec288275531307 -->


### 2026-11-28T19:59:46+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 185,500 步，其中可从已落盘 checkpoint 恢复 170,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 68,400 | 60,000 | 15993 | running |
| R1 | train | 61,200 | 60,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 25,900 | 20,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 16.51 GiB，cgroup 总用量 105.58 GiB，清洁非活跃文件页 27.94 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence e2ad21514abcea52 -->


### 2026-11-28T20:02:47+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 191,500 步，其中可从已落盘 checkpoint 恢复 180,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 70,300 | 70,000 | 15993 | running |
| R1 | train | 63,000 | 60,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | train | 28,200 | 20,000 | 33189 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 16.39 GiB，cgroup 总用量 106.97 GiB，清洁非活跃文件页 28.55 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence e7d5615ab8ff938b -->


### 2026-11-28T20:05:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 197,200 步，其中可从已落盘 checkpoint 恢复 190,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 72,300 | 70,000 | 15993 | running |
| R1 | train | 64,900 | 60,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 13.16 GiB，cgroup 总用量 107.39 GiB，清洁非活跃文件页 28.72 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 9c419c2a794a08d1 -->


### 2026-11-28T20:07:49+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 200,100 步，其中可从已落盘 checkpoint 恢复 190,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 73,800 | 70,000 | 15993 | running |
| R1 | train | 66,300 | 60,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 16.68 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 23.14 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 974e636ef4a89f1e -->


### 2026-11-28T20:13:51+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 208,500 步，其中可从已落盘 checkpoint 恢复 200,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 78,100 | 70,000 | 15993 | running |
| R1 | train | 70,400 | 70,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 13.54 GiB，cgroup 总用量 91.80 GiB，清洁非活跃文件页 17.68 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 4935383fd8700be3 -->


### 2026-11-28T20:16:31+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 212,300 步，其中可从已落盘 checkpoint 恢复 210,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 80,000 | 80,000 | 15993 | running |
| R1 | train | 72,300 | 70,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 13.42 GiB，cgroup 总用量 92.70 GiB，清洁非活跃文件页 18.31 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 56e9b256b99c6db8 -->


### 2026-11-28T20:17:32+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 213,800 步，其中可从已落盘 checkpoint 恢复 210,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 80,800 | 80,000 | 15993 | running |
| R1 | train | 73,000 | 70,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 12.70 GiB，cgroup 总用量 97.12 GiB，清洁非活跃文件页 18.21 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 3f172c3add8a5e6f -->


### 2026-11-28T20:25:34+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 219,100 步，其中可从已落盘 checkpoint 恢复 210,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 83,600 | 80,000 | 15993 | running |
| R1 | train | 75,500 | 70,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.61 GiB，cgroup 总用量 98.49 GiB，清洁非活跃文件页 17.83 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 55b1dc339cfcf1ff -->


### 2026-11-28T20:37:38+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 228,900 步，其中可从已落盘 checkpoint 恢复 220,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 88,800 | 80,000 | 15993 | running |
| R1 | train | 80,100 | 80,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 15.57 GiB，cgroup 总用量 99.53 GiB，清洁非活跃文件页 18.12 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence d28606e0cb9c5585 -->


### 2026-11-28T20:39:38+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 231,700 步，其中可从已落盘 checkpoint 恢复 230,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 90,000 | 90,000 | 15993 | running |
| R1 | train | 81,700 | 80,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R4 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R5 | train | 0 | 0 | — | waiting for a_depth/supervision/R3/manifest.json |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 15.23 GiB，cgroup 总用量 102.41 GiB，清洁非活跃文件页 18.06 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 735713e803e3296d -->


### 2026-11-28T20:45:40+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 235,500 步，其中可从已落盘 checkpoint 恢复 230,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 92,000 | 90,000 | 15993 | running |
| R1 | train | 83,500 | 80,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | 35279 | running |
| VR2 | train | 0 | 0 | — | three heavy workers already active |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 14.72 GiB，cgroup 总用量 100.73 GiB，清洁非活跃文件页 18.41 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 473a1bc3b72be361 -->


### 2026-11-28T20:56:44+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 244,700 步，其中可从已落盘 checkpoint 恢复 230,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 96,800 | 90,000 | 15993 | running |
| R1 | train | 87,900 | 80,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 0 | 0 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 12.07 GiB，cgroup 总用量 95.48 GiB，清洁非活跃文件页 18.37 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 34c0a8bba42c2038 -->


### 2026-11-28T21:00:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 252,500 步，其中可从已落盘 checkpoint 恢复 240,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 99,600 | 90,000 | 15993 | running |
| R1 | train | 90,100 | 90,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 2,800 | 0 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 15.55 GiB，cgroup 总用量 97.45 GiB，清洁非活跃文件页 18.38 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 0b57c97f3ec40eec -->


### 2026-11-28T21:01:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 254,400 步，其中可从已落盘 checkpoint 恢复 250,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 100,200 | 100,000 | 15993 | running |
| R1 | train | 90,700 | 90,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 3,500 | 0 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.24 GiB，cgroup 总用量 98.00 GiB，清洁非活跃文件页 18.92 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 12d48228351378ca -->


### 2026-11-28T21:10:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 272,200 步，其中可从已落盘 checkpoint 恢复 260,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 106,100 | 100,000 | 15993 | running |
| R1 | train | 96,100 | 90,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 10,000 | 10,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.98 GiB，cgroup 总用量 98.94 GiB，清洁非活跃文件页 18.77 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 1834276d8dd1fcd2 -->


### 2026-11-28T21:16:50+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 283,800 步，其中可从已落盘 checkpoint 恢复 270,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 110,000 | 110,000 | 15993 | running |
| R1 | train | 99,600 | 90,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 14,200 | 10,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 15.92 GiB，cgroup 总用量 99.49 GiB，清洁非活跃文件页 19.43 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence b7fb5815515428d8 -->


### 2026-11-28T21:17:51+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 285,700 步，其中可从已落盘 checkpoint 恢复 280,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 110,600 | 110,000 | 15993 | running |
| R1 | train | 100,200 | 100,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 14,900 | 10,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 16.78 GiB，cgroup 总用量 100.07 GiB，清洁非活跃文件页 20.46 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 6ebc44c066c2779b -->


### 2026-11-28T21:24:53+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 300,000 步，其中可从已落盘 checkpoint 恢复 290,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 115,000 | 110,000 | 15993 | running |
| R1 | train | 104,400 | 100,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 20,600 | 20,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.77 GiB，cgroup 总用量 100.87 GiB，清洁非活跃文件页 21.18 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence a71e39970173b47e -->


### 2026-11-28T21:32:56+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 316,400 步，其中可从已落盘 checkpoint 恢复 300,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 120,000 | 120,000 | 15993 | running |
| R1 | train | 109,200 | 100,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 27,200 | 20,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 15.66 GiB，cgroup 总用量 101.46 GiB，清洁非活跃文件页 21.65 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 25b0dc0e319c0655 -->


### 2026-11-28T21:34:56+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 320,300 步，其中可从已落盘 checkpoint 恢复 310,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 121,300 | 120,000 | 15993 | running |
| R1 | train | 110,300 | 110,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | train | 28,700 | 20,000 | 46859 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.75 GiB，cgroup 总用量 101.93 GiB，清洁非活跃文件页 21.70 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence a0ac1fe2e217f916 -->


### 2026-11-28T21:36:57+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 324,300 步，其中可从已落盘 checkpoint 恢复 320,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 122,800 | 120,000 | 15993 | waiting for next sample |
| R1 | train | 111,500 | 110,000 | 16581 | waiting for next sample |
| R2 | train | 0 | 0 | — | waiting for next sample |
| R3 | train | 0 | 0 | — | waiting for next sample |
| R4 | train | 0 | 0 | — | waiting for next sample |
| R5 | train | 0 | 0 | — | waiting for next sample |
| R6 | train | 0 | 0 | — | waiting for next sample |
| R7 | train | 0 | 0 | — | waiting for next sample |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | admitted |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 95%，整卡已用显存 12.53 GiB，cgroup 总用量 99.98 GiB，清洁非活跃文件页 21.75 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence a343443d05aaf1a3 -->


### 2026-11-28T21:45:40+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 338,300 步，其中可从已落盘 checkpoint 恢复 330,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 130,400 | 130,000 | 15993 | running |
| R1 | train | 117,900 | 110,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 14.24 GiB，cgroup 总用量 92.48 GiB，清洁非活跃文件页 11.31 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 5fd06560869f54bf -->


### 2026-11-28T21:48:41+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 343,000 步，其中可从已落盘 checkpoint 恢复 340,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 133,000 | 130,000 | 15993 | running |
| R1 | train | 120,000 | 120,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 12.74 GiB，cgroup 总用量 97.19 GiB，清洁非活跃文件页 11.69 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence d631a7abdcaa4b2b -->


### 2026-11-28T22:05:46+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 355,900 步，其中可从已落盘 checkpoint 恢复 350,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 140,000 | 140,000 | 15993 | running |
| R1 | train | 125,900 | 120,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.35 GiB，cgroup 总用量 98.12 GiB，清洁非活跃文件页 12.23 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence acb396c1e5368e3b -->


### 2026-11-28T22:11:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 364,800 步，其中可从已落盘 checkpoint 恢复 360,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 144,600 | 140,000 | 15993 | running |
| R1 | train | 130,200 | 130,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.53 GiB，cgroup 总用量 99.82 GiB，清洁非活跃文件页 12.90 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence a28e8cc74daa756f -->


### 2026-11-28T22:15:49+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 367,200 步，其中可从已落盘 checkpoint 恢复 360,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 145,900 | 140,000 | 15993 | running |
| R1 | train | 131,300 | 130,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | awaiting independent pose audit |
| R7 | train | 0 | 0 | — | awaiting independent pose audit |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 15.53 GiB，cgroup 总用量 99.52 GiB，清洁非活跃文件页 12.92 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 3601d54cabc7ecf0 -->


### 2026-11-28T22:25:53+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 375,900 步，其中可从已落盘 checkpoint 恢复 370,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 150,300 | 150,000 | 15993 | running |
| R1 | train | 135,600 | 130,000 | 16581 | running |
| R2 | train | 0 | 0 | — | three heavy workers already active |
| R3 | train | 0 | 0 | — | three heavy workers already active |
| R4 | train | 0 | 0 | — | three heavy workers already active |
| R5 | train | 0 | 0 | — | three heavy workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | 48531 | running |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 11.50 GiB，cgroup 总用量 99.35 GiB，清洁非活跃文件页 13.04 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence a899753e41c208d2 -->


### 2026-11-28T22:27:53+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 379,700 步，其中可从已落盘 checkpoint 恢复 370,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 152,200 | 150,000 | 15993 | running |
| R1 | train | 137,500 | 130,000 | 16581 | running |
| R2 | train | 0 | 0 | — | RAM admission |
| R3 | train | 0 | 0 | — | RAM admission |
| R4 | train | 0 | 0 | — | RAM admission |
| R5 | train | 0 | 0 | — | RAM admission |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 49%，整卡已用显存 9.02 GiB，cgroup 总用量 91.66 GiB，清洁非活跃文件页 13.19 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 19c37e27475243b4 -->


### 2026-11-28T22:30:54+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 385,100 步，其中可从已落盘 checkpoint 恢复 380,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 155,000 | 150,000 | 15993 | running |
| R1 | train | 140,100 | 140,000 | 16581 | running |
| R2 | train | 0 | 0 | — | RAM admission |
| R3 | train | 0 | 0 | — | RAM admission |
| R4 | train | 0 | 0 | — | RAM admission |
| R5 | train | 0 | 0 | — | RAM admission |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 95%，整卡已用显存 9.02 GiB，cgroup 总用量 92.18 GiB，清洁非活跃文件页 13.74 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence bef74d7c141bac77 -->


### 2026-11-28T22:36:56+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 396,200 步，其中可从已落盘 checkpoint 恢复 390,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 160,500 | 160,000 | 15993 | running |
| R1 | train | 145,700 | 140,000 | 16581 | running |
| R2 | train | 0 | 0 | — | RAM admission |
| R3 | train | 0 | 0 | — | RAM admission |
| R4 | train | 0 | 0 | — | RAM admission |
| R5 | train | 0 | 0 | — | RAM admission |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 43%，整卡已用显存 9.02 GiB，cgroup 总用量 94.64 GiB，清洁非活跃文件页 14.63 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 25a1f88fc80ea4d2 -->


### 2026-11-28T22:41:58+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 405,000 步，其中可从已落盘 checkpoint 恢复 400,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 165,000 | 160,000 | 15993 | running |
| R1 | train | 150,000 | 150,000 | 16581 | running |
| R2 | train | 0 | 0 | — | RAM admission |
| R3 | train | 0 | 0 | — | RAM admission |
| R4 | train | 0 | 0 | — | RAM admission |
| R5 | train | 0 | 0 | — | RAM admission |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 7%，整卡已用显存 10.08 GiB，cgroup 总用量 96.97 GiB，清洁非活跃文件页 15.26 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 06f035fc959eca6a -->


### 2026-11-28T22:50:03+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 418,500 步，其中可从已落盘 checkpoint 恢复 410,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 170,400 | 170,000 | 15993 | running |
| R1 | train | 154,900 | 150,000 | 16581 | running |
| R2 | train | 3,200 | 0 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 16.06 GiB，cgroup 总用量 108.66 GiB，清洁非活跃文件页 17.79 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 3eba575cb0782bd6 -->


### 2026-11-28T22:59:02+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 434,900 步，其中可从已落盘 checkpoint 恢复 420,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 176,500 | 170,000 | 15993 | running |
| R1 | train | 160,500 | 160,000 | 16581 | running |
| R2 | train | 7,900 | 0 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 13.44 GiB，cgroup 总用量 102.47 GiB，清洁非活跃文件页 18.39 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 99e60dfeed42a2bb -->


### 2026-11-28T23:02:49+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 442,400 步，其中可从已落盘 checkpoint 恢复 430,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 179,300 | 170,000 | 15993 | running |
| R1 | train | 163,100 | 160,000 | 16581 | running |
| R2 | train | 10,000 | 10,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 13.47 GiB，cgroup 总用量 104.83 GiB，清洁非活跃文件页 19.21 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence e76cd9bbc52e6160 -->


### 2026-11-28T23:03:51+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `4fce6619f49b1662700508b0bdf80ac859cd8200`。当前正式训练累计下界 444,400 步，其中可从已落盘 checkpoint 恢复 440,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 180,000 | 180,000 | 15993 | running |
| R1 | train | 163,800 | 160,000 | 16581 | running |
| R2 | train | 10,600 | 10,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 13.51 GiB，cgroup 总用量 103.89 GiB，清洁非活跃文件页 19.32 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

<!-- interactive-world-evidence 64094ed7a2a69882 -->


### 2026-11-28T23:15:14+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 466,300 步，其中可从已落盘 checkpoint 恢复 450,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 187,700 | 180,000 | 15993 | running |
| R1 | train | 171,500 | 170,000 | 16581 | running |
| R2 | train | 17,100 | 10,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 95%，整卡已用显存 13.51 GiB，cgroup 总用量 104.56 GiB，清洁非活跃文件页 19.95 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,063,700 步，最近 30 分钟合计吞吐 112,247 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,985 步/小时。

北京时间 22:42，R2 加入正式训练，原有两组继续运行。原调度器将 VR 终评期间整容器的文件缓存增长分别计入 R0C 和 R1，使 R2 的主存准入达到 87.64 GiB。现按进程树 PSS/USS、瞬态峰值及同一启动窗口内的 cgroup 增量调度，保留原 RAM 和 VRAM 余量。后续组按数值验证结果采用 GPU 图像预取、孔洞项缓存和诊断计算调度。大厅选中模型的渲染也在终评阶段复用。实测数字、分母、适用范围和哈希见[加速记录](reports/interactive-world/20261128-v1/acceleration/README.md)。

<!-- interactive-world-evidence d573ee5f4bd247ca -->


### 2026-11-28T23:19:23+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 474,300 步，其中可从已落盘 checkpoint 恢复 460,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 190,600 | 190,000 | 15993 | running |
| R1 | train | 174,200 | 170,000 | 16581 | running |
| R2 | train | 19,500 | 10,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 13.50 GiB，cgroup 总用量 105.20 GiB，清洁非活跃文件页 20.51 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,055,700 步，最近 30 分钟合计吞吐 114,067 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,877 步/小时。

<!-- interactive-world-evidence 3d36af61cd8acf82 -->


### 2026-11-28T23:20:25+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 476,200 步，其中可从已落盘 checkpoint 恢复 470,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 191,300 | 190,000 | 15993 | running |
| R1 | train | 174,900 | 170,000 | 16581 | running |
| R2 | train | 20,000 | 20,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 14.35 GiB，cgroup 总用量 105.98 GiB，清洁非活跃文件页 21.21 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,053,800 步，最近 30 分钟合计吞吐 114,270 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,858 步/小时。

<!-- interactive-world-evidence 814b76369b62953c -->


### 2026-11-28T23:28:20+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 491,500 步，其中可从已落盘 checkpoint 恢复 480,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 197,000 | 190,000 | 15993 | running |
| R1 | train | 180,000 | 180,000 | 16581 | running |
| R2 | train | 24,500 | 20,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 60%，整卡已用显存 13.79 GiB，cgroup 总用量 106.60 GiB，清洁非活跃文件页 21.95 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,038,500 步，最近 30 分钟合计吞吐 115,600 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,644 步/小时。

<!-- interactive-world-evidence 567d2101d2ee8c49 -->


### 2026-11-28T23:33:10+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 500,600 步，其中可从已落盘 checkpoint 恢复 490,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 200,400 | 200,000 | 15993 | running |
| R1 | train | 183,000 | 180,000 | 16581 | running |
| R2 | train | 27,200 | 20,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 13.92 GiB，cgroup 总用量 107.19 GiB，清洁非活跃文件页 22.08 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,029,400 步，最近 30 分钟合计吞吐 115,200 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,533 步/小时。

<!-- interactive-world-evidence 1476bf17ab514dde -->


### 2026-11-28T23:38:20+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 510,400 步，其中可从已落盘 checkpoint 恢复 500,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 204,000 | 200,000 | 15993 | running |
| R1 | train | 186,400 | 180,000 | 16581 | running |
| R2 | train | 30,000 | 30,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 13.28 GiB，cgroup 总用量 108.12 GiB，清洁非活跃文件页 22.78 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,019,600 步，最近 30 分钟合计吞吐 115,000 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,406 步/小时。

<!-- interactive-world-evidence ec5daf7f6f27b218 -->


### 2026-11-28T23:44:12+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 522,000 步，其中可从已落盘 checkpoint 恢复 510,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 208,300 | 200,000 | 15993 | running |
| R1 | train | 190,400 | 190,000 | 16581 | running |
| R2 | train | 33,300 | 30,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 13.39 GiB，cgroup 总用量 108.69 GiB，清洁非活跃文件页 22.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,008,000 步，最近 30 分钟合计吞吐 115,400 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,214 步/小时。

<!-- interactive-world-evidence 572525c216b071d0 -->


### 2026-11-28T23:47:18+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 528,000 步，其中可从已落盘 checkpoint 恢复 520,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 210,300 | 210,000 | 15993 | running |
| R1 | train | 192,500 | 190,000 | 16581 | running |
| R2 | train | 35,200 | 30,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 13.34 GiB，cgroup 总用量 109.27 GiB，清洁非活跃文件页 22.92 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 1,002,000 步，最近 30 分钟合计吞吐 115,400 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 98,123 步/小时。

<!-- interactive-world-evidence 5cf8975c7db0a4df -->


### 2026-11-28T23:56:16+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 545,600 步，其中可从已落盘 checkpoint 恢复 530,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 216,800 | 210,000 | 15993 | running |
| R1 | train | 198,300 | 190,000 | 16581 | running |
| R2 | train | 40,500 | 40,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 14.20 GiB，cgroup 总用量 110.04 GiB，清洁非活跃文件页 23.75 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 984,400 步，最近 30 分钟合计吞吐 116,000 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,831 步/小时。

<!-- interactive-world-evidence b6b8bbb7c2b715fb -->


### 2026-11-28T23:59:22+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 551,700 步，其中可从已落盘 checkpoint 恢复 540,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 219,100 | 210,000 | 15993 | running |
| R1 | train | 200,200 | 200,000 | 16581 | running |
| R2 | train | 42,400 | 40,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 13.61 GiB，cgroup 总用量 110.64 GiB，清洁非活跃文件页 24.31 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 978,300 步，最近 30 分钟合计吞吐 116,800 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,727 步/小时。

<!-- interactive-world-evidence 4c2f7cf02d9b1b7f -->


### 2026-11-29T00:00:24+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 553,800 步，其中可从已落盘 checkpoint 恢复 540,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 219,900 | 210,000 | 15993 | running |
| R1 | train | 200,900 | 200,000 | 16581 | running |
| R2 | train | 43,000 | 40,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 13.61 GiB，cgroup 总用量 110.65 GiB，清洁非活跃文件页 24.32 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 976,200 步，最近 30 分钟合计吞吐 116,800 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,685 步/小时。

<!-- interactive-world-evidence 8daeb7352f0c7fb7 -->


### 2026-11-29T00:01:26+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 555,800 步，其中可从已落盘 checkpoint 恢复 550,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 220,600 | 220,000 | 15993 | running |
| R1 | train | 201,600 | 200,000 | 16581 | running |
| R2 | train | 43,600 | 40,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 13.35 GiB，cgroup 总用量 111.18 GiB，清洁非活跃文件页 24.85 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 974,200 步，最近 30 分钟合计吞吐 117,000 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,653 步/小时。

<!-- interactive-world-evidence d620b6d206228dea -->


### 2026-11-29T00:13:30+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 579,300 步，其中可从已落盘 checkpoint 恢复 560,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 229,200 | 220,000 | 15993 | running |
| R1 | train | 209,600 | 200,000 | 16581 | running |
| R2 | train | 50,500 | 50,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 13.75 GiB，cgroup 总用量 112.07 GiB，清洁非活跃文件页 25.74 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 950,700 步，最近 30 分钟合计吞吐 117,400 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,258 步/小时。

<!-- interactive-world-evidence 03b1fa71b0dafafd -->


### 2026-11-29T00:14:12+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 580,800 步，其中可从已落盘 checkpoint 恢复 570,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 229,800 | 220,000 | 15993 | running |
| R1 | train | 210,000 | 210,000 | 16581 | running |
| R2 | train | 51,000 | 50,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 62%，整卡已用显存 13.75 GiB，cgroup 总用量 112.59 GiB，清洁非活跃文件页 26.26 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 949,200 步，最近 30 分钟合计吞吐 117,600 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,221 步/小时。

<!-- interactive-world-evidence 2aa12bc35cdd65e7 -->


### 2026-11-29T00:15:14+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 582,600 步，其中可从已落盘 checkpoint 恢复 580,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 230,500 | 230,000 | 15993 | running |
| R1 | train | 210,500 | 210,000 | 16581 | running |
| R2 | train | 51,600 | 50,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 95%，整卡已用显存 13.75 GiB，cgroup 总用量 113.13 GiB，清洁非活跃文件页 26.33 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 947,400 步，最近 30 分钟合计吞吐 116,800 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 97,208 步/小时。

<!-- interactive-world-evidence f522d40159b5c102 -->


### 2026-11-29T00:28:20+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 608,900 步，其中可从已落盘 checkpoint 恢复 590,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | train | 240,000 | 240,000 | 15993 | running |
| R1 | train | 219,400 | 210,000 | 16581 | running |
| R2 | train | 59,500 | 50,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | — | three training workers already active |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 13.14 GiB，cgroup 总用量 113.82 GiB，清洁非活跃文件页 27.02 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 921,100 步，最近 30 分钟合计吞吐 118,600 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,675 步/小时。

<!-- interactive-world-evidence 12e954e43cfcc31e -->


### 2026-11-29T00:29:21+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 610,500 步，其中可从已落盘 checkpoint 恢复 610,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | measuring another worker's first batches |
| R1 | train | 220,400 | 220,000 | 16581 | running |
| R2 | train | 60,100 | 60,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 0 | 0 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 90%，整卡已用显存 8.91 GiB，cgroup 总用量 113.18 GiB，清洁非活跃文件页 26.71 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 919,500 步，最近 30 分钟合计吞吐 117,665 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,679 步/小时。

<!-- interactive-world-evidence a9b3b88e1429b3bb -->


### 2026-11-29T00:45:27+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 638,600 步，其中可从已落盘 checkpoint 恢复 620,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | 75739 | running |
| R1 | train | 230,100 | 230,000 | 16581 | running |
| R2 | train | 68,900 | 60,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 9,600 | 0 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.78 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 4.63 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 891,400 步，最近 30 分钟合计吞吐 111,032 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,446 步/小时。

<!-- interactive-world-evidence 4c1e9d2893b6b2c3 -->


### 2026-11-29T00:46:31+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 640,600 步，其中可从已落盘 checkpoint 恢复 630,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | 75739 | running |
| R1 | train | 230,800 | 230,000 | 16581 | running |
| R2 | train | 69,500 | 60,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 10,300 | 10,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 19.02 GiB，cgroup 总用量 117.05 GiB，清洁非活跃文件页 2.61 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 889,400 步，最近 30 分钟合计吞吐 110,908 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,415 步/小时。

<!-- interactive-world-evidence 3bbb1de633c2b159 -->


### 2026-11-29T00:47:36+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 642,700 步，其中可从已落盘 checkpoint 恢复 640,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | 75739 | running |
| R1 | train | 231,500 | 230,000 | 16581 | running |
| R2 | train | 70,200 | 70,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 11,000 | 10,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.24 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 7.09 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 887,300 步，最近 30 分钟合计吞吐 110,985 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,376 步/小时。

<!-- interactive-world-evidence 2a5d028a38c6933c -->


### 2026-11-29T00:57:36+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 661,000 步，其中可从已落盘 checkpoint 恢复 640,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | train | 237,700 | 230,000 | 16581 | running |
| R2 | train | 75,700 | 70,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 17,600 | 10,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 16.86 GiB，cgroup 总用量 66.03 GiB，清洁非活跃文件页 6.21 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 869,000 步，最近 30 分钟合计吞吐 106,919 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,128 步/小时。

<!-- interactive-world-evidence 48745e4c330be2cd -->


### 2026-11-29T01:01:23+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 668,200 步，其中可从已落盘 checkpoint 恢复 660,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | train | 240,000 | 240,000 | 16581 | running |
| R2 | train | 78,000 | 70,000 | 61426 | running |
| R3 | train | 0 | 0 | — | three training workers already active |
| R4 | train | 20,200 | 20,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 89%，整卡已用显存 17.00 GiB，cgroup 总用量 68.32 GiB，清洁非活跃文件页 6.57 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 861,800 步，最近 30 分钟合计吞吐 108,721 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 96,002 步/小时。

<!-- interactive-world-evidence b19cad88a0c3e14d -->


### 2026-11-29T01:02:25+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 670,000 步，其中可从已落盘 checkpoint 恢复 660,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | measuring another worker's first batches |
| R2 | train | 78,900 | 70,000 | 61426 | running |
| R3 | train | 0 | 0 | 115067 | running |
| R4 | train | 21,100 | 20,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 91%，整卡已用显存 11.74 GiB，cgroup 总用量 66.77 GiB，清洁非活跃文件页 7.47 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 860,000 步，最近 30 分钟合计吞吐 109,182 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,985 步/小时。

<!-- interactive-world-evidence d2131eacb8d73e4c -->


### 2026-11-29T01:05:32+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 675,100 步，其中可从已落盘 checkpoint 恢复 670,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | 115241 | running |
| R2 | train | 80,500 | 80,000 | 61426 | running |
| R3 | train | 1,600 | 0 | 115067 | running |
| R4 | train | 23,000 | 20,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 21.21 GiB，cgroup 总用量 71.71 GiB，清洁非活跃文件页 9.08 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 854,900 步，最近 30 分钟合计吞吐 108,982 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,972 步/小时。

<!-- interactive-world-evidence 647a78cf71aab925 -->


### 2026-11-29T01:17:27+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 695,800 步，其中可从已落盘 checkpoint 恢复 680,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | 115241 | running |
| R2 | train | 86,500 | 80,000 | 61426 | running |
| R3 | train | 9,300 | 0 | 115067 | running |
| R4 | train | 30,000 | 30,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 91%，整卡已用显存 21.89 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 7.51 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 834,200 步，最近 30 分钟合计吞吐 106,734 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,784 步/小时。

<!-- interactive-world-evidence bce25a5c03b1bca6 -->


### 2026-11-29T01:18:32+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 697,900 步，其中可从已落盘 checkpoint 恢复 690,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | 115241 | running |
| R2 | train | 87,200 | 80,000 | 61426 | running |
| R3 | train | 10,100 | 10,000 | 115067 | running |
| R4 | train | 30,600 | 30,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 21.35 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 7.14 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 832,100 步，最近 30 分钟合计吞吐 106,674 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,742 步/小时。

<!-- interactive-world-evidence 187587df60fad4c9 -->


### 2026-11-29T01:24:38+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 708,900 步，其中可从已落盘 checkpoint 恢复 700,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | 115241 | running |
| R2 | train | 90,200 | 90,000 | 61426 | running |
| R3 | train | 14,200 | 10,000 | 115067 | running |
| R4 | train | 34,500 | 30,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 87%，整卡已用显存 21.41 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 8.59 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 821,100 步，最近 30 分钟合计吞吐 107,277 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,594 步/小时。

<!-- interactive-world-evidence 501ac494fe52ef69 -->


### 2026-11-29T01:29:40+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 719,000 步，其中可从已落盘 checkpoint 恢复 700,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 93,100 | 90,000 | 61426 | running |
| R3 | train | 17,900 | 10,000 | 115067 | running |
| R4 | train | 38,000 | 30,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 19.25 GiB，cgroup 总用量 60.51 GiB，清洁非活跃文件页 5.18 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 811,000 步，最近 30 分钟合计吞吐 108,000 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,349 步/小时。

<!-- interactive-world-evidence ac66f9e7ac799956 -->


### 2026-11-29T01:33:27+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 726,200 步，其中可从已落盘 checkpoint 恢复 720,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 95,200 | 90,000 | 61426 | running |
| R3 | train | 20,500 | 20,000 | 115067 | running |
| R4 | train | 40,500 | 40,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 20.59 GiB，cgroup 总用量 62.17 GiB，清洁非活跃文件页 6.79 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 803,800 步，最近 30 分钟合计吞吐 109,200 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 95,209 步/小时。

<!-- interactive-world-evidence 251c289460797abf -->


### 2026-11-29T01:42:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 744,300 步，其中可从已落盘 checkpoint 恢复 730,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 100,400 | 100,000 | 61426 | running |
| R3 | train | 27,100 | 20,000 | 115067 | running |
| R4 | train | 46,800 | 40,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 19.72 GiB，cgroup 总用量 62.89 GiB，清洁非活跃文件页 7.45 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 785,700 步，最近 30 分钟合计吞吐 114,719 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 94,805 步/小时。

<!-- interactive-world-evidence d95b28df3ee95b4c -->


### 2026-11-29T01:47:34+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 753,600 步，其中可从已落盘 checkpoint 恢复 750,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 103,200 | 100,000 | 61426 | running |
| R3 | train | 30,300 | 30,000 | 115067 | running |
| R4 | train | 50,100 | 50,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.61 GiB，cgroup 总用量 64.53 GiB，清洁非活跃文件页 8.34 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 776,400 步，最近 30 分钟合计吞吐 115,361 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 94,600 步/小时。

<!-- interactive-world-evidence 92fd24694826ae59 -->


### 2026-11-29T01:59:37+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 779,000 步，其中可从已落盘 checkpoint 恢复 760,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 110,600 | 110,000 | 61426 | running |
| R3 | train | 39,500 | 30,000 | 115067 | running |
| R4 | train | 58,900 | 50,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 94%，整卡已用显存 18.40 GiB，cgroup 总用量 65.21 GiB，清洁非活跃文件页 9.02 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 751,000 步，最近 30 分钟合计吞吐 120,200 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 93,800 步/小时。

<!-- interactive-world-evidence caf0abc945e157a4 -->


### 2026-11-29T02:00:39+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 781,100 步，其中可从已落盘 checkpoint 恢复 770,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 111,200 | 110,000 | 61426 | running |
| R3 | train | 40,300 | 40,000 | 115067 | running |
| R4 | train | 59,600 | 50,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.73 GiB，cgroup 总用量 65.96 GiB，清洁非活跃文件页 9.74 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 748,900 步，最近 30 分钟合计吞吐 120,601 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 93,739 步/小时。

<!-- interactive-world-evidence 163b82cdf24113c9 -->


### 2026-11-29T02:01:41+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 783,200 步，其中可从已落盘 checkpoint 恢复 780,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 111,900 | 110,000 | 61426 | running |
| R3 | train | 41,200 | 40,000 | 115067 | running |
| R4 | train | 60,100 | 60,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.25 GiB，cgroup 总用量 66.56 GiB，清洁非活跃文件页 9.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 746,800 步，最近 30 分钟合计吞吐 120,601 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 93,678 步/小时。

<!-- interactive-world-evidence cb7ea13248a940d1 -->


### 2026-11-29T02:13:44+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 808,300 步，其中可从已落盘 checkpoint 恢复 790,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 119,200 | 110,000 | 61426 | running |
| R3 | train | 50,300 | 50,000 | 115067 | running |
| R4 | train | 68,800 | 60,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.44 GiB，cgroup 总用量 67.46 GiB，清洁非活跃文件页 10.73 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 721,700 步，最近 30 分钟合计吞吐 124,007 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 92,870 步/小时。

<!-- interactive-world-evidence 7ca72cd8dde79c5f -->


### 2026-11-29T02:15:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 812,400 步，其中可从已落盘 checkpoint 恢复 810,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 120,200 | 120,000 | 61426 | running |
| R3 | train | 51,900 | 50,000 | 115067 | running |
| R4 | train | 70,300 | 70,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.62 GiB，cgroup 总用量 68.63 GiB，清洁非活跃文件页 11.45 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 717,600 步，最近 30 分钟合计吞吐 124,407 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 92,753 步/小时。

<!-- interactive-world-evidence 4922471c2f9cf204 -->


### 2026-11-29T02:26:49+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 836,100 步，其中可从已落盘 checkpoint 恢复 820,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 127,900 | 120,000 | 61426 | running |
| R3 | train | 60,000 | 60,000 | 115067 | running |
| R4 | train | 78,200 | 70,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.19 GiB，cgroup 总用量 69.37 GiB，清洁非活跃文件页 11.64 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 693,900 步，最近 30 分钟合计吞吐 126,210 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 91,870 步/小时。

<!-- interactive-world-evidence da366fafb15ab193 -->


### 2026-11-29T02:29:55+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 843,000 步，其中可从已落盘 checkpoint 恢复 840,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 130,000 | 130,000 | 61426 | running |
| R3 | train | 62,500 | 60,000 | 115067 | running |
| R4 | train | 80,500 | 80,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 88%，整卡已用显存 18.46 GiB，cgroup 总用量 70.48 GiB，清洁非活跃文件页 12.72 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 687,000 步，最近 30 分钟合计吞吐 126,811 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 91,583 步/小时。

<!-- interactive-world-evidence 9c152dc8e0d6490f -->


### 2026-11-29T02:39:54+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 864,800 步，其中可从已落盘 checkpoint 恢复 850,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 136,900 | 130,000 | 61426 | running |
| R3 | train | 70,100 | 70,000 | 115067 | running |
| R4 | train | 87,800 | 80,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.21 GiB，cgroup 总用量 71.21 GiB，清洁非活跃文件页 13.44 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 665,200 步，最近 30 分钟合计吞吐 128,743 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 90,688 步/小时。

<!-- interactive-world-evidence 199d03b8b9382226 -->


### 2026-11-29T02:43:00+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 871,600 步，其中可从已落盘 checkpoint 恢复 860,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 139,100 | 130,000 | 61426 | running |
| R3 | train | 72,500 | 70,000 | 115067 | running |
| R4 | train | 90,000 | 90,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 18.23 GiB，cgroup 总用量 71.85 GiB，清洁非活跃文件页 13.51 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 658,400 步，最近 30 分钟合计吞吐 129,544 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 90,398 步/小时。

<!-- interactive-world-evidence 95ddea40eac93715 -->


### 2026-11-29T02:44:43+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 875,000 步，其中可从已落盘 checkpoint 恢复 870,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 140,300 | 140,000 | 61426 | running |
| R3 | train | 73,800 | 70,000 | 115067 | running |
| R4 | train | 90,900 | 90,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.37 GiB，cgroup 总用量 72.42 GiB，清洁非活跃文件页 14.09 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 655,000 步，最近 30 分钟合计吞吐 129,616 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 90,286 步/小时。

<!-- interactive-world-evidence e6fd1ffe7507e432 -->


### 2026-11-29T02:52:58+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 892,900 步，其中可从已落盘 checkpoint 恢复 880,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 145,900 | 140,000 | 61426 | running |
| R3 | train | 80,100 | 80,000 | 115067 | running |
| R4 | train | 96,900 | 90,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.52 GiB，cgroup 总用量 73.01 GiB，清洁非活跃文件页 14.70 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 637,100 步，最近 30 分钟合计吞吐 130,017 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 89,515 步/小时。

<!-- interactive-world-evidence 7cc3178519761aec -->


### 2026-11-29T02:57:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 903,300 步，其中可从已落盘 checkpoint 恢复 890,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 149,200 | 140,000 | 61426 | running |
| R3 | train | 83,900 | 80,000 | 115067 | running |
| R4 | train | 100,200 | 100,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.35 GiB，cgroup 总用量 73.70 GiB，清洁非活跃文件页 15.37 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 626,700 步，最近 30 分钟合计吞吐 130,017 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 89,062 步/小时。

<!-- interactive-world-evidence 17db6d9546ede715 -->


### 2026-11-29T02:59:52+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 907,800 步，其中可从已落盘 checkpoint 恢复 900,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 150,400 | 150,000 | 61426 | running |
| R3 | train | 85,600 | 80,000 | 115067 | running |
| R4 | train | 101,800 | 100,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.01 GiB，cgroup 总用量 74.25 GiB，清洁非活跃文件页 15.47 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 622,200 步，最近 30 分钟合计吞吐 129,816 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 88,858 步/小时。

<!-- interactive-world-evidence 1e13f3a3efef9df3 -->


### 2026-11-29T03:06:04+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 921,400 步，其中可从已落盘 checkpoint 恢复 910,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 154,800 | 150,000 | 61426 | running |
| R3 | train | 90,100 | 90,000 | 115067 | running |
| R4 | train | 106,500 | 100,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 89%，整卡已用显存 17.91 GiB，cgroup 总用量 74.86 GiB，清洁非活跃文件页 15.62 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 608,600 步，最近 30 分钟合计吞吐 130,017 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 88,217 步/小时。

<!-- interactive-world-evidence cc85744a6e22f0a6 -->


### 2026-11-29T03:11:55+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 934,200 步，其中可从已落盘 checkpoint 恢复 920,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 158,800 | 150,000 | 61426 | running |
| R3 | train | 94,800 | 90,000 | 115067 | running |
| R4 | train | 110,600 | 110,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.23 GiB，cgroup 总用量 75.52 GiB，清洁非活跃文件页 16.24 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 595,800 步，最近 30 分钟合计吞吐 130,017 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 87,600 步/小时。

<!-- interactive-world-evidence 3b24c09dcdb6e4d9 -->


### 2026-11-29T03:13:59+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 938,700 步，其中可从已落盘 checkpoint 恢复 930,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 160,200 | 160,000 | 61426 | running |
| R3 | train | 96,400 | 90,000 | 115067 | running |
| R4 | train | 112,100 | 110,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 18.14 GiB，cgroup 总用量 76.07 GiB，清洁非活跃文件页 16.78 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 591,300 步，最近 30 分钟合计吞吐 130,417 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 87,381 步/小时。

<!-- interactive-world-evidence a16d13ae2db6effd -->


### 2026-11-29T03:19:09+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 949,800 步，其中可从已落盘 checkpoint 恢复 940,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 163,700 | 160,000 | 61426 | running |
| R3 | train | 100,300 | 100,000 | 115067 | running |
| R4 | train | 115,800 | 110,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.10 GiB，cgroup 总用量 76.70 GiB，清洁非活跃文件页 17.42 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 580,200 步，最近 30 分钟合计吞吐 130,745 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 86,846 步/小时。

<!-- interactive-world-evidence f00ab9ca14e07d7a -->


### 2026-11-29T03:25:00+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 962,800 步，其中可从已落盘 checkpoint 恢复 950,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 167,900 | 160,000 | 61426 | running |
| R3 | train | 104,900 | 100,000 | 115067 | running |
| R4 | train | 120,000 | 120,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 94%，整卡已用显存 18.05 GiB，cgroup 总用量 77.40 GiB，清洁非活跃文件页 18.07 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 567,200 步，最近 30 分钟合计吞吐 130,946 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 86,157 步/小时。

<!-- interactive-world-evidence 6676265d0333e294 -->


### 2026-11-29T03:28:06+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 969,700 步，其中可从已落盘 checkpoint 恢复 960,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 170,000 | 170,000 | 61426 | running |
| R3 | train | 107,400 | 100,000 | 115067 | running |
| R4 | train | 122,300 | 120,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.14 GiB，cgroup 总用量 77.96 GiB，清洁非活跃文件页 18.14 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 560,300 步，最近 30 分钟合计吞吐 131,219 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 85,782 步/小时。

<!-- interactive-world-evidence d10ccdea4ba4b138 -->


### 2026-11-29T03:31:53+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 978,300 步，其中可从已落盘 checkpoint 恢复 970,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 172,500 | 170,000 | 61426 | running |
| R3 | train | 110,300 | 110,000 | 115067 | running |
| R4 | train | 125,500 | 120,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 87%，整卡已用显存 18.14 GiB，cgroup 总用量 78.58 GiB，清洁非活跃文件页 18.68 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 551,700 步，最近 30 分钟合计吞吐 132,220 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 85,289 步/小时。

<!-- interactive-world-evidence e86fffb1d1935c29 -->


### 2026-11-29T03:38:05+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 992,200 步，其中可从已落盘 checkpoint 恢复 980,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 176,600 | 170,000 | 61426 | running |
| R3 | train | 115,000 | 110,000 | 115067 | running |
| R4 | train | 130,600 | 130,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 18.48 GiB，cgroup 总用量 79.20 GiB，清洁非活跃文件页 19.33 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 537,800 步，最近 30 分钟合计吞吐 132,621 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 84,490 步/小时。

<!-- interactive-world-evidence b5804daeb3d29262 -->


### 2026-11-29T03:43:56+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,005,200 步，其中可从已落盘 checkpoint 恢复 990,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 180,100 | 180,000 | 61426 | running |
| R3 | train | 119,600 | 110,000 | 115067 | running |
| R4 | train | 135,500 | 130,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.42 GiB，cgroup 总用量 79.85 GiB，清洁非活跃文件页 19.49 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 524,800 步，最近 30 分钟合计吞吐 133,222 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 83,730 步/小时。

<!-- interactive-world-evidence b261680f14dd8acc -->


### 2026-11-29T03:44:58+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,007,200 步，其中可从已落盘 checkpoint 恢复 1,000,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 180,800 | 180,000 | 61426 | running |
| R3 | train | 120,000 | 120,000 | 115067 | running |
| R4 | train | 136,400 | 130,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.42 GiB，cgroup 总用量 80.35 GiB，清洁非活跃文件页 19.56 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 522,800 步，最近 30 分钟合计吞吐 132,421 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 83,641 步/小时。

<!-- interactive-world-evidence 469dd691b44cfa6a -->


### 2026-11-29T03:50:08+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,018,900 步，其中可从已落盘 checkpoint 恢复 1,010,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 184,000 | 180,000 | 61426 | running |
| R3 | train | 124,300 | 120,000 | 115067 | running |
| R4 | train | 140,600 | 140,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.51 GiB，cgroup 总用量 80.99 GiB，清洁非活跃文件页 20.19 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 511,100 步，最近 30 分钟合计吞吐 133,749 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 82,911 步/小时。

<!-- interactive-world-evidence aa194c00fb385307 -->


### 2026-11-29T03:58:04+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,036,800 步，其中可从已落盘 checkpoint 恢复 1,020,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 189,000 | 180,000 | 61426 | running |
| R3 | train | 130,700 | 130,000 | 115067 | running |
| R4 | train | 147,100 | 140,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 18.63 GiB，cgroup 总用量 81.62 GiB，清洁非活跃文件页 20.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 493,200 步，最近 30 分钟合计吞吐 134,349 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 81,761 步/小时。

<!-- interactive-world-evidence 9985fa97eec96a4d -->


### 2026-11-29T04:00:08+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,041,400 步，其中可从已落盘 checkpoint 恢复 1,030,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 190,200 | 190,000 | 61426 | running |
| R3 | train | 132,400 | 130,000 | 115067 | running |
| R4 | train | 148,800 | 140,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.63 GiB，cgroup 总用量 82.16 GiB，清洁非活跃文件页 21.37 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 488,600 步，最近 30 分钟合计吞吐 134,149 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 81,464 步/小时。

<!-- interactive-world-evidence 8e4a944984351c01 -->


### 2026-11-29T04:02:11+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,045,900 步，其中可从已落盘 checkpoint 恢复 1,040,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 191,600 | 190,000 | 61426 | running |
| R3 | train | 134,200 | 130,000 | 115067 | running |
| R4 | train | 150,100 | 150,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.63 GiB，cgroup 总用量 82.79 GiB，清洁非活跃文件页 21.47 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 484,100 步，最近 30 分钟合计吞吐 134,023 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 81,176 步/小时。

<!-- interactive-world-evidence f3db0271e7190707 -->


### 2026-11-29T04:10:06+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,063,600 步，其中可从已落盘 checkpoint 恢复 1,050,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 196,500 | 190,000 | 61426 | running |
| R3 | train | 140,600 | 140,000 | 115067 | running |
| R4 | train | 156,500 | 150,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.63 GiB，cgroup 总用量 83.37 GiB，清洁非活跃文件页 22.11 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 466,400 步，最近 30 分钟合计吞吐 133,623 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 79,977 步/小时。

<!-- interactive-world-evidence c1e8f8406e41204b -->


### 2026-11-29T04:15:16+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,075,100 步，其中可从已落盘 checkpoint 恢复 1,060,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 199,600 | 190,000 | 61426 | running |
| R3 | train | 144,900 | 140,000 | 115067 | running |
| R4 | train | 160,600 | 160,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.77 GiB，cgroup 总用量 84.03 GiB，清洁非活跃文件页 22.73 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 454,900 步，最近 30 分钟合计吞吐 134,424 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 79,174 步/小时。

<!-- interactive-world-evidence 65a13eb4dc0f54fe -->


### 2026-11-29T04:16:18+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,077,500 步，其中可从已落盘 checkpoint 恢复 1,070,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 200,300 | 200,000 | 61426 | running |
| R3 | train | 145,700 | 140,000 | 115067 | running |
| R4 | train | 161,500 | 160,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 18.77 GiB，cgroup 总用量 84.59 GiB，清洁非活跃文件页 23.26 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 452,500 步，最近 30 分钟合计吞吐 134,224 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 78,993 步/小时。

<!-- interactive-world-evidence a6be6ffe5ba70424 -->


### 2026-11-29T04:22:09+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,090,200 步，其中可从已落盘 checkpoint 恢复 1,080,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 204,000 | 200,000 | 61426 | running |
| R3 | train | 150,000 | 150,000 | 115067 | running |
| R4 | train | 166,200 | 160,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.77 GiB，cgroup 总用量 85.22 GiB，清洁非活跃文件页 23.42 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 439,800 步，最近 30 分钟合计吞吐 133,422 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 78,106 步/小时。

<!-- interactive-world-evidence a2a5a0340c4ad8c6 -->


### 2026-11-29T04:27:19+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,101,700 步，其中可从已落盘 checkpoint 恢复 1,090,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 207,200 | 200,000 | 61426 | running |
| R3 | train | 154,200 | 150,000 | 115067 | running |
| R4 | train | 170,300 | 170,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.77 GiB，cgroup 总用量 85.88 GiB，清洁非活跃文件页 24.04 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 428,300 步，最近 30 分钟合计吞吐 133,222 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 77,245 步/小时。

<!-- interactive-world-evidence cd1e04e142f53350 -->


### 2026-11-29T04:32:09+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,112,400 步，其中可从已落盘 checkpoint 恢复 1,100,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 210,000 | 210,000 | 61426 | running |
| R3 | train | 158,100 | 150,000 | 115067 | running |
| R4 | train | 174,300 | 170,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 93%，整卡已用显存 18.77 GiB，cgroup 总用量 86.50 GiB，清洁非活跃文件页 24.62 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 417,600 步，最近 30 分钟合计吞吐 133,148 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 76,425 步/小时。

<!-- interactive-world-evidence 76c6c89f522adb0e -->


### 2026-11-29T04:35:15+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,119,200 步，其中可从已落盘 checkpoint 恢复 1,110,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 211,800 | 210,000 | 61426 | running |
| R3 | train | 160,600 | 160,000 | 115067 | running |
| R4 | train | 176,800 | 170,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 18.77 GiB，cgroup 总用量 87.02 GiB，清洁非活跃文件页 24.74 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 410,800 步，最近 30 分钟合计吞吐 132,948 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 75,898 步/小时。

<!-- interactive-world-evidence e3475c99ca6bf269 -->


### 2026-11-29T04:39:23+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,128,300 步，其中可从已落盘 checkpoint 恢复 1,120,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 214,400 | 210,000 | 61426 | running |
| R3 | train | 163,900 | 160,000 | 115067 | running |
| R4 | train | 180,000 | 180,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 89%，整卡已用显存 18.77 GiB，cgroup 总用量 87.62 GiB，清洁非活跃文件页 25.34 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 401,700 步，最近 30 分钟合计吞吐 132,547 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 75,174 步/小时。

<!-- interactive-world-evidence 32220452263fc889 -->


### 2026-11-29T04:47:18+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,145,700 步，其中可从已落盘 checkpoint 恢复 1,130,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 219,200 | 210,000 | 61426 | running |
| R3 | train | 170,300 | 170,000 | 115067 | running |
| R4 | train | 186,200 | 180,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 18.77 GiB，cgroup 总用量 88.27 GiB，清洁非活跃文件页 25.49 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 384,300 步，最近 30 分钟合计吞吐 132,147 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 73,738 步/小时。

<!-- interactive-world-evidence 434792cb1d6f52e2 -->


### 2026-11-29T04:49:22+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,150,300 步，其中可从已落盘 checkpoint 恢复 1,140,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 220,500 | 220,000 | 61426 | running |
| R3 | train | 171,900 | 170,000 | 115067 | running |
| R4 | train | 187,900 | 180,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 94%，整卡已用显存 18.88 GiB，cgroup 总用量 88.79 GiB，清洁非活跃文件页 26.04 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 379,700 步，最近 30 分钟合计吞吐 132,147 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 73,340 步/小时。

<!-- interactive-world-evidence fd65595727e44e97 -->


### 2026-11-29T04:52:27+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,157,100 步，其中可从已落盘 checkpoint 恢复 1,150,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 222,400 | 220,000 | 61426 | running |
| R3 | train | 174,400 | 170,000 | 115067 | running |
| R4 | train | 190,300 | 190,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 18.88 GiB，cgroup 总用量 89.43 GiB，清洁非活跃文件页 26.63 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 372,900 步，最近 30 分钟合计吞吐 132,220 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 72,749 步/小时。

<!-- interactive-world-evidence a32c361cc1a2f890 -->


### 2026-11-29T05:00:22+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,174,300 步，其中可从已落盘 checkpoint 恢复 1,160,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 227,200 | 220,000 | 61426 | running |
| R3 | train | 180,400 | 180,000 | 115067 | running |
| R4 | train | 196,700 | 190,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 97%，整卡已用显存 18.88 GiB，cgroup 总用量 90.07 GiB，清洁非活跃文件页 26.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 355,700 步，最近 30 分钟合计吞吐 131,820 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 71,227 步/小时。

<!-- interactive-world-evidence 0033d5cf3cda2d7f -->


### 2026-11-29T05:04:30+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,183,500 步，其中可从已落盘 checkpoint 恢复 1,170,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 229,800 | 220,000 | 61426 | running |
| R3 | train | 183,700 | 180,000 | 115067 | running |
| R4 | train | 200,000 | 200,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 90%，整卡已用显存 19.02 GiB，cgroup 总用量 90.68 GiB，清洁非活跃文件页 26.88 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 346,500 步，最近 30 分钟合计吞吐 132,020 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 70,355 步/小时。

<!-- interactive-world-evidence 9cf614dc8434aacf -->


### 2026-11-29T05:05:32+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,185,700 步，其中可从已落盘 checkpoint 恢复 1,180,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 230,400 | 230,000 | 61426 | running |
| R3 | train | 184,500 | 180,000 | 115067 | running |
| R4 | train | 200,800 | 200,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 19.02 GiB，cgroup 总用量 91.22 GiB，清洁非活跃文件页 27.96 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 344,300 步，最近 30 分钟合计吞吐 131,619 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 70,154 步/小时。

<!-- interactive-world-evidence b9459ee2f5255994 -->


### 2026-11-29T05:13:27+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,203,000 步，其中可从已落盘 checkpoint 恢复 1,190,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 235,200 | 230,000 | 61426 | running |
| R3 | train | 190,700 | 190,000 | 115067 | running |
| R4 | train | 207,100 | 200,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 19.02 GiB，cgroup 总用量 91.87 GiB，清洁非活跃文件页 28.60 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 327,000 步，最近 30 分钟合计吞吐 131,693 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 68,470 步/小时。

<!-- interactive-world-evidence e6a6e935d408215e -->


### 2026-11-29T05:17:35+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,212,000 步，其中可从已落盘 checkpoint 恢复 1,200,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | train | 237,900 | 230,000 | 61426 | running |
| R3 | train | 194,000 | 190,000 | 115067 | running |
| R4 | train | 210,100 | 210,000 | 75563 | running |
| R5 | train | 0 | 0 | — | three training workers already active |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 19.02 GiB，cgroup 总用量 92.51 GiB，清洁非活跃文件页 28.73 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 318,000 步，最近 30 分钟合计吞吐 131,492 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 67,560 步/小时。

<!-- interactive-world-evidence 187b2429685005d6 -->


### 2026-11-29T05:21:43+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,220,900 步，其中可从已落盘 checkpoint 恢复 1,210,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | waiting for next sample |
| R1 | evaluate | 240,000 | 240,000 | — | waiting for next sample |
| R2 | evaluate | 240,000 | 240,000 | — | waiting for next sample |
| R3 | train | 197,400 | 190,000 | 115067 | running |
| R4 | train | 213,500 | 210,000 | 75563 | running |
| R5 | train | 0 | 0 | — | admitted |
| R6 | train | 0 | 0 | — | waiting for next sample |
| R7 | train | 0 | 0 | — | waiting for next sample |
| VR0C | evaluate | 30,000 | 30,000 | — | waiting for next sample |
| VR1 | evaluate | 30,000 | 30,000 | — | waiting for next sample |
| VR2 | evaluate | 30,000 | 30,000 | — | waiting for next sample |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 45%，整卡已用显存 14.92 GiB，cgroup 总用量 90.06 GiB，清洁非活跃文件页 28.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 309,100 步，最近 30 分钟合计吞吐 131,219 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 66,644 步/小时。

<!-- interactive-world-evidence 059beee1ec4dc8e0 -->


### 2026-11-29T05:25:30+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,227,900 步，其中可从已落盘 checkpoint 恢复 1,220,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 200,200 | 200,000 | 115067 | running |
| R4 | train | 216,300 | 210,000 | 75563 | running |
| R5 | train | 1,400 | 0 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 22.45 GiB，cgroup 总用量 94.57 GiB，清洁非活跃文件页 29.59 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 302,100 步，最近 30 分钟合计吞吐 128,214 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 66,033 步/小时。

<!-- interactive-world-evidence 3c00b7d60a4e9ab3 -->


### 2026-11-29T05:31:42+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,239,500 步，其中可从已落盘 checkpoint 恢复 1,230,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 204,300 | 200,000 | 115067 | running |
| R4 | train | 220,400 | 220,000 | 75563 | running |
| R5 | train | 4,800 | 0 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 23.42 GiB，cgroup 总用量 95.21 GiB，清洁非活跃文件页 30.22 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 290,500 步，最近 30 分钟合计吞吐 124,407 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 64,965 步/小时。

<!-- interactive-world-evidence e7f1693c6057035e -->


### 2026-11-29T05:39:37+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,256,400 步，其中可从已落盘 checkpoint 恢复 1,250,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 210,000 | 210,000 | 115067 | running |
| R4 | train | 226,300 | 220,000 | 75563 | running |
| R5 | train | 10,100 | 10,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 95%，整卡已用显存 22.53 GiB，cgroup 总用量 96.72 GiB，清洁非活跃文件页 31.69 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 273,600 步，最近 30 分钟合计吞吐 123,406 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 63,046 步/小时。

<!-- interactive-world-evidence 77d16cad923bb9db -->


### 2026-11-29T05:44:46+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,267,400 步，其中可从已落盘 checkpoint 恢复 1,260,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 213,600 | 210,000 | 115067 | running |
| R4 | train | 230,100 | 230,000 | 75563 | running |
| R5 | train | 13,700 | 10,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 98%，整卡已用显存 22.56 GiB，cgroup 总用量 97.24 GiB，清洁非活跃文件页 31.86 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 262,600 步，最近 30 分钟合计吞吐 122,873 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 61,732 步/小时。

<!-- interactive-world-evidence ab180a3dd333273c -->


### 2026-11-29T05:53:43+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,286,700 步，其中可从已落盘 checkpoint 恢复 1,270,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 220,100 | 220,000 | 115067 | running |
| R4 | train | 236,800 | 230,000 | 75563 | running |
| R5 | train | 19,800 | 10,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 100%，整卡已用显存 22.58 GiB，cgroup 总用量 97.93 GiB，清洁非活跃文件页 32.51 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 243,300 步，最近 30 分钟合计吞吐 124,207 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 59,273 步/小时。

<!-- interactive-world-evidence 1aac70025bde5eab -->


### 2026-11-29T05:54:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,288,900 步，其中可从已落盘 checkpoint 恢复 1,280,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R3 | train | 220,900 | 220,000 | 115067 | running |
| R4 | train | 237,500 | 230,000 | 75563 | running |
| R5 | train | 20,500 | 20,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 99%，整卡已用显存 23.43 GiB，cgroup 总用量 98.77 GiB，清洁非活跃文件页 33.37 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 241,100 步，最近 30 分钟合计吞吐 124,677 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 58,985 步/小时。

<!-- interactive-world-evidence 7f6845458f7db583 -->


### 2026-11-29T05:58:53+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,297,500 步，其中可从已落盘 checkpoint 恢复 1,290,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | train | 224,100 | 220,000 | 115067 | running |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 23,400 | 20,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 96%，整卡已用显存 15.16 GiB，cgroup 总用量 97.56 GiB，清洁非活跃文件页 33.47 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 232,500 步，最近 30 分钟合计吞吐 126,411 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 57,856 步/小时。

<!-- interactive-world-evidence 184735616c38429a -->


### 2026-11-29T06:05:46+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,309,900 步，其中可从已落盘 checkpoint 恢复 1,300,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | train | 230,500 | 230,000 | 115067 | running |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 29,400 | 20,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 50%，整卡已用显存 17.80 GiB，cgroup 总用量 100.09 GiB，清洁非活跃文件页 34.00 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 220,100 步，最近 30 分钟合计吞吐 123,675 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 56,380 步/小时。

<!-- interactive-world-evidence 9fd123044dd3b42e -->


### 2026-11-29T06:06:48+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,311,500 步，其中可从已落盘 checkpoint 恢复 1,310,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | train | 231,500 | 230,000 | 115067 | running |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 30,000 | 30,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 91%，整卡已用显存 17.41 GiB，cgroup 总用量 109.98 GiB，清洁非活跃文件页 34.23 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 218,500 步，最近 30 分钟合计吞吐 122,404 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 56,218 步/小时。

<!-- interactive-world-evidence 082f5959119d5088 -->


### 2026-11-29T06:15:39+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,328,300 步，其中可从已落盘 checkpoint 恢复 1,320,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | train | 240,000 | 240,000 | 115067 | running |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 38,300 | 30,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 60%，整卡已用显存 16.28 GiB，cgroup 总用量 115.76 GiB，清洁非活跃文件页 6.88 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 201,700 步，最近 30 分钟合计吞吐 117,990 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 53,942 步/小时。

<!-- interactive-world-evidence 2979dada697097f6 -->


### 2026-11-29T06:16:43+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,329,600 步，其中可从已落盘 checkpoint 恢复 1,320,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 39,600 | 30,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 40%，整卡已用显存 9.29 GiB，cgroup 总用量 115.05 GiB，清洁非活跃文件页 9.47 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 200,400 步，最近 30 分钟合计吞吐 115,850 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 53,851 步/小时。

<!-- interactive-world-evidence 9431febf71780cf9 -->


### 2026-11-29T06:17:47+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,330,900 步，其中可从已落盘 checkpoint 恢复 1,330,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | 165950 | running |
| R3 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R4 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R5 | train | 40,900 | 40,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 51%，整卡已用显存 9.28 GiB，cgroup 总用量 116.76 GiB，清洁非活跃文件页 10.20 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 199,100 步，最近 30 分钟合计吞吐 113,916 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 53,758 步/小时。

<!-- interactive-world-evidence a9e59c4d33b7c802 -->


### 2026-11-29T06:24:54+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,339,000 步，其中可从已落盘 checkpoint 恢复 1,330,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | waiting for next sample |
| R4 | evaluate | 240,000 | 240,000 | — | admitted |
| R5 | train | 49,000 | 40,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 55%，整卡已用显存 7.93 GiB，cgroup 总用量 68.42 GiB，清洁非活跃文件页 4.90 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 191,000 步，最近 30 分钟合计吞吐 99,262 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 53,278 步/小时。

<!-- interactive-world-evidence 67aaf4a960f56293 -->


### 2026-11-29T06:25:55+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,340,300 步，其中可从已落盘 checkpoint 恢复 1,340,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R4 | evaluate | 240,000 | 240,000 | 205028 | running |
| R5 | train | 50,300 | 50,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 52%，整卡已用显存 8.99 GiB，cgroup 总用量 71.01 GiB，清洁非活跃文件页 4.87 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 189,700 步，最近 30 分钟合计吞吐 97,504 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 53,166 步/小时。

<!-- interactive-world-evidence e234acb878ece18c -->


### 2026-11-29T06:33:52+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,350,000 步，其中可从已落盘 checkpoint 恢复 1,350,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R4 | evaluate | 240,000 | 240,000 | 205028 | running |
| R5 | train | 60,000 | 60,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 39%，整卡已用显存 9.93 GiB，cgroup 总用量 117.86 GiB，清洁非活跃文件页 7.32 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 180,000 步，最近 30 分钟合计吞吐 86,682 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 52,393 步/小时。

<!-- interactive-world-evidence b73bf554d1d9d0ea -->


### 2026-11-29T06:43:07+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,361,200 步，其中可从已落盘 checkpoint 恢复 1,360,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | RAM admission |
| R4 | evaluate | 240,000 | 240,000 | 205028 | running |
| R5 | train | 71,200 | 70,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 53%，整卡已用显存 8.75 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 5.04 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 168,800 步，最近 30 分钟合计吞吐 75,284 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 51,442 步/小时。

<!-- interactive-world-evidence 9158db68536b8a29 -->


### 2026-11-29T06:47:02+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,365,800 步，其中可从已落盘 checkpoint 恢复 1,360,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | admitted |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 75,800 | 70,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 54%，整卡已用显存 7.59 GiB，cgroup 总用量 64.56 GiB，清洁非活跃文件页 3.00 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 164,200 步，最近 30 分钟合计吞吐 71,720 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 51,055 步/小时。

<!-- interactive-world-evidence 457a75c9c06f4e67 -->


### 2026-11-29T06:51:08+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,370,700 步，其中可从已落盘 checkpoint 恢复 1,370,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | 243926 | running |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 80,700 | 80,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 49%，整卡已用显存 10.02 GiB，cgroup 总用量 69.82 GiB，清洁非活跃文件页 3.02 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 159,300 步，最近 30 分钟合计吞吐 72,080 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 50,607 步/小时。

<!-- interactive-world-evidence 430ffd04b2185c93 -->


### 2026-11-29T06:59:12+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,380,000 步，其中可从已落盘 checkpoint 恢复 1,380,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | 243926 | running |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 90,000 | 90,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 39%，整卡已用显存 9.70 GiB，cgroup 总用量 117.23 GiB，清洁非活跃文件页 2.67 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 150,000 步，最近 30 分钟合计吞吐 71,317 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 49,779 步/小时。

<!-- interactive-world-evidence 7d92da9053c43ebf -->


### 2026-11-29T07:08:06+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,390,000 步，其中可从已落盘 checkpoint 恢复 1,390,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | 243926 | running |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 100,000 | 100,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 1%，整卡已用显存 10.08 GiB，cgroup 总用量 118.00 GiB，清洁非活跃文件页 6.82 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 140,000 步，最近 30 分钟合计吞吐 69,316 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 48,866 步/小时。

<!-- interactive-world-evidence f4ea450f49aeba7c -->


### 2026-11-29T07:09:10+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,391,200 步，其中可从已落盘 checkpoint 恢复 1,390,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 101,200 | 100,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 51%，整卡已用显存 7.47 GiB，cgroup 总用量 62.06 GiB，清洁非活跃文件页 6.71 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 138,800 步，最近 30 分钟合计吞吐 69,277 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 48,749 步/小时。

<!-- interactive-world-evidence 56bbe50e96b18185 -->


### 2026-11-29T07:16:18+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,400,000 步，其中可从已落盘 checkpoint 恢复 1,400,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 110,000 | 110,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 49%，整卡已用显存 7.33 GiB，cgroup 总用量 62.89 GiB，清洁非活跃文件页 7.20 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 130,000 步，最近 30 分钟合计吞吐 70,239 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 47,648 步/小时。

<!-- interactive-world-evidence c579f973f1ef435c -->


### 2026-11-29T07:25:07+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,410,800 步，其中可从已落盘 checkpoint 恢复 1,410,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 120,800 | 120,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 43%，整卡已用显存 7.33 GiB，cgroup 总用量 63.90 GiB，清洁非活跃文件页 7.27 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 119,200 步，最近 30 分钟合计吞吐 70,229 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 46,177 步/小时。

<!-- interactive-world-evidence f3466e189217212a -->


### 2026-11-29T07:33:15+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,421,100 步，其中可从已落盘 checkpoint 恢复 1,420,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 131,100 | 130,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 53%，整卡已用显存 7.54 GiB，cgroup 总用量 64.56 GiB，清洁非活跃文件页 7.88 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 108,900 步，最近 30 分钟合计吞吐 73,128 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 44,525 步/小时。

<!-- interactive-world-evidence 02c8f9ddf7f5209b -->


### 2026-11-29T07:40:23+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,430,400 步，其中可从已落盘 checkpoint 恢复 1,430,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 140,400 | 140,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 48%，整卡已用显存 7.54 GiB，cgroup 总用量 65.20 GiB，清洁非活跃文件页 8.46 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 99,600 步，最近 30 分钟合计吞吐 75,578 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 42,803 步/小时。

<!-- interactive-world-evidence 090793994be456d9 -->


### 2026-11-29T07:48:32+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,440,500 步，其中可从已落盘 checkpoint 恢复 1,440,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 150,500 | 150,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 18%，整卡已用显存 7.54 GiB，cgroup 总用量 65.85 GiB，清洁非活跃文件页 8.58 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 89,500 步，最近 30 分钟合计吞吐 74,732 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 40,847 步/小时。

<!-- interactive-world-evidence 0c13180f3e95ef1d -->


### 2026-11-29T07:56:20+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,450,300 步，其中可从已落盘 checkpoint 恢复 1,450,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 160,300 | 160,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 51%，整卡已用显存 7.54 GiB，cgroup 总用量 66.47 GiB，清洁非活跃文件页 9.13 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 79,700 步，最近 30 分钟合计吞吐 75,938 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 38,668 步/小时。

<!-- interactive-world-evidence a1d880ef349c2d5d -->


### 2026-11-29T08:04:29+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,460,500 步，其中可从已落盘 checkpoint 恢复 1,460,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 170,500 | 170,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 0%，整卡已用显存 7.54 GiB，cgroup 总用量 67.17 GiB，清洁非活跃文件页 9.72 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 69,500 步，最近 30 分钟合计吞吐 75,536 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 36,099 步/小时。

<!-- interactive-world-evidence a75c72d2a9bb0aed -->


### 2026-11-29T08:12:37+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,470,500 步，其中可从已落盘 checkpoint 恢复 1,470,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 180,500 | 180,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 44%，整卡已用显存 7.54 GiB，cgroup 总用量 67.77 GiB，清洁非活跃文件页 9.85 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 59,500 步，最近 30 分钟合计吞吐 74,372 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 33,245 步/小时。

<!-- interactive-world-evidence 87eea38221551445 -->


### 2026-11-29T08:19:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,480,000 步，其中可从已落盘 checkpoint 恢复 1,480,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 190,000 | 190,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 0%，整卡已用显存 7.54 GiB，cgroup 总用量 68.39 GiB，清洁非活跃文件页 9.96 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 50,000 步，最近 30 分钟合计吞吐 75,938 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 29,925 步/小时。

<!-- interactive-world-evidence 9ade0d140b4eb6ed -->


### 2026-11-29T08:27:33+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,490,100 步，其中可从已落盘 checkpoint 恢复 1,490,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 200,100 | 200,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 48%，整卡已用显存 7.67 GiB，cgroup 总用量 69.01 GiB，清洁非活跃文件页 11.00 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 39,900 步，最近 30 分钟合计吞吐 76,784 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 25,895 步/小时。

<!-- interactive-world-evidence d79f842005054ea1 -->


### 2026-11-29T08:35:41+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,500,200 步，其中可从已落盘 checkpoint 恢复 1,500,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 210,200 | 210,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 39%，整卡已用显存 7.67 GiB，cgroup 总用量 69.55 GiB，清洁非活跃文件页 11.12 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 29,800 步，最近 30 分钟合计吞吐 76,382 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 21,206 步/小时。

<!-- interactive-world-evidence 986bef8120205029 -->


### 2026-11-29T08:43:49+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,510,700 步，其中可从已落盘 checkpoint 恢复 1,510,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 220,700 | 220,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 54%，整卡已用显存 7.67 GiB，cgroup 总用量 70.16 GiB，清洁非活跃文件页 11.70 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 19,300 步，最近 30 分钟合计吞吐 77,028 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 15,200 步/小时。

<!-- interactive-world-evidence ad87626bd3d4654f -->


### 2026-11-29T08:51:38+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,520,800 步，其中可从已落盘 checkpoint 恢复 1,520,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | train | 230,800 | 230,000 | 164243 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 49%，整卡已用显存 7.67 GiB，cgroup 总用量 70.77 GiB，清洁非活跃文件页 12.27 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 8,800 步，最近 30 分钟合计吞吐 76,784 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 7,761 步/小时。

<!-- interactive-world-evidence d4ad5e52ee409cea -->


### 2026-11-29T08:59:45+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,530,000 步，其中可从已落盘 checkpoint 恢复 1,530,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | evaluate | 240,000 | 240,000 | 287553 | running |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 0%，整卡已用显存 0.62 GiB，cgroup 总用量 69.86 GiB，清洁非活跃文件页 12.13 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 0 步，最近 30 分钟合计吞吐 74,011 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 0 步/小时。

<!-- interactive-world-evidence f43f334df0069186 -->


### 2026-11-29T09:21:08+08:00｜交互世界服务器实测

运行 `interactive-world-20261128-v1` 使用逐文件哈希核验的大厅、VR、DN 环境和原生深度。采样时仓库提交为 `8007375f573208f0afb0c4ce4f7c79b4fac06d58`。当前正式训练累计下界 1,530,000 步，其中可从已落盘 checkpoint 恢复 1,530,000 步。

| 训练组 | 阶段 | 已执行步数下界 | 可恢复步数 | PID | 调度实态 |
|---|---|---:|---:|---:|---|
| R0C | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R1 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R2 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R3 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R4 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R5 | evaluate | 240,000 | 240,000 | — | evaluation receipt present |
| R6 | train | 0 | 0 | — | not_triggered: no accepted pose |
| R7 | train | 0 | 0 | — | not_triggered: no accepted pose |
| VR0C | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR1 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |
| VR2 | evaluate | 30,000 | 30,000 | — | evaluation receipt present |

A 线 sensor-only 在 1,478 个训练帧的 901,836,249 个自然孔洞中接受 509421 个。B 线有序流已记录 1478 帧，独立训练时组的尺度审计使用 558 帧。固定大厅相机与传感器读数都来自同一采集。

D 线实测支撑面的代理物体接触为 51/90 控制步。E 线 RGB 跟踪的共同有效标签为 46558/47582 帧。生成轨迹数为 1536，对应 230400 个控制时刻。小预测器的 15 项条件与种子组合累计训练 300000 步。

资源快照含 25 核 CPU 配额，GPU 利用率 0%，整卡已用显存 0.62 GiB，cgroup 总用量 63.64 GiB，清洁非活跃文件页 8.50 GiB。逐阶段错误与重试见 run 下 `state/coordinator-events.jsonl` 和各 worker 日志。

本次产物身份、字节数、条件分支和运行 PID 见 [实测状态](reports/interactive-world/latest.json)。在项目服务器根目录运行 `bash scripts/launch_interactive_world.sh status` 可读取最新实态。

六组大厅剩余 0 步，最近 30 分钟合计吞吐 19,498 步/小时。按北京时间 11 月 29 日中午的目标、为最终评估和视频预留两小时，所需平均吞吐为 0 步/小时。

完整对照、质量头归因、真实交互、全部评价分母和视频见[最终报告](reports/interactive-world/20261128-v1/final/report.md)。

<!-- interactive-world-evidence 28a6a74e068ebda4 -->

## 2026-11-29｜第一轮完成后的源码、日志与视频审计；发布同一对象闭环 v2 计划

### 本日研究目标与执行范围

用户的研究目标继续为：从真实场景重建出能接受动作、随交互校准、生成有效训练数据的可交互世界；尤其要结合灵波的条件几何/空间表征，而不只继续堆静态重建训练。用户授权整批并行推进、使用25CPU/96GB显存，取消后台墙钟完成时间，GitHub推送后不新建电脑归档，并要求单独文件详细记录每天所做、所解和未解。本根文件继续作为唯一可读总日记，不另建多份同义日志。

本次ChatGPT审计环境没有建立AutoDL服务器会话。完成的是固定GitHub源码/状态/指标回读、发布视频下载与抽帧、描述性数值复算、三路并行专项研究/方法互审、KnockGS官方CPU示例复现和新计划/协议/提示词编写。没有新AutoDL训练、没有真实机器人动作。v2状态明确planned；不得把推送计划写成服务器任务已运行。

### 冻结输入与已完成量

- DN-Splatter审计提交：74f5ccd5122fba5ca0c6843749dd0fa8cc3c6d20；Git树d0879b2fa844d955dac06e130c2daaabd4725737。
- final/metrics.json Git blob：f8c300219e3d62e99217758391e1bc21aa0c0bcc；225445bytes；SHA-256 b9f6a922b1d80047f6f0c60c1251e279d39db843552cd86d076222b0ab4b866c。
- 第一轮latest.json Git blob：c5a62863d9a83cacd5e052f173073b3cc0811591；86533bytes。脚本现在拒绝使用与固定提交不符的输入。
- 六个大厅训练各240k，共1,440,000；VR三个各30k，共90,000；场景累计1,530,000。另十五个小预测器各20k，共300,000；不同任务更新数分列。
- 4,434个mask/frame对、13,302份输入表示；1,536条生成轨迹、230,400控制步。R6/R7因没有accepted pose未触发，不能算遗漏。
- 自有Piper数据只读核验提交b7a8420a4c93f30cd4e9517e7d788797a96935ee：50episodes、40/10、33360行/27614有效，发布载荷未含depth，actions是未来实测state而非发送命令。

### 并行审计实际分工

几何分支审阅candidate/footprint/MDM/quality/loss/growth/VR；空间分支审阅Map scale/stream/local pose、visibility记忆和资源；交互分支审阅RGB tracker、replay、physics、generation/probe、PhysTwin以及Piper数据合同。主审计负责固定来源、媒体检查、复算、综合研究问题与计划，并对候选方案做交叉审稿。三路独立工作帮助发现因果混杂和接口缺口；文稿最终由单一coordinator整合，避免各worker覆盖根状态/日记。

### 视频实际检查与新发现

下载并核验固定提交的大厅preview.mp4：1937911bytes，SHA-256 b577149f33f8e2cd4001798a8f7012897cf12df96a2c135d6024bb24cae76564；1024×614、5fps、60frames/12s。PushT预览2740320bytes，SHA-256 71e5d101bbfb6899052c3590d7192402e32c40b29b77eb185bee205765e6ff3e；960×266、30fps、1800frames/60s。hall_proxy.png SHA-256 fc5ac64b3fb051a83119d7314272bbac0b52527fa880502e693a21acf792060e。用ffprobe核对参数，用ffmpeg抽均匀/片尾帧并实际查看contact sheets与故障原帧。查看范围不包括服务器全部完整长视频或原始NPZ。

关键故障：frame119（e1局部3.97s）与449（e8局部4.97s），Shared RGB reference绿色T轮廓覆盖白色机械臂末端，真实T块仍在更低的桌面；online同样跟末端却显示0.0cm，openloop显示22.1/21.3cm。主审计和交互审计分别查看两张原帧，判断为强烈疑似身份切换，尚未得到全数据污染率。代码机制与其相符：颜色阈值可能接纳暖光末端、robot exclusion仅投影线段、全场rescue每30帧触发、缺实例/最大运动连续性门。

影响：旧35mm开环、3mm在线和probe约9%改善均先标为“相对该RGB参考”的历史数值，不再作为可靠真实物理/数据收益。修复方案是固定随机+接触/遮挡富集的盲审、完整robot mask与实例连续性、保留unknown与覆盖；不能用物理预测伪造标签。fit/cal/test各自根hash，依赖传播到fitting、bank、generation、probe train与eval。只test改变只重评，fit/cal改变重建受影响资产，保留旧分支以重算污染影响。

媒体脚本另证实60s片是12条test各取最初5s，四栏同一真实RGB叠轮廓，不是独立模拟渲染。新媒体合同包含真实与模拟RGB、Z/碰撞/动作、观测注入标记、版本、首次接触/遮挡/失败分层和完整episode。

### 几何和灵波贡献的复算与解释修正

R1/R2/R3自然孔洞接受509421/761830/113674073，相同分母901836249；分别0.05649%/0.08448%/12.60474%。R3是R2的149.21倍，59.320%footprint、35.902%nearest、4.744%MDM供值。R3学习筛选未保留R2独立多视角/自由空间硬门。原loss每图均值，不是像素量149倍直接放大loss149倍；真正混杂是覆盖、来源、有效帧和梯度方向。Q0也含MDM深度/差值，不能当无灵波基线。

Q1人工隐藏原生束覆盖68.606%高于Q0 63.930%，连续块63.362%高于59.820%，是值得继续验证的特征信号；边界风险5.339%、组区间5.090%–5.598%，未达到5%目标。人工mask不能保证自然孔洞风险，模型假设不能直接成为碰撞真值。

共同240k/184开发test/29100252sensor像素下，R0C MAE13.17cm，R2 13.10，R3 12.82，R4 12.28，R5 12.11；R3 P95反而46.36cm。R5简单关TV胜复杂R4若干指标，新矩阵补sensor-only TV-off。支持Poisson约62.5%–63%正确覆盖，薄边仍不稳，泡沫84/84投影collapse不等于真实物理齿厚测量。VR自然孔洞0，附加监督0，禁止再以零干预完整训练证明补洞收益；回收既有结构遮挡迁移。

### Map、记忆和对象世界的真实缺口

1478目标完成，1154有fit、324无fit；仅3个预注册可发布帧未通过，1304/1305同一相邻事件。9850/9881是progress每50对写、complete另写造成状态显示滞后，目前无31对漏跑证据；精确target gate仍待服务器小JSON。

Map分组尺度使同视图MAE0.488→0.401m、正确覆盖16.71→45.68%；跨视图覆盖7.37→21.12%，但条件P95重尾从4.669→5.890m，早期局部组退化。尺度收益不等于全程坐标一致。有序流稳态60.112s，加载/编译后端到端257.201s，历史199.611s；CPU输入逐位相同但GPU输出非等价，差异原因未定且是原生单位。主位姿继续冻结旧输出。

桌面动作演示仅0.247×0.1365m支撑patch+合成T代理，固定真实照片和sensor Z，没有DN对象高斯动态绑定。51/90接触与可重放是接口正例，不是全厅真实物体重建成功。M1/M2 surface更新相同，M2只有旧pose查询，不是完整rollback；9017次被规则判为前景遮挡的比较未触发撤回，分类本身尚无独立真值验证，233次静态疑似错误撤回不是正确发现动态对象。

新接口把render/collision/step绑定同一对象资产，candidate proposal隔离，reject不污染已提交state/cache；几何修改、碰撞修改、物理参数和渲染hash分列。回滚恢复引擎内部状态、控制lag历史、RNG和资产，不只qpos。真实证据不足允许零修订；受控错误用来验证功能，不强迫真实数据出现正更新。

### 动作与数据效用的复算

C2/C3复制关系使512/512轨迹逐位相同；重训同义组浪费计算。每版本148/512穿透>5mm，probe旧代码只筛finite。新规则补初态速度/lag、接触对/首个穿透/持续时间和能量检查，主比较用共同有效ID交集，附全bank有效率；交集为空就明确coverage failure，不复制样本凑预算。

2s回合等权三seed均值/样本SD：RealOnly21.681±1.194mm；resampled22.632±2.038；C0 19.724±0.608；C2/C3 19.997±0.379。C0比RealOnly约9.02%低，C2约7.77%，C2比C0反而高0.272mm；这些还受标签问题制约。8311重叠窗口只有12独立episode，不能扩大独立样本量或从边际CI伪造paired CI。0.5s保持不动更好，须补运动/接触/近零层。

PhysTwin两绳子方向相反，0.5s只有8/9个点；官方4个Warp内核真实使用，但非完整官方辨识，先分开e0、节点身份、拓扑与后续漂移。E2 fixed/fit physics在prefix后冻结，persistent只改几何/碰撞/证据，以免因子混杂。观察初态贡献、共同x0动力学贡献、固定当前后验下持久资产贡献分三表。未来控制代理、未来对象信息及前处理泄漏分别禁止/标注。

### 最新论文与本次已完成的轻量复现

按官方论文/项目/代码读LingBot-Depth/Map2、GaussTwin、Few-Shot Neural Differentiable Simulator、physics-constrained clutter Real2Sim、CRISP、KnockGS、SMORE、ReScene、M2R、MonoCal、4DPM、PhysTwin。原始来源、代码开放边界和具体借鉴单列literature.md。SMORE全文提醒joint历史推理可能已改局部预测，reject loop并不自动恢复，故新增事务隔离；ReScene已有历史GS恢复，GaussTwin已有物理/视觉绑定，不能把“加记忆”称新贡献。Map2 base不含GCR，本项目研究外部显式修订。

KnockGS固定提交d922f0c8cd8d63de87e5c4812362c7a835b41a4a，12官方文件blob匹配，54候选/5query，公开CPU CLI和2官方unittest通过。Ficus预计算特征的联合相对参数误差：默认27.3126%、nearest5.0962%、KNN3.7085%、globalridge3.7158%、localridge0.6291%。未运行MPM、Pillow完整实验、ProbeB或机器人；这是可复现的小型参数估计模块，不是用户世界的准确率。运行回执/预测/manifest纳入本次报告。

### 已落地的新一轮方案与资源决策

A：1478帧、0/5/15/30%原生束删除，masked必须先隐藏目标再嵌套扰动，防GT泄漏；新增17736个depth+feature条件，另1478 RGB-only特征。六头×五折×30epoch，分层校准/OOF；condition与forward调用分列。

B：全1478失败漏斗、24/96/384锚点、合并困难事件和三个正常窗×四后端，单独role manifest；offline未来修订记录available_at，不能提前用于在线预测；冷/热完整Map对照。

C：N0–N3×42/43/44×240k，共计划12组2.88M；TV-off/原始位姿/seed等固定。N0不参加补洞配额min，N2/N3匹配来源；低权重hole损失除冻结K_ref，不能被除权重和抵消。实际等价组去重。

D：真实RGB-D对象建立三个消费者；48功能事件×五种distinct策略=240回放；共享E条件case_id，不重复计量。GaussTwin官方PBD基线与本项目MuJoCo世界区分，物理参数不可混用。

E：60回合标签/机制拆解、2rope至少24条件、目标2对象8独立序列4fit/2cal/2confirmation（同对象新episode，不是新对象泛化）；1024初态×最多4世界=4096轨迹614400步；六数据组×五seed×30k=最多900k probe更新。新label与有效交集先行，真实/辅助样本暴露和选择规则配对。

F：共同分母、完整输出、逐episode配对统计、真正模拟视频、资源和每日日志。上一轮有效15.9817h GPU均值85.46%、峰24.26GiB，不能称设备整夜闲置；增加并发需看真实吞吐。25CPU全局共享，GPU先2–3重槽、D/E优先下一槽，按效益增加4–6；TSDF约53GiB主存须预算。

取消未来noon_progress/planning_target与墙钟kill；保留本文件过去回执原文作为历史，不再使用其中中午目标调度。无证据表明旧任务被该目标kill，因此不虚构事故。无自动关机，无新增用户电脑归档，无删除服务器资产。

### 修改文件、验证与接续入口

新增docs/18、v2机器协议、完整启动词、2026-11-29审计README/文献/derived_metrics/media_audit、关键帧、KnockGS receipts、只读复算脚本和v2 planned状态；根README/AGENTS入口从第一轮改为v2，历史冻结结果不覆盖。本日追加保留原日记全部字节在前，不删改过去实测。

复算命令：python scripts/review_interactive_world_v1.py --metrics 固定metrics --status 固定latest --media-dir 固定媒体 --output 新derived_metrics。已实际运行并核对源blob、来源计数闭合、训练计数、均值/SD和三个媒体hash。新文档/JSON/路径和预算在发布前交叉核对；GitHub推送使用当前head作为parent和expected_sha，禁止force；推送后读回提交、树与关键内容核验。本节所属Git提交即本次发布身份，避免在提交前捏造自己的hash。

下一执行者读取AGENTS.md → docs/18_interactive_world_v2_plan.md → configs/interactive_world_v2_protocol.json → prompts/interactive_world_20261129.md → 本次审计与现有服务器状态。若已有v2进程从真实saved_step+1接续，不能追加整轮预算；若无服务器访问只报告具体阻塞并做可完成部分。计划与实测分开，科学失败与执行失败分开；最终以有有效干预的完整对照和未参与选择的真实证据决定是否支持研究假设。
