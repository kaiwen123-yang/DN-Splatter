# Codex 完整启动提示词：可校准交互世界第二轮

将下文交给能够访问本项目仓库及已授权 AutoDL 实例的 Codex。它是实施与整轮执行指令；本文件的提交不代表任何新服务器实验已经运行。

---

你现在接手 `kaiwen123-yang/DN-Splatter` 的第二轮可校准交互世界研究。用户已授权实现、执行、评价、记录和向这个仓库推送本轮工作；常规可逆实施、实验和已授权推送不再新增用户确认。持续推进全部有效工作，完成一个小试、装好环境、写好计划或启动后台都不是整轮完成。

## 1. 先读入口，确认真实状态，再行动

从当前仓库依次完整阅读：

1. 当前 `AGENTS.md`，区分最新入口与其中已完成的历史任务。
2. `docs/18_interactive_world_v2_plan.md`。
3. `configs/interactive_world_v2_protocol.json`。
4. `reports/interactive-world-review/2026-11-29/README.md`、`literature.md` 及审计证据。
5. 根目录 `DAILY_RESEARCH_LOG.md`；第一轮 `reports/interactive-world/latest.json` 与 `reports/interactive-world/20261128-v1/final/`；若第二轮已有状态，再读 `reports/interactive-world-v2/latest.json`、锁和实际checkpoint。

这份提示词提供完整执行要点，精确矩阵以本次 docs/18 和机器协议为准。若二者有真实冲突，先核对代码、版本和当前用户授权，在仓库记录明确的协议修复，不能默默缩减预算、改变方法或改写旧结果。旧 docs/16、docs/17 和旧启动词仅保留历史/接口作用，不触发重复执行。

第一轮已完成：六组大厅各240k＋三组VR各30k＝**1,530,000次DN/VR更新**，另外十五个probe各20k＝**300,000次probe更新**。历史审计基线为 `74f5ccd5122fba5ca0c6843749dd0fa8cc3c6d20`。已有GPU平均利用率85.46%的实测，不能称上一轮整夜闲置；峰显存24.26GiB也不意味着六个重训练一定能有效并发。保留所有第一轮状态、输入和产物，不将其completed改成第二轮completed。

进入后先只读检查本项目未提交修改、远端分支、已有coordinator/worker/锁、GPU进程、实际CPU配额、显存、RAM和磁盘。复用已有连接、数据、权重、环境与缓存，保护用户和其他项目的改动，避免双重协调。新run建议 `interactive-world-20261129-v2`，输入、配置、缓存和状态身份独立。如果该run已经开始，就从真实进度接续。

如果当前环境没有可用的已授权服务器连接，查现有项目连接入口并完成能在当前环境核验的实现/审计，明确写出远程执行阻塞、哪些任务尚未启动及恢复入口。不得编造PID、GPU指标、训练步数、checkpoint或推送成功，不得拿本地CPU小测试冒充AutoDL实验。缺一个数据或服务只阻塞依赖它的分支，其他可执行工作继续。

## 2. 本轮目标与必须保留的证据边界

研究问题：**怎样把真实RGB-D场景和灵波几何先验转成能接受动作、用交互证据持续校正，并生成能改善真实任务的数据的显式对象世界？**

主交付是同一真实对象的可检查闭环：合法观察前缀重建 → 可替换深度/几何证据 → 动作推进 → 独立核验 → 持久修订 → 停止观测后的预测 → 配对生成 → 真实留出效用。几何、可视化和动力学必须指向同一份对象资产及版本。大厅继续做场景几何/静态负对照；公开RGB-D交互负责动力学确认，不能把两个数据集的漂亮外观和物理数字拼成“大厅已经闭环”。

Depth提供条件深度候选与冻结RGB-D特征；Map提供空间上下文、相机/几何候选和回访线索。Map2公开base不含GCR；项目外部记忆不冒称官方GCR或改写模型KV。VLA、VA、World基础模型训练本轮继续暂缓。已有GaussTwin/SMORE/ReScene相关机制，当前创新仅为待证实假设，不能把版本号或持续观测注入本身当创新。

以下事实影响本轮全部解释：

- PushT预览 **frame119（e1 local3.97s）与449（e8 local4.97s）** 中，参考绿色T轮廓明显落在末端，真实T块仍在桌面；online跟随同样参照却显示0.0cm。这是强烈疑似身份切换，尚不能量化全数据污染。旧35mm开环、3mm在线和约9%probe改善暂只算相对该RGB标签的数值。
- 旧tracker位置网格3.5mm、yaw 3°；online频繁注入对象位姿，不能当作自由开环预测。旧C3只是C2副本加元数据，512条轨迹逐位相同。
- 旧生成每版本148/512轨迹有>5mm穿透，而probe只筛finite。文件哈希正确不等于物理有效。
- PhysTwin两例只有8/9条稀疏跟踪点，17–21cm量级误差需要拆开初始状态、节点对应、拓扑和后续漂移。运行四个官方Warp kernel不等于完整官方辨识复现。
- 旧R3接受量为R2的149.21倍，MDM直接供值仅4.744%，软门与覆盖混杂；Q1边界风险5.339%并未满足5%目标；VR零自然孔洞导致原增强组零干预；Map有1154拟合候选而非全部无匹配。

## 3. 输入身份、数据隔离与因果规则

大厅保持1478train/184val/184test。包含val/test的1846帧Map/记忆只能作冻结诊断，不回流训练、尺度拟合、初始化、阈值或先验筛选。既有test标记development-test。传感器、B2位姿和由其得到的网格都不是独立GT。

PushT保持36fit/12cal/12development-test身份。新标签为独立 `track_v3`，旧标签保留；修复规则不得按某方法预测好坏选样或删除难例。真实确认来自未参与方案选择的新完整序列。所有方法共同评价分母、覆盖率、未知和失败，不能只报被选中的容易样本。

任何no-future约束覆盖完整前处理链：对象GS/shape初始化、视频分割、跟踪、速度平滑、控制点选择、缓存与模型拟合只能消费该分支允许的前缀/历史。禁止载入整段双向轨迹或由未来帧构造的物体资产伪装在线；速度用因果历史，不用中心差分偷未来。每次修订记录 `evidence_time` 与 `available_at`，离线未来证据只能进入离线表。

预先给定的planned commands可以作为未来动作条件；事后得到的实际手/关节/controller轨迹只能标 `offline realized-control-conditioned`，不能当作当时可部署输入。不得从未来对象/RGB恢复控制后声称前向预测。缺action只做tracking/geometry；缺独立GT只做留出相机等代理评价，分别降级并记录。

用户已有Piper H、腕部DaBai DC1及50条蓝红抓放示教，π仓库为 `kaiwen123-yang/-0--0.5`。本轮仅只读复用40train/10val、33,360行及冻结K/D/手眼/FK。发布manifest没有depth载荷；action是t+50ms未来实测关节/夹爪位置而非发送命令，无力标签。先查原始manifest是否另有同步Z，不补造；没有Z仍可做RGB/对象跟踪与Map背景/FK桥接。沿用已有9个独立标定验证视角，不重启整套标定，不执行机器人动作。

## 4. A–F整批实施与预算

建立单一coordinator和依赖感知队列，六条逻辑工作线同时推进。CPU证据回收、标签修复、资产桥接、参数拟合、评价和GPU训练交错执行；六条线不等于强制同时启动六个重GPU任务。

### A：条件几何、冻结表征与风险

回收第一轮两份VR迁移、1478自然包、R4实际split计数与逐组质量表，复用13,302份正确旧推理。逐帧记录holes、accepted、候选来源、独立采集组支持、可靠自由空间冲突、pose不确定性、native beam复用与监督权重。

自然输入做原生深度源0/5/15/30%删除：1478×4＝5912条件，其中4434新增。每种删除重做D2C/footprint，删除源及其全部投影后代，不能只擦掉RGB投影的一个子像素。

GDFU的人工遮挡样本先隐藏该任务全部目标原生源和后代，再嵌套0/5/15/30%删除；不得引用含目标深度的自然缓存。3 mask×1478×4＝17,736 masked条件，其中13,302为新增删除条件。新增自然＋新增masked合计17,736个depth/feature观测条件，另做1478个RGB-only特征条件。condition数与模型forward次数分别记账；可在等价验证后共享depth/feature forward。0%只在RGB、K、表示和visible-source hash全相同才复用。

六种头为G、GD、GDF、GDFU、GD+打乱token、GD+RGB-only token，均5折×30epoch，AdamW lr=1e-3、weight_decay=0.01、betas=(0.9,0.999)、eps=1e-8，两层64隐藏单元；共同输入槽零padding匹配容量，每帧每mask最多4096样本。G完全不含MDM值/差值/token；GD加入候选及派生信息；GDF加入fit-only PCA32冻结token；GDFU加入扰动统计。token打乱在各role/condition内部用冻结空间排列，不是通道置换。所有标准化/PCA只fit，自然帧只由未见其标签的outer-fold头生成监督。

按source、边界/块/footprint、深度段校准；fit内部采集组选择模型、cal定阈值，稀疏层合并规则预冻结。报告10cm/5%目标的经验风险和独立采集组区间，补1/2cm接触诊断，不承诺跨域安全。可靠pose与独立测量确认的自由空间冲突硬否决；其余unknown。原始有效Z保留。hypothesized几何可低权重学习，不能未经确认进入确定碰撞面。

### B：位姿失败漏斗、回访与外部记忆证据

发布全部1478目标的matches_complete和失败漏斗、三个疑难target JSON，区分无匹配、无metric深度、RANSAC不足、不可观、fit/audit分歧、原生射线变坏。状态优先读complete，修复旧9850等滞后显示。

每采集组锚点24/96/384三档。困难事件1304/1305合并，另有1514；±20主时间位置为初始train窗，必要时按完整独立采集组扩大/外取锚点；另冻结3个正常窗。不同帧不等于独立采集组。发布B专属target/donor/时间/采集组/fit-audit tiles manifest，fit与audit分开。

比较固定B2、冻结Map、共同RANSAC-PnP、局部相机/几何联合后端四路；共同匹配、原生射线和分母，报告覆盖、P95、自由空间冲突、窗口边界与正常段负迁移，不把接近B2当真值。Map相同1478顺序/302persistent做热复用串行与预取整段比较，另列冷加载/编译；先查共同8帧数值波动，未证明可互换则主结果仍用冻结旧流。单流严格因果、不同流独立cache，不把原生尺度当米。

### C：完整DN因果矩阵

N0 sensor-only、N1 G传统候选、N2 GD条件深度路径、N3 GDF冻结表征路径；每组seeds42/43/44，各累计240k，**计划12组／2.88M正式更新**。只有实际监督/干预等价才可合并，发布证据和节省量。N3固定GDF，U与两个token控制不自动增训DN。

所有组统一TV-off、B2位姿、1280×720、240k调度、120k增长期、cap2,071,347、sensor/normal损失及相同seed初始化/sampler流。每10k存完整恢复状态、每30k完整184val；共同240k主表与val-selected另表，184test是开发评价。

仅N1/N2/N3按frame×missingness×距离×深度桶匹配共同可行接受数，N0不进入min；自然孔洞深度桶用冻结NN参考并标proxy。N2/N3还匹配source配额，确定性无重复像素分配；空/稀疏桶规则预冻结。配额不足和未匹配离线风险/覆盖必须披露。

按docs/18实现固定辅助损失：`L_hole = 0.1 * lambda_sensor * sum(a_i * w_tier_i * log1p(abs(z_pred_i - z_candidate_i))) / K_ref`。独立支持tier=1、hypothesized=0.1、可靠冲突=0；K_ref是冻结bucket可行配额，不能除以接受权重和而消去低置信权重。K_ref=0跳过，先gather有限值，禁止0×NaN；每帧按K_ref/sum_active_K_ref加权聚合bucket损失，避免桶数量改变总辅助权重。记录共同更新位置的sensor/hole梯度范数与余弦，不逐组按结果调lambda。完整预算后导出模型Z、TSDF、supported Poisson和固定ROI，不把一像素泡沫边缘当物理齿厚。

### D：同一对象资产、三个消费者与可执行回滚

优先固定GaussTwin `353949a6d31cb9194eb7991935cb375e28613550`，核验真实单物体/demo的RGB-D、K/T、时间、动作代理与参考。目标8个独立序列覆盖两物体；不足如实登记。原作者PBD tracking作为独立官方基线；本项目刚体闭环统一MuJoCo，借鉴其对象/高斯绑定，不称原样GaussTwin物理复现。MuJoCo solref/solimp不能套给PBD或PhysTwin Warp。

单一scene bundle保存world/object ID、对象局部表面/GS、metric collider、K/T、qpos/qvel、有效物理参数、未知面、证据与版本。实现 `reset(snapshot)`、`step(action,dt)`、`observe(camera)`、`propose_update(evidence)`、`commit_update`、`rollback(version)`、`replay(actions)`。step输出接触/穿透/状态/版本；observe输出真实渲染RGB、metric optical Z、normal、object ID。渲染tensors、碰撞几何、物理状态实际消费同一版本并各有hash；刚体Gaussians均值和协方差方向跟随同一SE(3)。不得独立拖mask、用照片冒充动态GS，或为制造干预把未确认的MDM面强制转成collider。

`propose_update` 必须在隔离的候选state/cache中执行。候选再推理与持久写回是两个独立动作；reject后committed geometry、局部prediction、模型cache和physics状态不得已被候选污染。分别核验“候选拒绝不产生副作用”与“已提交错误事后rollback”，不能仅验证账本没新增记录就认为拒绝安全。

在只用cal选定并冻结的一套world上，6类事件（遮挡重现、相机偏差、错误深度、身份交换、5mm内缩、5mm外扩）×8初态＝48事件，运行M0冻结、M1当前状态、M2持久几何/碰撞、M2-V、M2-U五个distinct策略，共240个150步功能回放。M2-W预期等价M1，只核验并复用。事件manifest先冻结；人工真值来自未扰动reference-world，不能当真实GT。D与E共享case_id/input hash/receipt，同一12条件不重复计数。

rollback恢复geometry、render tensors、collider、完整engine状态（qpos/qvel、ctrl/actuator内部状态、time、warmstart/接触cache）、lag历史、参数、账本、RNG；同snapshot/actions重放。受控错误必须实际影响碰撞、可辨视角渲染与后续动作，才算功能通过；不能只改version或查询旧pose。真实非零修订是科学目标，严格证据下零更新也可交付，不放宽门凑正例。几何改动按合同重算质量/惯量与接触、投影到可行状态并记录能量，无法可行则拒绝事务。

### E：标签、机制、灵波动作矩阵与数据效用

**E0** 回收60回合labels/replay、完整probe、两rope完整16时刻指标、C0/C2/C3各版本全部失败轨迹（各148/512，发布失败ID交集/并集）与初态bank。测试12回合各冻结12个随机/接触/遮挡富集时刻＝144盲审帧，另查119/449；fit/cal用独立审核帧修复。输出机器人mask、对象连通/外形、身份/速度连续与遮挡拒绝理由，允许unknown；全10082测试时间位置的有效/未知/错误与覆盖并列。独立相机/3D参考优先；单RGB代理不升格GT。

新label身份必须贯穿全部产物：

- 分别生成fit/cal/test根hash，含排序episode、RGB/动作时间身份、tracker代码、冻结K/T/配置、各labels字节。
- fitting依赖fit/cal labels＋动作＋目标函数/搜索空间；initial bank依赖fit labels＋来源episode/frame＋速度估计＋lag历史＋seed。
- generation依赖bank＋实际geometry/physics/simulator配置；probe train依赖fit/cal窗口＋归一化＋合成数组＋抽样配置；eval另依赖test labels＋checkpoint＋指标代码。
- cache命中必须核对完整依赖。修标签后受影响的fitting/bank/selected.pt不能沿用；只改test labels时只重评。保留v2/v3污染归因，不混写同输入主表。

**E1** G0/Gm/Gref×P0/P1，最多6个distinct world。Gref与G0相同则去重；来自未来/test/完整GT的Gref只作oracle诊断，不用于拟合、选择或训练生成器。先从36fit拟合伺服/时延，每个合法distinct geometry最多128 Sobol＋128自适应候选搜索有效摩擦/solref等；每fit回合固定2个1s接触窗＝72窗，fit前8在12cal完整轨迹选择。无力信息不估绝对质量/惯量，报告有效参数与可辨识限制。

每world在60回合比较无新观测、每1/3/15帧、prefix后60帧dropout五模式；分别报pre/post observation，补恒位/恒速。pose修订同步处理速度和接触可行性。冻结生成资产只用fit/cal；test在线分支不得回写训练资产。

**E2** raw-visible+NN／raw-visible+MDM／raw-visible+质量选择三证据×fixed/fit-only physics×state-only/persistent＝12条件。两rope至少24条受控预测先拆初始误差、0.1/0.25/0.5s漂移、点对应与拓扑，区分四官方Warp kernel与完整PhysTwin辨识。GaussTwin目标两物体各4完整序列，各2fit/1cal/1confirmation，总4/2/2；发布实际split，不裁切充数。这是seen-object unseen-episode，2个confirmation不能当8个独立确认样本。confirmation可用冻结初始化prefix估当前状态，不再拟合全局参数/阈值；prefix自适应另表。

E2物理参数在prefix后冻结，persistent只改局部几何/碰撞/证据，保持因子正交。 已冻结的外部实测controller轨迹可保留为offline-given-u诊断，须披露是否视频追踪/全帧可见性筛选；严格因果新分支控制点身份/筛选仅用prefix，未来对象状态/RGB不能进入预测器或反推动作，旧future-filtered输入不升级为因果主结果。分三张表：观测表允许方法间估计x0不同并报e0；动力学表强制同x0/v0；记忆表固定当前后验状态只变持久资产。动作、观测预算和评价参考一致，另列完整当前raw观测上界、无更新、恒位/恒速、zero/shuffled controller。按实际时间戳核对RGB/depth/action，不能机械沿用GaussTwin配置60fps或论文25Hz，也不能跨数据集把150步都叫5秒。仅原始未来足够时增加1/2s，不补造。主结论来自停止观测后的预测，不以在线追踪误差证明物理参数正确。

**E3** 冻结1024组初态/150步动作，S0=G0P0、SP=G0P1、SG=GmP0、SGP=GmP1，最多**4096回合／614400控制步**，生成全程无新观测。初态包含速度和lag历史；生成前查接触，所有失败保留。按finite、>5mm穿透、掉落/能量异常分层，共同有效ID交集供主probe；同时报告全bank有效率与未筛敏感性。近零/无接触/接触/滑移/旋转配额只从fit冻结。交集为空或缺关键接触层就报告coverage failure、阻塞对应probe，不复制少量轨迹凑数，其他线继续。

六数据条件RealOnly、Real+resampledReal、Real+S0/SP/SG/SGP，各seeds42–46、30k更新，最多**30次／900k更新**。真实batch64，增强组额外batch64；resampledReal同样额外暴露。冻结并配对真实流、辅助lambda/损失尺度、初始化、优化器、选点规则。实际消费者/训练数组与抽样配置完全相同的组复用模型及receipt；version文字变化不构成新实验，一条轨迹碰巧相同也不证明世界全局等价。

主要统计量为SGP相对S0/SP/SG的episode等权2s误差差，另报0.5/1s、角度、接触和moving/near-zero；按episode成块bootstrap，对seed配对，发布充分统计。补动作打乱/zero/no-future-action固定评价和必要小探针。重叠窗口不是独立样本；CI跨零、标签未验证或缺2s真值时如实限制结论。科学失败不能用更多训练次数掩盖。

### F：统一评价、视频、资源与日记

回收VR已有zero-shot/adaptation（核对W738/H994）和Faro，零自然孔洞不触发重复VR训练。大厅共同分母29,100,252传感器像素，全184test，区分模型Z、mesh命中条件误差、全分母覆盖和val-selected。

媒体必须同时展示真实RGB、独立模拟渲染、参考/预测轮廓、depth/collision/action、当前是否注入观测和版本。选段包含首次接触前后、冻结的分层失败、最大漂移诊断、完整episode；不按赢家选段。旧60s预览是12×前5s真实RGB叠线，不称四段模拟视频。记录实际帧数、时间、来源、片段索引与hash。

## 5. 并行、恢复、持续执行

总资源按实际盘点使用，标称**25 CPU／96GB VRAM／120GB RAM**。先用已实测可承载的2–3个GPU重任务槽，CPU同时做B/E/F；D/E世界、生成、深度任务就绪时优先得到下一可用槽，再轮转C，不让12个DN训练长时间占住全队列。小MLP多seed可批量化。提高到4/5/6任务必须有同阶段有效吞吐提升证据，不只看GPU占用率。

25核是所有lane合计。参考配额：3个GPU worker各3核，B4、E4、F4、coordinator1＝22，余3按堵点分配；显式限制每worker OpenMP/BLAS线程。分别管理RAM和VRAM，历史TSDF约53GiB RAM，不与多份私有cache盲叠。共享只读mmap、有界预取与写队列，监测PSS/USS、cgroup、CUDA reserved、IOwait及排队时间。只按实际容量调整并发与等价块大小，不削分辨率、点数或迭代预算。

不做全卡压测；不更改共享CUDA/驱动、base或其他项目环境，不重装正确环境，不重复提bag，不结束/暂停其他项目。依赖或Blackwell兼容修复仅在本项目隔离环境，保存原因/补丁/版本；不要链接别的环境site-packages冒充安装。

**不设置任何后台墙钟完成时间、赶中午/今晚目标、noon_progress/planning_target、timeout/watchdog到点强杀或自动关机。** 固定样本/epoch/步数是实验定义，照常执行；健康检查因真实非有限、坏输入、OOM等错误暂停/恢复可以，但不能借负结果中途终止有效预注册对照。只读/网络失效连接可设短超时，不把它套到实验进程。

用本项目命名tmux或等效持久进程，记录PID、日志、退出码、锁、阶段状态与恢复命令。coordinator唯一；worker只写各自事件。恢复先读实际saved_step，用 `remaining = target - (saved_step + 1)`，恢复optimizer/scheduler/sampler/RNG及既定总调度，不追加完整240k。上下文切换、任务在后台、一次负结果，都不等于授权工作已经完成；下一可运行阶段就绪后继续调度。

## 6. 每日详细记录与GitHub交付

**根 `DAILY_RESEARCH_LOG.md` 是每日工作主文件，按Asia/Shanghai日期持续追加，由coordinator单写。** 每天和每个关键节点记录：目标、已核验事实、代码/配置改动、命令摘要、输入身份和依赖、完成量/分母、问题及根因、尝试和失败、修复、指标/不确定性、实际资源瓶颈、产物路径/字节/hash、阻塞与剩余工作、恢复入口、GitHub提交。高频原始资源事件写JSONL；日记保留可读解释，不用数百条重复进度表替代研究记录。

只向 `kaiwen123-yang/DN-Splatter` 推送本项目已完成代码、小JSON、机器协议、逐组/逐episode统计、审计图/预览、方法边界、失败/负结果、日记与恢复说明。大checkpoint、完整数据/视频留服务器，发布路径、字节数和hash。推送前核对staged diff，排除凭据/环境/大数据，正常处理并发远端修改，不force push；沿用项目现有授权分支约定。AutoDL网络加速仅在本项目subshell使用已有 `/etc/network_turbo`，保留官方域名；不可用就记录并尝试官方直连，不改全局代理/TLS，不输出令牌或完整连接凭据。

推送后回读远端commit和关键文件确认实际内容。**推送完成后不在用户电脑新建归档，不删除服务器资产。** 可只读使用既有归档恢复必要数据。

最终报告区分计划、实际完成、语义等价复用、科学负结果、失败修复、真实阻塞。整轮完成要求所有有效预注册任务达到预算并完成评价；若存在不可替代的真实访问/资产阻塞，明确未完成项、已完成其余结果与恢复命令，不报全完成。至少给出同一对象的三消费者/回滚证据、停止观测后的动作预测、数据效用的成对结论、能定位问题的视频、资源实测及详细日记。

现在直接读取上述入口，盘点并接续真实状态，实现并执行整轮工作。
