# 本项目的执行约定

## 当前任务入口：同一真实对象的可校准交互世界 v2（2026-11-29）

用户继续明确授权整批推进，不再只做零碎小试。当前入口是 [docs/18_interactive_world_v2_plan.md](docs/18_interactive_world_v2_plan.md)、[configs/interactive_world_v2_protocol.json](configs/interactive_world_v2_protocol.json)、[prompts/interactive_world_20261129.md](prompts/interactive_world_20261129.md)。先读[2026-11-29日志/视频/源码审计](reports/interactive-world-review/2026-11-29/README.md)和[新文献](reports/interactive-world-review/2026-11-29/literature.md)，每日详细追加[DAILY_RESEARCH_LOG.md](DAILY_RESEARCH_LOG.md)。

第一轮固定证据为74f5ccd5122fba5ca0c6843749dd0fa8cc3c6d20：六组大厅各240k、三组VR各30k已经完成，另15个probe共300k；不要依docs/17旧启动词重跑。这次提交是审计与新实施计划，v2真实状态单独写reports/interactive-world-v2/latest.json，初始planned，不覆盖第一轮completed。

**本入口覆盖下面历史阶段的任务数量、并发和接续入口，通用环境隔离/证据真实性/保护原数据规则继续适用。** 完整执行A–F：条件几何和风险、空间基准、N0–N3×3seed×240k（实际等价去重）、真实对象的渲染/碰撞/动作统一接口、交互与配对数据效用、评价和资源管理。D/E核心闭环就绪时优先取得下一GPU槽，不能让12个DN一直排在前面。VLA/VA/World基础模型训练继续暂缓。

PushT公开视频frame119/449有参考轮廓跟到机械臂末端的强烈疑似身份切换；旧35mm/3mm和probe增益只作为相对旧标签的历史数值。先盲审并修复标签，按fit/cal/test根hash使相关fitting/bank/generation/train/eval缓存失效。没有独立参考不能称真实GT；不能用未来对象帧、双向跟踪或全序列资产伪装在线预测。C3与C2、零孔洞VR重复组不能为占设备重跑。

同一对象的真实几何必须被render/collision/step共同消费，proposal隔离、reject不污染当前状态，rollback恢复完整仿真/控制历史和资产。未知面不可直接变成确定碰撞表面；真实零更新可以是科学负结果，不为凑阳性降低证据门。数据缺少只阻塞相应分支，其他线继续。

允许使用全部已分配25CPU/96GB显存/120GB主存，按实际cgroup和吞吐调度；六逻辑线并行，GPU重任务先2–3槽，再实测增加4–6，所有worker共享CPU/主存预算。**不设墙钟完成时限、noon_progress/planning_target、timeout/watchdog到点强杀或自动关机。** 固定epoch/步数预算照常执行；实际错误保存状态修复，不能以赶时间缩数据、分辨率或更新量。

用户已有Piper H、腕部DC1及50条数据；只读复用冻结标定/40train10val。已发布载荷未含depth，action为未来实测关节而非发送命令，不执行机器人动作、不重做整套标定。未经核验不得假设另有同步Z。

总状态/日记/提交由一个coordinator单写，各worker写lane事件。根日记按Asia/Shanghai日期，详细解释目标、实际改动、输入身份、问题原因、修复、指标分母、失败、资源和恢复入口；高频进度写JSONL。小代码/JSON/预览推本GitHub仓库并读回commit核验；大数据/模型/全视频留服务器列路径、字节和SHA-256。**推送后不再在用户电脑新建归档，不删除服务器资产，不force push。**

无服务器会话时报告明确访问阻塞，只能称已完成审计/CPU复算/计划发布，不能声称GPU实验已启动。获得现有授权连接后持续完成完整矩阵与评价，不以装环境/启动tmux/短测试代替交付。

## 第一轮已完成：灵波支持的可校准交互世界历史入口（2026-11-28）

用户已将目标扩展为：从真实场景重建出能接受动作、随交互校准、生成有效训练数据的可交互世界。当前完整入口为 [docs/17_interactive_world_plan.md](docs/17_interactive_world_plan.md)、[configs/interactive_world_protocol.json](configs/interactive_world_protocol.json)、[prompts/interactive_world_20261128.md](prompts/interactive_world_20261128.md)。先读 [现状/视频复核](reports/interactive-world-review/2026-11-28/README.md) 与 [文献](reports/interactive-world-review/2026-11-28/literature.md)，持续维护根目录 [DAILY_RESEARCH_LOG.md](DAILY_RESEARCH_LOG.md)。

本轮明确授权实现并执行六条并行工作线：A 条件深度与 MDM 表征质量头，B 尺度/匹配/局部位姿，C 新 DN 薄结构对照，D 对象/碰撞/动作桥梁，E 公共交互校准与数据探针，F 外部几何评价/媒体/运行管理。R1–R5 各累计 240k；R0C/R6/R7 按新协议触发，VR1/VR2 各 30k。VLA/VA/World 大模型训练继续暂缓。

**这项新授权覆盖下文与 docs/16 中“仅离线、不新训 DN”的旧范围，以及首轮“只准一个训练进程/预处理训练网格全部串行”的历史约定。** 当前按实测 cgroup 内存、PSS/USS、GPU reserved 和 CPU 线程调度，允许使用全部已分配 25 CPU / 96GB VRAM / 120GB RAM。六条工作线可并行，重训练并发取决于实际容量；先改善共享缓存/预取，再增加第二/第三训练进程。保护其他项目和原结果的约定继续适用。

持续执行到已授权工作完成或明确真实阻塞；缺一个资产只阻塞对应分支。不要只提交计划、装环境或启动后台后宣称整轮完成。不设墙钟完成 deadline，不以 timeout/watchdog 强杀任务，不自动关机，不因负结果提前停止完整对照。

新实验状态见 reports/interactive-world/latest.json，旧 B2/B3/VR/LingBot 状态保持冻结。计划与实测分开；不能用旧 completed 标记跳过新任务。已有 1846 帧探索含留出信息，不进入严格训练先验；传感器/B2 位姿不是独立真值；Map 公开 base 不含 GCR，外部对象记忆不等于改写模型 KV。

根 DAILY_RESEARCH_LOG.md 按 Asia/Shanghai 每日追加，写目标、实际操作、问题/根因/修复、指标与分母、失败、资源、产物/哈希、提交及恢复入口。coordinator 单写，worker 写各 lane 事件。只向本仓库推送，小文件 GitHub、大文件服务器路径+哈希。推送后不再新建用户电脑归档，也不删除服务器数据。可读取既有归档恢复必要资产。

## 已完成的 LingBot 离线阶段：历史入口（2026-11-28）

用户本轮要求先测试 LingBot-Depth 与 LingBot-Map，并将完整计划和 Codex 提示词推送本仓库。执行新任务时，先完整读取 `docs/16_lingbot_depth_map_plan.md`、`configs/lingbot_depth_map_protocol.json`、`prompts/lingbot_depth_map_20261128.md`。本次计划提交不代表已经启动或完成模型实验。

当前工作是现有 Gemini 335 大厅数据上的预训练模型离线推理、评测和可视化；Depth 与 Map 两条独立环境/任务可并行，按实际显存/RAM调度，允许使用已分配全部资源。VLA、VA 和腕相机迁移暂缓；不自动启动新的 DN 训练、不重做历史 B2/B3、不改旧输入或结果。新任务按独立 run 与状态保存，不能使用旧完成标记跳过。

**B2 与 B3 均已完成。** `reports/capture-full-quality-v3/20261122-v1/overview.md`、`B3_完整视频与指标对比.md` 和 `selection_freeze.json` 已给出完整结果：冻结 B2 210k 渲染模型、B3 210k supported Poisson 网格。下面关于 11 月 23 日接续 B3 的内容是历史背景，不能触发重跑。根 `reports/latest_status.json` 仍是 VR Room 的历史状态。

本轮保持原 1478/184/184 划分；全 1846 帧 Map 仅作单独标注的完整采集探索，不能回流为不含留出信息的训练先验。原始传感器深度、已有轨迹和网格不是独立 GT。两线在接口正确后持续推进全量离线任务，效果差也如实交付，不设中间人工审批或墙钟完成时限。代码/小报告推 GitHub，大产物留服务器列路径和哈希，不做本机归档。

本历史节按当时离线任务解释后文；当前任务以最上方 docs/17 入口为准。后文的环境隔离、保护并发工作、真实证据、凭据保护、持续执行和禁止 force push 等通用约定继续适用。

## 任务和授权

用户已授权在其 AutoDL 实例上复现 DN-Splatter，创建本项目独立 Conda 环境，复用合适的既有资源，并将本项目计划、代码改动、配置、指标和结论推送到 `kaiwen123-yang/DN-Splatter`。目标机器标称 RTX PRO 6000 96GB、120GB RAM、25 核 CPU；以只读盘点得到的实际可用资源为准。

首轮目标：**Blackwell 适配 + VR Room 单场景累计 30,000 次更新 + 评估/渲染 + Poisson 网格和几何指标**。不要停在“环境装好”或短运行通过；满足实际运行条件后应继续到最终产物。

**最新资源授权（2026-11-18）：用户现在专心进行本项目，允许使用 AutoDL 实例分配的全部 CPU 和整张 GPU。此授权覆盖此前“其他任务优先、CPU 仅 4–6 线程、GPU 繁忙即排队”的策略。** CPU 预算以容器实际配额和 affinity 为准，标称 25 核；GPU 可使用整卡算力和可用的 96GB 显存，不人为设置共享份额。软件环境和文件仍按下文隔离。

## 已完成任务的历史接续记录

**历史接续状态（2026-11-23，审阅源码 `d6405240df30c49e71365f87fdce4ec7ce7c7462`，对应 B3 现已完成）：B2 已完整完成 240k，val 选中 210k；test PSNR24.681dB、模型Z MAE0.1236m，但支持Poisson的10cm正确覆盖仍仅61.95%。当时任务是接续 B3 run `capture-full-quality-v3-20261122-v1`，完成既定 A/B/条件 C 与完整交付。** 以下保留当时的执行依据；当前启动入口见本文件开头。

先读 `reports/capture-quality-review/2026-11-23/overview.md`、三份专项复核和 `prompts/capture_quality_continue_20261123.md`，再按 `docs/15_capture_surface_quality_plan.md`、`configs/capture_surface_quality_protocol.json` 的冻结规则执行。11-22 13:58北京时间的B3回执是历史启动证据，不能代替当前服务器实态。先查现有进程、阶段、锁和产物，接续原run，避免双重协调。审阅版本主shell仅接到A4全val；B诊断、独立输入/初始化、条件训练和最终交付仍需完整串接。纹理诊断的incomplete不能通过改字符串绕过，也不能当三项等价跳过训练的证据。协议允许的可选关闭必须有实际诊断/接口证据和原因。

B3至少一项位姿、深度权重或纹理细分实际改变训练且通过原协议核验时，执行一次完整240k；三项均完成真实诊断且无有效改动时才允许skipped_equivalent。实施未完成或失败单列。保持1478/184/184、完整图像和参考分母，冻结选择后完整开发test。代码/小报告推送GitHub，大产物留AutoDL并列路径与哈希；默认不做Windows归档、不删除服务器数据。B2的`curve.json`内容错标为B1六节点，B2曲线以`selection.json`八节点及逐节点指标为准。

### 已完成 B2 的历史任务约定

**以下为2026-11-21制定、现已执行完的B2任务背景。** 当时B0和Metric3D B1已完成，证据冻结在 `3728dae350a240d317702d57e560554d529679c6`；B1 Test PSNR16.885dB、模型深度MAE0.336m，同支持网格10cm正确覆盖59.02%。该历史计划不代表B2仍在等待运行。

先读 `reports/capture-quality-review/2026-11-21/overview.md`、三份专项复核、`docs/14_capture_quality_plan.md`、`configs/capture_quality_protocol.json`。服务器入口 `prompts/autodl_capture_quality.md`；本地协调入口 `prompts/local_capture_quality.md`。复用既有授权连接、数据、独立环境和Metric3D先验，不再次提取bag、重装Blackwell、重做VR Room或全局SfM。

B2明确允许并要求按新协议实施：真实数据支持的局部位姿纠正、重新生成主训练初始化并补充可靠训练SfM种子、每epoch shuffle、降低opacity剔除阈值、充分reset恢复和120k增长期、从头累计240k、停止增长后不再cull/reset。保留原1478/184/184、1280×720、真实sensor Z和B1法线/主损失；所有改动记录。它是联合场景适配，不能冒充单因素消融或论文原样30k。

现成B1六checkpoint全184val评价属于同一任务的准备，不新增短训练。B2每累计30k完整val，按协议选模型，始终报告240k最终；然后全test、1846位置全程视频、训练原生sensor TSDF、模型TSDF及相同协议支持Poisson。test已是开发对照，不重新称盲测。辅助图只建图，留出只固定地图定位；留出不参与BA/尺度/初始化/融合。原s01/B0/B1/VR及各自输入、完成标记和评价协议全部保留。

**用户明确不希望反复小规模验证和零碎修复。** 一次静态输入核对、第一正式batch与首个实际细化事件核对后持续整轮；没有独立smoke训练、参数扫描、中间人工审批或完成deadline。真实错误作最小修复继续；指标不好仍完成并如实交付。局部位姿修复未解决的项记录实值和失败标记继续，不用插值造位姿，不删难帧美化分母。

全部现成输入在AutoDL。新run/input副本独立，不写共享硬链接覆盖B1。旧训练峰RSS约79GiB，预处理、训练、全量评价和大网格顺序执行。允许全部已分配CPU/GPU；按实际容量调整数值等价的缓存/块大小，不悄悄删点、降分辨率或缩短目标。不得结束其他项目进程。

docs/08/09/10/11/12/13和旧提示词作为已执行历史/接口依据保留，其中“本轮只换法线、不改采样或延长240k”只适用于已完成B1，不再限制明确授权的B2。docs/12法线坐标和docs/13支持网格定义继续沿用。首轮docs/00–05和VR协议保留为实现/对比依据，不再次执行已完成阶段。

运行前检查远端和本项目未提交修改，计划字段与实测字段分开。后续场景/任务用独立run、输入身份和状态，不能用旧checkpoint或旧完成标记跳过新任务。

## 隔离边界

以下 GPU、CUDA、25 核和 Conda 训练环境约定适用于 AutoDL。**本地 bag 审计另行盘点本机 CPU/RAM、磁盘和 Python，优先复用兼容读取工具；缺依赖时建立本项目专属轻量 venv 或 Conda 环境。** 不向 base、系统 Python 或其他项目装包，不要求安装完整 ROS、Docker、WSL 或复制 Blackwell/CUDA 环境。原始文件只读；小型报告写仓库，完整时间表和临时输出放项目 `.local/`。

1. 先只读盘点 GPU 进程、利用率、显存、CPU/RAM、磁盘、Conda 前缀和现成工具链。不要启动全 GPU 压测来“检查环境”。
2. 不结束、暂停、重启或修改其他项目进程，不关闭实例，不重启容器，不设置自动关机或任务完成时限。
3. 不在 base 或其他项目环境里 install/uninstall/upgrade；不使用全局 `pip`、`sudo pip`、`conda update --all`。
4. 不更换驱动，不修改 `/usr/local/cuda` 等共享链接，不修改系统 CUDA、全局包、全局 Git/Conda/pip 配置、shell 启动文件。
5. 新建独立 Conda prefix：`$DN_PROJECT_ROOT/.local/conda/dn-splatter-bw`。已经存在时核对归属与状态后续用，不能无判断覆盖或删除。
6. 合适的现成 CUDA Toolkit、只读数据/权重、wheel 下载可以复用。包版本和 ABI 必须核对；不要把其他环境的 site-packages、已编译 gsplat 扩展或整套环境通过软链接当成本项目环境。
7. 为本项目设置独立 Conda 包缓存、pip/HF/Torch/XDG/编译缓存和 TMPDIR。变更仅作用于本项目 shell / tmux 进程。不得重定义 HOME、CODEX_HOME。
8. 本项目首轮只运行一个正式训练进程，允许其使用整张目标 GPU。编译、预处理、评估和 Poisson 可使用全部已分配 CPU；显式记录 `DN_CPU_BUDGET` 和各阶段 worker/native 线程数，避免多进程与内部线程相乘。编译并发按实际内存需求调整，Poisson 显式设置 `n_threads=DN_CPU_BUDGET`。不为了占满资源新增实验或改变算法参数。
9. 不再要求其他项目优先，也不因看到 GPU 利用率或其他活跃进程就自动排队。检查设备健康、实际剩余显存/RAM/磁盘后推进；已有任务的存在本身不是阻塞。全资源使用授权不包含终止、暂停或重排其他项目进程。只有实际容量不足或运行失败时才记录具体阻塞并保留恢复入口，不承诺仍在运行的任务没有性能影响。

## GitHub 与网络

用户明确要求 GitHub 优先使用 AutoDL 官方学术加速。AutoDL 上的 GitHub clone/fetch/push、GitHub 源码依赖下载，先在本项目子 shell 中 `source /etc/network_turbo`，保留原始 `https://github.com/...` 地址。参考 https://www.autodl.com/docs/network_turbo/ 。

该加速约定按执行位置适用。本地 Windows/WSL 审计使用本机现有 GitHub 连接和凭据，不假定存在 AutoDL 的 `/etc/network_turbo`，不复制 AutoDL 代理或修改全局代理。

不得向 .bashrc、全局 gitconfig 或其他项目写代理。加速脚本缺失/不可用时记录，再尝试官方域名直连，保留可重试工作；不要臆造加速端口、证书设置或第三方镜像。禁止关闭 TLS 校验。Zenodo/PyPI/Conda 未被官方内置服务列为支持域，独立处理这些下载，避免错误代理影响正常网络。

不要输出代理密码、令牌、完整环境变量、SSH 信息或带身份头的 HTTP 调试日志。优先使用实例现有的 GitHub 凭据，不复制凭据到代码或报告。

## 固定源码与方法

官方副本放 `.local/upstream/dn-splatter`，固定提交 `811f5cdf342d92d12a9d9a4be185d374c430c184`。它是经审计选出的历史候选，不是作者认证的唯一论文版本。原始工作副本只服务本项目。

- 首轮模型为 dn-splatter，数据为 vr_room/iPhone，预训练 Omnidata，历史版 `sensor-depth-lambda` / `normal-format opengl`。
- 当前 main 的权重/开关差异、历史版尺度项差异见 docs/03；不得把 AGS-Mesh、新版 API 或最新 README 的参数直接混进本轮。
- 先尝试在支持 sm_120 的工具链上编译 gsplat 1.0.0 的正常和 legacy 后端。RGB/depth 与 normal 两条渲染路径都要验证梯度。
- 仅为实际编译/运行错误做最小兼容修复，保存补丁、原因、前后行为与版本。新增可复用代码放 scripts/ 等跟踪目录；不能只留在被忽略的 .local/。
- 不静默改变训练损失、深度尺度、点数、图像分辨率、数据划分、迭代数、网格方法或评估阈值来得到更好结果。若必要变更，先记录偏差并保留原始协议，不伪装成论文原样结果。
- 首轮不额外启动整套消融、Splatfacto、多场景或参数搜索。

## 持续执行与恢复

任务持续到结果交付或真实阻塞。使用本项目命名的 tmux 会话或等效持久进程，保存日志、PID、退出码和阶段状态。不要给训练/网格任务套固定完成 deadline、`timeout`、自动关机或 watchdog 强杀。

允许对只读环境命令和失效连接设置短命令超时；这不等于给完整实验设置时限。只有实测资源不足等真实阻塞才进入资源等待，不设置“其他 GPU 进程全部退出”或“GPU 必须空闲”的固定门槛。确需等待时可跨多次上下文或会话，留下具体原因、状态、下一步和恢复命令，避免重复启动。

Nerfstudio 1.1.3 的恢复训练会把 max_num_iterations 作为本次追加步数。已完成B2及按协议触发的B3 C阶段累计目标均为240,000，零基最后step239,999；从对应run的checkpoint读取实际saved_step，使用 `remaining=240000-(saved_step+1)`，保留原240k优化器/调度以及sampler/RNG状态。历史B0/B1/VR的目标仍为30k，不改写旧记录。不要盲目追加整个目标步数，不用未经核实的load-config覆盖规则丢失参数。

已完成B2的每10k恢复checkpoint、每30k完整val节点及最终模型保留。B3条件训练继承相同累计预算和恢复约定，按docs/15完成现有整轮和最终交付；无新增小训练或阶段人工审阅门槛。

## 证据与推送

严格区分：计划已提交 / 环境可用 / 单场景流程完成 / 指标接近原文 / 全文复现。训练 loss、漂亮渲染图和程序返回码都不能单独证明论文指标对齐。

必须交付 docs/05 指定的配置、来源、实际计数、指标、图片、网格和产物清单。Faro 评估存在分轨迹聚合问题，保留官方原始结果，审计结果另存并解释定义，不覆盖原始输出。

只向本用户复现仓库推送，不向 maturk/dn-splatter 推送，不 force push。推送前检查 staged diff，排除凭据、原始进程参数、数据集、环境、模型大文件。大产物先本项目保留并做清单与哈希；普通 Git 先提交小文件和结论。有用户已配置的本项目大文件存储时再后台上传，不为此配置额外账号或花费。

默认不做 Windows 硬盘归档、不删除服务器数据、不清理其他项目缓存。失败也应推送已完成的工作、实际错误、精简日志和可继续执行的命令。只有真实权限/访问/资源阻塞才明确报告，不因常规实施选择重复请求许可。
