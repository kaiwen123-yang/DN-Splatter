# DN-Splatter：重建与可校准交互世界

**2026-11-29：第一轮六组大厅240k与三组VR30k已全部完成，共1.53M场景训练更新，另15个probe共300k；新的v2计划已制定，尚未在本次审计会话中启动AutoDL实验。** 当前主目标是从真实场景形成能接受动作、随交互校准、生成有效训练数据的同一对象世界。

[最新日志/视频/源码审计](reports/interactive-world-review/2026-11-29/README.md) · [v2完整计划](docs/18_interactive_world_v2_plan.md) · [Codex启动提示词](prompts/interactive_world_20261129.md) · [机器协议](configs/interactive_world_v2_protocol.json) · [13项文献与方法定位](reports/interactive-world-review/2026-11-29/literature.md) · [每日详细研究记录](DAILY_RESEARCH_LOG.md) · [v2状态](reports/interactive-world-v2/latest.json)

**关键结论：各组件已经能运行，但可信真实闭环尚未成立。** PushT视频出现参考轮廓疑似跟到末端的身份切换，旧毫米级精度与probe增益需重新验证；R3覆盖/来源/门限混杂，C2/C3轨迹相同，当前大厅动作展示使用合成代理。v2将分开检验灵波深度与表征、构建真正共享几何/碰撞/外观的世界，验证停止观测后的预测与真实数据效用。

执行A–F六条逻辑工作线，N0–N3×3seeds完整DN对照、真实RGB-D交互、配对生成与5seed数据效用并行；相同输入/零干预组去重。重GPU并发按实测吞吐从2–3增加，D/E主闭环优先获得可用槽。**不设后台墙钟完成时间，不自动关机，推GitHub后不新建电脑归档。** VLA/VA/World基础模型训练继续暂缓。

第一轮[完整结果](reports/interactive-world/20261128-v1/final/report.md)、[完成状态](reports/interactive-world/latest.json)与[原计划](docs/17_interactive_world_plan.md)保持冻结，不按旧启动词重跑；原README的“新的训练/仿真尚未执行”仅适用于当时计划提交，现已纠正。

**2026-11-28 大厅 LingBot 离线实验已完成。** Depth 完成 1,478 张无人工遮挡训练图和 60 次固定遮挡推理。Map 2 在三个独立序列中分别输出 256、1,478 和 1,846 帧，最后一项包含留出 RGB。图像、视频、轨迹和单因素对照建议见[中文结果](reports/lingbot-depth-map/20261128-v1/README.md)。[状态](reports/lingbot-depth-map/latest.json) · [完整计划](docs/16_lingbot_depth_map_plan.md) · [执行提示词](prompts/lingbot_depth_map_20261128.md) · [机器协议](configs/lingbot_depth_map_protocol.json)。

**大厅 B2/B3 均已完成。** 最新冻结选择为 B2 210k 渲染模型与 B3 210k supported Poisson 网格，见 [B3 完整结果](reports/capture-full-quality-v3/20261122-v1/overview.md)及[中文视频与指标对比](reports/capture-full-quality-v3/20261122-v1/B3_完整视频与指标对比.md)。该离线阶段已完成；其基线和产物供当前 docs/17 使用，不触发历史 B2/B3 重跑。

## 原始复现目标与历史工作

目标是在 **RTX PRO 6000 96GB、120GB RAM、25 核 CPU** 的现有 AutoDL 实例上，完成：

**环境盘点与隔离 → Blackwell 适配 → MuSHRoom VR Room 30,000 次训练 → RGB/深度评估与渲染 → Poisson 网格及几何评估。**

**资源策略已更新：用户现在专心进行本项目，授权使用全部已分配 CPU 和整张 GPU。** 标称 25 核 CPU、96GB 显存，以 AutoDL 容器实际配额为准；不再执行原来的 4–6 线程上限或其他任务优先排队策略。Conda、源码、缓存、数据和输出继续独立管理；已有其他项目进程不由本项目自动终止或修改。

## 当前状态

- 2026-11-29：完成第一轮后续审计、关键视频标签故障定位、数值重算与KnockGS公开CPU参数示例复现；发布v2整批实验计划与启动词。无新增AutoDL执行声明。
- 2026-11-28：建立六线交互世界第一轮，随后于11-29完成；原计划发布与实际完成回执分别保留。
- 2026-11-18：建立复现计划、执行约束、协议配置和只读环境检查脚本。
- 2026-11-18：依据用户最新授权，将执行约定、配置和 Codex 提示词同步改为使用实例全部 CPU/GPU 资源。
- 目标 AutoDL 已完成盘点，独立 Python 3.10 环境及 VR Room iPhone/Faro 几何包已就位。该场景的实测阶段、checkpoint 和指标见 [VR Room 历史运行状态](reports/latest_status.json)，该文件不代表大厅 B3 或 LingBot 的当前状态。下文列出的协议数值为目标值。
- 2026-11-19：VR Room 首轮完整执行结束，结果提交 `c747cc9`。累计 30k；同轨迹 PSNR 26.9720 / SSIM 0.88108；官方网格 F-score@5cm 86.8629%、C-L1 2.5517cm、NC 89.6993%。主要指标接近论文 Table 4，当前结论限于单场景历史实现。
- 已复核六张图像拼图、两张网格预览及运行/评价脚本，新增 [结果审查](reports/review_2026-11-19.md)、[第二轮计划](docs/04_round2_plan.md) 和 [自有数据接入说明](docs/06_custom_data.md)。仓库尚无第二场景完成记录。
- 2026-11-19：本地 Gemini 335 bag 审计已回传 `a13bb40`。实际原件 `H:\capture.bag\capture.bag`，5,919,666,852字节；RGB/毫米Z深度/双相机标定与时间关联可用，相机位姿缺失，原生深度未注册至RGB。见 [原始审计](reports/capture-bag-audit/20261119T091841Z-3982cb26/overview.md)。
- 已对四组回传原数值样例执行同帧D2C并核对SDK/DN接口，见 [数据复核](reports/capture-bag-review/2026-11-19/overview.md)。
- 2026-11-19：首段几何回传 `d72f568`：241对唯一RGB-D，193张训练图单一地图，48张留出图固定地图定位，统一尺度1.46499035 m/SfM单位，436361点训练初始化；历史读取器逐帧通过。见 [首段几何结果](reports/capture-geometry/20261119-s01-5hz-3982cb26/overview.md)。
- 2026-11-19：capture-s01已完整完成，结果提交 `ee3e87b`。241帧、193/24/24；累计30k、step29999、440882高斯；Test PSNR23.3502、SSIM0.77934、LPIPS0.30406，同采集深度等权帧MAE0.19838m。原始Poisson已交付；桌沿/椅腿细节和末段238/239仍有明显失败。见[完整结果](reports/capture-s01-dn-30k/20261119-v1/overview.md)与[效果复核](reports/capture-s01-review/2026-11-19/overview.md)。
- 2026-11-20：capture-full已完整结束，结果提交 `e26ae72`。1846主帧零缺口，1478 train /184 val /184 test；30k、step29999、172425高斯；Test PSNR15.8256、SSIM0.63841、LPIPS0.43844，合并参考像素深度MAE约0.492m；原始Poisson和全程视频完成。见[完整结果](reports/capture-full-dn-30k/20261119-v1/overview.md)。
- 2026-11-20：[全程效果复核](reports/capture-full-review/2026-11-20/overview.md)发现旧同源48张留出中47张PSNR下降，旧239深度反而改善；训练容量/调度和原始网格额外遮挡面需分别解释。
- 2026-11-20 完成 **Metric3D v2 ViT-Large** 法线替换对照。184 个测试视角上，B0/B1 的 PSNR 为 15.826 / 16.885 dB，传感器深度 MAE 为 0.492 / 0.336 m。使用同一支持网格流程时，10 cm 正确覆盖率为 58.88% / 59.02%。[完整实验结果](reports/capture-full-metric3d-30k/20261120-v1/overview.md) · [详细指标解读、图与逐帧 Excel](reports/capture-full-quality/2026-11-21/overview.md)。
- 2026-11-21 已将全程对照与复算材料恢复至私有外置盘，并按 SHA256 读回核验。公开视频、几何和报告共 18 个文件。[GitHub Release](https://github.com/kaiwen123-yang/DN-Splatter/releases/tag/capture-full-metric3d-30k-20261120-v1) · [归档与发布回执](reports/capture-full-metric3d-30k/archive-20261121.json)。
- 2026-11-21 制定[B2完整质量改进计划](docs/14_capture_quality_plan.md)。11 月 22 日完成 240k、选点、全量评价、三种网格及同预算 30k 补评。[B2 实测对照](reports/capture-full-quality-v2/20261121-v1/B2_完整指标对比.md)
- 目标不是仅安装成功，而是尽可能在一个持续执行的任务中完成上述完整流程。
- 原论文历史实现与论文公式存在待核实差异，首轮结果应标记为“固定历史官方实现的单场景基线”，不能提前称完整论文复现成功。

## 从这里开始

执行当前任务请完整读取 [v2可校准交互世界计划](docs/18_interactive_world_v2_plan.md)、[v2协议](configs/interactive_world_v2_protocol.json)与[完整启动提示词](prompts/interactive_world_20261129.md)。先盘点当前实例的真实资产和进程，恢复必要数据/环境，再并行推进 A–F；不得把既有路径当成现存证据。每日进度写入 [DAILY_RESEARCH_LOG.md](DAILY_RESEARCH_LOG.md)。

已完成的 [LingBot 离线计划](docs/16_lingbot_depth_map_plan.md)作为历史基线保留。最新 [大厅全程录像回执](reports/lingbot-depth-map/20261128-v1/hall_recording.json)登记 6 分 19.075 秒离线视频；16:33 的执行回执记录旧查看器与端口转发已关闭，不再假定 localhost 服务在线。

### 已完成的大厅质量改进基线

**B2 已完成 240k，验证集选中 210k。** 自采大厅开发测试集 PSNR 为 24.681 dB，模型深度 MAE 为 12.36 cm，支持 Poisson 网格 10 cm 正确覆盖为 61.95%。后续质量改进建议见[大厅重建质量诊断](reports/capture-quality-review/2026-11-22/overview.md)，其中列有原生深度融合、局部位姿和纹理残差的新测量。

**2026-11-24：B3 已完成并交付完整结果。** 参见 [B3 总报告](reports/capture-full-quality-v3/20261122-v1/overview.md)和[冻结选择](reports/capture-full-quality-v3/20261122-v1/selection_freeze.json)。11 月 23 日的[质量复核](reports/capture-quality-review/2026-11-23/overview.md)与[B3 接续提示词](prompts/capture_quality_continue_20261123.md)保留为历史记录，不是当前启动入口。原[完整计划](docs/15_capture_surface_quality_plan.md)与[参数及验收规则](configs/capture_surface_quality_protocol.json)保持冻结。

- [B2 指标、固定画面与网格](reports/capture-full-quality-v2/20261121-v1/B2_完整指标对比.md) · [运行状态](reports/capture-full-quality-v2/latest.json)
- [B1 质量复核](reports/capture-quality-review/2026-11-21/overview.md) · [已执行的 B2 方案](docs/14_capture_quality_plan.md) · [机器协议](configs/capture_quality_protocol.json)
- [法线接口](docs/12_metric3d_normal_adapter.md) · [支持网格](docs/13_capture_supported_mesh.md) · [论文 VR Room 对照](reports/vr-room-iphone-30k/summary.md)

## GitHub：优先 AutoDL 官方学术加速

在 **AutoDL 的本项目子 shell** 中启用官方内置服务，保留原始 GitHub HTTPS URL。例如首次获取仓库：

```bash
(
  source /etc/network_turbo
  git clone https://github.com/kaiwen123-yang/DN-Splatter.git /root/autodl-tmp/DN-Splatter
)
```

如果目标目录已经存在，先检查其远端与工作区，不能覆盖或强制重置。`/root/autodl-tmp/DN-Splatter` 是建议路径，实际以数据盘和已有目录盘点结果为准。

后续 GitHub clone/fetch/push、从 GitHub 获取依赖，也优先使用这个方式。不要写全局代理或修改其他项目配置。内置服务不可用时记录原因，再尝试原官方域名直连；不能把带身份凭据的 push 改投第三方镜像。Zenodo、PyPI、Conda 下载按域单独处理，不假定该服务支持所有网址。

本地 Windows/WSL 的 bag 审计使用本机现有 GitHub 连接；上述 AutoDL 命令不要求在本机执行。

依据：[AutoDL 官方学术资源加速文档](https://www.autodl.com/docs/network_turbo/)。

## 固定的起点

| 项目 | 首轮约定 |
| --- | --- |
| 用户复现仓库 | `kaiwen123-yang/DN-Splatter` |
| 官方源码 | `maturk/dn-splatter` |
| 历史候选提交 | `811f5cdf342d92d12a9d9a4be185d374c430c184` |
| 模型 / 数据 | `dn-splatter` / MuSHRoom `vr_room`，iPhone |
| 法线 | 预训练 Omnidata；历史 parser 参数为 `opengl` |
| 总训练更新数 | 30,000；零基 checkpoint 目标 step 为 29,999 |
| 网格 | `gs-mesh dn`；5,000,000 目标采样点；Poisson depth 9 |
| 几何协议 | 固定官方裁剪脚本，F-score 阈值 0.05 m；审计确认实际使用全部 long_capture 注册视角，严格 training-only 另存诊断 |
| 首轮训练并发 | 一个正式训练进程使用整张 GPU；不额外并行启动其他实验 |
| CPU 预算 | 允许全部已分配 CPU，标称 25 核；按实际 quota/affinity 确认，按阶段设置并发 |
| 首轮实测环境 | Python 3.10.22、PyTorch 2.7.1/cu128、torchvision 0.22.1、CUDA Toolkit 12.8、Nerfstudio 1.1.3、gsplat 1.0.0 源码构建 |

这组环境已用于目标机器的正式 30k、评价和网格导出；实际包清单见 [environment_actual.txt](reports/environment_actual.txt)，编译信息见 [compiled_extensions.json](reports/vr-room-iphone-30k/compiled_extensions.json)。独立梯度探针没有运行，正式运行证据与该探针状态分别记录。

## 项目目录约定

| 路径 | 用途 | 进入普通 Git |
| --- | --- | --- |
| `docs/`、`prompts/`、`configs/` | 计划、提示词、协议 | 是 |
| `scripts/` | 项目工具与最终可复用执行脚本 | 是 |
| `patches/` | 对固定官方源码的可重放最小补丁 | 是 |
| `reports/` | 脱敏状态、指标、结论、产物清单 | 是 |
| `.local/conda/dn-splatter-bw/` | 专属 Conda 前缀 | 否 |
| `.local/upstream/dn-splatter/` | 固定提交的官方工作副本 | 否；提交 SHA 与补丁 |
| `.local/data/`、`.local/cache/`、`.local/tmp/` | 数据、独立缓存、临时文件 | 否 |
| `.local/runs/<run-id>/` | checkpoint、完整日志、渲染、网格 | 否；提交指标和清单 |
| `.local/reports/` | 原始环境盘点及私有诊断 | 否；公开摘要需脱敏 |

不向官方仓库推送。VR Room和s01结果保持原样；已完成的自采全程历史任务由docs/10和configs/capture_full_test_protocol.json规定；当前任务由docs/17规定。docs/04中的基准第二轮留待后续，不自动增加AGS-Mesh或超参数搜索。

## 文献和实现依据

论文：*DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing*，WACV 2025。

[来源与核查入口](docs/sources.md)。仓库不会上传用户提供的出版商 PDF、公开数据集原包或模型权重到普通 Git。
