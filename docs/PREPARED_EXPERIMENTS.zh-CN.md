# 非 Omega 实验准备与启动说明

2026-10-07 更新：用户已要求按 PDF 继续必做实验。Part 2 六组正式实验已完成；Part 3 由 `configs/core_continuation_pipeline.json` 的独立 104 阶段核心计划推进，三场景、种子 2026、C0/C1/C2 两轮。实际进度、费用和证据见 [执行状态](RUN_STATUS.zh-CN.md)。本文下述 574 阶段扩展图保持未启用，不再代表正在运行的核心计划；历史“尚未授权／权重待上传”描述只适用于记录当时。

本次范围由用户确认：包括 Part 1 未受 Omega 权重影响的实验，以及 Part 2、Part 3 和主要扩展。此文描述可执行代码和准备状态，不代表实验结果。正式指标必须来自 HPC 的真实运行和独立评估。

## 已实现的实验

| 部分 | 实验配置 | 输出目录 |
| --- | --- | --- |
| Part 1 主线 | 三个课程场景的 COLMAP / VGGT，统一标准 3DGS；延续既有控制器 | `runs/part1/` |
| Part 1 扩展 | room、garden 的两种初始化；课程场景追加 2027、2028 种子，共 16 个新运行；每个运行五个验证点及独立最终测试 | `runs/part1_extensions/` |
| Part 2 | 官方 i3dgs，从 RGB 独立建立完整、稀疏重建；三个课程场景和 room、garden；原生层次模型渲染、配对 ATE 和覆盖率 | `runs/part2/<scene>/<full或sparse>/` |
| Part 3 | 从 Part 2 稀疏相机和叶节点几何建立标准 GS 的 R0；7,000 步 R0，随后每轮 3,000 步，真实执行两轮生成和重建 | `runs/part3/<scene>/seed<seed>/` |
| Part 3 控制与消融 | C0 真实图继续训练；C1 等权生成；C2 置信度加权闭环；C3 基于 R0 的开环；C5 未恢复渲染的自身监督。默认课程场景三个种子，额外场景一个种子 | 各种子的 `C0/C1/C2/C3/C5` 子目录 |
| 诊断 | i3dgs 短序列原生重建和验证；Part 3 的 40+30+30 步 C0/C2 小闭环 | `runs/diagnostic/` |

三个课程场景为 Waymo-405841、DL3DV-2、Re10k-1。稀疏采样固定原始帧索引，间隔分别为 10、30、30，偏移 1；对应 20、11、10 张训练输入。完整设置也只使用预先固定的训练 RGB。参考位姿仅由独立评估器读取。

VGGT-Omega 未加入本次非 Omega 提交图，由原 Part 1 图独立管理。官方权限已获准，416 Reproduction 权重于 10 月 6 日完成本地官方 SHA-256 校验，正在上传 HPC。C4 主动视角规划、第三个额外场景 truck、以及未选用的替代算法属于可选后续研究，目前没有声称已实现。

## 实现与资源边界

- 代码：`p4/part2/`、`p4/part3/`、`p4/part1_extensions.py`、`p4/extra_data.py`。
- 环境：Part 2 独立 Python 3.12 / Torch 2.7.1 / CUDA 11.8；GeoQuery 独立 Torch 2.6 / CUDA 12.4。既有 Part 1 环境继续用于标准 GS。
- 权重：公开模型固定官方仓库 revision、长度及官方摘要，下载完成并通过校验后才发布 `verified.json`；GPU 程序离线读取。
- 数据：额外数据来自官方 Mip-NeRF 360 `360_v2.zip`；只导入 room、garden，保留源档案、对象身份、CRC 和本地 SHA-256。额外场景的 SfM 参考不标成度量真值。
- 状态恢复：标准 GS 保存优化器、随机状态、采样队列及协议哈希；官方 i3dgs 不支持完整恢复，失败后保留证据，不自动从头重跑。
- 费用：本次只做准备，未新增付费 GPU 实验。现有 10 元授权属于原 Part 1 范围；Part 2/3 与新增扩展的执行开关保持关闭。完整研究网格不是 10 元内完成的承诺。
- 队列：正式基准使用普通 A40，免费 debug 仅作诊断。提交器检查实时配额、存储和共享账本；GPU 同时在途最多两个，不取消无关任务。

## HPC 准备记录

主工作区：`/hpc2hdd/home/hyan904/project/Project_4`，账号 `hyan904@hpc2login.hpc.hkust-gz.edu.cn`。本地保留源码和文档镜像。

2026-10-05 的 CPU 准备：

- Part 3 安装任务 `12921752` 已生成 `logs/part3_environment_ready.json`，状态为 `cpu_imports_ready`，明确 `gpu_execution_validated=false`。
- Part 2 首次安装任务 `12921750` 因新环境没有 pip 而失败；修复后，免费 CPU 任务 `12921798` 已完成独立环境、原生 CUDA 扩展编译、依赖检查和 CPU 导入验收。`logs/part2_environment_ready.json` 状态为 `cpu_prepared_gpu_validation_pending`，GPU 诊断仍待执行。
- 免费 CPU 任务 `12921812` 已完成三个课程场景的完整/稀疏输入和 32 帧诊断输入。完整输入分别 149、229、209 帧，稀疏输入分别 20、11、10 帧，均只含训练 RGB；记录见 `logs/part2_inputs_ready.json`。
- Part 2 公开权重已在本机完整验证，随后进行 HPC 上传；GeoQuery / SD-Turbo 与额外场景数据仍在下载。未完成上传的本地 receipt 不代表 HPC 就绪。
- 新增 vendor 源码已上传，并逐文件校验固定 Git 内容、修正跨平台换行和索引；迁移证据保留于 `logs/vendor_*normalization.json` 与 `archive/vendor_windows_indices_20261005/`。

安装作业只申请 2 个 CPU 核、24 GB 内存、28 分钟 debug 时限，预留费用均为 0 元，不申请 GPU。下载总耗时受网络影响；尚无 Part 2/3 的 GPU 吞吐实测，因此不提供正式实验完成时间承诺。

## 检查和启动入口

在 HPC 主工作区运行以下只读准备命令，不会提交实验：

```bash
bash scripts/run_python.sh scripts/prepared_suite.py --build --write-report
```

包括 room、garden 和重复种子的完整配置：

```bash
bash scripts/run_python.sh scripts/prepared_suite.py --build --extensions --write-report
```

生成 `configs/prepared_pipeline.json` 与 `logs/prepared_suite_readiness.json`。为控制费用，默认 C3/C5 只安排在预先选定的 Waymo 和 Re10k；额外场景先运行一个种子，课程场景保留三个种子。包含扩展的默认配置为 574 个任务阶段。

所有组合仍可显式准备：在构建命令中增加 `--full-grid`，得到 806 个阶段的最大网格。此选项只扩大准备范围，不授予计算预算。阶段数包含训练、生成、评估和 CPU 准备，不能当作独立实验数。图验证会拒绝重复任务、环状依赖、Omega 依赖和正式任务使用 debug。源码或配置变化后必须重新构建，过期计划不能直接提交。

准备报告区分 `READY_TO_SUBMIT`、`WAITING_FOR_PREDECESSOR`、`BLOCKED_EXTERNAL_INPUTS`、`OUTPUTS_PRESENT`。最后一项只表示文件存在，具体运行入口仍验证协议和文件摘要；它不是实验质量认证。

公开权重可在本地继续分段下载，凭据不参与这些下载：

```powershell
python -B scripts/fetch_later_assets.py --groups part2 part3 --download --max-seconds 21600 --workers 4
```

每次调用有期限，退出码 2 表示达到期限、保留续传状态。不得同时对同一个文件启动两个下载者。

本地某组权重完整验证后，可断点上传到固定 HPC 目录，远端逐文件复核，并最后发布组 receipt：

```powershell
python -B scripts/sync_prepared_assets.py --groups part2 --max-seconds 1800
```

本次已启动有界后台 CPU 流程：当前 Part 2 上传结束或到期后，后续进程最多运行 8 小时，复核并补传 Part 2，再等待 Part 3 完整 receipt 后上传。过程不提交 Slurm/GPU 作业；状态见 `logs/asset_upload_progress.json`，进程记录见 `logs/asset_upload_chain_process.json`。Part 3 下载另有 6 小时上限，下载失败或到期会保留已收到的片段，不虚报完成。

10 月 6 日已保留并安全接续 6.88 GB 旧片段；`adopt` 明确记录前缀尚未验证，最终必须匹配官方 GCS MD5，并通过 ZIP CRC 与本地 SHA-256。`scripts/finish_extra_data.py` 等当前下载进程退出后自动执行完整校验；只有 `verified_waiting_hpc_transfer` 表示本地归档验证完成。归档上传、`extract` 和 `prepare` 仍需在后续 CPU 阶段完成；不要在 GPU 分配中等待下载、解压或环境安装。

10 月 6 日 GPU 准备补充：Part 2 权重已在 HPC 校验完成，两次免费 debug 启动诊断发现并修复了隔离目录中 `poses/*.cu` 的路径问题，以及 MegaLoc 半精度特征与原有 FP32 Sinkhorn 概率的聚合类型冲突。兼容处理只提升聚合输入特征的精度，并记录实现 SHA-256；不修改固定 vendor 或权重。HPC 的 14 项 Part 2 相关测试通过，原生 GPU 重建与渲染验收仍待完成。两个失败作业的日志与账本记录保留，后续付费开关继续关闭。

以下为之后的实际提交入口，目前费用授权、环境、数据、权重或诊断条件不足时会拒绝执行：

```bash
bash scripts/run_python.sh scripts/prepared_suite.py --build --extensions --write-report --submit
```

启动前还会拒绝与现有 Part 1 控制器重复运行。当前健康的 Part 1 控制器继续自己的任务；本次没有启动第二个实验控制器。正式 Part 2 必须先通过原生 GPU 重建与渲染诊断，正式 Part 3 必须先通过第二轮诊断评估。

## 完成验收

本次完整 CPU 测试在本地和 HPC 均为 108 项通过。本地耗时 19.428 秒，日志为 `logs/prepared_suite_cpu_tests.log`；HPC 免费 CPU 验收任务 `12921874` 耗时 8.825 秒，日志为 `logs/p4_prepared_suite_cpu_validation-12921874.err`。测试检查输入隔离、相机和尺度约定、Part 2 到 Part 3 桥接、第二轮父模型来源、置信度梯度、完整恢复状态、断点传输及提交限制。测试日志、HPC 环境 receipt 和准备报告分别保留；CPU 测试通过不能替代真实 GPU 试跑。

真正的“可正式开跑”还要求：所有对应外部资源在 HPC 校验完成、GPU 诊断通过、阶段耗时和显存可接受、正式计算预算明确。所有失败、部分覆盖和缺失资源保留在报告中，禁止提前填入指标或宣布项目完成。
