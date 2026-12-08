# 代码导航与复现命令

这份指南解释“哪个文件负责什么、输入输出是什么、从哪里运行”。当前成果以 [baseline 固定入口](BASELINE_FOUNDATION.zh-CN.md) 和 `runs/baseline_practical_closure_20261011/release_v1/` 为准；历史计划中的 `pending`、`preparation only` 或可选 seed 不代表现在仍待执行，也不代表那些配置已经跑过。

## 初学者阅读顺序

1. 先读 `p4/data.py`，理解原图、训练/验证/测试、manifest（逐帧来源清单）。
2. 读 `p4/geometry.py` 与 `p4/initialize.py`，理解相机、点云如何变成 3DGS 输入。
3. 读 `p4/train.py` 与 `p4/evaluate.py`：训练只看训练图，评价在另一条路径加载参考相机。
4. 再看 `p4/part2/` 的原生 i3dgs 路线，以及 `p4/part3/` 如何生成额外监督。
5. 最后看结果入口和控制器；“命令成功”“控制器完成”“模型充分优化”是不同概念。

逐文件中文注释见 [注释版入口](annotated_code/README.zh-CN.md)。注释镜像供阅读，不能作为新的可执行安装目录；根目录冻结源码的字节哈希参与断点与评估兼容性校验。不要为了加注释或绕过报错修改这些哈希。

## 数据在三个部分如何流动

```text
课程原始图像 → 去畸变/缩放、划分、来源哈希 → train RGB
  Part 1：COLMAP / VGGT / Ω → 相机和初始点 → 同一标准 3DGS → 30k 模型
  Part 2：full / sparse → 官方 i3dgs 原生优化 → hierarchy 原生模型
                              └→ 稀疏几何导出 → Part 3 的 R0（7k）
  Part 3：R0 → 渲染/GeoQuery 生成 → C0/C1/C2（10k）→ 第二轮（13k）
参考相机 + held-out RGB → 独立渲染评价 → 固定名单重新汇总 → 正式结果表
```

i3dgs 自己的训练、层级模型和渲染器不等于 Part 1 的 3DGS 后端。其导出的点云只是 Part 3 的桥接输入，Part 2 正式评价仍评估原生 hierarchy。

## 实现文件地图

| 文件 | 职责与关键边界 |
|---|---|
| `p4/__init__.py` | Python 包标识。 |
| `p4/common.py` | 项目根路径、JSON 原子写入、文件 SHA-256；原子写入避免中断留下半个文件。 |
| `p4/data.py` | 课程包下载/安全解压、去畸变、缩放与内参更新、原始编号划分、独立参考和 manifest。 |
| `p4/extra_data.py` | 官方额外 COLMAP 场景的下载校验与导入；不表示已进入主结果。 |
| `p4/geometry.py` | world-to-camera 位姿、相机中心、四元数、像素变换、投影/反投影、Sim(3) 对齐与 COLMAP 文本读写。 |
| `p4/initialize.py` | 三个 Part 1 初始化器；train-only 输入，神经深度/相机预测、点筛选和 COLMAP 格式输出。 |
| `p4/verify_reference.py` | 用训练图几何核查参考位姿方向，输出核查凭据；不是训练时注入参考位姿。 |
| `p4/train.py` | 调用固定官方 3DGS 模型/渲染器，管理 loss、学习率、增密/剪枝、快照和完整恢复状态。 |
| `p4/evaluate.py` | 训练相机估计一次全局 Sim(3)，独立渲染验证/测试视图，保存逐帧指标和图像。 |
| `p4/evaluation_protocol.py` | 核对批准的内容不重叠名单、数据和证据哈希，按逐帧值重算正式汇总。 |
| `p4/baseline_results.py` | 正式测试统一入口，拒绝旧 Re10k35 混入新表。 |
| `p4/validation_results.py` | 验证集统一入口；与测试名单和用途分开。 |
| `p4/report.py` | 历史 Part 1 汇总/曲线生成，保留缺失状态；新正式表使用冻结发布表或上述统一入口。 |
| `p4/part1_extensions.py` | 额外场景/seed 的阶段图构建器；构建计划不提交作业。 |
| `p4/part2/__init__.py` | Part 2 包标识。 |
| `p4/part2/__main__.py` | `prepare/run/export/evaluate/compare/stages` 命令分发。 |
| `p4/part2/assets.py` | 固定官方源码、依赖和权重核验，离线加载路由与环境凭据。 |
| `p4/part2/compatibility.py` | 已记录的原生接口兼容层，如 bootstrap 数据形状适配。 |
| `p4/part2/pipeline.py` | 按原始编号选择 full/sparse 帧，调用官方流程，核验终点并导出 Part 3 桥接几何。 |
| `p4/part2/evaluation.py` | 使用原生 i3dgs hierarchy 渲染并评估；轨迹比较记录共同帧覆盖率。 |
| `p4/part3/__init__.py` | 配置、稀疏输入检查、查询相机插值、几何置信度、父模型关系和不可变输入校验。 |
| `p4/part3/__main__.py` | `r0/render/generate/train/preflight` 命令分发，记录每次执行凭据。 |
| `p4/part3/plan.py` | 将分支与轮次构建成依赖图；包含未执行的研究选项，不等于主结果清单。 |
| `p4/part3/views.py` | 用父模型渲染 RGB/深度/alpha，读取训练参考，调用固定 GeoQuery 权重生成。 |
| `p4/part3/trainer.py` | 真实监督与 pseudo 监督融合；两套抽样随机状态分离，管理续训和轮次关系。 |

## 脚本和配置地图

| 文件或目录 | 用途 |
|---|---|
| `scripts/runtime.sh`、`run_python.sh` | 选择 Part 1/GS 环境与 CUDA 路径后执行 Python；不申请 GPU。 |
| `scripts/part2_run.sh`、`part3_python.sh` | 分别选择 i3dgs 环境，以及 GS/GeoQuery 分离环境；生成命令使用离线资源。 |
| `scripts/bootstrap_cpu.sh`、`part2_setup_cpu.sh`、`part3_setup_cpu.sh` | 新环境安装和扩展编译；有下载、安装和写日志副作用，不是日常启动命令。 |
| `scripts/fetch_vendor.py`、`fetch_later_assets.py` | 按锁定配置获取官方源码/后续资源。 |
| `scripts/prepare_assets.py`、`assets_cpu.sh` | 课程数据、VGGT/Ω、LPIPS 资源准备；下载在 CPU 完成。 |
| `scripts/part2_assets.py`、`part3_assets.py` | 后续方法源码、权重和环境核查入口。 |
| `scripts/part2_native.py` | 固定官方 i3dgs 原生入口的运行包装，保留命令与运行产物。 |
| `scripts/train_stage.py` | 已有 `latest.pth` 时传入 `--resume`；训练器核对协议并恢复状态。 |
| `scripts/smoke_train.py`、`validate_cpu.sh` | 小型训练/恢复核查与 CPU 单元检查；不能把 smoke 成绩当正式结果。 |
| `scripts/build_pipeline.py`、`build_core_continuation.py` | 构建 Part 1 / 核心后续阶段计划，会写配置；保留历史计划，不自动重新生成。 |
| `scripts/prepared_suite.py` | 扩展阶段计划和就绪检查；`--submit` 明确提交，`--full-grid` 扩大范围。 |
| `scripts/controller.py`、`core_controller.py`、`prepared_controller.py` | CPU 控制器：检查依赖、额度、恢复条件和有界尝试；旧计划不代表今天应重跑。 |
| `scripts/submit_job.py` | Slurm 提交、实际配额与预算账本校验；保留旧累计付费限制，不能自动绕过。 |
| `scripts/status.py`、`pull_status.ps1`、`queue_ready.py` | 状态摘要、本地拉取和队列检查；最终科学结论以发布表为准。 |
| `scripts/audit_part1.py`、`audit_renderer_parity.py`、`recheck_part1_evaluation.py` | 历史实现/渲染/评估核查。 |
| `scripts/refine_training_geometry.py`、`report_implementation_repair.py`、`part1_qualitative.py` | 已记录的几何诊断、修复报告和效果图；不能用诊断结果替换主实验。 |
| `scripts/hf_login.py`、`login_huggingface.*`、`download_omega*`、`sync_omega_weight.py`、`sync_prepared_assets.py`、`finish_extra_data.py` | 历史认证、断点下载与资源同步辅助；令牌不能写入文档或源码。 |
| `scripts/validation_stage01/`、`scripts/baseline_foundation_20261007/` | 分阶段验证、官方对照、修复回归、冻结发布；日期是证据批次，不是废弃标记。 |
| `configs/part1.json`、`part2.json`、`part3.json` | 科学参数与资源标识；Part 3 的可选 seeds/分支列表不等于已完成实验。 |
| `configs/vendor-lock.json`、`later_assets.lock.json` | 官方代码/权重来源与固定版本；Part 2 来源同时保存在 `part2.json`。 |
| `configs/requirements-part1.txt`、`requirements-part3.txt` | 安装约束；含范围依赖，复核环境要同时看已解析包清单。 |
| `configs/evaluation_protocols/` | 当前批准测试与验证的精确文件名、内容哈希和批准凭据。 |
| `configs/core_continuation*.json`、`pipeline.json`、`prepared_*.json`、`execution.json`、`budget.json` | 原执行图、控制器与预算配置，保留以解释作业；不能因文件存在便重启。 |
| `configs/part1_extensions*`、`extra_data.json`、`part3_smoke.json`、`part1_simple_pinhole.json`、`refine_vggt_ba.json`、`repair_pipeline.json` | 扩展计划、诊断或修复批次配置；是否采用看相应 receipt 与正式 registry。 |
| `tests/` | 数据、坐标、训练适配、恢复、指标、划分、调度及闭环回归检查。 |

## 环境与数据准备

已有 HPC 工程复用 `envs/part1`、`envs/part2`、`envs/geoquery`，无需再安装。本地镜像不含完整权重；HPC 的 `data/weights/envs/vendor/logs/runs/.cache` 是存储映射，不能当作普通临时文件夹搬动。

新机器需要 Linux、兼容 NVIDIA 驱动、CUDA 编译器、GCC/G++、Git、curl、Python/conda，并适配脚本中本机绝对路径。安装脚本只适合作为已记录的重建配方，不能承诺跨机器一键得到完全相同环境；不要在冻结环境原地重装。

| 环境 | 已记录版本 | 重建配方/版本证据 |
|---|---|---|
| Part 1、Part 3 GS | Python 3.11.15，Torch 2.6.0+cu124，Torchvision 0.21.0+cu124；pycolmap 3.13.0 | `scripts/bootstrap_cpu.sh`、`configs/requirements-part1.txt`、`logs/requirements-resolved.txt`。 |
| i3dgs | Python 3.12.14，Torch 2.7.1+cu118，Torchvision 0.22.1+cu118 | `scripts/part2_setup_cpu.sh`、`logs/part2_requirements_resolved.txt`。 |
| GeoQuery | Python 3.11.15，Torch 2.6.0+cu124，Diffusers 0.25.1，Transformers 4.38.0 | `scripts/part3_setup_cpu.sh`、`configs/requirements-part3.txt`、`logs/requirements-part3-resolved.txt`。 |

冻结时重新读取的包清单位于 `runs/baseline_practical_closure_20261011/integrity_retry_v2/integrity/{environment_packages,part2_environment_packages}.json`。同目录 `vendor_versions.json`、源码快照和两批 `files.json` 保留源码/权重核验；源码包不包含全部数据和模型。早期环境 receipt 中的 GPU pending 字样是当时的安装状态，不覆盖后来的实际运行验收。

仅在**新的工程副本/新环境、CPU 资源、已有下载许可**下使用安装/准备命令，已有项目跳过本段：

```bash
bash scripts/bootstrap_cpu.sh
bash scripts/part2_setup_cpu.sh
bash scripts/part3_setup_cpu.sh --environment-only
bash scripts/run_python.sh scripts/prepare_assets.py data
bash scripts/run_python.sh scripts/prepare_assets.py vggt
bash scripts/run_python.sh scripts/prepare_assets.py omega
bash scripts/run_python.sh scripts/prepare_assets.py metrics
# 后续方法的固定权重；有界下载可能需再次执行同一命令直至资源核验完成。
bash scripts/run_python.sh scripts/fetch_later_assets.py --groups part2 part3 --download --max-seconds 1200
```

Ω 必须已获 Hugging Face 授权且在终端登录；下载项固定为 `vggt_omega_1b_416_reproduce.pt`，以 `weights/vggt_omega/verified.json` 核对来源、修订和哈希。后续资源清单在 `configs/later_assets.lock.json`，完成后分别用 `bash scripts/part2_run.sh scripts/part2_assets.py verify` 和 `bash scripts/run_python.sh scripts/part3_assets.py` 核验。不要向聊天、日志或仓库写 token。

课程数据准备得到 `data/prepared/<scene>/{train,validation,test}/images`、`manifest.json`、`eval_reference.json`。旧预处理保留的 Re10k 重复 held-out 图不删除；正式名单在汇总层剔除，保持旧模型/输入哈希可追溯。长边 512、原始帧编号、缩放/去畸变后的内参均由 manifest 记录。

## 运行命令：先看输出，再执行新实验

以下均从 HPC 项目根目录执行。包装脚本不向调度器申请资源。`--help`、冻结核查、已有指标重汇总使用 CPU；初始化神经模型、训练、渲染与生成须在已分配 GPU 中。调度前遵守 `AGENTS.md` 和 `../EXPERIMENT_SCHEDULING.md`，不直接恢复历史整批控制器。

```bash
# CPU：只读核查发布文件和科学源码是否改变
envs/part1/bin/python -B scripts/baseline_foundation_20261007/finalize_practical_baselines_20261011.py verify
# CPU：查看原图数量及各真实入口的参数
bash scripts/run_python.sh -m p4.data inspect
bash scripts/run_python.sh -m p4.initialize --help
bash scripts/run_python.sh -m p4.train --help
bash scripts/run_python.sh -m p4.evaluate --help
bash scripts/part2_run.sh -m p4.part2 --help
bash scripts/part3_python.sh --help
```

Part 1 的单实验例子见 [README](../README.md#运行与结果复用)。训练分段保存 `checkpoints/latest.pth`，重复同一 `train_stage.py` 参数恢复完整状态；`--max-seconds 1200` 是进程工作限额，不包含排队，也不保证完整实验在 20 分钟内结束。必须为保存 checkpoint 留出分配时限余量。

Part 2 新实验最小调用关系如下；所有输出使用新命名空间。原生默认 EOF 终点不等于固定 30k，不能把 `run` 被中断的部分模型当成完成：

```bash
NEW_P2=runs/my_i3dgs_v1/DL3DV-2/sparse
# CPU 准备；下列 run 和 evaluate 需要 GPU，export 为模型格式桥接。
bash scripts/part2_run.sh -m p4.part2 prepare --prepared data/prepared/DL3DV-2 --output "$NEW_P2" --setting sparse
bash scripts/part2_run.sh -m p4.part2 run --output "$NEW_P2"
bash scripts/part2_run.sh -m p4.part2 export --output "$NEW_P2"
bash scripts/part2_run.sh -m p4.part2 evaluate --prepared data/prepared/DL3DV-2 --output "$NEW_P2" --split test
bash scripts/run_python.sh -m p4.baseline_results --source "$NEW_P2/evaluation/test" --output "$NEW_P2/evaluation/content_disjoint_v1"
```

i3dgs 原生入口不能从任意部分 hierarchy 自动接续。是否使用现有恢复工具必须先核实该实验类型支持完整恢复；不能用重复启动伪装续跑。设置 full 时只改变 `--setting full`，仍保持 train-only 协议。

Part 3 按 `r0 → render → generate → train` 构建，每一步显式记录父模型和输出。下例展示**新一轮** C1 接口；`DATASET` 应指完整稀疏桥接数据，`PARENT` 是同一新实验的完整 R0 checkpoint，不能省略来源校验：

```bash
DATASET=runs/part2/DL3DV-2/sparse/dataset
NEW_P3=runs/my_fusion_v1/DL3DV-2/seed2026
bash scripts/part3_python.sh r0 --dataset "$DATASET" --output "$NEW_P3/R0" --seed 2026 --max-seconds 1200
# 待 R0 完整完成后执行。C1/C2 的 R1 比较须共享同一份生成结果。
PARENT="$NEW_P3/R0/checkpoints/latest.pth"
bash scripts/part3_python.sh render --dataset "$DATASET" --parent "$PARENT" --output "$NEW_P3/shared_R1/rendering" --branch C1 --round 1 --seed 2026
bash scripts/part3_python.sh generate --rendered "$NEW_P3/shared_R1/rendering" --output "$NEW_P3/shared_R1/generation" --branch C1 --round 1 --seed 2026
bash scripts/part3_python.sh train --dataset "$DATASET" --parent "$PARENT" --generated "$NEW_P3/shared_R1/generation" --output "$NEW_P3/C1/R1" --branch C1 --round 1 --seed 2026 --max-seconds 1200
```

这个例子只展示 C1 单轮依赖，不等于已完成 C0/C1/C2 对照。C2 使用同一 R1 生成工件时，要按已验收 shared-R1 的复制/元数据适配规则建立对应 manifest，不能只换 `--branch` 忽略工件绑定。具体命令、哈希和共享关系保存在 `runs/baseline_foundation_20261007/selective_rerun/plan.json`、`fusion/shared_r1_v1/summary.json` 和 `selective_rerun/postrun_v3/summary.json`；这些计划已执行验收，不能原路径重放。第二轮使用各分支 R1 父模型重新生成，预算为 7k + 3k + 3k，不能直接把冻结 legacy 父模型当新实现 checkpoint。

评估 Part 3 使用 `p4.evaluate`，传入桥接 `--dataset`、对应 `--model`、实际 `--iteration 10000` 或 `13000`。随后必须经过正式测试或验证入口：

```bash
# SAVED_EVAL 指该实验已保存的逐帧评估目录；OUT 为全新目录。
bash scripts/run_python.sh -m p4.baseline_results --source "$SAVED_EVAL" --output "$OUT"
# 若是 validation 评估，使用下面入口，不能把 test 结果交给它。
bash scripts/run_python.sh -m p4.validation_results --source "$SAVED_VAL_EVAL" --output "$VAL_OUT"
```

## 如何找模型、日志和正式结果

| 类型 | 路径模式与用途 |
|---|---|
| Part 1 模型 | `runs/part1/<scene>/<method>/gs/`；`training_trace.json` 为采样训练轨迹，`training_status.json` 为实际终点，`training_protocol.json` 为参数/输入绑定。 |
| GS 快照与恢复 | `point_cloud/iteration_<n>/point_cloud.ply` 用于对应迭代渲染；`checkpoints/latest.pth` 保存续跑状态，不能只用 PLY 恢复 Adam/RNG。 |
| 原生 i3dgs | `runs/part2/<scene>/<full或sparse>/`；`native.log`、`native_command.json`、`input_manifest.json`、`native_complete.json`；`model/hierarchy.ply` 与 metadata 为实际模型。 |
| Part 3 当前模型 | R0/C0 在 `runs/part3/<scene>/seed2026/`；修复验收后的 C1/C2 在 `runs/part3_baseline_v1_candidate/<scene>/seed2026/`。旧 C1/C2 仅作历史。 |
| 渲染与指标 | 每个模型的 `evaluation/<split>/.../summary.json`、`per_frame.json`、预测/参考图；原始评估与批准名单汇总分开保留。 |
| 正式发布 | `runs/baseline_practical_closure_20261011/release_v1/result_registry.json` 给出每个结果的来源路径、指标和分组。 |
| 验证与修复 | `runs/baseline_foundation_20261007/` 与相关日期验证目录；严格失败和未验证声明也属于证据。 |
| 作业和环境 | `logs/` 中的 Slurm 日志、预算账本、resolved requirements；具体 job 与路径以实验 receipt 为准。 |
| 本次说明材料 | `runs/project_documentation_20261011/` 保存提取、校验与整理凭据，`docs/REPRODUCTION_RESULTS.zh-CN.md` 为分析入口。 |
| 终态指标补充 | `runs/metrics_supplement_20261012/v1/`：24 个固定模型的两类训练诊断、15 组新增正式验证、逐帧记录、模型哈希和提交凭据；不替换旧测试结果。 |

模型选择按预定训练终点，而不是从测试表挑最高分。训练轨迹末条 loss 不等于全训练集平均误差；种子配置不等于有效重复实验。最终报告分别注明 trace 口径、可用 train/validation/test 指标、实际 seed 数及缺失信息。

补充评估脚本位于 `scripts/metrics_supplement_20261012/`：`make_plan.py`绑定原模型和输入名单，`evaluate_case.py`调用现有渲染器，`batch.py`隔离两套后端并调用正式验证汇总入口，`finalize.py`核验后生成表格。`train_registered`覆盖全部保留训练相机；`train_input_reference`覆盖全部原始输入，稀疏名单保持稀疏，参考位姿只用于独立评估。这两类指标不能混列为同一种训练误差。

这些脚本绑定已完成批次的 `v1` 目录，主要用于核查与追溯，不应原样重复提交或覆盖旧输出。新的补评估先使用新版本目录并冻结新计划。Part 2 原始标量 loss 没有保存在当时的日志中；新的重算或重放不能填作历史训练 loss。完整补充与准确命令见[证据报告](../runs/metrics_supplement_20261012/v1/REPORT.zh-CN.md)。

目录整理只清理已确认可再生的临时产物。保留 `.cache/huggingface` 离线资源、CUDA 扩展、vendor 编译文件、权重、checkpoint、数据与所有原始日志；它们不能仅因位于 cache 或看似重复就删除。核心运行文件和实验路径保持不变，以免破坏相对路径与哈希证据。
