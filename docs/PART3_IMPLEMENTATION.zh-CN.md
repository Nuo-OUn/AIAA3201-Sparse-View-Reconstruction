# Part 3 可执行准备与限制

状态：代码和 CPU 合约测试已完成，尚未执行新的 GPU 作业，尚无 Part 3 重建或质量结果。`p4/train.py`、`p4/evaluate.py` 和 Part 1 控制器保持不变。CPU 环境/权重准备的实际状态以 `logs/part3_environment_ready.json`、`weights/geoquery/verified.json` 为准；这些文件不代表 GPU 运行验收。

## 已固定的实现

- 生成器采用[官方 GeoQuery](https://github.com/Xiaoc7/GeoQuery/tree/8439c4ffdf87783c9dbc29329c72df77ab13e01d)，commit `8439c4ffdf87783c9dbc29329c72df77ab13e01d`。使用实际 `GeoQuery.sample`，不是 gsplat 示例的训练器；标准 3DGS 后端仍为项目已锁定的 Graphdeco 版本。
- [官方 checkpoint](https://huggingface.co/DIG-UESTC/GeoQuery/tree/78862f07c9711f6b384215073838a90be457365e) 为 `geoquery_window_size3_down1.pkl`，5,227,917,490 字节，SHA-256 `3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1`。按官方运行脚本设置 `neighborhood_size=3`、`low_res_only=True`、timestep 199。
- [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2) 固定 revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`。下载 tokenizer、scheduler、text encoder、UNet、VAE 的配置及完整 safetensors，不下载未使用的单文件 checkpoint 和 fp16 副本。GPU 进程将官方硬编码模型 ID 定向到已校验本地目录并禁止网络下载。
- GeoQuery 官方 `sample` 实际返回 `(PIL.Image, elapsed_seconds)`。官方加载器缺少训练好的 geometry modules 时会随机初始化；本项目先检查 checkpoint，禁止这一回退。缺少有效参考深度、输出形状错误或原样返回输入均显式失败。
- `envs/geoquery` 独立安装 PyTorch 2.6 / torchvision 0.21、diffusers 0.25.1、transformers 4.38、PEFT 0.9、Hub 0.25.1；`cupy-cuda12x` 为官方 softsplat 必需依赖。生成推理不使用可选 xformers。渲染和 3DGS 优化继续使用 `envs/part1`，不修改该环境。

## 数据和坐标边界

R0 只读取 `runs/part2/<scene>/sparse/dataset`。入口要求 manifest 明确为 `part=part2, setting=sparse, method=i3dgs, pose_source=i3dgs_estimated, geometry_source=i3dgs_hierarchy_leaf_centers, reference_poses_used=false`，并校验稀疏输入 RGB 哈希、几何、Part 2 协议哈希以及无多余图像。完整序列桥接结果、COLMAP/GT 初始化或含测试 RGB 的目录会被拒绝。

R0 为独立新建的标准 3DGS，不能当成 Part 2 的 i3dgs 模型。其初始相机和点云只来自上述桥接。所有分支共享 R0 参数、Adam 状态、densification 状态和随机状态。真实相机在 Part 3 中固定；查询平移在相邻估计训练相机中心间线性插值，旋转采用最短弧 SLERP。第二轮查询使用不同的插值比例，不读取测试或参考相机。

所有 GS 存储 K 使用首像素中心 0.5 的 COLMAP 约定。GeoQuery 使用整数中心：适配器先将真实参考 RGB 在同一相机姿态下重采样到查询 K，渲染对应参考深度，并把 GeoQuery 的 cx/cy 减 0.5。参考视场外像素的深度和支持度置零。图像尺寸先对齐到 8 的倍数，同时缩放 K，避免 `sample` 内部隐式缩放造成半像素错误。

原版 rasterizer 的 `depth` 是累积逆深度，不直接当作公制深度。项目使用相同的 splatting 权重，另渲染全 1 和归一化相机 z 颜色，获得 alpha 和 alpha 归一化的期望相机 z；深度与估计相机同尺度。期望深度和 alpha 是当前几何的诊断代理，不能称为测量真值或几何完整率。

## 两轮与对照

正式默认 R0 7,000 步，每轮 3,000 步，每轮最多 8 个查询，三个种子为 2026/2027/2028。相邻真实相机不足时按预先声明规则减少查询数并记录实际数量，不重复同一视角充数。

为控制首次完整执行的成本，默认 C0/C1/C2 覆盖全部选定场景；C3/C5 仅在预先指定的 Waymo-405841、Re10k-1 运行。三个课程场景保留三个种子，额外 `room`、`garden` 默认只使用 `extra_scene_seeds=[2026]`。所有组合的实现仍可通过 `p4.part3.build_stages(..., full_grid=True)` 准备；显式传入 `seeds` 可覆盖默认种子选择，不会启动计算。包括两个额外场景时，默认生成 338 个正式 stage，完整矩阵为 570 个；诊断配置始终为 14 个 stage。

| 分支 | 生成来源 | 监督 |
|---|---|---|
| C0 | 无 | 同样每轮 3,000 次优化，仅真实稀疏图 |
| C1 | R0→生成→R1→重新渲染生成→R2 | 生成图等权 |
| C2 | 同上，真实闭环主线 | 可见性、相对深度一致性和真实 RGB 重投影一致性权重 |
| C3 | 两批不同查询都基于 R0，训练仍先 R1 再 R2 | 与 C2 相同置信度规则，作为开环对照 |
| C5 | 每轮当前模型未经恢复的渲染 | 相同查询和更新预算，无 GeoQuery 调用 |

每一步都包含真实图的原版 L1+SSIM 损失，每四步额外加入一个伪图项，lambda=0.3。像素损失按有效置信度质量归一化；SSIM 仅在整个 11×11 窗口均可信时参与，避免被拒绝像素通过窗口产生梯度。全零权重帧安全跳过；整轮全被拒绝时训练自然变为真实图继续优化，并在结果中标记 `all_generated_rejected`。不承诺产生增益。

旧伪图采用每轮替换策略；第二轮只有新一轮伪图。所有分支均执行相同步数，一步恰有一次 optimizer update，包含阶段末一步。Part 3 快照保存于优化器更新后。此边界和 Part 1 原版末步快照边界不同，因此不把 Part 3 R0 与 Part 1 快照逐步等同。

C4 主动视角选择是明确保留的可选研究扩展，目前不产生可执行 stage；planner 遇到 C4 会报错。额外场景配置支持已准备的 `room`、`garden`，`truck` 单列为可选未准备场景。

## 入口、恢复与执行边界

CPU 准备：

```bash
bash scripts/part3_setup_cpu.sh --environment-only
envs/part1/bin/python scripts/fetch_later_assets.py --groups part3 --download
envs/part1/bin/python scripts/fetch_later_assets.py --groups part3 --check
```

下载只在 CPU 运行。若 HPC 无法直接访问官方 Hub，可在本机按相同锁文件下载后同步到指定权重目录，再在 HPC 执行离线 `--check`。不改用门控模型，不代替用户接受外部条款。

`p4.part3.build_stages(...)` 构建按上述默认范围限定的可审阅 DAG，不提交作业；`full_grid=True` 提供所有配置组合。独立阶段入口为：

```bash
bash scripts/part3_python.sh r0 --dataset runs/part2/Re10k-1/sparse/dataset --output runs/part3/Re10k-1/seed2026/R0
bash scripts/part3_python.sh render --dataset <sparse_dataset> --parent <R0_or_R1_checkpoint> --branch C2 --round 1 --output <render_dir>
bash scripts/part3_python.sh generate --rendered <render_dir> --branch C2 --round 1 --output <generation_dir>
bash scripts/part3_python.sh train --dataset <sparse_dataset> --parent <R0_or_R1_checkpoint> --generated <generation_dir> --branch C2 --round 1 --output <round_dir>
```

命令中的占位符仅用于说明接口；正式 DAG 内每条命令均为具体路径。第二轮父模型与生成 manifest 哈希必须对应刚完成的 R1；C3 的例外须同时指定并校验共享 R0 `--origin`。每张生成图保存相机、输入和输出哈希、随机种子、生成耗时及父 checkpoint SHA-256。改变已有目录的输入会被拒绝。

训练支持完整原子 checkpoint、Adam 状态、密度统计、真实/伪图采样队列、Python/NumPy/Torch/CUDA RNG 和协议哈希。所有继续训练自动读取本阶段 `checkpoints/latest.pth`，不重新随机开始。信号只请求在优化步骤后安全暂停；失败保留最后一个完整 checkpoint。渲染和生成在每张图完成后提交 receipt，重复执行跳过已验证条目。CUDA kernel 不保证位级确定性。

各阶段 `execution/*.json` 保留每次调用的开始、结束、实际进程秒数、Slurm job ID 和失败原因，用于汇总包含反复加载/验证开销的总成本。单张图记录 diffusion 推理秒数。若进程被硬杀，开始记录保留为未完成，必须结合调度器 elapsed 补报，不能把缺失结束时间视为零成本。

正式作业配置 `formal=true`、普通 A40、最长 1 小时/过程 3300 秒，最多三次有界继续尝试；不自动重试 FAILED/OOM。`configs/part3_smoke.json` 明确为诊断：R0=40 步、两轮各 30 步、每轮一张生成图，debug 最长 15 分钟，结果不进入基准。正式 R0 被 smoke 的完整第二轮验证指标 receipt 阻挡；实际队列规则仍由提交器读取 HPC 父策略和 live quota 核验。新 Part 2/3 GPU 计算尚未授权执行，准备 DAG 不改变这一点。

评估独立调用 `p4.evaluate`，读取原始稀疏估计相机用于一次全局 Sim(3) 对齐，所有分支共用真实测试划分。参考位姿仅在此评估进程打开。每个 R0/R1/R2 有原版格式 PLY、完整 K 和协议快照，可用现有评估器。

## 当前验证覆盖与仍需实际验证

CPU 单元测试覆盖稀疏/完整/测试隔离、SO(3) 插值、K 半像素一致性、无几何支撑时的零置信度、零权重归一化、拒绝像素无梯度、不可变来源、R2 必须读取 R1、C3 例外和提交图边界。命令：`python -m unittest discover -s tests -p test_part3.py -v`。

GPU smoke、官方 checkpoint 实际反序列化、softsplat JIT、显存峰值、恢复后的完整两轮训练以及独立指标仍需后续授权运行后确认。代码与 CPU 测试通过不等于这些环节已完成。尤其官方 GeoQuery 的几何深度需求与稀疏重建支持不足可能导致明确失败或全帧拒绝，须保留并报告结果。
