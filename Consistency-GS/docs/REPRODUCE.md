# 环境与复现步骤

## 复现层级

1. **结果表复算：可直接运行。** 仅 Python 标准库，使用发布的逐图指标，没有重新计算图像指标。
2. **科学代码与实际配置复核：可直接阅读/CPU 检查。** 包括 losses、相机映射、LoRA、VAE VJP、完整 30k 状态转换与原运行配置。
3. **GPU 重跑：需要外部数据、模型及准备好的实验输入。** 本发布没有公开项目生成的 7k Adam 状态、LoRA 或条件缓存的下载地址。应先完成以下资产准备；不能声称全新 clone 已经具备所有输入。发布整理没有再执行 GPU 重跑。

## 1. 环境

实际环境为 Linux/Python 3.11，PyTorch 2.6.0+cu124、torchvision 0.21.0、diffusers 0.32.1、transformers 4.51.3、lpips 0.1.4、numpy 1.26.4、accelerate 1.0.1、einops 0.8.0、safetensors 0.5.3。主训练/生成在 A800 80GB；主机内存请求 128GB。不能使用主仓库早期 part3 的旧 diffusers 版本替代。

```bash
python3.11 -m venv /data/consistencygs/env
source /data/consistencygs/env/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r Consistency-GS/configs/requirements-gsfixer.txt
```

再按固定版本 GSFixer 的安装说明安装额外依赖及 CUDA 扩展。A800 的编译目标为 `TORCH_CUDA_ARCH_LIST=8.0`；历史 A40 的 sm86 二进制不能直接复用。p4 渲染环境与 GSFixer 生成环境通过独立子进程隔离，避免双方顶层 `utils` 包冲突。公开发布未附二进制。

```bash
git clone --recursive https://github.com/GVCLab/GSFixer.git /data/consistencygs/GSFixer
git -C /data/consistencygs/GSFixer checkout 19e0216934b60cb167a3ddb3c16ba1b95fe68ff4
git -C /data/consistencygs/GSFixer submodule update --init --recursive
# 在独立的 project_v1 副本上应用两个已使用的补丁；不要修改已有 baseline。
git -C /data/consistencygs/GSFixer apply /absolute/repo/Consistency-GS/code/scripts/gsfixer_reproduction_20261012/patches/reference_rgb_range.patch
git -C /data/consistencygs/GSFixer apply /absolute/repo/Consistency-GS/code/scripts/gsfixer_reproduction_20261012/patches/generated_ssim_operands.patch
```

核对 `configs/scale12_30k/planning/native_source.json` 的源码指纹。另需固定版本的 graphdeco 3DGS；不要把更新的上游行为静默带入本实验。

## 2. 独立工作区与资产

原模块按项目根目录定位配置和输入。Git 历史中的 `Camera-GS/` 在当前目录名为 `Consistency-GS/`，其 `camera_gs_*` 模块相应改名为 `consistency_gs_*`。`provenance/source_manifest.json` 同时记录原实验源码和当前导出源码的 SHA-256，方便核对旧作业记录。使用一个**新目录**导出，避免覆盖旧项目：

```bash
python Consistency-GS/tools/export_workspace.py --output /data/consistencygs/reproduction \
  --bindings /data/consistencygs/local_bindings.json
```

`local_bindings.json` 是本地文件，不提交 Git，例如：

```json
{
  "ARTIFACT_ROOT": "/data/consistencygs/historical-artifacts",
  "SERVER_HOME": "/home/your-user",
  "SCRATCH_ROOT": "/scratch/your-user"
}
```

导出只复制源码和配置；返回 `EXPORTED_NOT_ASSET_READY` 是预期行为。它不下载数据、不申请 GPU、不修改旧运行，也不伪造通过收据。

工作区按原布局配置本地资源或软链接：

```text
reproduction/
  scripts/                         # 本发布导出的模块
  p4/                              # baseline 依赖
  vendor/gsfixer_20261012/project_v1/Reconstruction/
  vendor/gaussian-splatting/
  weights/gsfixer_20261012/{GSFixer,CogVideoX-5b-I2V,blip2-opt-2.7b,dinov2-with-registers-large}/
  weights/vggt/model.pt
  .cache/torch/hub/checkpoints/vgg16-397923af.pth
  runs/<experiment>/protocol.json
  runs/<experiment>/planning/      # 固定相机、划分、样本/噪声顺序
  runs/<experiment>/data/<pair>/<mode>/
```

实际运行配置以 `configs/<experiment>/` 为准。`${PROJECT_ROOT}` 等是重定位标记，不是有效的远程地址。归档配置中路径变更后的 JSON hash 不再等于旧记录，旧 source freeze 也不能套在新路径上：必须为**新的复现运行**检查所有来源、重新绑定新配置及 source freeze；原始 SHA256 只作为 provenance 保留。不能为让检查通过而把不同 RGB/相机或 checkpoint 的 hash 改成“正确”。

原实验输入包括：

- `planning/pairs/<pair>.json` 的 49 帧物理相机、K/w2c、GT 路径/hash 和端点。
- 同相机缺陷 `control.pt`：内部帧来自冻结 7k GS，仅首尾用真实照片。
- `condition.pt`：原 GSFixer 参考/文字/控制特征、真实 scheduler 配置、相机 ID。
- 训练模式的 `real_target.pt`：真实 GT 视频完整 VAE posterior mode，非教师生成。
- `complete.json` 对各文件的大小/hash 绑定，以及独立训练/评价划分。

`scale/assets.py`/`path_audit.py`/`build.py` 保存数据资格与规划逻辑，`parent.py` 保存新稀疏 7k 父模型的训练，`data_gpu.py` 保存真实相机渲染及条件/GT 编码。原四场景还复用主仓库已验证 baseline 的配准/父模型；相关完整产物需在本地恢复或按主仓库流程重建。参考源与限制见 [ASSETS.md](ASSETS.md)。

旧工程 `repair_a800_v1/v2` 是本地编译光栅化及 Git 可执行文件的入口，不是可下载的通用环境。新机器应按同源码构建 sm80 扩展、记录本机库 hash，生成自己的 `overlay_manifest.json`/`git_manifest.json` 后使用；不能照搬已删除账号路径或跳过真实 commit 检查。此项迁移没有在本发布整理中重跑 GPU。

## 3. 训练入口

以下是原实验的实际模块入口，**要求上述输入与本地 source freeze 已完成**；在 Linux 正式 GPU allocation 中，从工作区根目录运行。不是自动向原集群提交的命令。

```bash
export PYTHONPATH="$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TEACHGS_SOFT_SECONDS=6600
export TEACHGS_HARD_SECONDS=7080
# W0_A/W5_A/W0_B/W5_B 各独立单卡；原命令内部含真实梯度检查。
python -B -m scripts.consistency_gs_scale_20261025.worker --mode train --group W0_A
python -B -m scripts.consistency_gs_scale_20261025.worker --mode train --group W5_A
```

另两个训练 seed 使用 `W0_B/W5_B`，原 `schedule_20261023.json` 与 `schedule_20261025.json` 已附，不重新随机挑样本。每个模型最终 960 次；two videos/step 不是两次 optimizer.step。W5 保持权重 5、alpha 门控与完整 VAE，不加 LPIPS loss。

G1 实际采用两卡，两个原始正常视频并行、FP32 梯度求和、一次主 AdamW：

```bash
# 每个命令在可见两张 A800 的 allocation 内运行，两 seed 独立。
python -B -m scripts.consistency_gs_g1_followup_20261026.parallel4_v1.worker --group G1_A
python -B -m scripts.consistency_gs_g1_followup_20261026.parallel4_v1.worker --group G1_B
```

G1 执行前检查三步串行/双卡梯度和 Adam，以及新进程完整冷恢复；数值门槛保留在 `parallel4_v1/gate.py`。不要通过修改门禁或减少分辨率“完成”复现。原依赖控制器持有的前置收据是历史流水线约束；新工作区应建立自己的已验证输入依赖，不能虚构原 20 条重建的成功记录。

## 4. 修复生成和评价

使用 `planning/inference.json` 中的 task 名逐个运行；每条固定 49 帧/480×720、50 DDIM 步、CFG 6。全部相应训练终态完成后开始，读取固定 960 adapter：

```bash
python -B -m scripts.consistency_gs_scale_20261025.inference \
  --task S2-kitchen__p0__W5_A__normal__s42
python -B -m scripts.consistency_gs_g1_followup_20261026.inference \
  --task S2-kitchen__p0__G1_A__normal__s42
```

推理入口同时保存完整视频、uint8 RGB 缓存、相机 ID、逐帧真实 GT PSNR/SSIM/LPIPS-VGG。完整正常/反向/非均匀 × 42/2026 配置在 inference 清单，不能仅跑例子就称 48/120 完成。独立 metrics 模块定义范围和 SSIM；summary 仅对共有内部相机聚合。

## 5. 完整 30k

当前 30k 只运行 G0、W0_A/W5_A/W0_B/W5_B；**没有 G1 reconstruction 入口或结果交付**。先核对 `planning/models.json` 固定 adapter、`scenes.json` 完整父状态与 camera splits，不能接旧 9k 或只恢复 PLY 丢失 Adam。

```bash
export CGS_SOFT_SECONDS=13200
export CGS_HARD_SECONDS=14160
# 一条 case 一卡；p4 独立渲染核对和正式八步恢复探针是完整链的一部分。
python -B -m scripts.consistency_gs_scale_reconstruction_20261026.worker_entry \
  --task S2-kitchen__W5_A --probe
# 内部 76 表示探针已持久化，需要新进程恢复同一 task；不是完成。
python -B -m scripts.consistency_gs_scale_reconstruction_20261026.worker_entry \
  --task S2-kitchen__W5_A
```

原完整调度入口在 `control.py::element`，包含独立 p4 camera probe/原生八步回滚和后续恢复；不得只运行上述 worker 而省掉输入门禁。保留该实现供重建本地任务链，**不要运行归档 `--launch/--monitor` 去连接旧任务**。原检查使用实际 GPU 渲染，不由 CPU AST 检查替代。

状态完整包括 Gaussian、两优化器、全局 LR/SH、真实/伪图队列、RNG、已生成片段和阶段指针。安全退出 75 仅表示完整保存可续跑；其他错误需要定位，只恢复失败 case。7k/17k/27k 每轮 7 段，正式终态 30k，不选最佳中间分数。原 I/O 修复只在耐久保存成功后把超时转为安全退出，不放宽数值或文件完整性要求。

## 6. 输出与验收

- 修复：固定终态 adapter、完整 48/120 任务、每视频 47 内部帧及共同相机集合、两训练 seed 分表。
- 重建：20 个 30k `complete.json`、420 个 clip 收据、80 个评估端点、同初始状态与实际模型 hash。
- 训练/推理/重建成本分别按实际 GPU 张数 × 分配秒计；不把多卡墙钟称 GPU-hours。
- 新机器的复现结果另建目录，不替换本发布的历史 CSV。发布表格可用 `tools/summarize.py` 在 CPU 上再次核验。

早期消融的对应训练/推理/评价模块和 protocol 一并保留在 `code/scripts/gsfixer_multimode_*`、`consistency_gs_perceptual_*` 中。它们使用各自的旧数据/320 更新/Alex 评价协议，不能把当前配置直接套入后仍声称复现旧表。
