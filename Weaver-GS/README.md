# Weaver-GS

面向稀疏视图 3D Gaussian Splatting 的多时序采样与质量感知选帧项目。这是当前论文叙事的独立交接包：保留原版冻结评分器、完整正式结果、必要源码与配置，以及五组可复现可视化。

**最终验收快照：2026-11-14。609 条正式 30k 重建均完成并验收。** 所有数值见下方结果入口。

- [完整最终结果表](results/RESULTS.md)：主实验、两套泛化、固定候选池/随机种子对照、评分器诊断和五项消融。
- [五组可视化图册](visualization/Weaver-GS_visualizations.pdf)：5 张主图、11 张补充图的入口，独立 PDF 和真实图像素材同时保留。
- [复现说明](docs/REPRODUCE.md)、[实验协议](docs/PROTOCOL.md)、[交接注意事项](docs/HANDOFF.md)。

## 方法

修复模型在同一条件上学习 Normal、Reverse 和 Nonuniform 时序。推理时三种拍法提供同物理相机的候选帧，冻结 DINOv2 特征和一个小评分头决定选哪张完整原图。不会把不同候选的像素拼接、融合，也不读取测试 GT 参与选择。

Weaver-GS 与随机选帧共用固定 W0 参考轨迹产生的候选池；各重建分支从相同 7k 父状态独立优化到 30k。普通 Normal 对照按自身 GS 状态生成修复。额外的 FixedPool_Normal 对照用于区分候选池与选帧本身的作用。

| 内部实验 ID | 论文用名 | 含义 |
| --- | --- | --- |
| `G1_Normal` | Standard FT + Normal | 匹配训练预算的标准 Normal 微调 |
| `W0_Normal` | DTS FT + Normal | 多时序微调，重建采用 Normal |
| `Random_Frame` | DTS + Random | 固定三拍候选池中的随机完整帧 |
| `QSS_Frame` | Weaver-GS | 原版冻结评分器的逐相机完整帧选择 |
| `GSFixer_Official` | GSFixer (official pretrained) | 官方基础模型，未添加学习到的 LoRA |

## 已完成实验

| 实验 | 完整范围 | 完成量 | 数据 |
| --- | --- | ---: | --- |
| DL3DV 主实验 | 28 场景 × 3/6/9-view × 四方法 | 336/336 | `results/official_active_per_scene.csv` |
| 泛化 | Mip-NeRF 360 的 9 场景、NeRFBusters 的 12 场景 × 三 view × W0/Weaver-GS | 126/126 | 同上，按 dataset 区分 |
| 候选池/种子对照 | 28 场景 × 6-view × FixedPool_Normal、Random seed 44/45 | 84/84 | `results/controls_per_scene.csv` |
| GSFixer 泛化对照 | 21 场景 × 三 view，匹配本项目相机与初始化 | 63/63 | `results/official_gsfixer_ood_per_scene.csv` |
| 选帧与直接修复诊断 | 21 个验证场景；另有四个预先指定的直接修复示例 | 25 项任务 | `visualization/data/` |
| 离线评分器消融 | 去参考、去缺陷、去相机、RGB-only、LPIPS-only | 5/5 | `results/ablations/` |
| 早期开发对照 | 论文仍引用的四场景方法/选择变体比较，旧指标口径 | 已归档 | `results/development/` |

正式 PSNR/SSIM/LPIPS 均采用冻结的 GSFixer 官方 PNG/VGG0.1 协议，按场景等权。官方来源的论文数值与本地匹配重建不混合统计。选帧诊断的 21 个场景曾用于选模，不能称为独立测试集。

主实验 Weaver-GS 相对 DTS + Random 的完整 28 场景平均 PSNR 增益，在 3/6/9-view 分别为 **+0.044982 / +0.083761 / +0.034220 dB**；LPIPS 分别降低 **0.003252 / 0.003017 / 0.002257**。收益较小且并非所有场景为正；逐场景差值及场景 bootstrap 区间完整保留，不只展示获胜样例。

## 目录

```text
Weaver-GS/
  results/             正式逐场景结果、汇总、消融及独立开发对照
  visualization/       五组图、真实输入图像、图注和绘图代码
  models/              原版评分器、G1/W0 Release 权重入口与哈希
  configs/             数据划分、相机、预处理、实验与环境配置
  code/campaign/       主实验科学 worker、评分头和候选对应规则
  code/native_project/ 原生 GS 优化、图像修复与旧实验兼容入口
  code/trajectories/    三拍法采样与生成
  code/diagnostics/    PR-IQA/CrossScore 和直接修复诊断
  code/runtime_adapters/ 硬件绑定与正式指标适配
  dependencies/        第三方源码与版本记录
  provenance/          原始/导出哈希、正式回执、协议修订及交付验证
  tools/               无 GPU 的结果复算、校验与评分器接口
  docs/                方法协议、复现和交接说明
```

## 快速核对

```bash
python -m pip install -r requirements-analysis.txt
python tools/summarize.py
python tools/validate.py
```

绘图和统计不需要集群、登录信息或 GPU。评分器可用 `python tools/scorer.py inspect` 检查，需另装 PyTorch。完整重建需要有权访问的数据、官方大模型、G1/W0 端点以及合适的 Linux/CUDA 环境；G1/W0 已训练权重提供于[同仓库 Release](models/README.md)，无需重训；官方基础模型和数据集按各自条款另行获取。所有来源与内容哈希已记录。具体步骤见 [复现说明](docs/REPRODUCE.md)。

