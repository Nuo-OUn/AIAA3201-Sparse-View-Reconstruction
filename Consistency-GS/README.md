# Consistency-GS

**GSFixer 上的跨拍摄模式一致性微调：代码、实际配置与已完成实验结果。**

本目录独立于仓库原有的三维重建流程。Consistency-GS 是本项目的研究实验名称，不是 GSFixer 官方实现或已经证明有效的新基准方法。发布内容截至 2026-10-27；仅整理已有结果，没有启动新训练、视频扩散或重建。

## 方法

同一真实相机序列构造正常、反向和非均匀采样视频。冻结 GSFixer 主干，只更新 LoRA，使模型在不同拍法下对**同一物理相机的内部帧**给出一致预测。

```text
真实照片及相机 → 冻结 7k 3DGS 的缺陷渲染
                       ↓
          正常视频 + 反向 / 非均匀视频
                       ↓
            同一个 GSFixer + LoRA
                       ↓
     scheduler 输出 → 预测干净 latent → 完整时序 VAE
                       ↓
          物理相机 ID 对齐的内部 RGB 帧
                       ↓
      配对去噪损失 + λ × 单侧接收梯度的 RGB L1
```

\[
L=\tfrac12(L_{\mathrm{repair},1}+L_{\mathrm{repair},2})
  +\lambda L_{\mathrm{cons}}.
\]

一致性仅在 `alpha_bar >= 0.25` 启用，逐更新交替停止梯度的一侧。49 帧对应 13 个 latent 时间位置；按完整视频解码后匹配相机，不能按 RGB 帧索引直接平均 latent。两次视频反向传播累积后只执行一次 AdamW 更新。VAE 冻结但接收侧允许梯度通过；精确重算 VJP 用于控制显存。详见 [方法与源码导航](docs/METHOD.md)。

| 模型 | 每次更新的两个视频 | 一致性系数 | 扩规模训练 |
|:--|:--|--:|:--|
| G0 | 不微调 | — | 原版 GSFixer |
| G1 | 正常 + 正常 | 0 | 两个训练 seed，各 960 更新 |
| W0 | 正常 + 增强 | 0 | 两个训练 seed，各 960 更新 |
| W5 | 正常 + 增强 | 5 | 两个训练 seed，各 960 更新 |

**W0 带拍摄增强，不是 G1。** 本轮 W0/W5/G1 没有感知或 LPIPS 训练损失。历史感知监督实验单独收录，不与主实验混用。

## 主要结果

以下均为四场景等权平均。微调模型先平均两个训练 seed；修复图再平均两个生成 seed。PSNR/SSIM 越高越好，LPIPS 越低越好。完整逐图和逐 seed 数据位于 [results/](results/README.md)。

**表 1：修复图准确性，正常拍法。** uint8 RGB 缓存、相同物理相机交集、LPIPS-VGG v0.1。这是图像修复分数，**不是 3DGS 重建分数**。

| 模型 | PSNR ↑ (dB) | SSIM ↑ | LPIPS-VGG ↓ |
|:--|--:|--:|--:|
| G0 | 11.7142 | 0.30806 | 0.59412 |
| G1 | 12.4117 | 0.33517 | 0.57444 |
| W0 | 12.4013 | 0.33524 | **0.57426** |
| W5 | **13.3725** | **0.38100** | 0.58021 |

**表 2：完整三轮生成—3DGS 重建，固定 30k 测试终态。** 原生 float RGB、LPIPS-VGG v0.1；每场景同一完整 7k Gaussian/Adam 起点。G1 的重建被取消，未运行，不填充其分数。

| 模型 | PSNR ↑ (dB) | SSIM ↑ | LPIPS-VGG ↓ |
|:--|--:|--:|--:|
| G0 | 12.0951 | 0.29601 | 0.63119 |
| W0 | 12.1767 | 0.30096 | **0.62961** |
| W5 | **12.2075** | **0.30670** | 0.63392 |

W5 对 W0 的修复图 PSNR 平均提高约 **0.9713 dB**，但完整 30k 重建只提高 **0.0308 dB**，LPIPS-VGG 变差 **0.00431**。八个“场景 × 训练 seed”对照中，仅两组同时改善三个重建指标。现有证据不支持宣称稳定的最终重建优势。

正常拍法的固定相机样例（生成 seed 42，训练 seed A；按既定相机顺序选择，不按分数选图）：

![GT、缺陷输入、G0、G1、W0、W5 对比](figures/restoration_seed_A.png)

[训练 seed B 对照](figures/restoration_seed_B.png)。拼图仅供定性查看，指标来自原始评测记录。

## 目录

```text
Consistency-GS/
  code/          # 实际运行的科学实现及必要的历史工程依赖
  configs/       # 实际 protocol、采样顺序、相机/划分、模型来源与环境版本
  results/       # 分实验逐图 CSV、逐 seed 差值与主要对比表
  figures/       # 少量固定相机样例
  docs/          # 方法、复现、资产来源、评价边界
  provenance/    # 原源码/发布源码哈希、实验完成范围、发布检查
  tools/         # 无 GPU 表格复算、独立工作区导出及发布核验
```

## 使用与复现

无需模型或 GPU 即可复算主表：

```bash
python Consistency-GS/tools/verify_release.py
python Consistency-GS/tools/summarize.py --output /tmp/consistencygs-tables
```

训练、推理与 3DGS 的实际入口和依赖见 [REPRODUCE.md](docs/REPRODUCE.md)，下载来源见 [ASSETS.md](docs/ASSETS.md)。建议 Linux、Python 3.11、CUDA 12.4、A800 80GB；完整软件版本另列于配置文件。

**复现边界：** 本发布包含实际实现、固定计划和定量记录，不包含原始照片、预训练权重、训练得到的 LoRA、7k Gaussian/Adam 状态或中间条件缓存。官方公开资产提供来源链接；项目产生的 checkpoint 目前没有公开下载链接。公开数据可以重新预处理和训练，但仅下载本仓库不足以逐位恢复历史实验。已保存的哈希用于核对来源，不能替代缺失文件。发布整理只做 CPU 检查，没有将新目录重新跑完一次 GPU 全链；不会把静态检查写成重新复现成功。

## 实验范围和限制

- 主实验：12 场景、48 个真实照片配对、每配对 20 次、960 更新；两训练 seed 为 `20261023/20261025`。
- 图像修复：G0/W0/W5 共 120 段，G1 共 48 段；正常/反向/非均匀、生成 seed `42/2026`。
- 完整 30k：kitchen、KITTI360、treehill、Train，各 G0/W0_A/W5_A/W0_B/W5_B，共 20 条；7k/17k/27k 各生成 7 段，共 420 段。
- kitchen/KITTI 已用于项目开发。treehill/Train 不参与该轮 LoRA 训练；不能忽略历史评价使用或密集 SfM 提供的相机信息。KITTI 的估计轨迹误差约 17.34 参考单位/22.60°，限制其结论解释。
- 历史 320 更新的十权重消融、感知监督及早期 30k 结果另表存放，使用 LPIPS-Alex；不与当前 LPIPS-VGG 混表。2000 更新短程 GS 不能称完整 30k。
- 源码目录中的 `teachgs`、`tracegs` 等名称是复用工具的历史命名；主实验没有 TRACE-GS 教师或轨迹蒸馏。

## 上游与许可

基于 [GSFixer](https://github.com/GVCLab/GSFixer)、[CogVideoX](https://github.com/THUDM/CogVideo)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 与 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。模型、数据和第三方组件须遵守各自许可；本目录不重新授权它们。原 GSFixer 参考图范围与伪图 SSIM 两项已使用的修正单独记录，不将本项目 G0 声称为未经适配的官方论文数值。
