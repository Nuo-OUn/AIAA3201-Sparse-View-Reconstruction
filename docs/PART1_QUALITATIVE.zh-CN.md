# Part 1：同测试视角重建对比

按作业 PDF 第 6 页的定性比较要求，以下展示原始九组 30,000 步模型。每场景按原始帧序选择测试集首帧、中间帧和末帧，三种方法使用同一目标图像、参考视角和评价协议。未根据分数挑选好看的样例，未重新训练或更改模型。

图下为该帧的原始 PSNR / SSIM / LPIPS-Alex，来自量化为 PNG 前的正式评估。图像直接使用已保存渲染；汇总指标仍以完整测试集为准。输入与渲染的 SHA-256、固定选择规则见 [可视化证据](../runs/part1/qualitative_manifest.json)。

## Waymo-405841：室外街道

三种方法均有道路、车辆和建筑边缘错位，远处纹理存在模糊或拉伸。不能仅凭三张图推断全部误差来自动态物体；独立诊断也观察到相机标定与几何误差。

![Waymo 同测试视角对照](../runs/part1/figures/qualitative_Waymo-405841.png)

## DL3DV-2：室外建筑与花坛

COLMAP 的建筑与地面结构相对稳定；VGGT 的边缘重影、VGGT-Ω 的局部拉伸在这些固定样例中可见。方法表现依赖场景，不能把模型规模扩大解释成每场景必然提升。

![DL3DV 同测试视角对照](../runs/part1/figures/qualitative_DL3DV-2.png)

## Re10k-1：室内客厅

COLMAP 出现明显整体倾斜和错位；VGGT 的视场和边界也偏离目标；VGGT-Ω 在这些视图中更接近目标。保留 COLMAP 失败图，与其约 50° 的正式旋转误差及 7.48 dB PSNR 一起分析。此前的单焦距消融没有修复该失败，不能隐藏或换成训练视图。

![Re10k 同测试视角对照](../runs/part1/figures/qualitative_Re10k-1.png)

这些图与 [完整测试指标、收敛曲线](PART1_RESULTS.zh-CN.md)、[完整重建时间](PART1_RUNTIME.zh-CN.md) 和 [实现审计](IMPLEMENTATION_AUDIT.zh-CN.md) 配套使用。Part 1 的核心实验与展示已有证据；报告仍须如实讨论失败和评估协议边界。
