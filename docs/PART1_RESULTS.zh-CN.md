# Part 1 实测结果

更新时间：2026-10-07T00:04:57.572292+08:00（Asia/Shanghai）。

配置矩阵共 **9** 组；初始化完成 **9** 组，训练完成 **9** 组，最终测试评估通过 **9** 组，协议锁定且全部证据齐全 **9** 组。

“—”表示没有可核验的测量值。训练时间是记录的累计优化时间；初始化耗时是实际 wall time。ATE 单位随场景参考轨迹变化，不能直接将不同场景的 ATE 平均。

| 场景 | 方法 | 状态 | 初始化 / s | 注册数 / 输入数 | ATE RMSE | 旋转误差 / ° | 最终 PSNR / dB | SSIM | LPIPS-Alex | 训练 / s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Waymo-405841 | COLMAP | 完成 | 409.24 | 149/149 | 0.55551 | 2.330 | 16.944 | 0.5425 | 0.3369 | 709.89 |
| Waymo-405841 | VGGT | 完成 | 70.12 | 149/149 | 0.71640 | 1.375 | 17.434 | 0.5635 | 0.3587 | 746.87 |
| Waymo-405841 | VGGT-Ω | 完成 | 48.96 | 149/149 | 0.61040 | 2.352 | 16.878 | 0.5583 | 0.3625 | 788.89 |
| DL3DV-2 | COLMAP | 完成 | 259.00 | 229/229 | 0.00828 | 0.234 | 25.581 | 0.8419 | 0.0416 | 409.36 |
| DL3DV-2 | VGGT | 完成 | 154.48 | 229/229 | 0.03224 | 0.531 | 19.013 | 0.5070 | 0.1102 | 589.76 |
| DL3DV-2 | VGGT-Ω | 完成 | 63.45 | 229/229 | 0.01455 | 0.291 | 21.692 | 0.6870 | 0.1258 | 550.62 |
| Re10k-1 | COLMAP | 完成 | 672.87 | 209/209 | 0.19649 | 50.062 | 7.481 | 0.1632 | 0.7488 | 491.55 |
| Re10k-1 | VGGT | 完成 | 131.51 | 209/209 | 0.04354 | 3.883 | 11.296 | 0.3138 | 0.3912 | 650.51 |
| Re10k-1 | VGGT-Ω | 完成 | 58.48 | 209/209 | 0.00982 | 0.892 | 18.845 | 0.6829 | 0.0563 | 558.19 |

## 协议与可复现信息

- 配置协议：`p1_dense_rgb_mod8_v1`；状态：`locked`。
- 配置 SHA-256：`b23ff7d6958f9f8935076ae88e755212864aa401aabecc5e29a8018a3e81613c`。
- 随机种子：`2026`；目标：`30000` iterations；预处理长边：`512`。
- 每个模型用注册成功的训练相机拟合一次 Sim3，再在共同的独立测试参考视角渲染；没有逐测试帧对齐。
- 收敛点来自 validation；主表最终质量来自 test。诊断 smoke 指标不进入本表。
- 注册失败帧保留在分母中。Re10k 参考方向必须有成功且绑定原始文件哈希的独立验证。
- 本页覆盖当前配置的单随机种子矩阵；尚未运行的重复实验和消融不计为完成。

| 上游实现 | 固定提交 |
|---|---|
| gaussian-splatting | `54c035f7834b564019656c3e3fcc3646292f727d` |
| vggt | `a288dd0f14786c93483e45524328726ab7b1b4ce` |
| vggt-omega | `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6` |

## 收敛与运行证据

已通过校验的正式 validation 测点：**45**。图仅连接真实测点，不插入预测或补齐缺失迭代。

![convergence_DL3DV-2](../runs/part1/figures/convergence_DL3DV-2.png)

![convergence_Re10k-1](../runs/part1/figures/convergence_Re10k-1.png)

![convergence_Waymo-405841](../runs/part1/figures/convergence_Waymo-405841.png)

- **Waymo-405841 / COLMAP**：完成；[最终评估](../runs/part1/Waymo-405841/colmap/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **Waymo-405841 / VGGT**：完成；[最终评估](../runs/part1/Waymo-405841/vggt/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **Waymo-405841 / VGGT-Ω**：完成；[最终评估](../runs/part1/Waymo-405841/vggt_omega/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **DL3DV-2 / COLMAP**：完成；[最终评估](../runs/part1/DL3DV-2/colmap/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **DL3DV-2 / VGGT**：完成；[最终评估](../runs/part1/DL3DV-2/vggt/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **DL3DV-2 / VGGT-Ω**：完成；[最终评估](../runs/part1/DL3DV-2/vggt_omega/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **Re10k-1 / COLMAP**：完成；[最终评估](../runs/part1/Re10k-1/colmap/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **Re10k-1 / VGGT**：完成；[最终评估](../runs/part1/Re10k-1/vggt/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。
- **Re10k-1 / VGGT-Ω**：完成；[最终评估](../runs/part1/Re10k-1/vggt_omega/gs/evaluation/test/iteration_30000/summary.json)；训练进度 30000/30000。

项目账本已结算费用 **¥1.43**，未结算预留 **¥0.00**。该口径包含项目环境准备、诊断和控制器等已登记作业，不等于 Part 1 GPU 训练单项费用。

[完整机器可读汇总与证据哈希](../runs/part1/summary.json)。
