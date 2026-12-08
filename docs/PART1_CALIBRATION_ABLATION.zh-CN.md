# Part 1：COLMAP 相机模型消融

更新时间：2026-10-07T18:37:25.626876+08:00（北京时间）。

此变体将 COLMAP 自标定由 PINHOLE（分别估计 fx、fy）约束为 SIMPLE_PINHOLE（单一焦距）。输入图像、划分、种子与 30,000 步 3DGS 预算保持一致；原始结果保留。

初始化 3/3；训练 3/3；validation 15/15；最终 test 3/3；证据完整 3/3。

PENDING 表示尚未完成；“—”表示尚无通过校验的测量。Δ = 新变体 − 原始 COLMAP；PSNR/SSIM 越高越好，LPIPS 越低越好。

| 场景 | 版本 | 状态 | PSNR ↑ | SSIM ↑ | LPIPS-Alex ↓ | ATE ↓ | 旋转误差 ° ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| Waymo-405841 | 原始 PINHOLE | COMPLETE | 16.944 | 0.5425 | 0.3369 | 0.55551 | 2.330 |
| Waymo-405841 | SIMPLE_PINHOLE | COMPLETE | 17.106 | 0.5569 | 0.3152 | 0.54117 | 2.226 |
| Waymo-405841 | Δ | 同协议实测 | 0.162 | 0.0144 | -0.0216 | — | — |
| DL3DV-2 | 原始 PINHOLE | COMPLETE | 25.581 | 0.8419 | 0.0416 | 0.00828 | 0.234 |
| DL3DV-2 | SIMPLE_PINHOLE | COMPLETE | 25.754 | 0.8485 | 0.0388 | 0.00619 | 0.211 |
| DL3DV-2 | Δ | 同协议实测 | 0.172 | 0.0066 | -0.0028 | — | — |
| Re10k-1 | 原始 PINHOLE | COMPLETE | 7.481 | 0.1632 | 0.7488 | 0.19649 | 50.062 |
| Re10k-1 | SIMPLE_PINHOLE | COMPLETE | 7.247 | 0.1572 | 0.7805 | 0.22291 | 48.290 |
| Re10k-1 | Δ | 同协议实测 | -0.235 | -0.0060 | 0.0317 | — | — |

## 证据与边界

- 修复配置 SHA-256：`e5599a84c3aeef67c02847fede0cb2c54570f9b9014dc95f49b1aeef76b6d378`。
- 表中最终画质来自 test；收敛数据独立保存在 JSON 的 validation_convergence 字段。
- ATE 使用各场景参考坐标单位，不跨场景平均。单一种子及三个场景不足以推断普遍优越性。
- 调整相机模型是否有效，以实测增减为准；低分不会被隐藏或替换为估算值。
- [完整汇总与逐文件 SHA-256](../runs/part1_simple_pinhole/summary.json)。
- [Waymo-405841 新变体原始 test 指标](../runs/part1_simple_pinhole/Waymo-405841/colmap/gs/evaluation/test/iteration_30000/summary.json)。
- [DL3DV-2 新变体原始 test 指标](../runs/part1_simple_pinhole/DL3DV-2/colmap/gs/evaluation/test/iteration_30000/summary.json)。
- [Re10k-1 新变体原始 test 指标](../runs/part1_simple_pinhole/Re10k-1/colmap/gs/evaluation/test/iteration_30000/summary.json)。
