# Baseline 正式项目评估表（内容隔离 v1）

Re10k 使用已批准9张不与训练/验证重复的测试图；DL3DV39张、Waymo25张。保留相同指标与预测，未重新训练。此表修复测试图片内容重叠，不代表全部官方复现已验收。

| 场景 | 来源 | 覆盖 | PSNR | SSIM | LPIPS-Alex |
|---|---|---|---:|---:|---:|
| Waymo-405841 | runs/part1/Waymo-405841/colmap/gs/evaluation/test/iteration_30000 | 25/25 | 16.94445 | 0.54246 | 0.33689 |
| Waymo-405841 | runs/part1/Waymo-405841/vggt/gs/evaluation/test/iteration_30000 | 25/25 | 17.43417 | 0.56353 | 0.35873 |
| Waymo-405841 | runs/part1/Waymo-405841/vggt_omega/gs/evaluation/test/iteration_30000 | 25/25 | 16.87820 | 0.55835 | 0.36246 |
| Waymo-405841 | runs/part2/Waymo-405841/full/evaluation/test | 25/25 | 16.19698 | 0.55849 | 0.51302 |
| Waymo-405841 | runs/part2/Waymo-405841/sparse/evaluation/test | 25/25 | 15.66930 | 0.55087 | 0.60852 |
| Waymo-405841 | runs/part3/Waymo-405841/seed2026/R0/evaluation/test/iteration_7000 | 25/25 | 15.52365 | 0.48656 | 0.47029 |
| Waymo-405841 | runs/part3/Waymo-405841/seed2026/C0/R1/evaluation/test/iteration_10000 | 25/25 | 15.56829 | 0.48474 | 0.47111 |
| Waymo-405841 | runs/part3/Waymo-405841/seed2026/C0/R2/evaluation/test/iteration_13000 | 25/25 | 15.52875 | 0.48202 | 0.47343 |
| Waymo-405841 | runs/part3_baseline_v1_candidate/Waymo-405841/seed2026/C1/R1/evaluation/test/iteration_10000 | 25/25 | 15.62689 | 0.49094 | 0.46692 |
| Waymo-405841 | runs/part3_baseline_v1_candidate/Waymo-405841/seed2026/C1/R2/evaluation/test/iteration_13000 | 25/25 | 15.59907 | 0.48951 | 0.46653 |
| Waymo-405841 | runs/part3_baseline_v1_candidate/Waymo-405841/seed2026/C2/R1/evaluation/test/iteration_10000 | 25/25 | 15.53921 | 0.48517 | 0.46991 |
| Waymo-405841 | runs/part3_baseline_v1_candidate/Waymo-405841/seed2026/C2/R2/evaluation/test/iteration_13000 | 25/25 | 15.52992 | 0.48406 | 0.47110 |
| DL3DV-2 | runs/part1/DL3DV-2/colmap/gs/evaluation/test/iteration_30000 | 39/39 | 25.58138 | 0.84189 | 0.04158 |
| DL3DV-2 | runs/part1/DL3DV-2/vggt/gs/evaluation/test/iteration_30000 | 39/39 | 19.01328 | 0.50702 | 0.11025 |
| DL3DV-2 | runs/part1/DL3DV-2/vggt_omega/gs/evaluation/test/iteration_30000 | 39/39 | 21.69153 | 0.68697 | 0.12584 |
| DL3DV-2 | runs/part2/DL3DV-2/full/evaluation/test | 39/39 | 22.85151 | 0.76333 | 0.21316 |
| DL3DV-2 | runs/part2/DL3DV-2/sparse/evaluation/test | 39/39 | 22.26043 | 0.74013 | 0.29683 |
| DL3DV-2 | runs/part3/DL3DV-2/seed2026/R0/evaluation/test/iteration_7000 | 39/39 | 18.59402 | 0.65088 | 0.19367 |
| DL3DV-2 | runs/part3/DL3DV-2/seed2026/C0/R1/evaluation/test/iteration_10000 | 39/39 | 18.60887 | 0.64897 | 0.19308 |
| DL3DV-2 | runs/part3/DL3DV-2/seed2026/C0/R2/evaluation/test/iteration_13000 | 39/39 | 18.58237 | 0.64650 | 0.19438 |
| DL3DV-2 | runs/part3_baseline_v1_candidate/DL3DV-2/seed2026/C1/R1/evaluation/test/iteration_10000 | 39/39 | 18.73982 | 0.65164 | 0.19173 |
| DL3DV-2 | runs/part3_baseline_v1_candidate/DL3DV-2/seed2026/C1/R2/evaluation/test/iteration_13000 | 39/39 | 18.74228 | 0.65076 | 0.19072 |
| DL3DV-2 | runs/part3_baseline_v1_candidate/DL3DV-2/seed2026/C2/R1/evaluation/test/iteration_10000 | 39/39 | 18.59396 | 0.64939 | 0.19424 |
| DL3DV-2 | runs/part3_baseline_v1_candidate/DL3DV-2/seed2026/C2/R2/evaluation/test/iteration_13000 | 39/39 | 18.59760 | 0.64833 | 0.19471 |
| Re10k-1 | runs/part1/Re10k-1/colmap/gs/evaluation/test/iteration_30000 | 9/35 | 7.63219 | 0.16798 | 0.73635 |
| Re10k-1 | runs/part1/Re10k-1/vggt/gs/evaluation/test/iteration_30000 | 9/35 | 11.13345 | 0.30601 | 0.38558 |
| Re10k-1 | runs/part1/Re10k-1/vggt_omega/gs/evaluation/test/iteration_30000 | 9/35 | 18.85420 | 0.67769 | 0.05257 |
| Re10k-1 | runs/part2/Re10k-1/full/evaluation/test | 9/35 | 14.07636 | 0.54287 | 0.35535 |
| Re10k-1 | runs/part2/Re10k-1/sparse/evaluation/test | 9/35 | 11.64972 | 0.41295 | 0.41401 |
| Re10k-1 | runs/part3/Re10k-1/seed2026/R0/evaluation/test/iteration_7000 | 9/35 | 14.49288 | 0.48689 | 0.17410 |
| Re10k-1 | runs/part3/Re10k-1/seed2026/C0/R1/evaluation/test/iteration_10000 | 9/35 | 14.50987 | 0.48558 | 0.17178 |
| Re10k-1 | runs/part3/Re10k-1/seed2026/C0/R2/evaluation/test/iteration_13000 | 9/35 | 14.46697 | 0.48140 | 0.18047 |
| Re10k-1 | runs/part3_baseline_v1_candidate/Re10k-1/seed2026/C1/R1/evaluation/test/iteration_10000 | 9/35 | 14.58564 | 0.48982 | 0.16777 |
| Re10k-1 | runs/part3_baseline_v1_candidate/Re10k-1/seed2026/C1/R2/evaluation/test/iteration_13000 | 9/35 | 14.78551 | 0.49154 | 0.16093 |
| Re10k-1 | runs/part3_baseline_v1_candidate/Re10k-1/seed2026/C2/R1/evaluation/test/iteration_10000 | 9/35 | 14.52544 | 0.48714 | 0.17490 |
| Re10k-1 | runs/part3_baseline_v1_candidate/Re10k-1/seed2026/C2/R2/evaluation/test/iteration_13000 | 9/35 | 14.59971 | 0.48716 | 0.17294 |
