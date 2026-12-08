# 冻结项目结果（按比较问题分组）

所有行均来自已通过`p4.baseline_results`的保存结果。PSNR/SSIM/LPIPS-Alex为float RGB指标；按图像算术平均。下列组不组成跨协议总排名，官方benchmark数字另见验收报告。

## Part1_initializer_30000/Waymo-405841

Whole initialization pipeline, not pose-only ablation

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| colmap+3DGS | 25 | 16.944452 | 0.542457 | 0.336886 |
| vggt+3DGS | 25 | 17.434165 | 0.563533 | 0.358727 |
| vggt_omega+3DGS | 25 | 16.878204 | 0.558347 | 0.362461 |

## Part2_online_density/Waymo-405841

Default online endpoint; full/sparse input-density comparison

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| i3dgs-online-full | 25 | 16.196981 | 0.558490 | 0.513023 |
| i3dgs-online-sparse | 25 | 15.669299 | 0.550872 | 0.608519 |

默认即时终态；输入数量不等于最终关键帧数。Re10k两个模型各仅30次GS更新，不作为充分收敛质量基线。

## Part3_paired_closure/Waymo-405841

R0 shared; compare C0/C1/C2 at the same iteration; R0 is an earlier anchor

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| R0@7000 | 25 | 15.523651 | 0.486558 | 0.470293 |
| C0@10000 | 25 | 15.568290 | 0.484745 | 0.471112 |
| C0@13000 | 25 | 15.528748 | 0.482019 | 0.473426 |
| C1@10000 | 25 | 15.626889 | 0.490940 | 0.466922 |
| C1@13000 | 25 | 15.599075 | 0.489514 | 0.466529 |
| C2@10000 | 25 | 15.539207 | 0.485174 | 0.469912 |
| C2@13000 | 25 | 15.529919 | 0.484064 | 0.471100 |

## Part1_initializer_30000/DL3DV-2

Whole initialization pipeline, not pose-only ablation

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| colmap+3DGS | 39 | 25.581383 | 0.841885 | 0.041585 |
| vggt+3DGS | 39 | 19.013278 | 0.507020 | 0.110247 |
| vggt_omega+3DGS | 39 | 21.691525 | 0.686972 | 0.125838 |

## Part2_online_density/DL3DV-2

Default online endpoint; full/sparse input-density comparison

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| i3dgs-online-full | 39 | 22.851507 | 0.763328 | 0.213163 |
| i3dgs-online-sparse | 39 | 22.260429 | 0.740128 | 0.296834 |

默认即时终态；输入数量不等于最终关键帧数。Re10k两个模型各仅30次GS更新，不作为充分收敛质量基线。

## Part3_paired_closure/DL3DV-2

R0 shared; compare C0/C1/C2 at the same iteration; R0 is an earlier anchor

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| R0@7000 | 39 | 18.594023 | 0.650879 | 0.193671 |
| C0@10000 | 39 | 18.608874 | 0.648971 | 0.193082 |
| C0@13000 | 39 | 18.582373 | 0.646502 | 0.194378 |
| C1@10000 | 39 | 18.739819 | 0.651641 | 0.191726 |
| C1@13000 | 39 | 18.742280 | 0.650760 | 0.190725 |
| C2@10000 | 39 | 18.593962 | 0.649392 | 0.194242 |
| C2@13000 | 39 | 18.597602 | 0.648326 | 0.194714 |

## Part1_initializer_30000/Re10k-1

Whole initialization pipeline, not pose-only ablation

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| colmap+3DGS | 9 | 7.632187 | 0.167978 | 0.736348 |
| vggt+3DGS | 9 | 11.133447 | 0.306010 | 0.385579 |
| vggt_omega+3DGS | 9 | 18.854197 | 0.677693 | 0.052575 |

## Part2_online_density/Re10k-1

Default online endpoint; full/sparse input-density comparison

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| i3dgs-online-full | 9 | 14.076356 | 0.542871 | 0.355350 |
| i3dgs-online-sparse | 9 | 11.649718 | 0.412955 | 0.414013 |

默认即时终态；输入数量不等于最终关键帧数。Re10k两个模型各仅30次GS更新，不作为充分收敛质量基线。

## Part3_paired_closure/Re10k-1

R0 shared; compare C0/C1/C2 at the same iteration; R0 is an earlier anchor

| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| R0@7000 | 9 | 14.492881 | 0.486893 | 0.174097 |
| C0@10000 | 9 | 14.509865 | 0.485577 | 0.171779 |
| C0@13000 | 9 | 14.466972 | 0.481404 | 0.180473 |
| C1@10000 | 9 | 14.585643 | 0.489815 | 0.167767 |
| C1@13000 | 9 | 14.785514 | 0.491536 | 0.160934 |
| C2@10000 | 9 | 14.525441 | 0.487140 | 0.174903 |
| C2@13000 | 9 | 14.599715 | 0.487160 | 0.172942 |
