# 指标与表格索引

所有 CSV 数值取自已经完成的实验；空值表示不适用或未记录，不补零。

| 目录 | 实验 | 模型终态 | 评价口径 |
|:--|:--|:--|:--|
| `main/` | 主 README 的逐场景、逐训练 seed、宏平均表 | 960 / 30k | 当前 VGG；用 `tools/summarize.py` 从下列逐图记录复算 |
| `scale12/` | G0、W0/W5 双训练 seed，120 段修复 | 960 | uint8 RGB、LPIPS-VGG |
| `g1_repair/` | G1 双训练 seed，48 段修复 | 960 | 同上；**没有 G1 3DGS 分数** |
| `scale12_30k/` | 四场景、五分支、20 条完整三轮重建 | 固定 30k | float RGB、原生 SSIM、LPIPS-VGG；另保留 7k/17k/27k |
| `weights_0_to_1/` | 权重 0/0.1/0.5/1 | 320 / 2000 GS 更新 | 历史 LPIPS-Alex |
| `weights_2_5/` | 权重 2/5 | 320 / 2000 GS 更新 | 历史 LPIPS-Alex |
| `weights_10_to_50/` | 权重 10/15/20/50，十权重汇总 | 320 / 2000 GS 更新 | 历史 LPIPS-Alex |
| `perceptual/` | P0/P1 × 两训练 seed | 320，仅修复 | VGG feature 训练损失；**评价为 LPIPS-Alex** |
| `early_30k/` | G0/W0/W1 × kitchen/KITTI/room | 旧 320 LoRA，固定 30k | 历史 LPIPS-Alex；不是当前 960 W5 |

早期修复的准确性使用当时保存的 float RGB 指标；缓存型跨拍法敏感性使用 uint8。保留原列名与作用域，不能用同一个 `LPIPS` 标签把这些数值合并。`all_ten_summary.csv` 的 `scope` 分清修复与 2000 更新重建，`*_std` 是两个生成 seed 的波动，不是多个训练 seed 的统计置信区间。

主表修复评价先取 normal/reverse/nonuniform 共同内部相机集合：kitchen/KITTI 各 21，treehill/Train 各 35。按视频内相机、生成 seed、训练 seed、场景逐层等权平均；三种拍法各自保留，主表只使用 normal。G0 无训练 seed，不伪造两次训练。

完整重建采用每场景固定 test 相机，先平均场景内相机，再平均两个训练 seed，最后四场景等权平均。不是把所有相机堆一起使 Train 权重更大。test RGB 只用于评分。`per_frame.csv` 包含实际 GT hash，可检查对应关系；重定位后的渲染路径是来源标识，文件本身未打包。

评价没有曝光拟合、按分数挑相机、裁剪以提高分数或最优 checkpoint 选择。修复图按 480×720；重建沿用各场景实际相机分辨率，对应表在 `configs/scale12_30k/planning/scenes.json`。SSIM 使用冻结 GSFixer 原生实现；LPIPS 输入 `[0,1]` RGB 恰好转换一次为 `[-1,1]`。

G1 目录中的 `image_reconstruction_normal.csv` 是历史交付生成的跨 G0/G1/W0/W5 修复汇总，不是新 3D 任务。当前主表以 `main/` 由逐相机记录重算的版本为准。
