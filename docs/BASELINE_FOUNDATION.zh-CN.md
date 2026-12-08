# Baseline 固定入口与使用范围

**当前实际使用的baseline已完成适用范围内的实用验收，可以作为后续创新的固定基础。** 版本为 `baseline-practical-v1-20261011`。当前没有待修复的已证实实现错误，也没有必须追加的GPU验证或重训项。

按用户2026-10-11的要求，验收关注实现、数据、指标可靠及已解释的性能差异，不要求逐位一致或原论文数值等价。原严格测试的FAIL、UNVERIFIED以及低分全部保留，没有事后改阈值。

- [完整验收报告](../runs/baseline_practical_closure_20261011/release_v1/REPORT.zh-CN.md)
- [四维机器验收表与源码冻结](../runs/baseline_practical_closure_20261011/release_v1/acceptance_table.json)
- [36组正式结果，按9个比较组分表](../runs/baseline_practical_closure_20261011/release_v1/RESULTS.zh-CN.md)
- [结果索引与逐项来源](../runs/baseline_practical_closure_20261011/release_v1/result_registry.json)
- [2026-10-12 终态训练与验证补充](../runs/metrics_supplement_20261012/v1/REPORT.zh-CN.md)：24 个模型的训练视角指标、15 组新增正式验证已完成；原模型、选择规则、测试表与冻结源码不变。训练指标分别报告已注册相机与完整原始输入的参考相机诊断。Part 2 原始标量 loss 未保存，仍为 N/A。

| Baseline | 当前用途 | 必须保留的说明 |
|---|---|---|
| COLMAP+3DGS | Part1整体初始化流程比较 | Re10k低分保留；原生注册、导出、坐标与对齐已核对，不能把低分直接判成实现错误。 |
| VGGT+3DGS | 同上 | 官方41类quick验证完成；crop、置信度和点数上限是已声明的项目设置。 |
| VGGT-Ω+3DGS | 同上 | 使用官方416 Reproduction权重；Sintel修复后max_size512与416文档差异已说明。 |
| i3dgs-online | 默认即时流程的full/sparse输入密度比较 | Re10k各仅30次Gaussian更新；不能声称充分收敛，不能与30k离线模型混排为等训练量质量比较。 |
| GeoQuery项目适配版 | 两轮生成回灌及后续融合创新 | train-only参考与GS深度属于项目适配，不冒充完整原论文流程。 |
| C0/C1/C2 | 同场景、同轮次的配对对照 | 使用修复后的C1/C2；共享R0/R1生成，真实与pseudo抽样分离。C2优于C1不是验收条件。 |

HI-SLAM2/S3PO-GS未运行，记为N/A；作业Part2选择Option A（i3dgs）即可，不需要为了清单部署Option B。

## 固定数据与结果

| 场景 | 测试图数 | 验证图数 | 说明 |
|---|---:|---:|---|
| Re10k-1 | 9 | 11 | 已分别批准剔除与训练RGB相同的测试/验证图；旧35帧指标仅作历史。 |
| DL3DV-2 | 39 | 38 | 原成员不变。 |
| Waymo-405841 | 25 | 25 | 原成员不变。 |

协议：[测试](../configs/evaluation_protocols/content_disjoint_v1.json)、[验证](../configs/evaluation_protocols/content_disjoint_validation_v1.json)。内容相异不等于视频帧统计独立；这些场景已在开发中查看过，不能称为新盲测。

36组结果与[原批准表](../runs/baseline_v1_evaluation_20261008/index.json)逐帧、均值完全一致。本次只分组与冻结，未改模型、指标、相机、划分或训练协议。Part1/2/3不能合并成不披露输入与训练量差异的总排名。

Part3入口：R0/C0保留在 `runs/part3/<scene>/seed2026/`；已验收C1/C2位于 `runs/part3_baseline_v1_candidate/<scene>/seed2026/`。旧目录中的C1/C2有抽样混杂，只作历史记录。额外100epoch的i3dgs诊断没有替换默认即时结果。

## 创新实验的评估入口

先保存预测与逐帧指标，再通过统一入口；输出必须是不存在的新目录：

```bash
# 正式测试：固定Re10k9 / DL3DV39 / Waymo25
bash scripts/run_python.sh -m p4.baseline_results \
  --source runs/NEW_EXPERIMENT/evaluation/test/iteration_13000 \
  --output runs/NEW_EXPERIMENT/evaluation/content_disjoint_v1/iteration_13000

# 调参验证：固定Re10k11 / DL3DV38 / Waymo25
bash scripts/run_python.sh -m p4.validation_results \
  --source runs/NEW_EXPERIMENT/evaluation/validation/iteration_13000 \
  --output runs/NEW_EXPERIMENT/evaluation/content_disjoint_validation_v1/iteration_13000
```

入口核对帧名、数据manifest、批准凭据、图像哈希和逐帧算术平均，拒绝测试/验证混用。项目表是float RGB的PSNR/SSIM/LPIPS-Alex；官方PNG、LPIPS-VGG与raw01诊断另列。旧35帧汇总不能绕过入口进入正式表。

创新方法使用新版本与输出目录，记录父模型、生成来源、真实/生成采样次数、有效监督权重、生成开销与总耗时。改变科学协议仍需批准；不能覆盖baseline来提高分数。

## 冻结与复核

```bash
python -B scripts/baseline_foundation_20261007/finalize_practical_baselines_20261011.py verify
```

该命令核对发布证据和科学源码漂移。代码/配置快照：`runs/baseline_practical_closure_20261011/integrity_retry_v2/integrity/source_snapshot.tar.gz`；两套环境包记录：同目录的 `environment_packages.json`、`part2_environment_packages.json`。大模型与权重保留HPC，哈希与来源保留在两组CPU检查的 `files.json` 中。

最后一批通过10组共94项已有检查，以及6项防误用检查；36组评估、2181项配对修复证据、代码和权重均已核验。CPU任务12967757/12967764实际49秒、GPU0秒、费用0元。初次Git检查因编译/Python缓存触发，递归源码/子模块内容核对通过，失败日志保留。

论文统计等价、充分优化i3dgs质量公平、GeoQuery作者原始闭环等价及新数据泛化，是尚未承诺的更强研究结论，不是当前基线未完成的必修项。本验收也不等于最终课程报告、额外数据和演示视频已经完成。

## 历史证据

此前文档已[原样归档](../runs/baseline_practical_closure_20261011/history/BASELINE_FOUNDATION.pre_release.zh-CN.md)。其中旧排队状态、“仍未全面验收”及追加严格数值等价实验的建议均为当时记录，以本入口和新验收报告为当前状态。

- [room完整30k及原生评估](../runs/baseline_foundation_20261007/followthrough_20261009/debug_closeout_20261010/REPORT.zh-CN.md)
- [room遮挡与311相机差异定位](../runs/baseline_foundation_20261007/followthrough_20261009/room_outlier_closeout_20261011/REPORT.zh-CN.md)
- [此前四维审计](../runs/baseline_foundation_20261007/followthrough_20261009/closeout_v1/acceptance_table.json)
