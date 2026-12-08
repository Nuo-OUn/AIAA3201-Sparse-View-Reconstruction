> **2026-10-11验收范围调整：** 用户确认以“实现与协议可靠、性能没有未解释的重大差距、适合继续创新”为项目基线目标，不要求与官方逐位一致。历史严格数值检查与官方复现缺口继续保留，但不自动阻塞有明确适用范围的项目基线。没有更换测试集、指标、模型或训练协议。两组CPU收尾核验均已完成：[36组结果与2181项修复证据](../runs/baseline_practical_closure_20261011/results/completed.json)（12967757）及[代码、权重、10组回归检查](../runs/baseline_practical_closure_20261011/integrity_retry_v2/integrity/completed.json)（12967764）。初次Git检查被子模块编译/Python缓存触发，源码与嵌套依赖内容核对通过；失败记录保留。实际CPU分配共49秒、GPU0秒、费用0元。按用户要求，等下一次请求再统一整合各baseline验收结论。下文的“未全面验收”及长训练数值等价要求属于此前严格标准的历史记录。

> **2026-10-11最新GPU实测：** room遮挡由少数Gaussian直接造成，在断点前已存在；checkpoint/PLY一致，39张旧渲染精确回放。311相机的微小差异已定位到FP32求逆布局，统一中心后311张浮点图完全一致。两次短GPU验证共66秒、0元，原正式分数保留。见[遮挡定位报告](../runs/baseline_foundation_20261007/followthrough_20261009/room_outlier_closeout_20261011/REPORT.zh-CN.md)。

> **2026-10-09历史实测：** 四项针对性检查已完成，GPU184秒、费用0元。旧3GPU小时额度已放宽。验收范围及当时剩余验证见[报告](../runs/baseline_foundation_20261007/remaining_20261009/REPORT.zh-CN.md)。下文保留此前记录。

# Baseline 使用入口与验收范围

**本轮已批准的验证运行和验收已完成。** 当前36组项目结果、官方3DGS room30k、VGGT完整41类、Ω完整Sintel及GeoQuery原生60k均有相应范围证据。论文数值等价和i3dgs部分公平性仍按证据标为UNVERIFIED；不能笼统宣称全部通过。最新[报告与四维范围](../runs/baseline_foundation_20261007/closure_20261009/geoquery_complete_v1/REPORT.zh-CN.md)。

## 正式项目结果

采用 [内容隔离协议](../configs/evaluation_protocols/content_disjoint_v1.json) 和 [当前36组结果表](../runs/baseline_v1_evaluation_20261008/RESULTS.zh-CN.md)。对应机器表为 [index.json](../runs/baseline_v1_evaluation_20261008/index.json)。

| 场景 | 正式测试数量 | 原测试数量 | 限制 |
|---|---:|---:|---|
| Re10k-1 | 9 | 35 | 原35张有26张与训练RGB完全相同；用户已批准仅使用9张不与训练、验证RGB重复的图片。覆盖范围缩小，不能冒充35张独立测试。 |
| DL3DV-2 | 39 | 39 | 本轮逐文件和解码RGB检查未发现跨划分的完全相同图片。 |
| Waymo-405841 | 25 | 25 | 同上。 |

内容相异不等于视频帧统计独立。上述测试场景已在开发期间查看过，不能宣称全新盲测。Re10k原验证集还有24/35张与训练重复，旧35帧验证汇总仅作历史记录；用户已另外批准固定11张与训练及测试均不重复的验证图用于后续调参。训练输入不变。

原始指标与图片保存在原实验目录。新C1/C2使用 `runs/part3_baseline_v1_candidate` 中已验收的独立抽样修复结果；R0/C0复用原有有效产物。旧C1/C2的配对混杂结果仅作历史观察。

## 后续创新的评估入口

模型训练、原生渲染及逐帧指标代码保持原样。保存图像和逐帧指标后，**正式结果必须再通过下列统一入口**：

```bash
bash scripts/run_python.sh -m p4.baseline_results \
  --source runs/NEW_EXPERIMENT/evaluation/test/iteration_13000 \
  --output runs/NEW_EXPERIMENT/evaluation/content_disjoint_v1/iteration_13000
```

`--source` 是实际完成的评估目录，也支持i3dgs的原生项目评估目录。输出必须选一个不存在的新目录。入口验证完成状态、精确帧名、数据manifest、协议/批准凭据、预测与参考图片哈希，并对固定测试帧作算术平均。它不重新计算图片指标、不改变相机对齐、不加载或修改模型。

底层渲染器仍可保存原35帧，但这35帧汇总不能直接进入正式表。上述入口在Re10k仅接受固定9帧；其他两场景保留全部原测试帧。未审计的新场景、缺帧、重复帧、图片或数据manifest变化均会报错。若以后改变数据或划分，需要新增独立内容检查和协议，不能沿用旧哈希绕过验证。

原 `p4.report` 及旧报告保留用于历史检查；本次正式比较的入口是 `p4.baseline_results` 和上面的新结果表，不能混用旧Re10k35帧表。

## 后续调参的验证入口

[验证集协议](../configs/evaluation_protocols/content_disjoint_validation_v1.json) 独立于测试协议：Re10k11张、DL3DV38张、Waymo25张。Re10k固定名单为 `00020.png`、`00028.png`、`00036.png`、`00044.png`、`00140.png`、`00148.png`、`00156.png`、`00164.png`、`00260.png`、`00268.png`、`00276.png`。

先用相应评估器保存 `validation` 划分的预测和逐帧指标，再执行：

```bash
bash scripts/run_python.sh -m p4.validation_results \
  --source runs/NEW_EXPERIMENT/evaluation/validation/iteration_13000 \
  --output runs/NEW_EXPERIMENT/evaluation/content_disjoint_validation_v1/iteration_13000
```

此入口拒绝测试集评估，测试入口也拒绝验证集评估。验证数字用于调参，正式成绩仍使用固定测试集。此次只启用协议与入口，没有训练模型或伪造尚未生成的验证指标；现有36组测试成员和均值经回归检查完全不变。

## 证据与已知范围

- [内容检查](../runs/baseline_foundation_20261007/closure_20261008/content_split/summary.json)：原文件、处理后文件、解码RGB三层检查；CPU任务12943256。
- [协议批准](../runs/baseline_foundation_20261007/closure_20261008/content_split/adoption_approval.json)：只改变测试评估成员，不改变训练数据或checkpoint。
- [回归检查](../runs/baseline_foundation_20261007/closure_20261008/content_split/regression_windows.json)：旧35帧隔离失败26项，新9帧为零；另外覆盖缺帧、重复、错误图片、未批准协议和不按分数选择帧。
- [正式汇总](../runs/baseline_v1_evaluation_20261008/inputs.json)：CPU任务12943289，36组预测/参考哈希核对及汇总完成，GPU开销为零。
- [验证集批准](../runs/baseline_foundation_20261007/closure_20261008/content_split/validation_adoption_approval.json)及[验证回归](../runs/baseline_foundation_20261007/closure_20261008/content_split/validation_regression_windows.json)：原35帧内容检查失败24项，新11帧通过；验证/测试接口不能混用，36组测试指标保持一致。

四维状态必须区分实现正确性、官方复现、项目适配、比较公平性。当前项目适配通过的局部检查，不会自动将官方数字复现标为PASS；i3dgs即时终态、GeoQuery项目改编版及官方原生协议仍须明确区分。

## 2026-10-10：room 完整接续与原生评估

已完成同一冻结配置的 30k 训练（0→17165→30000）及39帧原生评估，CPU控制器于18:45:31结束。接续恢复、完整步数、相机采样、学习率、144次增密、4次opacity reset、GT配对及指标聚合检查通过。本次PSNR/SSIM/LPIPS-VGG为31.506592/0.919954/0.217180；此前锁定官方代码原生复现为31.640919/0.920699/0.216855。这是room官方复现协议的验证记录，不替换项目正式结果表。

**仍未全面验收：** 00013.png（DSCF4771.JPG）单帧PSNR下降5.6686dB，本次右下出现额外半透明遮挡。两套GT PNG相同，独立PSNR复算确认差异；新增正平方误差的92.39%集中在右下四分区。不能以平均仅差0.1343dB掩盖此异常，也不能尚未查明原因就判为实现错误或METHOD_FAILURE。此前严格rotation数值对照FAIL保留，整体数值等价仍UNVERIFIED。下一步应使用现有checkpoint定位该异常，而非直接重跑所有baseline。

详见[本轮报告](../runs/baseline_foundation_20261007/followthrough_20261009/debug_closeout_20261010/REPORT.zh-CN.md)、[机器结果](../runs/baseline_foundation_20261007/followthrough_20261009/debug_closeout_20261010/results.json)及[逐帧差值](../runs/baseline_foundation_20261007/followthrough_20261009/debug_closeout_20261010/paired_per_frame.json)。所有旧结果、协议与checkpoint保留。

## 2026-10-10晚：遮挡定位的首批证据

CPU任务12966493已完成，1,310,367个Gaussian的checkpoint与PLY六组参数逐元素完全一致，排除导出损坏；几何筛选发现近相机的大投影候选点，但尚未证明因果。只读取现有模型的短GPU检查12966504已提交A40 debug，费用0元、8分钟硬上限；22:28:32时因账号GPU配额等待。它将先验证原生图像精确回放，再检查相机路径和内存中的候选点消融，不训练或修改原模型。详见[诊断报告](../runs/baseline_foundation_20261007/followthrough_20261009/room_outlier_diagnosis_20261010/REPORT.zh-CN.md)。局部导出PASS不能扩展为baseline全部通过。
