"""Assemble the Chinese report from measured, hash-bound reporting evidence.

No training or image evaluation is performed here. Missing values remain null;
single-seed observations are never reported as having zero standard deviation.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/project_documentation_20261011"
BASE = "runs/baseline_foundation_20261007"
SCENES = ["Waymo-405841", "DL3DV-2", "Re10k-1"]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def link(label, path):
    return f"[{label}](../{path})"


def triple(metrics):
    if not metrics:
        return "N/A"
    return f"{metrics['psnr_db']:.3f} / {metrics['ssim']:.4f} / {metrics['lpips_alex']:.4f}"


def main():
    evidence = load("runs/project_documentation_20261011/training_evidence.json")
    all_cases = evidence["cases"]
    cases = sorted([c for c in all_cases if c["final_model"]],
                   key=lambda c: (c["part"], SCENES.index(c["scene"]), c["display_name"]))
    assert len(cases) == 24
    registry = load("runs/baseline_practical_closure_20261011/release_v1/result_registry.json")
    assert len(registry["cases"]) == 36
    registry_by_case = {c["source_case"]: c for c in registry["cases"]}
    rows = []
    for i, case in enumerate(cases, 1):
        assert case["test"]["metrics"] == registry_by_case[case["source_case"]]["metrics"]
        row = {"id": f"B{i:02d}", **case,
               "seed_statistics": {"n": 1, "seed": case["seed"],
                                   "test_mean": case["test"]["metrics"],
                                   "validation_mean": case["validation"].get("metrics"),
                                   "sample_standard_deviation": None,
                                   "reason": "Only one same-protocol seed; cross-frame variation is not seed SD"}}
        rows.append(row)
    summary = {"source": "training_evidence.json", "frozen_version": registry["version"],
               "final_models": rows, "model_count": len(rows),
               "missing_value": "null/N/A means not measured or not available, never zero",
               "no_change_to_frozen_models_or_protocol": True}
    (OUT / "final_model_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text = ["""# 最终复现结果与后续研究参考

更新：2026-10-11。固定版本：**baseline-practical-v1-20261011**。本报告整理已经完成的实验，不替换模型、不重训、不改变训练和评估逻辑。

当前 baseline 可以在声明范围内支持后续创新：Part 1 比较整体初始化流程；Part 2 比较 i3dgs 默认在线流程的 full/sparse 输入；Part 3 比较 GeoQuery 项目适配中的 C0/C1/C2。不能据此宣称所有方法与论文完全等价，或已证明新场景泛化。

本次核对36条已批准结果，选出24个固定终态模型，并保留12条Part 3过程记录。找到Part 1全部9个模型的验证日志，使用已有逐帧指标完成45份规范验证汇总（9模型×5检查点），未使用GPU。**所有终态模型缺少完整训练集渲染指标；Part 2缺原始标量loss，Part 2/3缺所选正式模型的验证指标。** 下表如实记为N/A，不能用其他模型的诊断结果填空。

主要入口：[机器可读最终模型表](../runs/project_documentation_20261011/final_model_summary.json)、[原始训练证据与逐项路径](../runs/project_documentation_20261011/training_evidence.json)、[证据核验](../runs/project_documentation_20261011/training_evidence_verification.json)、[冻结36项测试表](../runs/baseline_practical_closure_20261011/release_v1/RESULTS.zh-CN.md)。

## 1. 场景、协议与模型选择

| 场景 | 场景含义 | dense训练RGB / sparse训练RGB | 验证 / 测试图数 | 参考位姿 |
|---|---|---:|---:|---|
| Waymo-405841 | 前向车载相机的室外街道序列 | 149 / 20 | 25 / 25 | 数据包提供的相机轨迹；报告保留参考轨迹单位 |
| DL3DV-2 | 室外建筑、花坛和地面 | 229 / 11 | 38 / 39 | SfM参考，非已证实米制真值 |
| Re10k-1 | 室内客厅/餐厅视频序列 | 209 / 10 | 11 / 9 | SfM参考，非已证实米制真值 |

图像长边最多512像素，不放大小图；保持比例，按像素中心变换内参，Waymo先按锁定流程去畸变。VGGT/Ω预测时还有各自的原生网络预处理，不能把网络输入尺寸与最终渲染尺寸混同。dense表示全部允许的训练帧；sparse表示按固定稀疏规则选择训练帧，不是“模型最终留下多少关键帧”。

训练、验证、测试RGB按批准的内容去重协议隔离；Re10k旧35张测试图中26张与训练重复，旧35张验证图中24张与训练重复，旧汇总仅作历史。当前测试9、验证11张互不重叠且不与训练重复。评估器只用训练侧对应轨迹拟合一次Sim(3)，再评价保留视角；参考位姿不进入初始化或Gaussian优化。时间相近的视频帧仍相关，内容不重复不等于统计独立。

| 方法 | 当前登记模型的选择规则 | 预算与主要区别 |
|---|---|---|
| COLMAP / VGGT / VGGT-Ω + 3DGS | 固定30,000步的保存PLY；未在本次汇总改选最好分数 | 同一3DGS后端、dense训练集和30k调度；原生点数/筛选不同，比较的是整体初始化，不是只比较位姿 |
| i3dgs full / sparse | 原生默认在线流程处理完输入后的导出模型 | 原生后端、关键帧与优化次数随流程而变；不等同于30k离线充分收敛 |
| C0 / C1 / C2 | 固定R2末13,000步；R0 7k、R1 10k保留作过程 | 同一稀疏R0；每轮3k更新。C0仅真实监督，C1等权生成监督，C2置信加权生成监督 |

上述是**当前冻结登记规则**，不意味着这些开发场景历史上从未被查看、诊断或影响方案；不能再称它们为全新的盲测集。Part 1的PLY保存边界为反传后、该步增密/优化前，Part 3终态为优化后；以评估记录中的实际PLY哈希识别所选模型，不把`latest.pth`与同编号PLY默认为逐位相同。

每个同协议主结果只有一个seed：Part 1/3是2026，i3dgs原生训练是0（导出点云另用2026）。2027/2028只存在于预备配置中，没有对应已完成扩展实验。因此下表均为 **n=1，均值就是该次结果，seed标准差=N/A**；不能写“±0”，也不能把三个场景当成三个seed。

## 2. 最终训练loss与train / validation / test表现

指标三元组统一写为 **PSNR(dB)↑ / SSIM↑ / LPIPS-Alex↓**。按每帧指标算术平均，float RGB [0,1]、无额外曝光拟合/mask/crop；SSIM为锁定3DGS的11×11、σ=1.5、零填充版本；LPIPS为Alex v0.1、RGB归一化到[-1,1]。展示PNG经过量化，图表中的指标来自量化前记录，未从图片重新计算。

“训练loss”是**最后一条日志所采样视图的更新前raw loss**，不是EMA，也不是全训练集平均：`Lreal = 0.8×L1 + 0.2×(1−SSIM)`。Part 3生成监督每4步一次，`Ltotal = Lreal + 0.3×Lpseudo`；C2的pseudo项内部已按置信度处理。不同目标、采样和场景的loss不能直接排名。

### Part 1：固定30k终态

| ID / 场景 | 初始化器 | 最后采样loss | 训练集三指标 | 验证集三指标 | 测试集三指标 |
|---|---|---:|---|---|---|
"""]
    for r in rows:
        if r["part"] == "part1":
            text.append(f"| {r['id']} / {r['scene']} | {r['display_name']} | {r['final_loss']['real_loss']:.6f} | N/A | {triple(r['validation']['metrics'])} | {triple(r['test']['metrics'])} |\n")
    text.append("""
9个终态模型的验证/测试PLY哈希逐项一致。训练loss较低只能说明被采样训练视图可被拟合；尤其Re10k的COLMAP仍可能在保留视角产生明显几何错误。

![Part1训练loss](figures/reproduction_20261011/part1_training_loss.png)

上图绘制原始记录点，无平滑，纵轴为对数。不是逐步完整日志，不从单个末步值判断收敛。

![Part1验证曲线](figures/reproduction_20261011/part1_validation_trajectory.png)

验证曲线来自1k/3k/7k/15k/30k五个保存检查点。Waymo三路在早期检查点的验证PSNR更高，30k没有带来单调提升；DL3DV三路和Re10k的Ω在保存点中以30k最好。这是单seed下早停/正则化的研究线索，不能仅据此断言过拟合，更没有据此更换固定30k模型。

![Part1测试指标](figures/reproduction_20261011/part1_test_metrics.png)

### Part 2：i3dgs默认在线终态

| ID / 场景 | 输入 | 输入RGB / 导出关键帧 | 原生运行秒数 | 最后loss | 训练集三指标 | 验证集三指标 | 测试集三指标 |
|---|---|---:|---:|---|---|---|---|
""")
    for r in rows:
        if r["part"] == "part2":
            text.append(f"| {r['id']} / {r['scene']} | {r['display_name'].split('-')[-1]} | {r['attempted_frames']} / {r['exported_keyframes']} | {r['training_seconds']:.2f} | N/A | N/A | N/A | {triple(r['test']['metrics'])} |\n")
    text.append("""
这里的时间是原生程序elapsed，不能与只计CUDA训练段的Part 1/3时间直接比较。原始运行未保存逐次GS更新计数或标量loss，不能把“关键帧数×每循环30次”当成实际更新数。后续严格协议诊断重放显示Re10k默认终态仅有30次有效GS更新，追加优化能显著改善验证表现；该重放的模型哈希不同，诊断验证分数没有填进上表。

| ID / 场景 | 输入 | 位姿有效帧 / 输入帧 | 各自轨迹ATE RMSE | 平均旋转误差° |
|---|---|---:|---:|---:|
""")
    for r in rows:
        if r["part"] == "part2":
            s = load(registry_by_case[r["source_case"]]["verified_summary_path"])
            pose = s["pose_metrics_unchanged"]
            text.append(f"| {r['id']} / {r['scene']} | {r['display_name'].split('-')[-1]} | {pose['common_frames']} / {r['attempted_frames']} | {pose['ate_rmse']:.6f} | {pose['rotation_mean_deg']:.3f} |\n")
    text.append("""
ATE仅在各模型实际保留的相机与参考的交集上，经训练侧Sim(3)计算，单位为参考轨迹单位；上表full/sparse有效帧集合不同，**不能凭ATE数值宣布谁的轨迹更准**。DL3DV和Re10k的full/sparse共同有效帧仅1张，共同帧ATE不适用。关键帧覆盖率也不是几何完整性；没有真实几何，不能报告真实几何完整性达标。

### Part 3：两轮生成回灌的固定13k终态

| ID / 场景 | 分支 | 末步真实loss / pseudo项 / 重建总loss | 训练集三指标 | 验证集三指标 | 测试集三指标 |
|---|---|---|---|---|---|
""")
    for r in rows:
        if r["part"] == "part3":
            loss = r["final_loss"]
            pseudo = "无生成监督" if loss["pseudo_loss"] is None else f"{loss['pseudo_loss']:.6f}"
            total = loss["total_loss_reconstructed_from_logged_terms"]
            text.append(f"| {r['id']} / {r['scene']} | {r['display_name']} | {loss['real_loss']:.6f} / {pseudo} / {total:.6f} | N/A | N/A | {triple(r['test']['metrics'])} |\n")
    text.append("""
总loss由日志分量按公式重建，可能与GPU单精度加法有末位舍入差异；不是另一个完整训练集测量。日志每100步采样，恰落在每4步一次的pseudo更新上，因此这些pseudo值不能代表所有更新都有生成监督。

R1共享同一批生成图，真实视图抽样与pseudo抽样使用独立随机状态；R2允许因父模型不同而生成不同图片，均有父checkpoint和生成manifest哈希。每轮有3,000次真实视图采样与`optimizer.step`调用；C1/C2另计算750次pseudo视图loss，C0没有。增密会重绑定参数，因此调用次数不等于每个参数的Adam计数：已验收的C1/C2每轮参数有效Adam计数增加2,970，750次pseudo中720次伴随直接参数更新；其余30次仍执行loss、反传和真实视图的增密统计，不能称整个迭代没有监督；不据此宣称pseudo梯度直接控制增密。细节见[调度与计数实测](../runs/baseline_foundation_20261007/selective_rerun/postrun_v3/summary.json)。相同13k迭代标签不等于相同监督量或总成本。

![Part3训练loss](figures/reproduction_20261011/part3_training_loss.png)

图中只画R1/R2原始记录，虚线为10k轮次边界；共享R0的完整loss保存在机器证据中。C2的加权pseudo loss偏小并不证明生成更准确，也可能是高误差区域被降权/剔除、有效支持区域及SSIM窗口发生变化。该loss按有效权重总量归一化，统一缩小正权重不会直接降低它。

![Part3测试过程](figures/reproduction_20261011/part3_test_trajectory.png)

以上是保存检查点上的**测试**曲线，仅回顾过程，不用来挑选模型或调参；纵轴因场景不同而不同，微小变化不应从视觉斜率夸大。正式验证曲线缺失，不能声称由验证集选出了最优13k模型。

## 3. 效果图与比较分析

每个场景固定选择批准测试名单按文件名排序后的中间帧：Waymo `000096.png`、DL3DV `frame_00153.png`、Re10k `00104.png`。本次固定采用文件名中间帧规则，不按单帧分数或观感择优，所有方法使用同一目标。27张原图/渲染的字节哈希已核对；[图像来源清单](../runs/project_documentation_20261011/qualitative/manifest.json)保留逐帧指标。图是代表性检查，不替代全测试集统计。

![Part1同视角效果](figures/reproduction_20261011/part1_qualitative.png)

**Part 1没有跨场景通吃的初始化器。** DL3DV的COLMAP为25.581 dB，明显高于VGGT 19.013和Ω 21.692；Re10k则Ω达到18.854，COLMAP仅7.632。Waymo中VGGT的PSNR/SSIM较高，但COLMAP的LPIPS-Alex更低，因此不能只用一项指标给出统一胜者。图中Re10k的COLMAP有明显倾斜/错位；DL3DV的COLMAP保留结构较好。

Re10k的COLMAP低分保留为当前流程的场景失败证据：原生209/209张注册、平均观测重投影误差约0.949px，仍有约50.062°参考旋转偏差。原生导出、项目解析、相机投影和参考帧对应已经核查，低重投影误差并不能保证参考坐标下的轨迹正确。低视差/几何退化是解释线索，尚不能称为唯一已证实原因；不通过调整测试对齐或删除坏视角“修高”分数。

![Part2同视角效果](figures/reproduction_20261011/part2_qualitative.png)

**Part 2回答的是在线流程的输入密度问题。** 全部三场景的整体测试均值full优于sparse，但固定单帧图中Waymo/DL3DV的sparse可更好，说明局部质量与均值不同。可见边界黑区、纹理模糊和局部错位。不能将这些默认在线终态与Part 1的30k训练或Part 3的13k训练混排，进而断言i3dgs方法本身不如离线方法。

![Part3同视角效果](figures/reproduction_20261011/part3_qualitative.png)

**现有单seed结果支持C1的小幅收益，尚不支持C2优于C1。** 固定R2比较如下；没有多seed方差，不能宣称统计显著。

| 场景 | C1−C0 PSNR dB | C2−C0 PSNR dB | C2−C1 PSNR dB |
|---|---:|---:|---:|
""")
    for scene in SCENES:
        scores = {r["display_name"].split("@")[0]: r["test"]["metrics"]["psnr_db"] for r in rows if r["part"] == "part3" and r["scene"] == scene}
        text.append(f"| {scene} | {scores['C1']-scores['C0']:+.4f} | {scores['C2']-scores['C0']:+.4f} | {scores['C2']-scores['C1']:+.4f} |\n")
    text.append("""
C1三场景的SSIM/LPIPS也优于C0；C2在DL3DV的LPIPS略差于C0，说明置信加权可能牺牲有用监督。当前图片中三分支差异较小，Re10k仍有重影和几何错位。更合理的下一步是研究权重是否校准、生成视图是否提供新信息，而不是在测试集反复调权重直到C2超过C1。

## 4. 官方参照与项目结果的边界

以下是独立官方验证线，与上面的项目场景表分开。数字接近只能提供对应设置下的证据，不将其变成事后数值验收阈值。代码固定版本见[锁定清单](../configs/vendor-lock.json)及[后续依赖清单](../configs/later_assets.lock.json)。

| 方法/参照 | 本地实测 | 官方或论文参照 | 数据、预算、评估是否一致 | 结论与证据 |
|---|---|---|---|---|
""")
    gs = load(BASE + "/followthrough_20261009/debug_closeout_20261010/results.json")
    text.append(f"| 3DGS room原生与项目适配 | 适配PSNR {gs['project_adapter_debug']['PSNR']:.3f}；SSIM {gs['project_adapter_debug']['SSIM']:.4f}；VGG {gs['project_adapter_debug']['LPIPS']:.4f} | 同版本原生 {gs['official_native']['PSNR']:.3f} / {gs['official_native']['SSIM']:.4f} / {gs['official_native']['LPIPS']:.4f} | 同room、272 train/39 test、30k、1557×1038、官方PNG/VGG raw01；不是项目Alex口径 | 差−0.134dB，不要求逐位等价；{link('30k记录', BASE+'/followthrough_20261009/debug_closeout_20261010/results.json')} |\n")
    vggt = load(BASE + "/closure_20261009/vggt_full_acceptance.json")
    actual = " / ".join(f"{m['ours_percent']:.3f}" for m in vggt["metrics"])
    ref = " / ".join(f"{m['official_FF_Quick_percent']:.2f}" for m in vggt["metrics"])
    text.append(f"| VGGT Co3D FF Quick | AUC@3/5/15/30：{actual}% | {ref}% | 41类、399序列、每序列10帧，seed0、feed-forward无BA；不等于项目3DGS质量评估 | 完整quick执行与独立AUC核对；{link('记录',BASE+'/closure_20261009/vggt_full_acceptance.json')} |\n")
    omega = load(BASE + "/official_omega_sintel_native_v2/full/summary.json")["metrics"]
    text.append(f"| VGGT-Ω Sintel | AUC3 {omega['AUC@3']:.3f}%，AUC30 {omega['AUC@30']:.3f}%，AbsRel {omega['AbsRel']:.5f}，δ1.25 {omega['delta125']:.3f}% | 35.5%，73.4%，0.094，89.9% | 416 Reproduction权重、锁定作者修复后的max_size512评估，16场景；不把416推理示例当作512 benchmark | 余下数值差异公开保留；{link('结果',BASE+'/official_omega_sintel_native_v2/full/summary.json')}、{link('配置解释',BASE+'/closure_20261008/omega_protocol_resolution.json')} |\n")
    native = load(BASE + "/i3dgs_official_room/independent_acceptance.json")["native_csv_metrics"]
    text.append(f"| i3dgs room原生协议 | {native['PSNR']:.4f} / {native['SSIM']:.4f} / VGG raw01 {native['LPIPS_VGG_raw01']:.4f} | 缺对应作者单场景数值，N/A | 原生311输入/39测试、8459 GS更新；test_hold仍让测试RGB参与位姿，公开MegaLoc替代论文MixVPR；不同于项目严格train-only | 原生路径覆盖可核查，论文质量等价未验证；{link('记录',BASE+'/i3dgs_official_room/independent_acceptance.json')} |\n")
    geo = load(BASE + "/closure_20261009/geoquery_full_acceptance_v1/receipt.json")["evaluation"][-1]["native_float_metrics"]
    text.append(f"| GeoQuery room 60k原生入口 | {geo['psnr']:.3f} / {geo['ssim']:.4f} / Alex {geo['lpips']:.4f} | 缺同资产的作者room结果，N/A | 9训练/39测试、779×519、60k、30次生成；train-only DA3深度和SfM从头初始化，缺作者父GS/MVSFormer++资产；SSIM是torchmetrics口径 | 入口/配对/损失/保存验证，不能称原论文数值复现；{link('记录',BASE+'/closure_20261009/geoquery_full_acceptance_v1/receipt.json')} |\n")
    text.append("""
3DGS当前原生代码与论文原版也可能因修复产生数值差异，见[官方说明](https://github.com/graphdeco-inria/gaussian-splatting#evaluation)。room逐帧仍保留一个明显遮挡离群视角；保存checkpoint的重渲染、311相机矩阵和独立加载路径已核对，遮挡Gaussian在断点前就已存在。诊断删除该Gaussian得到的改善没有用于正式分数，也没有覆盖原结果，见[定位记录](../runs/baseline_foundation_20261007/followthrough_20261009/room_outlier_closeout_20261011/REPORT.zh-CN.md)。均值接近不等于每张图都一致。

官方实现入口：[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Ω锁定版本](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6)、[i3dgs](https://github.com/graphdeco-inria/i3dgs)、[GeoQuery](https://github.com/Xiaoc7/GeoQuery)。本项目沿用锁定版本，不因为上游更新而升级环境。完整论文阅读笔记在[文献综述](../LITERATURE_REVIEW.zh-CN.md)。

## 5. 有研究价值的后续方向

以下是待验证假设，不是已经证明的新方法。本轮未启动这些实验。所有小实验采用新输出目录，冻结父模型/随机状态/采样顺序；只用批准验证集选择策略，不通过测试集反复选方案。新增实验先记录实测吞吐、预算和停止条件，GPU按A40 debug安全断点执行；超过30分钟或需要大下载仍按项目约定确认。

| 方向 | 现有结果揭示的问题 | 先做的小实验 | 值得继续的证据 |
|---|---|---|---|
| 置信度校准与信息量联合加权 | C2没有超过C1；小pseudo loss可能来自偏重易拟合区域/排除困难区域，几何一致性高也未必补足新内容 | 固定同一R0和共享R1生成图，先在训练图留一视角的可重投影区域统计置信度与误差/覆盖率关系；再用一场景同一3k段比较C1、原C2及一个预先选定的校准权重 | 权重能在独立验证集稳定识别有用生成监督；改善不只来自改变有效loss总量。若权重与误差无关系，先修校准假设 |
| 训练预算/早停与在线终态诊断 | Waymo的固定30k验证PSNR不如早期点；i3dgs重放追加优化有效，方法差异与优化量混杂 | 先用现有5点验证曲线及i3dgs 0/1/10/100epoch诊断做CPU收益-更新量图，不重训；后续在一个场景固定初始化，比较预先锁定的两个更新预算或验证早停规则 | 在相同预算定义下获得可复现质量-时间收益；随后补多seed，不能直接把不同预算的最佳点混入原表 |
| 无参考真值的初始化失效检测 | Re10k COLMAP注册率100%、重投影误差低，仍出现大旋转偏差；现有常用sanity指标会漏报 | 复用保存匹配和相机，CPU统计视差、三角化角、单应性占比、重采样稳定性，检查能否在不使用test RGB/参考GT的情况下预警；再在独立新验证场景检验锁定规则 | 能提前识别退化，同时不错误拒绝DL3DV这类COLMAP表现好的场景；明确检测与后续fallback各自贡献 |
| 参考深度可靠性与生成闭环稳定性 | GeoQuery项目用GS深度替代预计算深度；已有接口对照提示深度来源可能比后端数值差异影响更大 | 从固定父模型选4个查询，锁定生成随机种子，只替换GS深度/已准备的train-only DA3深度，检查尺度、有效区域和遮挡；先做接口与几何一致性对照，再接同一短优化段 | 改善来自深度质量而非额外输入RGB或更大生成预算；若几何一致性不改善，不进入大规模搜索 |
| 覆盖驱动的生成视角选择 | 每轮固定8个生成视图，C1收益仅约0.07–0.32dB，可能重复支持已充分约束区域 | 先用现有相机/点云在CPU评估候选视角的可见性、新覆盖和外推距离；固定生成张数与父模型，对比当前选择与一个覆盖优先选择器，仅跑一轮 | 同等生成数/时间下，验证集与未见区域均改善且不增加幻觉；通过后再验证第二轮和多seed |

优先建议先做**置信度校准**和**预算/早停分析**：与现有C0/C1/C2、固定验证日志直接衔接，成本小且能解释当前结果。任何声称“新方法有效”的结论仍需要同协议多seed统计和未用于开发的新场景；当前缺失的正式Part 2/3验证测量应在其用于调参前补齐，完整训练集指标则用于诊断训练/泛化差距。

## 6. 逐模型证据与文件保留

以下链接的`记录`是本地保留的原始小文件副本；相同相对路径的完整模型和运行日志保留在HPC。`测试`链接指向冻结后的规范表，`验证`链接指向本轮仅CPU汇总结果。JSON还保留模型哈希、父模型、生成来源、真实参数、时间和准确命令。缺少标量记录不代表训练没有进行，缺少验证也不以诊断替代。

| ID | 原模型目录（HPC项目内） | 日志/运行记录 | 验证证据 | 测试证据 |
|---|---|---|---|---|
""")
    for r in rows:
        record = r["final_loss"].get("source") or next(p for p in r["evidence_paths"] if p.endswith("native_complete.json"))
        local_record = "runs/project_documentation_20261011/training_sources/" + record
        assert (ROOT / local_record).is_file(), local_record
        val = link("验证", r["validation"]["approved_summary"]) if r["validation"]["status"] == "AVAILABLE" else "N/A"
        text.append(f"| {r['id']} | `{r['model_directory']}` | {link('记录',local_record)} | {val} | {link('测试',r['test']['source_summary'])} |\n")
    text.append("""
文件整理没有搬动被配置、checkpoint或证据引用的路径。仅清除本地5个空Python缓存目录，以及HPC37个可从保留源码再生成的`.pyc`（838,684字节）；两份清单在[本地记录](../runs/project_documentation_20261011/cleanup_local.json)、[HPC记录](../runs/project_documentation_20261011/cleanup_hpc.json)。模型权重、训练checkpoint、配置、日志、失败记录和历史结果均保留；HPC权重大文件10个，约21.55GB十进制，不复制到本机，见[保留清单](../runs/project_documentation_20261011/storage_preservation.json)。

核心源码字节哈希参与恢复校验，因此原运行代码不动；中文逐段注释放在[学习镜像](annotated_code/README.zh-CN.md)，去注释token与AST双重核对，切勿用学习镜像替换运行入口。源码/环境快照和权重哈希入口见[baseline固定说明](BASELINE_FOUNDATION.zh-CN.md)，逐文件用途和安装/执行命令见[代码导读](CODE_GUIDE.zh-CN.md)。

复跑本次文档生成（只需Python、NumPy、Pillow、Matplotlib；不加载训练环境、不申请GPU）：

```bash
python -B scripts/documentation_20261011/verify_annotated_code.py
python -B scripts/documentation_20261011/build_figures.py
python -B scripts/documentation_20261011/build_report.py
python -B scripts/baseline_foundation_20261007/finalize_practical_baselines_20261011.py verify
```

本次图表使用已保存的证据；首次从HPC重新采集可运行`collect_training_evidence.py`和`collect_qualitative.py`（同目录），其准确命令、文件哈希和CPU汇总凭据均保留在本轮输出目录。请勿在本地镜像缺数据/渲染时用它们覆盖现有采集结果。
""")
    destination = ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md"
    destination.write_text("".join(text), encoding="utf-8")
    receipt = {"report": destination.relative_to(ROOT).as_posix(),
               "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
               "source_evidence_sha256": hashlib.sha256((OUT / "training_evidence.json").read_bytes()).hexdigest(),
               "final_models": len(rows), "test_rows_equal_frozen_registry": True,
               "n_gt_1": sum(r["seed_statistics"]["n"] > 1 for r in rows),
               "training_metrics_missing": sum(r["train"]["status"] == "MISSING" for r in rows),
               "validation_available": sum(r["validation"]["status"] == "AVAILABLE" for r in rows),
               "GPU_seconds": 0}
    (OUT / "report_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
