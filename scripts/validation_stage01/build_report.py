"""Build a bounded Stage 0/1 acceptance report from saved measured evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/validation_stage01_20261007"

def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def publish(name, value):
    with (OUT / name).open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)

def main():
    cpu = read("stage1_metrics/cpu_v1/summary.json")
    alex = read("stage1_metrics/gpu_v1/summary.json")
    vgg = read("stage1_metrics/vgg_v1/summary.json")
    camera = read("stage1_camera_gpu_tracked_guard/summary.json")
    i3dgs = read("stage1_i3dgs_gpu/summary.json")
    saved = read("stage1_saved_artifacts/summary.json")
    accounting = read("jobs/accounting.json")
    verification = read("stage0/verification.json")
    assert cpu["status"] == alex["status"] == vgg["status"] == saved["status"] == "PASS"
    assert camera["all_passed"] and i3dgs["all_passed"]
    metric_evidence = ["stage1_metrics/criteria.json", "stage1_metrics/input_pairs.json",
                       "stage1_metrics/cpu_v1/per_frame.json", "stage1_metrics/gpu_v1/per_frame.json", "stage1_metrics/vgg_v1/per_frame.json"]
    rows = []
    def row(name, implementation, official, adaptation, fairness, scope, blockers, evidence, next_step):
        rows.append(dict(method_or_component=name, implementation_check=implementation,
            official_reproduction=official, project_adaptation=adaptation, comparison_fairness=fairness,
            valid_scope=scope, blocking_issues=blockers, evidence_paths=evidence, minimal_next_step=next_step))
    row("PSNR / SSIM / LPIPS 同图组件", "PASS", "N/A", "PASS", "PASS",
        "108对固定PNG；逐帧计算一致性；Alex、VGG及输入范围分别命名。全36组1188行另验聚合/身份。",
        "非完整官方benchmark；原浮点render未保存，不能把历史浮点与PNG的差异全归于量化。",
        metric_evidence + ["stage1_saved_artifacts/summary.json"], "若需官方VGG表，仅复评完整已保存图像并单独出表。")
    row("共享 full-K / Graphdeco 渲染组件", "PASS", "N/A", "PASS", "N/A",
        "40项CPU解析；9个P1模型各1训练相机。3个居中真实相机；6个非居中采用解析投影及标明的居中反事实控制。",
        "不覆盖优化器/调度；不证明上游神经像素中心预测约定或参考轨迹正确。",
        ["stage1_camera_cpu/summary.json", "stage1_camera_gpu_tracked_guard/summary.json", "jobs/camera_tracked_guard_gpu_receipt.json"],
        "同初始化/批次单步更新，再覆盖增密/剪枝/reset/resume的短训练。")
    row("i3dgs 保存模型相机/渲染组件", "PASS", "N/A", "PASS", "N/A",
        "6个现有leaf-only模型，每个1个训练相机；原生stock与真实项目evaluator.frame。",
        "未验证曝光恢复、非叶层级切换或实际优化步数。",
        ["stage1_i3dgs_cpu/summary.json", "stage1_i3dgs_gpu/summary.json"], "验证原生训练量、bootstrap/EOF与曝光链路。")
    for name, variant, issue in [
        ("COLMAP+3DGS", "colmap", "Re10k低分及大旋转误差来源未证实；需原生重投影、焦距、帧对应与对齐条件检查。"),
        ("VGGT+3DGS", "vggt", "官方预处理→原始预测→筛选/导出尚无逐环节对照；crop、阈值、点数上限待验证。"),
        ("VGGT-Ω+3DGS", "vggt_omega", "416 Reproduction权重身份通过；原始预测、过滤及项目适配尚未独立验证。")]:
        row(name, "UNVERIFIED", "UNVERIFIED", "UNVERIFIED", "PASS",
            "公平性PASS仅限已记录许可输入、16项后端配置及test集合一致；其余比较公平性仍UNVERIFIED，不表示纯位姿消融或论文级端到端验收。",
            issue + " 共享训练循环单步/调度及官方benchmark证据仍缺。",
            [f"stage0/runs/part1/{s}/{variant}.json" for s in ["Waymo-405841", "DL3DV-2", "Re10k-1"]] + ["stage1_camera_gpu_tracked_guard/summary.json", "configuration_comparison.json"],
            "先共享GS最小训练对照，再定位该初始化器的首个差异。")
    row("i3dgs full / sparse", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED",
        "6组当前项目严格RGB隔离实验；相机/保存模型局部通过不等于完整baseline通过。",
        "实际optimizer步数和全部历史GS监督帧缺计数；原生test_hold允许测试RGB参与位姿，曝光协议也不同。",
        ["stage0/index.json", "stage1_i3dgs_gpu/summary.json", "protocols.json"],
        "一个短原生参照与独立严格协议，各记录真实位姿/GS更新量、bootstrap和曝光。")
    row("Part3 C0（稀疏GS控制）", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED",
        "共享R0及每段7000/3000/3000 runtime counter有记录；真实GS帧为10/11/5。",
        "P3循环与P1不同；跨轮optimizer/RNG恢复、有效监督等价尚未验证。",
        ["stage0/index.json", "protocols.json", "configuration_comparison.json"], "固定R0做单步及跨轮恢复检查。")
    row("GeoQuery + 项目C1/C2", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED",
        "已用锁定官方生成权重；当前为Graphdeco+当前GS深度+两轮项目适配。",
        "官方示例未复现；替代预计算深度不等价已证实；等权退化/零权重梯度及闭环对照待测。",
        ["stage0/provenance.json", "stage0/index.json", "protocols.json"],
        "先官方接口，逐项替换后端/深度/调度；固定生成图测试C2=1及生成权重=0。")
    # Clarify the wording: absence of equivalence evidence is not evidence of non-equivalence.
    rows[-1]["blocking_issues"] = "官方示例未复现；当前GS深度替代预计算深度的等价性未验证；等权退化/零权重梯度及闭环对照待测。"
    for name in ["HI-SLAM2", "S3PO-GS"]:
        row(name, "N/A", "N/A", "N/A", "N/A", "本项目没有实际运行", "不适用", ["stage0/index.json"], "本轮不部署。")
    decisions = {
        "retain": "全部36组原始产物保留。图像身份/覆盖/聚合可信；限定项目协议下可作观察和后续定位证据。没有方法在本轮获得完整论文级端到端验收。",
        "reevaluate_only": "若要与官方VGG指标口径比较，已有PNG可完整复评；本轮108对为实现验证样本，不能冒充全部场景的新均值。",
        "rerender_only": "本轮未证实测试相机/渲染错误，暂没有必须重渲染项。",
        "must_retrain": [],
        "must_retrain_note": "本轮尚未证实训练错误，不能据此开出重训清单；不是已证明所有训练正确。",
        "confirmed_method_failure": [],
        "method_failure_note": "COLMAP Re10k及稀疏i3dgs低分继续保留为观察结果。原生诊断和训练量未验证前不确定归为METHOD_FAILURE。",
        "unverified": ["全部实际baseline的官方benchmark复现", "共享及P3训练更新/调度", "COLMAP异常根因", "VGGT/Omega初始化适配", "i3dgs训练量/曝光/完整历史监督集合", "GeoQuery深度替代和闭环", "C0/C1/C2等价对照"]}
    publish("acceptance_table.json", {"schema_version": 1, "statuses": ["PASS", "FAIL", "UNVERIFIED", "N/A"],
        "no_overall_score": True, "rows": rows, "old_result_disposition": decisions,
        "official_and_project_tables_separate": True, "protocols": "protocols.json",
        "created_at": datetime.now(timezone.utc).isoformat(), "report_generator_sha256": sha(Path(__file__))})
    impacts = [
        {"component": "p4/data.py / p4.geometry 相机转换", "affected": "使用对应场景或转换路径的P1/P2/P3；原生i3dgs训练的内部相机须独立判断", "action": "区分训练输入与仅评估使用；仅评估问题先重渲染"},
        {"component": "Graphdeco GaussianModel / rasterizer / full-K相机", "affected": "P1和P3的渲染/优化；P2原生后端不直接依赖此训练实现", "action": "共享组件失败时暂停P1/P3相关验证"},
        {"component": "p4/train.py 训练循环", "affected": "P1；P3是p4/part3/trainer.py独立循环，仅共享部分帮助函数/官方模型", "action": "按具体调用位置确定影响，不统一宣告三部分都需重训"},
        {"component": "i3dgs 原生重建", "affected": "P2；P3从其sparse保留相机和leaf点导出初始化；P1无此上游", "action": "必要时重训受影响P2及对应P3下游，保留独立P1"},
        {"component": "GeoQuery参考深度/生成接口", "affected": "P3对应C1/C2生成及其后代；不影响共享R0/C0或P1/P2", "action": "仅重做对应生成与后续优化"},
        {"component": "指标/汇总", "affected": "调用该指标/汇总函数的结果", "action": "优先已存PNG重评；统一记录PNG和旧float口径差异"}]
    publish("dependency_impact.json", {"manifest_index": "stage0/index.json", "components": impacts,
        "entrypoints": {"part1": "p4.initialize -> p4.train -> GaussianModel/rasterizer -> p4.evaluate",
            "part2": "p4.part2.pipeline -> scripts/part2_native.py -> native i3dgs SceneModel -> p4.part2.evaluation",
            "part3": "P2 sparse export -> p4.part3.trainer + Graphdeco -> p4.part3.views/GeoQuery -> p4.evaluate"}})
    camera_pixels = max(d["max_abs"] for case in camera["cases"] for d in case["projection_differences"].values())
    camera_rgb = max(c["rgb_differences"]["stock_vs_canonical_centered"]["max_abs"] for c in camera["cases"])
    i3_max = max(c["converged_project_vs_reference_RGB"]["max_abs"] for c in i3dgs["cases"])
    i3_rms = max(c["converged_project_vs_reference_RGB"]["rmse"] for c in i3dgs["cases"])
    table_lines = ["| 方法/组件 | 实现检查 | 官方复现 | 项目适配 | 比较公平性 | 有效范围 / 阻塞 | 证据 | 最小下一步 |",
                   "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        evidence = r["evidence_paths"][0]
        table_lines.append("| " + " | ".join([r["method_or_component"], r["implementation_check"], r["official_reproduction"],
            r["project_adaptation"], r["comparison_fairness"], r["valid_scope"] + " 阻塞：" + r["blocking_issues"],
            f"[证据]({evidence})", r["minimal_next_step"]]) + " |")
    report = f"""# Baseline 阶段0/1验收报告

日期：2026-10-07，北京时间。**已完成现场冻结、36组manifest及首批独立实测；尚无任何方法被认证为完整官方复现或论文级端到端baseline。** 本轮未修改旧实现、未升级依赖、未训练、未启动104阶段重跑。

原始项目在本地与HPC均无根Git历史，因此使用[逐文件冻结](freeze/hpc_before.json)及源码归档，不虚构commit；官方子仓库commit、工作区status、子模块和27项资产来源/哈希见[provenance](stage0/provenance.json)。本地原源码130项及HPC132项最终比对均无变化，见[本地保存验证](preservation_local.json)与[HPC保存验证](preservation_hpc.json)。首次现场归档保存在项目 archive/baseline_validation_20261007。

已生成[36组精确manifest](stage0/index.json)：P1 9、P2 6、P3 21。阶段0读取4139个文件，4011项历史receipt比对全部一致。权重包含官方VGGT-Ω 416 Reproduction。哈希一致仅证明身份与完整性，不能替代算法验证。

**实际依赖与输入。** P1采用各初始化器→COLMAP格式→项目P1循环/官方Graphdeco模型和渲染器→项目评估。P2使用原生i3dgs独立后端。P3使用P2 sparse保留相机/leaf点→独立P3训练循环/Graphdeco→GeoQuery闭环→共享评估。不能把P2归入P1训练后端，也不能把P1循环结论自动套到P3。[组件影响范围](dependency_impact.json)已列明。

| 场景 | 统一train / validation / test | P2 full输入→最终关键帧 | sparse输入→最终关键帧 | P3真实GS监督帧 |
|---|---:|---:|---:|---:|
| Waymo-405841 |149 / 25 / 25|149→31|20→10|10|
| DL3DV-2 |229 / 38 / 39|229→19|11→11|11|
| Re10k-1 |209 / 35 / 35|209→6|10→5|5|

manifest逐一列出准确文件名、分辨率/内参、初始化参与帧、点贡献帧、父模型/生成来源及评估证据；缺少历史记录的字段明确标UNVERIFIED，例如COLMAP/P2未保存完整逐帧点贡献。输入声明与实际数据目录均仅含train，不含validation/test RGB；但完整历史文件访问与逐optimizer抽样轨迹未记录，不能声称做过运行时穷尽监控。P2全部历史GS监督帧及真实优化计数为UNVERIFIED。P1“30k”为iteration标签，源码推断单次完整运行29999次step，缺独立运行计数；P3有R0=7000、两轮各3000的counter。这些记录不足本身不判FAIL。 本轮36组仅覆盖实际主baseline与核心闭环；另存的SIMPLE_PINHOLE探索性消融和旧diagnostic目录未逐组纳入此次36组验收，其结果不能自动获得通过。三个场景的test分数此前已被多次查看，其中Re10k/Waymo已用于异常诊断与相机模型消融，因此应披露为已接触的测试场景，后续调参不能再称其为独立盲测。

**已记录配置的严格对照。** [configuration_comparison.json](configuration_comparison.json)在三个场景逐项确认P1优化器、种子、版本、保存的training_images列表及顺序等16项配置一致；三个场景C0/C1/C2第一轮的R0父checkpoint SHA256各自相同。此处证明记录及文件身份，不证明反序列化后的优化器/RNG恢复或每步样本一致。可复跑命令为 `python -B scripts/validation_stage01/check_configurations.py`。

**两套协议独立保存于[protocols.json](protocols.json)。** 以下两表不得合并。

| Project protocol（已有课程结果） | 信息限制与参考 |
|---|---|
| P1/P2/P3 | test RGB只供最终评估；不参与位姿、深度、Gaussian优化、曝光拟合或生成参考。参考位姿仅独立评估器可见。 |
| 对齐与指标 | 训练帧拟合一次Sim(3)，变换held-out相机；不按test分数选对齐。不加曝光拟合/mask/crop。逐图均值，LPIPS-Alex[-1,1]。 |
| 参考来源/单位 | Waymo是课程提供gt文件，具体传感器来源及米制尚未独立证实；DL3DV/Re10k为SfM非度量参考。ATE用各自reference单位，不跨场景直接平均。 |

| Official reproduction（本轮尚未完成） | 需遵循的独立口径 |
|---|---|
| 3DGS | 固定版本原生train/render/metrics；原生LPIPS-VGG及PNG口径。当前官方代码修复可能改变论文数字，须锁定匹配版本与设置。[官方说明](https://github.com/graphdeco-inria/gaussian-splatting) |
| VGGT / Ω | 确定官方benchmark、预处理和导出/BA配置，再做原始预测与适配对照。[VGGT官方入口](https://github.com/facebookresearch/vggt) |
| i3dgs | test_hold排除test图像的GS优化，但允许其位姿训练；原生曝光与当前项目reload不同。严格隔离项目结果不能称同协议复现。[官方参数](https://github.com/graphdeco-inria/i3dgs/blob/main/args.py) |
| GeoQuery | 官方gsplat及预计算参考深度；项目替换后端/深度/两轮调度需逐项验证。[官方仓库](https://github.com/Xiaoc7/GeoQuery) |

**首批实测结果。** 每项标准均先写入criteria，未按最终分数放宽；新失败日志也保留。

| 检查 | 实测 | 证据与边界 |
|---|---|---|
| 保存结果完整性/聚合 |36组、1188行通过；PSNR均值重算最大差{saved['max_mean_differences']['psnr_db']:.3g} dB，SSIM/LPIPS为0|[逐组](stage1_saved_artifacts/per_group.json)：图像哈希、精确test名单、无重复、有限值、均值。 |
| 同PNG的PSNR/SSIM |108对通过；最大PSNR差{cpu['max_implementation_abs_delta']['psnr_db']:.3g} dB，SSIM差0|[逐帧](stage1_metrics/cpu_v1/per_frame.json)，独立官方入口；P1/P3本来就调用官方SSIM，P2为独立实现。 |
| LPIPS-Alex / VGG |108对各通过；两者实现差均≤5.97e-8，重复差0|[Alex](stage1_metrics/gpu_v1/per_frame.json)、[VGG](stage1_metrics/vgg_v1/per_frame.json)。VGG的[-1,1]与官方metrics.py的[0,1]分别记录，不与Alex混名。 |
| 合成相机/预处理 |40/40通过|[CPU](stage1_camera_cpu/summary.json)：独立Hamilton、R(X-C)、投影、四元数符号、中心、半像素、crop/resize、OpenCV畸变参照。 |
| 3DGS加载/渲染 |9/9局部通过；解析像素误差≤{camera_pixels:.3g}px；同float32姿态居中控制RGB最大差{camera_rgb:.3g}|[逐组](stage1_camera_gpu_tracked_guard/summary.json)。官方参考不调用项目转换函数。3个真实居中COLMAP可直接对照；6个神经主点偏移约0.247–0.507px，stock无法表达，实际图像差只描述；居中反事实不冒充原相机。 |
| i3dgs相机/原生渲染 |6/6局部通过；RGB最大差{i3_max:.3g}、最大RMS{i3_rms:.3g}|[逐组](stage1_i3dgs_gpu/summary.json)。cut及重复稳定；6个模型nonleaf=0，仅静态leaf范围；曝光未验。 |

历史float指标与保存PNG另做描述性对照：抽样最大PSNR差0.002397 dB、SSIM差0.000691、LPIPS-Alex差0.006575；不能全归因于PNG量化，因为原始浮点张量未保存。脚本另含受控float→PNG实验用于隔离该构造输入的量化影响，未冒充旧渲染。此次数值差不支持将多dB崩分归因于被测指标公式，但未排除参考位姿、上游初始化或优化问题。

验证工具本身有两项修正：CPU张量转contiguous以适配官方PSNR的view，像素逐值不变；Git guard区分受跟踪源码与simple-knn未跟踪编译文件。原验证脚本、旧产品实现、旧结果及原数值阈值均未改。失败作业12939111/12939120/12939138与修正依据保存在[jobs](jobs/accounting.json)，不作为baseline FAIL。

**四维验收表。** PASS只对“有效范围”成立；N/A为该组件无完整benchmark概念或方法未运行。方法的实现检查UNVERIFIED不否认其局部组件PASS。[机器可读完整表](acceptance_table.json)另含所有证据路径。

{chr(10).join(table_lines)}

**旧结果如何处理。** 全部原始产物保留；36组图像身份、覆盖和算术汇总可信，可用于受限项目观察。需要官方VGG口径时只复评已保存PNG，不需训练；本轮108对验证样本不构成新的全场景均值。当前没有已证实必须重训或重渲染的分支，也没有已证实METHOD_FAILURE；这不代表训练正确。Re10k低分等异常仍待原生几何及真实训练量验证。所有方法的官方benchmark、上游适配、训练调度和完整比较资格仍有缺口，暂不能发布为完成论文级公平复现的最终表。

优先补三项证据：[预算明细](next_minimal_budget.json)。①共享GS同初始化单步+短训练调度/恢复；②i3dgs原生与严格协议各自的实际更新/曝光/bootstrap记录；③GeoQuery官方接口及固定生成图的等权/零权重控制。三项预计合计19–42 GPU分钟，硬分配上限60分钟，单作业≤15分钟；debug费用0，若另行使用0.58元/小时普通A40口径约0.18–0.41元，上限0.58元。此处只有预算，未提交。

额外COLMAP原生几何检查可先纯CPU5–15分钟；VGGT/Ω小批次预处理/预测链对照预计4–10 GPU分钟、上限15分钟。完整官方benchmark需先确定场景、已有数据与成本；超过30分钟或需大下载先报成本等待确认，不包含在已提交作业中。官方整包评估图约7GB、预训练模型约14GB，本轮未下载。[官方资产说明](https://github.com/graphdeco-inria/gaussian-splatting)

**本轮计算：{accounting['gpu_seconds_consumed']} GPU秒 = {accounting['gpu_hours_consumed']:.4f} GPU小时，费用0元，2 GPU小时预算尚余{accounting['gpu_seconds_remaining']/60:.2f} GPU分钟。** [Slurm原始记账](jobs/accounting.json)包含失败尝试；CPU下载VGG16为553433881字节，校验SHA256=397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0，权重只在HPC。逐次提交的排队/计算/导出及北京时间预估保存在jobs/*forecast*.json和stage0/submission.json。

可复跑入口均在 scripts/validation_stage01：manifest.py --hash-large；metric_checks.py --mode prepare，再metric_cpu_contiguous.py和metric_checks.py --mode gpu/vgg；camera_checks.py --mode cpu，再camera_gpu_tracked_guard.py；i3dgs_camera_checks.py --mode cpu/gpu；check_saved_outputs.py。GPU须通过HPC Slurm并使用对应run_python.sh或part2_run.sh环境。脚本拒绝覆盖现有证据；再次执行须先建立新的独立验证命名空间并重新冻结criteria，不能删除本次目录假装首次运行。build_report.py从保存证据生成本报告与机器表，不触发任何训练。
"""
    with (OUT / "REPORT.zh-CN.md").open("x", encoding="utf8") as stream:
        stream.write(report)
    print(json.dumps({"report": str(OUT / "REPORT.zh-CN.md"), "acceptance_rows": len(rows), "gpu_seconds": accounting["gpu_seconds_consumed"]}))

if __name__ == "__main__":
    main()
