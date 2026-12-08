"""Aggregate actual Part 1 artifacts, preserving missing/failed/blocked cells.

No scheduler calls, training, downloads, or inferred metric values occur here.
Run ``python -m p4.report`` after controller state changes. Plotting is optional
and uses only completed, non-diagnostic validation evaluations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile

from p4.common import ROOT, atomic_json, load_json, sha256

METHOD_LABELS = {"colmap": "COLMAP", "vggt": "VGGT", "vggt_omega": "VGGT-Ω"}
STATUS_LABELS = {
    "COMPLETE": "完成", "FINAL_METRICS_RECORDED": "最终指标已记录，部分运行证据缺失",
    "MEASURED_PROTOCOL_UNLOCKED": "已有测量，协议未锁定", "FAILED_INITIALIZATION": "初始化失败",
    "FAILED_TRAINING": "训练失败", "FAILED_EVALUATION": "评估失败", "INVALID_ARTIFACT": "结果文件校验失败",
    "ACTIVE": "排队或运行中", "TRAINING_PARTIAL": "训练有进度，尚未完成", "INITIALIZED": "初始化完成",
    "WAITING_FOR_INPUTS": "等待数据/权重/前序快照", "WAITING_FOR_DEPENDENCY": "等待前序阶段",
    "WAITING_FOR_PROTOCOL_LOCK": "等待协议锁定", "WAITING_FOR_JOB_SLOT": "等待资源名额",
    "FAILED_REQUIRES_INSPECTION": "失败，等待检查", "BLOCKED": "阻塞", "MISSING": "尚无运行结果",
    "SUBMITTED": "已提交", "UNKNOWN_SUBMISSION": "提交状态不明，需核验",
}


def _number(value, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if nonnegative and value < 0:
        return None
    return value


class Artifacts:
    """Read atomic JSON artifacts; record invalid files without inventing values."""

    def __init__(self, root):
        self.root = Path(root)
        self.evidence = {}
        self.errors = []

    def read(self, relative, expected_type=dict):
        path = self.root / relative
        if not path.is_file():
            return None
        try:
            value = load_json(path)
            if not isinstance(value, expected_type):
                raise ValueError(f"Expected a JSON {expected_type.__name__}")
            self.evidence[str(relative).replace("\\", "/")] = sha256(path)
            return value
        except (OSError, ValueError, TypeError) as error:
            self.errors.append({"path": str(relative).replace("\\", "/"), "error": str(error)})
            return None


def _validated_evaluation(artifacts, relative, iteration, split, prepared):
    """Accept complete same-split results only, with exact per-frame coverage."""
    summary = artifacts.read(relative / "summary.json")
    if not isinstance(summary, dict):
        return None
    try:
        if (summary.get("status") != "complete" or summary.get("diagnostic") is not False
                or summary.get("iteration") != iteration or summary.get("split") != split
                or summary.get("per_frame_alignment") is not False or summary.get("model_updated") is not False):
            raise ValueError("Not a completed non-diagnostic fixed-model evaluation for this iteration/split")
        per_frame = artifacts.read(relative / "per_frame.json", list)
        if not isinstance(per_frame, list) or not per_frame:
            raise ValueError("Missing per-frame metrics")
        if summary.get("per_frame_sha256") != sha256(artifacts.root / relative / "per_frame.json"):
            raise ValueError("Per-frame metrics checksum mismatch")
        names = [row["image_name"] for row in per_frame]
        if len(names) != len(set(names)):
            raise ValueError("Repeated held-out image names")
        metrics = summary["metrics"]
        if metrics.get("frames") != len(names):
            raise ValueError("Aggregate and per-frame coverage differ")
        if prepared:
            expected = {row["image_name"] for row in prepared["frames"] if row["split"] == split}
            if set(names) != expected or summary.get("data_protocol_hash") != prepared.get("protocol_hash"):
                raise ValueError("Evaluation differs from the locked processed RGB split/protocol")
        # Recompute cheap aggregates; do not repeatedly hash large PLY/RGB files.
        from p4.evaluate import aggregate_metrics
        aggregate = aggregate_metrics(per_frame, names)
        for key in ("psnr_db", "ssim", "lpips_alex"):
            actual = metrics.get(key)
            expected = aggregate[key]
            if expected is None:
                if actual is not None or metrics.get("psnr_infinite") is not True:
                    raise ValueError("Infinite PSNR representation is inconsistent")
            elif _number(actual) is None or not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9):
                raise ValueError("Aggregate does not match measured per-frame metrics")
        pose = summary.get("pose_metrics", {})
        if any(_number(pose.get(key), True) is None for key in ("ate_rmse", "rotation_mean_deg")):
            raise ValueError("Missing or nonfinite fixed-alignment pose metrics")
        return summary
    except (KeyError, TypeError, ValueError, OSError) as error:
        artifacts.errors.append({"path": str(relative / "summary.json").replace("\\", "/"), "error": str(error)})
        return None


def _stage_outcome(controller, name):
    outcome = controller.get("stages", {}).get(name)
    if isinstance(outcome, dict):
        return outcome.get("status", "BLOCKED"), outcome
    return outcome, None


def _one_run(artifacts, scene, method, config, controller):
    path = Path("runs/part1") / scene / method
    start_errors = len(artifacts.errors)
    complete = artifacts.read(path / "init_complete.json") or {}
    failed = artifacts.read(path / "init_failed.json") or {}
    timing = artifacts.read(path / "timing.json") or {}
    registration = artifacts.read(path / "registration.json") or {}
    training = artifacts.read(path / "gs/training_status.json") or {}
    protocol = artifacts.read(path / "gs/training_protocol.json") or {}
    initialization = artifacts.read(path / "dataset/manifest.json") or {}
    prepared = artifacts.read(Path("data/prepared") / scene / "manifest.json")
    reference_verification = artifacts.read(Path("data/prepared") / scene / "reference_verification.json")
    final_iteration = config["gs_iterations"]
    final_folder = path / f"gs/evaluation/test/iteration_{final_iteration}"
    final = _validated_evaluation(artifacts, final_folder, final_iteration, "test", prepared)
    evaluation_failure = artifacts.read(final_folder / "failure.json") or {}
    validation = []
    for iteration in config["snapshot_iterations"]:
        folder = path / f"gs/evaluation/validation/iteration_{iteration}"
        value = _validated_evaluation(artifacts, folder, iteration, "validation", prepared)
        if value:
            validation.append({"iteration": iteration,
                               "training_seconds": _number(value.get("training_elapsed_seconds"), True),
                               "metrics": value["metrics"], "source": (folder / "summary.json").as_posix(),
                               "pose_metrics": value.get("pose_metrics")})
    pose = final.get("pose_metrics") if final else validation[-1]["pose_metrics"] if validation else None
    if not pose:
        # Pose metrics are published before image rendering; keep that origin
        # explicit when image evaluation failed or is still running.
        candidates = [final_folder] + [path / f"gs/evaluation/validation/iteration_{i}"
                                      for i in reversed(config["snapshot_iterations"])]
        for folder in candidates:
            value = artifacts.read(folder / "pose_metrics.json")
            if value and _number(value.get("ate_rmse"), True) is not None:
                pose = value
                break
    initialized = complete.get("status") == "complete" and complete.get("diagnostic") is not True
    trained = training.get("status") == "complete" and training.get("iteration") == final_iteration and training.get("diagnostic") is not True
    stem = scene.lower().replace("-", "") + "_" + method
    stage = ("init_" + stem) if not initialized else ("train_" + stem) if not trained else "test_" + stem
    scheduler_status, scheduler_detail = _stage_outcome(controller, stage)
    errors = artifacts.errors[start_errors:]
    coverage = registration or complete
    denominator = coverage.get("input_frames")
    registered = coverage.get("registered_frames")
    ratio = (registered / denominator if isinstance(registered, int) and isinstance(denominator, int)
             and denominator > 0 and 0 <= registered <= denominator else None)
    complete_evidence = (ratio is not None and timing.get("status") == "complete"
                         and _number(timing.get("total_wall_seconds"), True) is not None
                         and _number(training.get("training_seconds"), True) is not None)
    if final and initialized and trained and complete_evidence:
        status = "COMPLETE" if config.get("status") == "locked" else "MEASURED_PROTOCOL_UNLOCKED"
    elif final:
        status = "FINAL_METRICS_RECORDED"
    elif failed and not initialized:
        status = "FAILED_INITIALIZATION"
    elif training.get("status") == "failed":
        status = "FAILED_TRAINING"
    elif evaluation_failure and trained:
        status = "FAILED_EVALUATION"
    elif errors:
        status = "INVALID_ARTIFACT"
    elif scheduler_status:
        status = scheduler_status
    elif training.get("iteration", training.get("last_completed_iteration", 0)):
        status = "TRAINING_PARTIAL"
    elif initialized:
        status = "INITIALIZED"
    else:
        status = "MISSING"
    return {"scene": scene, "method": method, "path": path.as_posix(), "status": status,
            "status_zh": STATUS_LABELS.get(status, status), "initialized": initialized, "trained": trained,
            "final_evaluated": final is not None, "fully_complete": status == "COMPLETE",
            "initialization_wall_seconds": _number(timing.get("total_wall_seconds"), True),
            "initialization_timing_status": timing.get("status"),
            "registration": {"registered_frames": registered, "input_frames": denominator, "rate": ratio,
                             "missing_names": coverage.get("missing_names")},
            "pose_metrics": pose, "final_metrics": final.get("metrics") if final else None,
            "final_iteration": final_iteration, "training_iteration": training.get("iteration", training.get("last_completed_iteration")),
            "training_seconds": _number(training.get("training_seconds"), True),
            "training_elapsed_at_final_snapshot": _number(final.get("training_elapsed_seconds"), True) if final else None,
            "validation_convergence": validation, "scheduler_stage": stage,
            "scheduler_status": scheduler_status, "scheduler_detail": scheduler_detail,
            "failure": failed if failed and not initialized else training if training.get("status") == "failed"
                       else evaluation_failure if evaluation_failure and not final else None,
            "artifact_errors": errors, "training_protocol_hash": protocol.get("protocol_hash"),
            "data_protocol_hash": prepared.get("protocol_hash") if prepared else initialization.get("protocol_hash"),
            "initialization_config_sha256": initialization.get("config_sha256"),
            "reference_verification": reference_verification,
            "final_summary_path": (final_folder / "summary.json").as_posix() if final else None}


def _plots(root, runs, directory, enabled):
    if not enabled:
        return {"status": "disabled", "files": []}
    if not any(row["validation_convergence"] for row in runs):
        return {"status": "no_completed_validation_measurements", "files": []}
    if importlib.util.find_spec("matplotlib") is None:
        return {"status": "matplotlib_unavailable", "required_dependency": "matplotlib>=3.8,<4", "files": []}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        styles = {"colmap": "#355C7D", "vggt": "#C06C84", "vggt_omega": "#3C8D74"}
        for scene in sorted({row["scene"] for row in runs}):
            selected = [row for row in runs if row["scene"] == scene and row["validation_convergence"]]
            if not selected:
                continue
            figure, axes = plt.subplots(3, 2, figsize=(10, 9), constrained_layout=True)
            any_points = False
            for row_index, (metric, label) in enumerate((("psnr_db", "PSNR (dB)"), ("ssim", "SSIM"), ("lpips_alex", "LPIPS (Alex)"))):
                for run in selected:
                    values = run["validation_convergence"]
                    for column, x_key in enumerate(("iteration", "training_seconds")):
                        valid = [v for v in values if _number(v.get(x_key), True) is not None and _number(v["metrics"].get(metric)) is not None]
                        if not valid:
                            continue
                        any_points = True
                        axes[row_index, column].plot([v[x_key] for v in valid], [v["metrics"][metric] for v in valid],
                                                    marker="o", linewidth=1.5, color=styles.get(run["method"]),
                                                    label=METHOD_LABELS.get(run["method"], run["method"]))
                for column in range(2):
                    axes[row_index, column].set_ylabel(label)
                    axes[row_index, column].set_xlabel("Iteration" if column == 0 else "Measured training time (s)")
                    axes[row_index, column].grid(alpha=.2)
                    if axes[row_index, column].has_data():
                        axes[row_index, column].legend(frameon=False)
            figure.suptitle(f"{scene}: held-out validation convergence\nMeasured checkpoints only; final test metrics are excluded")
            if any_points:
                path = directory / f"convergence_{scene}.png"
                temporary = path.with_name(path.stem + ".partial.png")
                figure.savefig(temporary, dpi=180)
                os.replace(temporary, path)
                files.append(path.relative_to(root).as_posix())
            plt.close(figure)
        return {"status": "generated" if files else "no_finite_validation_measurements", "files": files}
    except Exception as error:
        return {"status": "plotting_failed", "error": str(error), "files": []}


def collect(root=ROOT, plots=True):
    root = Path(root).resolve()
    artifacts = Artifacts(root)
    config = artifacts.read(Path("configs/part1.json"))
    if not isinstance(config, dict):
        raise ValueError("A valid configs/part1.json is required")
    if not config.get("scenes") or not config.get("initializers") or not isinstance(config.get("gs_iterations"), int):
        raise ValueError("Part 1 config lacks its scene/method/iteration grid")
    controller = artifacts.read(Path("logs/controller_status.json")) or {}
    vendor = artifacts.read(Path("configs/vendor-lock.json")) or {}
    budget = artifacts.read(Path("logs/budget_ledger.json"))
    runs = [_one_run(artifacts, scene, method, config, controller)
            for scene in config["scenes"] for method in config["initializers"]]
    coverage = {"expected_runs": len(runs), **{key: sum(bool(row[key]) for row in runs)
                 for key in ("initialized", "trained", "final_evaluated", "fully_complete")},
                "validation_measurements": sum(len(row["validation_convergence"]) for row in runs)}
    method_means = {}
    # Cross-scene image quality means are reported only with every configured
    # scene complete for that method. Pose ATE is never averaged across scales.
    for method in config["initializers"]:
        rows = [row for row in runs if row["method"] == method]
        if rows and all(row["fully_complete"] for row in rows):
            values = [row["final_metrics"] for row in rows]
            infinite = any(value.get("psnr_infinite") for value in values)
            method_means[method] = {"scenes": len(rows), "aggregation": "equal_weight_per_scene",
                                    "psnr_db": None if infinite else sum(v["psnr_db"] for v in values) / len(values),
                                    "psnr_infinite": infinite,
                                    "ssim": sum(v["ssim"] for v in values) / len(values),
                                    "lpips_alex": sum(v["lpips_alex"] for v in values) / len(values)}
    money = None
    if isinstance(budget, dict):
        try:
            jobs = budget.get("jobs", [])
            actual = [float(j["cost_actual_cny"]) for j in jobs if j.get("cost_actual_cny") is not None]
            outstanding = [float(j.get("cost_reserved_cny", 0)) for j in jobs if j.get("cost_actual_cny") is None]
            if any(not math.isfinite(value) or value < 0 for value in actual + outstanding):
                raise ValueError("Invalid monetary value")
            money = {"scope": "all_jobs_in_project_budget_ledger", "settled_actual_cny": round(sum(actual), 2),
                     "outstanding_reserved_cny": round(sum(outstanding), 2)}
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            artifacts.errors.append({"path": "logs/budget_ledger.json", "error": str(error)})
    chart_result = _plots(root, runs, root / "runs/part1/figures", plots)
    return {"schema_version": 1, "updated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "timezone": "Asia/Shanghai", "coverage": coverage,
            "all_configured_runs_complete": bool(runs) and coverage["fully_complete"] == len(runs),
            "protocol": {"name": config.get("protocol_name"), "status": config.get("status"),
                         "config_sha256": artifacts.evidence.get("configs/part1.json"), "seed": config.get("seed"),
                         "target_iterations": config["gs_iterations"], "snapshot_iterations": config["snapshot_iterations"],
                         "image_long_edge": config.get("image_long_edge"), "evaluation": config.get("evaluation"),
                         "split": config.get("split"), "gs": config.get("gs")},
            "vendor_pins": vendor, "runs": runs, "complete_method_means": method_means,
            "plots": chart_result, "budget": money, "controller_status": controller.get("status"),
            "artifact_sha256": artifacts.evidence, "artifact_errors": artifacts.errors,
            "limitations": ["Only on-disk measurements are aggregated; missing cells are not estimated.",
                            "A complete grid means the configured single-seed scene/method grid, not unrun ablations.",
                            "Validation convergence and final test quality are kept separate.",
                            "ATE is in each scene's reference units; no cross-scene ATE mean is computed."]}


def _fmt(value, digits=3):
    return "—" if _number(value) is None else f"{value:.{digits}f}"


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(summary, root, destination):
    coverage, protocol = summary["coverage"], summary["protocol"]
    def link(relative, label):
        target = Path(os.path.relpath(Path(root) / relative, Path(destination).parent)).as_posix()
        return f"[{label}]({target})"
    lines = ["# Part 1 实测结果", "", f"更新时间：{summary['updated_at']}（Asia/Shanghai）。", "",
             f"配置矩阵共 **{coverage['expected_runs']}** 组；初始化完成 **{coverage['initialized']}** 组，"
             f"训练完成 **{coverage['trained']}** 组，最终测试评估通过 **{coverage['final_evaluated']}** 组，"
             f"协议锁定且全部证据齐全 **{coverage['fully_complete']}** 组。", ""]
    if coverage["fully_complete"] == 0:
        lines += ["**当前没有完整完成的正式实验组，不能据此声称 Part 1 已完成或比较最终方法优劣。**", ""]
    elif not summary["all_configured_runs_complete"]:
        lines += ["**当前矩阵尚未齐全；空白项保留为缺失，不用已完成子集代替完整比较。**", ""]
    lines += ["“—”表示没有可核验的测量值。训练时间是记录的累计优化时间；初始化耗时是实际 wall time。"
              "ATE 单位随场景参考轨迹变化，不能直接将不同场景的 ATE 平均。", "",
              "| 场景 | 方法 | 状态 | 初始化 / s | 注册数 / 输入数 | ATE RMSE | 旋转误差 / ° | 最终 PSNR / dB | SSIM | LPIPS-Alex | 训练 / s |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["runs"]:
        pose, metrics = row["pose_metrics"] or {}, row["final_metrics"] or {}
        registration = row["registration"]
        count = (f"{registration['registered_frames']}/{registration['input_frames']}"
                 if registration["rate"] is not None else "—")
        psnr = "∞" if metrics.get("psnr_infinite") else _fmt(metrics.get("psnr_db"))
        values = [row["scene"], METHOD_LABELS.get(row["method"], row["method"]), row["status_zh"],
                  _fmt(row["initialization_wall_seconds"], 2), count, _fmt(pose.get("ate_rmse"), 5),
                  _fmt(pose.get("rotation_mean_deg")), psnr, _fmt(metrics.get("ssim"), 4),
                  _fmt(metrics.get("lpips_alex"), 4), _fmt(row["training_seconds"], 2)]
        lines.append("| " + " | ".join(_cell(v) for v in values) + " |")
    lines += ["", "## 协议与可复现信息", "",
              f"- 配置协议：`{protocol['name']}`；状态：`{protocol['status']}`。",
              f"- 配置 SHA-256：`{protocol['config_sha256']}`。",
              f"- 随机种子：`{protocol['seed']}`；目标：`{protocol['target_iterations']}` iterations；预处理长边：`{protocol['image_long_edge']}`。",
              "- 每个模型用注册成功的训练相机拟合一次 Sim3，再在共同的独立测试参考视角渲染；没有逐测试帧对齐。",
              "- 收敛点来自 validation；主表最终质量来自 test。诊断 smoke 指标不进入本表。",
              "- 注册失败帧保留在分母中。Re10k 参考方向必须有成功且绑定原始文件哈希的独立验证。",
              "- 本页覆盖当前配置的单随机种子矩阵；尚未运行的重复实验和消融不计为完成。", "",
              "| 上游实现 | 固定提交 |", "|---|---|"]
    for name, pin in summary["vendor_pins"].items():
        lines.append(f"| {_cell(name)} | `{pin.get('commit', '未记录') if isinstance(pin, dict) else _cell(pin)}` |")
    if not summary["vendor_pins"]:
        lines.append("| 尚无可读取的锁定记录 | — |")
    lines += ["", "## 收敛与运行证据", "",
              f"已通过校验的正式 validation 测点：**{coverage['validation_measurements']}**。图仅连接真实测点，不插入预测或补齐缺失迭代。", ""]
    for path in summary["plots"]["files"]:
        lines.append("!" + link(path, Path(path).stem))
        lines.append("")
    if not summary["plots"]["files"]:
        plot_messages = {"no_completed_validation_measurements": "尚无完整 validation 测量，未生成收敛图。",
                         "matplotlib_unavailable": "当前环境没有 matplotlib，指标已汇总；安装 matplotlib>=3.8,<4 后可生成收敛图。",
                         "disabled": "本次调用关闭绘图。", "no_finite_validation_measurements": "没有可绘制的有限数值测点。"}
        lines += [plot_messages.get(summary["plots"]["status"], "绘图失败，详见 summary.json 的 plots.error。"), ""]
    for row in summary["runs"]:
        label = f"{row['scene']} / {METHOD_LABELS.get(row['method'], row['method'])}"
        evidence = link(row["final_summary_path"], "最终评估") if row["final_summary_path"] else "最终评估尚缺失"
        details = f"- **{label}**：{row['status_zh']}；{evidence}"
        if row["training_iteration"] is not None:
            details += f"；训练进度 {row['training_iteration']}/{row['final_iteration']}"
        if row["scheduler_detail"]:
            details += "；调度原因 " + _cell(row["scheduler_detail"].get("reason", row["scheduler_detail"].get("status")))
        if row["failure"]:
            details += "；错误 " + _cell(row["failure"].get("message", row["failure"].get("error", row["failure"].get("status"))))
        lines.append(details + "。")
    if summary["artifact_errors"]:
        lines += ["", "校验问题：", ""]
        lines.extend(f"- `{_cell(error['path'])}`：{_cell(error['error'])}" for error in summary["artifact_errors"])
    if summary["budget"]:
        costs = summary["budget"]
        lines += ["", f"项目账本已结算费用 **¥{costs['settled_actual_cny']:.2f}**，未结算预留 **¥{costs['outstanding_reserved_cny']:.2f}**。"
                  "该口径包含项目环境准备、诊断和控制器等已登记作业，不等于 Part 1 GPU 训练单项费用。"]
    lines += ["", link("runs/part1/summary.json", "完整机器可读汇总与证据哈希") + "。", ""]
    return "\n".join(lines)


def _atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def report(root=ROOT, plots=True):
    root = Path(root).resolve()
    summary = collect(root, plots=plots)
    document = root / "docs/PART1_RESULTS.zh-CN.md"
    atomic_json(root / "runs/part1/summary.json", summary)
    _atomic_text(document, markdown(summary, root, document))
    return {"status": "reported", "coverage": summary["coverage"], "plots": summary["plots"],
            "markdown": str(document), "json": str(root / "runs/part1/summary.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(report(args.root, plots=not args.no_plots), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
