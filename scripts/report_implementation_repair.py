"""Report the isolated SIMPLE_PINHOLE calibration ablation from measured evidence.

Reuses Part 1's per-frame validation, never changes the baseline report, and
does not submit jobs or estimate absent measurements. Large PLY/RGB hashes
remain the evaluator's responsibility; this report checks their JSON receipts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p4.common import ROOT, atomic_json, sha256
from p4.report import Artifacts, _atomic_text, _fmt, _number, _one_run, _validated_evaluation

CONFIG = Path("configs/part1_simple_pinhole.json")
CONFIG_SHA256 = "e5599a84c3aeef67c02847fede0cb2c54570f9b9014dc95f49b1aeef76b6d378"
RUNS = Path("runs/part1_simple_pinhole")


def repair_run(artifacts, scene, config):
    path = RUNS / scene / "colmap"
    start_errors = len(artifacts.errors)
    initialized = artifacts.read(path / "init_complete.json") or {}
    manifest = artifacts.read(path / "dataset/manifest.json") or {}
    timing = artifacts.read(path / "timing.json") or {}
    training = artifacts.read(path / "gs/training_status.json") or {}
    protocol = artifacts.read(path / "gs/training_protocol.json") or {}
    run_config = artifacts.read(path / "gs/run_config.json") or {}
    prepared = artifacts.read(Path("data/prepared") / scene / "manifest.json")
    target = config["gs_iterations"]

    def error(relative, message):
        artifacts.errors.append({"path": relative.as_posix(), "error": message})

    init_ok = initialized.get("status") == "complete" and initialized.get("diagnostic") is False
    if init_ok:
        manifest_path = path / "dataset/manifest.json"
        if (not manifest or manifest.get("config_sha256") != CONFIG_SHA256
                or manifest.get("diagnostic") is not False or manifest.get("split") != "train"
                or initialized.get("dataset_manifest_sha256") != artifacts.evidence.get(manifest_path.as_posix())):
            error(manifest_path, "Initialization is not bound to this repair config/train manifest")
            init_ok = False
    train_ok = (training.get("status") == "complete" and training.get("iteration") == target
                and training.get("target_iterations") == target and training.get("diagnostic") is False)
    if train_ok:
        if (not init_ok or not protocol.get("protocol_hash")
                or protocol.get("dataset_manifest_sha256") != initialized.get("dataset_manifest_sha256")
                or protocol.get("frames") != manifest.get("frames")
                or protocol.get("seed") != config["seed"] or protocol.get("iterations") != target
                or protocol.get("diagnostic") is not False
                or run_config.get("dataset_fingerprint") != protocol.get("dataset_fingerprint")
                or not protocol.get("dataset_fingerprint")):
            error(path / "gs/training_protocol.json", "Training does not match the repair initialization/protocol")
            train_ok = False

    def evaluation(split, iteration):
        folder = path / "gs/evaluation" / split / f"iteration_{iteration}"
        if not prepared:
            if (artifacts.root / folder / "summary.json").exists():
                error(folder / "summary.json", "Prepared split manifest is required to validate coverage")
            return None
        value = _validated_evaluation(artifacts, folder, iteration, split, prepared)
        if value is None:
            return None
        metadata = artifacts.read(path / f"gs/point_cloud/iteration_{iteration}/metadata.json") or {}
        inputs = value.get("inputs", {})
        if (not init_ok or not protocol.get("protocol_hash")
                or metadata.get("iteration") != iteration or metadata.get("diagnostic") is not False
                or metadata.get("protocol_hash") != protocol.get("protocol_hash")
                or inputs.get("training_protocol_hash") != protocol.get("protocol_hash")
                or not metadata.get("ply_sha256") or inputs.get("ply_sha256") != metadata["ply_sha256"]):
            error(folder / "summary.json", "Evaluation is not bound to a matching repair snapshot/protocol")
            return None
        return value

    validation = []
    for iteration in config["snapshot_iterations"]:
        value = evaluation("validation", iteration)
        if value:
            validation.append({"iteration": iteration, "metrics": value["metrics"],
                               "source": (path / f"gs/evaluation/validation/iteration_{iteration}/summary.json").as_posix()})
    final = evaluation("test", target)
    registered, attempted = initialized.get("registered_frames"), initialized.get("input_frames")
    coverage_ok = (type(registered) is int and type(attempted) is int
                   and attempted > 0 and 0 <= registered <= attempted)
    evidence_ok = (coverage_ok and timing.get("status") == "complete"
                   and _number(timing.get("total_wall_seconds"), True) is not None
                   and _number(training.get("training_seconds"), True) is not None)
    errors = artifacts.errors[start_errors:]
    complete = (init_ok and train_ok and final is not None and evidence_ok and not errors
                and len(validation) == len(config["snapshot_iterations"]))
    failed = (training.get("status") == "failed" or
              bool(artifacts.read(path / "init_failed.json")) and not init_ok)
    status = "COMPLETE" if complete else "INVALID_ARTIFACT" if errors else "FAILED" if failed else "PENDING"
    return {"scene": scene, "method": "colmap", "variant": "SIMPLE_PINHOLE", "path": path.as_posix(),
            "status": status, "initialized": init_ok, "trained": train_ok,
            "final_evaluated": final is not None, "fully_complete": bool(complete),
            "training_iteration": training.get("iteration", training.get("last_completed_iteration")),
            "registration": {"registered_frames": registered, "input_frames": attempted},
            "initialization_wall_seconds": _number(timing.get("total_wall_seconds"), True),
            "training_seconds": _number(training.get("training_seconds"), True),
            "final_metrics": final["metrics"] if final else None,
            "pose_metrics": final["pose_metrics"] if final else None,
            "data_protocol_hash": final.get("data_protocol_hash") if final else None,
            "metric_protocol": final.get("metric_protocol") if final else None,
            "training_protocol_hash": protocol.get("protocol_hash"),
            "validation_convergence": validation, "artifact_errors": errors,
            "final_summary_path": (path / f"gs/evaluation/test/iteration_{target}/summary.json").as_posix() if final else None}


def collect(root=ROOT):
    artifacts = Artifacts(Path(root).resolve())
    config = artifacts.read(CONFIG)
    baseline_config = artifacts.read(Path("configs/part1.json"))
    if (not config or artifacts.evidence.get(CONFIG.as_posix()) != CONFIG_SHA256
            or config.get("status") != "locked" or not baseline_config
            or config.get("baseline_config_sha256") != artifacts.evidence.get("configs/part1.json")):
        raise ValueError("Both locked repair config and its original baseline hash are required")
    runs, comparisons = [], []
    for scene in config["scenes"]:
        repair = repair_run(artifacts, scene, config)
        baseline = _one_run(artifacts, scene, "colmap", baseline_config, {})
        baseline_summary = artifacts.read(Path(baseline["final_summary_path"])) if baseline["final_summary_path"] else None
        compatible = bool(repair["final_evaluated"] and baseline["final_evaluated"]
                          and repair["data_protocol_hash"] == baseline["data_protocol_hash"]
                          and repair["metric_protocol"] is not None and baseline_summary
                          and repair["metric_protocol"] == baseline_summary.get("metric_protocol"))
        delta = None
        if compatible:
            delta = {key: (repair["final_metrics"][key] - baseline["final_metrics"][key]
                           if _number(repair["final_metrics"].get(key)) is not None
                           and _number(baseline["final_metrics"].get(key)) is not None else None)
                     for key in ("psnr_db", "ssim", "lpips_alex")}
        comparisons.append({"scene": scene, "baseline_status": baseline["status"],
                            "baseline_final_metrics": baseline["final_metrics"],
                            "baseline_pose_metrics": baseline["pose_metrics"],
                            "baseline_source": baseline["final_summary_path"],
                            "baseline_artifact_errors": baseline["artifact_errors"],
                            "repair_status": repair["status"], "same_data_and_metric_protocol": compatible,
                            "delta_repair_minus_baseline": delta})
        runs.append(repair)
    coverage = {"expected_runs": len(runs), "expected_validation_measurements": len(runs) * len(config["snapshot_iterations"]),
                **{key: sum(bool(row[key]) for row in runs)
                   for key in ("initialized", "trained", "final_evaluated", "fully_complete")},
                "validation_measurements": sum(len(row["validation_convergence"]) for row in runs)}
    return {"schema_version": 1, "updated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "variant": "COLMAP SIMPLE_PINHOLE calibration-prior ablation", "config_sha256": CONFIG_SHA256,
            "baseline_config_sha256": config["baseline_config_sha256"], "coverage": coverage,
            "all_configured_runs_complete": coverage["fully_complete"] == len(runs),
            "runs": runs, "comparisons": comparisons, "artifact_sha256": artifacts.evidence,
            "artifact_errors": artifacts.errors,
            "limitations": ["Single-seed controlled ablation; original PINHOLE results remain intact.",
                            "No absent or pending measurement is estimated.",
                            "Deltas require matching held-out data and metric protocols.",
                            "Large PLY/RGB files are verified during evaluation, not rehashed by this report."]}


def markdown(summary):
    c = summary["coverage"]
    lines = ["# Part 1：COLMAP 相机模型消融", "", f"更新时间：{summary['updated_at']}（北京时间）。", "",
             "此变体将 COLMAP 自标定由 PINHOLE（分别估计 fx、fy）约束为 SIMPLE_PINHOLE（单一焦距）。"
             "输入图像、划分、种子与 30,000 步 3DGS 预算保持一致；原始结果保留。", "",
             f"初始化 {c['initialized']}/{c['expected_runs']}；训练 {c['trained']}/{c['expected_runs']}；"
             f"validation {c['validation_measurements']}/{c['expected_validation_measurements']}；"
             f"最终 test {c['final_evaluated']}/{c['expected_runs']}；证据完整 {c['fully_complete']}/{c['expected_runs']}。", "",
             "PENDING 表示尚未完成；“—”表示尚无通过校验的测量。Δ = 新变体 − 原始 COLMAP；"
             "PSNR/SSIM 越高越好，LPIPS 越低越好。", "",
             "| 场景 | 版本 | 状态 | PSNR ↑ | SSIM ↑ | LPIPS-Alex ↓ | ATE ↓ | 旋转误差 ° ↓ |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row, comparison in zip(summary["runs"], summary["comparisons"]):
        for version, status, metrics, pose in [
            ("原始 PINHOLE", comparison["baseline_status"], comparison["baseline_final_metrics"], comparison["baseline_pose_metrics"]),
            ("SIMPLE_PINHOLE", row["status"], row["final_metrics"], row["pose_metrics"]),
        ]:
            metrics, pose = metrics or {}, pose or {}
            psnr = "∞" if metrics.get("psnr_infinite") else _fmt(metrics.get("psnr_db"))
            lines.append(f"| {row['scene']} | {version} | {status} | {psnr} | {_fmt(metrics.get('ssim'), 4)} | "
                         f"{_fmt(metrics.get('lpips_alex'), 4)} | {_fmt(pose.get('ate_rmse'), 5)} | {_fmt(pose.get('rotation_mean_deg'))} |")
        delta = comparison["delta_repair_minus_baseline"] or {}
        lines.append(f"| {row['scene']} | Δ | {'同协议实测' if delta else '待比较'} | {_fmt(delta.get('psnr_db'))} | "
                     f"{_fmt(delta.get('ssim'), 4)} | {_fmt(delta.get('lpips_alex'), 4)} | — | — |")
    lines += ["", "## 证据与边界", "",
              f"- 修复配置 SHA-256：`{summary['config_sha256']}`。",
              "- 表中最终画质来自 test；收敛数据独立保存在 JSON 的 validation_convergence 字段。",
              "- ATE 使用各场景参考坐标单位，不跨场景平均。单一种子及三个场景不足以推断普遍优越性。",
              "- 调整相机模型是否有效，以实测增减为准；低分不会被隐藏或替换为估算值。",
              "- [完整汇总与逐文件 SHA-256](../runs/part1_simple_pinhole/summary.json)。"]
    for row in summary["runs"]:
        if row["final_summary_path"]:
            lines.append(f"- [{row['scene']} 新变体原始 test 指标](../{row['final_summary_path']})。")
    if summary["artifact_errors"]:
        lines += ["", "## 文件校验异常", ""]
        lines += [f"- `{error['path']}`：{error['error']}" for error in summary["artifact_errors"]]
    return "\n".join(lines) + "\n"


def report(root=ROOT):
    root = Path(root).resolve()
    summary = collect(root)
    output = root / RUNS / "summary.json"
    document = root / "docs/PART1_CALIBRATION_ABLATION.zh-CN.md"
    atomic_json(output, summary)
    _atomic_text(document, markdown(summary))
    return {"status": "reported", "coverage": summary["coverage"], "json": str(output), "markdown": str(document)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(report(parser.parse_args().root), ensure_ascii=False, indent=2))
