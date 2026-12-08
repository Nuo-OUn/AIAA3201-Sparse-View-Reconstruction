"""Verify render-only evidence and publish a separate Stage 1 supplement."""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.evaluate import aggregate_metrics
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def verify_training(path, expected_names, model_hashes):
    summary = load_json(path / "summary.json")
    frames = load_json(path / "per_frame.json")
    assert summary["status"] == "complete" and summary["model_updated"] is False
    assert summary["inputs"]["model_hashes"] == model_hashes
    assert sha256(path / "per_frame.json") == summary["per_frame_sha256"]
    assert summary["metrics"] == aggregate_metrics(frames, expected_names)
    for row in frames:
        render = (path / row["render_path"]).resolve()
        assert render.is_relative_to(path.resolve()) and sha256(render) == row["render_sha256"]
    return {"metrics": summary["metrics"], "source": str(path.relative_to(ROOT)),
            "summary_sha256": sha256(path / "summary.json"), "scope": summary["inputs"]["scope"]}


def triple(metrics):
    return "%.3f / %.4f / %.4f" % (metrics["psnr_db"], metrics["ssim"], metrics["lpips_alex"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wait-seconds", type=int, default=0)
    args = p.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while not all((OUT / "batches" / part / "complete.json").exists() for part in ("part1", "part2", "part3")):
        if time.monotonic() >= deadline:
            raise RuntimeError("Batches are not all complete; no final table published")
        if list((OUT / "batches").glob("*/failed.json")):
            raise RuntimeError("A batch failed; inspect its evidence instead of publishing an incomplete table")
        time.sleep(15)
    plan = load_json(OUT / "plan.json")
    registry = ROOT / "runs/baseline_practical_closure_20261011/release_v1/result_registry.json"
    assert sha256(registry) == plan["registry_sha256"]
    for name, digest in plan["source_sha256"].items():
        assert sha256(ROOT / name) == digest, name
    rows = []
    for case in plan["cases"]:
        base = Path(case["base"])
        for name, digest in case["model_hashes"].items():
            path = (base / "model" / name if case["native"] else
                    base / "point_cloud" / ("iteration_" + str(case["iteration"])) / name)
            assert sha256(path) == digest, str(path)
        directory = OUT / "cases" / case["id"]
        done = load_json(directory / "complete.json")
        assert done["model_hashes"] == case["model_hashes"]
        registered_names = [r["image_name"] for r in load_json(directory / "train_registered/per_frame.json")]
        assert set(registered_names) <= set(case["input_names"])
        registered = verify_training(directory / "train_registered", registered_names, case["model_hashes"])
        all_input = verify_training(directory / "train_input_reference", case["input_names"], case["model_hashes"])
        if case["needs_validation"]:
            validation_path = directory / "validation_approved/summary.json"
            raw = load_json(Path(done["validation"]["source"]) / "summary.json")
            assert raw["diagnostic"] is False and raw["model_updated"] is False
            measured = raw["inputs"]["native_model_sha256"] if case["native"] else {"point_cloud.ply": raw["inputs"]["ply_sha256"]}
            assert measured == case["model_hashes"]
        else:
            validation_path = ROOT / case["previous_validation"]["approved_summary"]
        validation = load_json(validation_path)
        assert validation["split"] == "validation" and validation["status"] == "complete"
        assert validation["evaluation_protocol_sha256"] == sha256(ROOT / "configs/evaluation_protocols/content_disjoint_validation_v1.json")
        old_test = load_json(ROOT / case["previous_test"]["source_summary"])
        assert old_test["metrics"] == case["previous_test"]["metrics"]
        rows.append({"id": case["id"], "part": case["part"], "scene": case["scene"], "label": case["label"],
                     "selected_model": case["base"], "model_hashes": case["model_hashes"], "seed": case["seed"],
                     "n_seeds": 1, "seed_standard_deviation": None,
                     "registered_frames": len(registered_names), "original_input_frames": len(case["input_names"]),
                     "train_registered": registered, "train_input_reference": all_input,
                     "validation": {"metrics": validation["metrics"], "source": str(validation_path.relative_to(ROOT)),
                                    "summary_sha256": sha256(validation_path), "reused": not case["needs_validation"]},
                     "test": case["previous_test"], "historical_loss": case["historical_loss"]})
    completed = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
    seconds = sum(load_json(OUT / "batches" / part / "complete.json")["elapsed_seconds"] for part in ("part1", "part2", "part3"))
    result = {"status": "complete", "completed_beijing": completed,
              "stage": 1, "model_selection_unchanged": True, "frozen_test_results_unchanged": True,
              "new_training": False, "new_validation_models": 15, "training_models": 24,
              "raw_native_loss_recovered": False, "GPU_batch_elapsed_seconds": seconds, "cost_cny": 0,
              "plan_sha256": sha256(OUT / "plan.json"), "rows": rows}
    target = OUT / "result_table.json"
    if target.exists():
        raise FileExistsError("Retain completed supplement; choose a new output version")
    atomic_json(target, result)
    lines = ["# 第一阶段：终态模型训练与验证指标补充\n",
             "完成：" + completed + "。24 个固定终态模型；无重训、无模型改选，原测试表及冻结源码未修改。\n",
             "24 个模型的训练视角渲染与全部原始输入视角诊断、15 个缺失的正式验证评估已补齐；Part 1 原有 9 个验证结果直接复用。\n",
             "**Part 2 的 6 次原始运行没有记录标量 loss，无法追溯恢复，仍为 N/A。** 本次没有用诊断重跑或终态重算冒充原训练日志。\n",
             "三指标依次为 PSNR(dB)↑ / SSIM↑ / LPIPS-Alex↓。沿用原 float RGB 评估，不从量化 PNG 重算指标；无曝光拟合、额外裁剪或缩放。\n",
             "- **训练·估计相机**：所有已保留的训练相机，反映这些优化视角的拟合；分母和覆盖率逐项列出。\n",
             "- **训练输入·参考相机**：完整原始输入名单，包含未注册帧；以原评估器的单个训练侧 Sim(3)转换参考相机，测量这些视角的重建。参考位姿仅进入评估。这是独立诊断，不是原始 loss；稀疏模型只评估原稀疏输入，不借用密集输入。\n",
             "- 验证按已批准的内容去重名单：Waymo 25、DL3DV 38、Re10k 11；测试沿用冻结 25/39/9 张结果。均为单 seed，标准差 N/A。\n",
             "- 两类训练分数所用相机不同，不能混成一列或用差值单独证明过拟合。训练输入仍可能含重复内容；按原文件名单平均，不擅自修改训练协议。\n",
             "| ID / 场景 | 方法 | 保留相机 / 输入 | 训练·估计相机 | 训练输入·参考相机 | 验证 | 冻结测试 |\n|---|---|---:|---|---|---|---|\n"]
    for r in rows:
        lines.append("| %s / %s | %s | %d / %d | %s | %s | %s | %s |\n" % (
            r["id"], r["scene"], r["label"], r["registered_frames"], r["original_input_frames"],
            triple(r["train_registered"]["metrics"]), triple(r["train_input_reference"]["metrics"]),
            triple(r["validation"]["metrics"]), triple(r["test"]["metrics"])))
    lines += ["\n计算：三个 A40 debug 批次累计 %.2f GPU 分钟（进程计时，含加载与评估）；费用 0 元。\n" % (seconds / 60),
              "\n证据：[机器可读表](result_table.json)、[模型与输入名单](plan.json)、[提交及时间估计](submission_forecast.json)、[CPU 回归检查](cpu_checks.log)。每项原始逐帧指标、PNG 哈希与命令保存在 `cases/Bxx/` 和 `batches/partX/`。\n",
              "\n第二阶段已有正式终态验证表和已注册训练相机诊断，见 `runs/stage2_generalization_20261011/v1/publication_20261012_v2/`；它们与本补充的第一阶段结果分开保留。\n"]
    (OUT / "REPORT.zh-CN.md").write_text("\n".join(lines), encoding="utf8")
    atomic_json(OUT / "delivery_check.json", {"status": "verified", "models_unchanged": 24,
        "formal_validation_models": 24, "training_registered_models": 24, "training_all_original_input_models": 24,
        "old_test_registry_unchanged": True, "scientific_source_files_unchanged": len(plan["source_sha256"]),
        "table_sha256": sha256(target), "report_sha256": sha256(OUT / "REPORT.zh-CN.md")})
    print(json.dumps({"status": "complete", "GPU_minutes": seconds / 60, "output": str(OUT)}))


if __name__ == "__main__":
    main()
