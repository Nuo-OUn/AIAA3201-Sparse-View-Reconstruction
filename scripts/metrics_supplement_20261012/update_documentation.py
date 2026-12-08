"""Refresh current report tables, retaining the complete original report copy."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def triple(values):
    return "%.3f / %.4f / %.4f" % (values["psnr_db"], values["ssim"], values["lpips_alex"])


def main():
    data = json.loads((OUT / "result_table.json").read_text(encoding="utf8"))
    assert data["status"] == "complete" and len(data["rows"]) == 24
    rows = {r["id"]: r for r in data["rows"]}
    destination = ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md"
    old = destination.read_bytes()
    backup = OUT / "original_REPRODUCTION_RESULTS.zh-CN.md"
    if backup.exists():
        if backup.read_bytes() != old:
            raise FileExistsError("Documentation already changed; preserve both versions")
    else:
        backup.write_bytes(old)
    text = old.decode("utf8")
    text = text.replace("更新：2026-10-11。", "补充更新：2026-10-12（原报告：2026-10-11）。", 1)
    old_intro = next(line for line in text.splitlines() if line.startswith("本次核对36条"))
    text = text.replace(old_intro,
        "本报告覆盖36条已批准结果、24个固定终态模型和12条Part 3过程记录。2026-10-12已从相同终态模型补齐24组训练视角指标、24组完整原始输入视角诊断，以及原先缺失的15组Part 2/3正式验证指标；Part 1已有9组终态验证结果直接复用。**Part 2原始运行未记录标量loss，仍为N/A，无法事后追溯恢复。** 无重训、无模型改选，冻结测试结果保持不变。详见[补充结果与逐帧证据](../runs/metrics_supplement_20261012/v1/REPORT.zh-CN.md)及[机器可读表](../runs/metrics_supplement_20261012/v1/result_table.json)；[原报告快照](../runs/metrics_supplement_20261012/v1/original_REPRODUCTION_RESULTS.zh-CN.md)保留原缺项记录。")
    text = text.replace("[机器可读最终模型表]", "[原始机器可读最终模型表]", 1)
    marker = "### Part 1：固定30k终态"
    note = ("下表训练指标使用**全部已保留的估计训练相机**，括号为保留相机数/原始输入图像数；i3dgs未注册的输入帧不在这列内。"
            "另对每个模型的**完整原始输入名单**（稀疏仍只含稀疏输入）进行了参考相机下的独立渲染诊断，见[补充表](../runs/metrics_supplement_20261012/v1/REPORT.zh-CN.md)。"
            "两列相机来源不同，不能混用；参考位姿只在评估中使用，不进入训练。\n\n")
    text = text.replace(marker, note + marker, 1)
    text = text.replace("训练集三指标", "训练视角三指标（保留/输入）")
    lines = []
    updated_tables, updated_links = 0, 0
    for line in text.splitlines():
        match = re.match(r"\| (B\d{2}) / ", line)
        if match:
            r = rows[match.group(1)]
            cells = [c.strip() for c in line.strip("|").split("|")]
            # The pose-error table also starts with Bxx / scene. Its different
            # columns are not photometric metrics and must remain unchanged.
            if len(cells) != (8 if r["part"] == "part2" else 6):
                lines.append(line)
                continue
            train_column, validation_column = (5, 6) if r["part"] == "part2" else (3, 4)
            assert cells[train_column] == "N/A"
            cells[train_column] = triple(r["train_registered"]["metrics"]) + "（%d/%d）" % (r["registered_frames"], r["original_input_frames"])
            cells[validation_column] = triple(r["validation"]["metrics"])
            line = "| " + " | ".join(cells) + " |"
            updated_tables += 1
        match = re.match(r"\| (B\d{2}) \|", line)
        if match and rows[match.group(1)]["part"] != "part1":
            r = rows[match.group(1)]
            line = line.replace("| N/A |", "| [验证](../" + r["validation"]["source"] + ") |", 1)
            updated_links += 1
        lines.append(line)
    assert (updated_tables, updated_links) == (24, 15)
    text = "\n".join(lines) + "\n"
    text = text.replace("正式验证曲线缺失，不能声称由验证集选出了最优13k模型。",
                        "本次补齐固定13k终态的验证指标，但没有补齐各过程检查点的验证曲线；不能声称由验证集选出了最优13k模型。")
    text = text.replace("当前缺失的正式Part 2/3验证测量应在其用于调参前补齐，完整训练集指标则用于诊断训练/泛化差距。",
                        "正式Part 2/3终态验证测量现已补齐，可作为后续研究的固定参照；新增训练诊断须结合相机来源与覆盖率解释。")
    text = text.replace("`验证`链接指向本轮仅CPU汇总结果。", "`验证`链接包含原有Part 1的CPU汇总及本次Part 2/3补评估。")
    text = text.replace("缺少标量记录不代表训练没有进行，缺少验证也不以诊断替代。",
                        "Part 2缺少原始标量记录不代表训练没有进行，本次验证使用原正式模型而非诊断重放模型。")
    text = text.replace("python -B scripts/documentation_20261011/build_report.py\n", "python -B scripts/documentation_20261011/build_report.py  # 生成2026-10-11历史快照；当前补充见下文\n")
    text += ("\n2026-10-12补充的可复跑入口位于`scripts/metrics_supplement_20261012/`；"
             "`make_plan.py`核对固定模型，`evaluate_case.py`只渲染，`batch.py`分离运行环境，`finalize.py`核验并汇总，"
             "`update_documentation.py`填入当前报告且备份原文。准确命令见补充目录的`batches/`。旧PDF仍是2026-10-11快照，补充数据以上述新表为准。\n")
    destination.write_text(text, encoding="utf8")
    receipt = {"old_report_sha256": hashlib.sha256(old).hexdigest(), "new_report_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
               "updated_metric_rows": updated_tables, "new_validation_links": updated_links,
               "frozen_release_changed": False, "models_changed": False}
    (OUT / "documentation_update.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
