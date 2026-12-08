"""Add measured full-input diagnostics to the current report, without rerunning models."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/metrics_supplement_20261012"


def main():
    source = RUN / "v1/result_table.json"
    results = json.loads(source.read_text(encoding="utf8"))
    assert results["status"] == "complete" and len(results["rows"]) == 24
    path = ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md"
    original = path.read_bytes()
    text = original.decode("utf8")
    heading = "### 完整原始训练输入：参考相机诊断"
    if heading in text:
        raise FileExistsError("The publication section is already present")
    archive = RUN / "publication_v1/archive/REPRODUCTION_RESULTS.before_pdf_update.zh-CN.md"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as stream:
        stream.write(original)
    section = [heading, "",
        "本表覆盖每个模型的全部原始输入名单，包含未注册帧；稀疏模型仍只使用其原始稀疏名单。参考相机由原评估器的单个训练侧Sim(3)变换到模型坐标系，参考位姿仅用于独立渲染评估，不进入初始化或训练。它与前表的估计训练相机指标分开解释，也不替代原始训练loss。",
        "",
        "| ID / 场景 | 方法 | 输入图数 | PSNR | SSIM | LPIPS-Alex |",
        "|---|---|---:|---:|---:|---:|"]
    for r in results["rows"]:
        m = r["train_input_reference"]["metrics"]
        assert m["frames"] == r["original_input_frames"]
        section.append("| %s / %s | %s | %d | %.3f | %.4f | %.4f |" %
                       (r["id"], r["scene"], r["label"], m["frames"], m["psnr_db"], m["ssim"], m["lpips_alex"]))
    colmap = next(r for r in results["rows"] if r["id"] == "B07")
    section += ["",
        "补充诊断：Re10k的COLMAP在209张估计训练相机下为%.3f dB；对同一份209张训练RGB使用参考相机后为%.3f dB，正式验证为%.3f dB。较高的训练拟合分数因此不能单独证明几何正确，训练/测试差距也不能简单解释成过拟合。本对照同时涉及位姿和内参，不能据此确定其中哪项是唯一根因。" %
        (colmap["train_registered"]["metrics"]["psnr_db"], colmap["train_input_reference"]["metrics"]["psnr_db"], colmap["validation"]["metrics"]["psnr_db"]),
        "",
        "本次三个A40 debug作业累计占用507秒（8.45 GPU分钟），费用0元；24个模型哈希与旧测试记录一致，15组新增验证均通过批准名单汇总。[机器可读数据与逐项路径](../runs/metrics_supplement_20261012/v1/result_table.json)、[调度计时](../runs/metrics_supplement_20261012/v1/accounting.json)和[交付核验](../runs/metrics_supplement_20261012/v1/delivery_check.json)保留完整来源。",
        ""]
    text = text.replace("## 3. 效果图与比较分析", "\n".join(section) + "\n## 3. 效果图与比较分析", 1)
    text = text.replace("旧PDF仍是2026-10-11快照，补充数据以上述新表为准。",
                        "[PDF报告](../output/pdf/Project_4_Reproduction_Report.zh-CN.pdf)同步纳入2026-10-12补充；2026-10-11旧PDF已保留在本地/HPC归档及Git历史中。")
    path.write_text(text, encoding="utf8")
    # Preserve each previously tracked file's line-ending convention. Scientific
    # files are not edited; avoiding unrelated EOL diffs makes review clearer.
    names = ["README.md", "docs/REPRODUCTION_RESULTS.zh-CN.md", "docs/BASELINE_FOUNDATION.zh-CN.md",
             "docs/CODE_GUIDE.zh-CN.md", "docs/GITHUB_SYNC.zh-CN.md", "scripts/documentation_20261011/export_report_pdf.py"]
    for name in names:
        before = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)
        file = ROOT / name
        current = file.read_bytes().replace(b"\r\n", b"\n")
        if b"\r\n" in before and before.count(b"\n") == before.count(b"\r\n"):
            current = current.replace(b"\n", b"\r\n")
        file.write_bytes(current)
    receipt = {"source_result_table_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "original_report_sha256": hashlib.sha256(original).hexdigest(),
               "updated_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "new_full_input_rows": 24, "experimental_results_modified": False}
    (RUN / "publication_v1/report_update.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
