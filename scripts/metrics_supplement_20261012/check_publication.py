"""Verify numeric report/PDF coverage and prepare small visual QA contact sheets."""
from pathlib import Path
import argparse
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/metrics_supplement_20261012"
PUB = RUN / "publication_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_export(directory):
    manifest = json.loads((directory / "export_manifest.json").read_text(encoding="utf8"))
    for name, record in manifest.items():
        assert sha(directory / name) == record["sha256"], name
    return manifest


def verify_frozen_sources(root):
    path = root / "runs/stage2_generalization_20261011/planning/stage1_freeze_check.json"
    checks = json.loads(path.read_text(encoding="utf8"))["scientific_source_checks"]
    for row in checks:
        assert sha(root / row["path"]) == row["expected"], row["path"]
    return len(checks)


def verify_report_rows(rows, text, pages):
    compact = re.sub(r"\s+", "", "\n".join(pages))
    lines = text.splitlines()
    verified_cases = set()
    for row in rows:
        case = row["id"]
        matches = [line for line in lines if line.startswith("| " + case + " / ")]
        photo = next(line for line in matches if "/" in line.split("|")[-2])
        for name in ("train_registered", "validation", "test"):
            values = row[name]["metrics"]
            triple = "%.3f / %.4f / %.4f" % (values["psnr_db"], values["ssim"], values["lpips_alex"])
            assert triple in photo, (case, name)
            assert triple.replace(" ", "") in compact, ("PDF triple", case, name)
        values = row["train_input_reference"]["metrics"]
        expected = "| %s / %s | %s | %d | %.3f | %.4f | %.4f |" % (
            case, row["scene"], row["label"], row["original_input_frames"],
            values["psnr_db"], values["ssim"], values["lpips_alex"])
        assert expected in text
        assert all(format(values[key], spec) in compact for key, spec in
                   (("psnr_db", ".3f"), ("ssim", ".4f"), ("lpips_alex", ".4f")))
        verified_cases.add(case)
    assert "无法事后追溯恢复" in compact
    assert all("2026-10-12" in page for page in pages)
    return len(verified_cases)


def write_contact_sheets(render_dir, page_count):
    from PIL import Image, ImageDraw

    # Contact sheets aid full-document inspection; inspect the new metric pages
    # at their full rendered resolution as well before declaring visual QA done.
    images = sorted(render_dir.glob("page-*.png"))
    assert len(images) == page_count
    sheets = []
    for offset in range(0, len(images), 9):
        canvas = Image.new("RGB", (1260, 990), "#dce2e6")
        draw = ImageDraw.Draw(canvas)
        for k, path in enumerate(images[offset:offset + 9]):
            with Image.open(path) as rendered:
                page = rendered.convert("RGB")
            page.thumbnail((408, 292))
            x, y = (k % 3) * 420 + 6, (k // 3) * 330 + 26
            canvas.paste(page, (x, y))
            draw.text((x, y - 21), "Page " + str(offset + k + 1), fill="#12334b")
        target = PUB / ("contact_%02d.jpg" % (offset + 1))
        canvas.save(target, quality=92)
        sheets.append(str(target.relative_to(ROOT)))
    return sheets


def main():
    from pypdf import PdfReader

    parser = argparse.ArgumentParser()
    parser.add_argument("--render-dir", type=Path, default=ROOT / "tmp/pdfs/metrics_publication_20261012")
    args = parser.parse_args()
    data = json.loads((RUN / "v1/result_table.json").read_text(encoding="utf8"))
    text = (ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md").read_text(encoding="utf8")
    reader = PdfReader(ROOT / "output/pdf/Project_4_Reproduction_Report.zh-CN.pdf")
    pages = [p.extract_text() or "" for p in reader.pages]
    model_count = verify_report_rows(data["rows"], text, pages)
    source_manifest = json.loads((PUB / "pdf_export/export_manifest.json").read_text(encoding="utf8"))
    assert sha(ROOT / source_manifest["source"]) == source_manifest["source_sha256"]
    assert sha(ROOT / source_manifest["pdf"]) == source_manifest["pdf_sha256"]
    source_count = verify_frozen_sources(ROOT)
    sheets = write_contact_sheets(args.render_dir, len(pages))
    report = {"status": "numeric_and_source_checks_passed", "pages": len(pages),
              "fixed_models_checked": model_count, "core_frozen_files_unchanged": source_count,
              "metric_pages": [i + 1 for i, p in enumerate(pages) if "B01 /" in p or "B10 /" in p or "B16 /" in p or "参考相机诊断" in p],
              "contact_sheets": sheets, "visual_QA_pending": True,
              "report_sha256": source_manifest["source_sha256"], "pdf_sha256": source_manifest["pdf_sha256"]}
    (PUB / "checks.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
