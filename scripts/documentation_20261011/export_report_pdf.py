"""Typeset the existing Markdown report; never change experimental content.

Requires ReportLab, pypdf and Pillow. Chinese fonts are embedded from Windows.
The final PDF is landscape A4 to keep wide result tables and plots readable.
"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import os
import re

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
    TableStyle, Image, PageBreak, KeepTogether, CondPageBreak,
)
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md"
OUTPUT = ROOT / "output/pdf/Project_4_Reproduction_Report.zh-CN.pdf"
EVIDENCE = ROOT / "runs/project_documentation_20261011/pdf_export"
W, H = landscape(A4)
MARGIN = 38
WIDTH = W - MARGIN * 2
HEIGHT = H - 78
BLUE = colors.HexColor("#174e75")
TEXT = colors.HexColor("#202e3b")
MUTED = colors.HexColor("#566773")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReportDoc(BaseDocTemplate):
    def __init__(self, target, report_date="2026-10-11"):
        self.report_date = report_date
        super().__init__(str(target), pagesize=(W, H), leftMargin=MARGIN,
                         rightMargin=MARGIN, topMargin=39, bottomMargin=39,
                         title="Project 4 - 最终复现结果与后续研究参考",
                         author="Project 4", subject="baseline-practical-v1-20261011",
                         allowSplitting=1, pageCompression=1)
        frame = Frame(MARGIN, 39, WIDTH, HEIGHT, leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0, id="body")
        self.addPageTemplates(PageTemplate(id="main", frames=frame, onPage=self.header))

    def header(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d7e0e5"))
        canvas.setLineWidth(.5)
        canvas.line(MARGIN, H - 28, W - MARGIN, H - 28)
        canvas.setFillColor(MUTED)
        canvas.setFont("CJK", 7)
        canvas.drawString(MARGIN, H - 20, "PROJECT 4  |  最终复现结果与后续研究参考")
        canvas.drawRightString(W - MARGIN, H - 20, "baseline-practical-v1-20261011")
        canvas.line(MARGIN, 29, W - MARGIN, 29)
        caption = "冻结结果的排版版本" if self.report_date == "2026-10-11" else "冻结模型的补充评估报告"
        canvas.drawString(MARGIN, 17, caption + "  |  " + self.report_date)
        canvas.drawRightString(W - MARGIN, 17, str(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable):
        key = getattr(flowable, "bookmark_key", None)
        if key:
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.getPlainText(), key,
                                     level=getattr(flowable, "outline_level", 0), closed=False)


class Converter:
    def __init__(self):
        self.references = []
        self.reference_ids = {}
        self.image_paths = []
        self.tables = 0
        self.styles = {
            "body": ParagraphStyle("Body", fontName="CJK", fontSize=9.4, leading=15,
                                   textColor=TEXT, wordWrap="CJK", spaceAfter=9,
                                   splitLongWords=1, allowWidows=0, allowOrphans=0),
            "title": ParagraphStyle("Title", fontName="CJK-Bold", fontSize=23, leading=33,
                                    textColor=BLUE, spaceBefore=12, spaceAfter=15, keepWithNext=True),
            "h2": ParagraphStyle("H2", fontName="CJK-Bold", fontSize=15, leading=23,
                                 textColor=BLUE, spaceBefore=4, spaceAfter=12, keepWithNext=True),
            "h3": ParagraphStyle("H3", fontName="CJK-Bold", fontSize=11.8, leading=19,
                                 textColor=BLUE, spaceBefore=11, spaceAfter=8, keepWithNext=True),
            "cell": ParagraphStyle("Cell", fontName="CJK", fontSize=8.4, leading=12.3,
                                   textColor=TEXT, wordWrap="CJK", splitLongWords=1),
            "head": ParagraphStyle("Head", fontName="CJK-Bold", fontSize=8.6, leading=12.5,
                                   textColor=colors.white, wordWrap="CJK"),
            "caption": ParagraphStyle("Caption", fontName="CJK", fontSize=8.5, leading=13,
                                      textColor=MUTED, spaceBefore=3, spaceAfter=9),
            "figurecaption": ParagraphStyle("FigureCaption", fontName="CJK", fontSize=8.5, leading=12,
                                             textColor=MUTED, spaceBefore=2, spaceAfter=6),
            "code": ParagraphStyle("Code", fontName="CJK", fontSize=8.1, leading=12,
                                   textColor=TEXT, wordWrap="CJK", backColor=colors.HexColor("#f1f5f7"),
                                   borderPadding=9, spaceBefore=6, spaceAfter=10),
            "ref": ParagraphStyle("Ref", fontName="CJK", fontSize=7.6, leading=10.8,
                                  textColor=TEXT, wordWrap="CJK", spaceAfter=6, splitLongWords=1),
        }

    def reference(self, label, target):
        if target not in self.reference_ids:
            self.reference_ids[target] = len(self.references) + 1
            if target.startswith(("http://", "https://")):
                visible = target
                kind = "web"
            else:
                path = Path(os.path.normpath(SOURCE.parent / target))
                assert path.exists(), path
                visible = path.relative_to(ROOT).as_posix()
                kind = "project_relative"
            self.references.append({"id": self.reference_ids[target], "label": label,
                                    "target": target, "visible_path": visible, "kind": kind})
        n = self.reference_ids[target]
        return f'<link href="#ref{n}" color="#174e75">{html.escape(label)}[{n}]</link>'

    def inline(self, text):
        # Work on isolated tokens before XML escaping, so paths and < never break
        # ReportLab's paragraph markup. Conversion changes typography only.
        pattern = r"(\[[^\]]+\]\([^)]+\)|\*\*.+?\*\*|`[^`]+`)"
        out = []
        for part in re.split(pattern, text):
            match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
            if match:
                out.append(self.reference(*match.groups()))
            elif part.startswith("**") and part.endswith("**"):
                out.append("<b>" + html.escape(part[2:-2]) + "</b>")
            elif part.startswith("`") and part.endswith("`"):
                out.append('<font color="#315e73">' + html.escape(part[1:-1]) + "</font>")
            else:
                out.append(html.escape(part))
        return "".join(out).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")

    def table(self, lines):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
        rows = [r for r in rows if not all(re.fullmatch(r":?-+:?", x) for x in r)]
        header = rows[0]
        n = len(header)
        if n == 8:
            ratios = [1.4, .6, .9, .85, .65, 2.1, 1.8, 1.8]
        elif "PSNR" in header:
            ratios = [1.6, 1.7, .75, .85, .85, 1]
        elif "初始化器" in header:
            ratios = [1.25, 1.2, .85, 2.1, 1.85, 1.85]
        elif n == 6:
            ratios = [1.2, .95, 2.15, 2, 1.8, 1.8]
        elif header[0] == "ID":
            ratios = [.45, 5, 1, 1, 1]
        elif header[0] == "方法/参照":
            ratios = [1.2, 1.7, 1.5, 2.7, 2]
        elif header[0] == "方向":
            ratios = [1.05, 2.2, 3.8, 2.8]
        elif n == 5 and header[0] == "场景":
            ratios = [1.4, 2, 1.4, 1.2, 2.5]
        elif n == 3:
            ratios = [1.5, 2.8, 4.1]
        else:
            ratios = [1.6] + [1] * (n - 1)
        widths = [WIDTH * x / sum(ratios) for x in ratios]
        data = [[Paragraph(self.inline(cell), self.styles["head" if i == 0 else "cell"])
                 for cell in row] for i, row in enumerate(rows)]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f8")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 0), (-1, 0), .5, BLUE),
            ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#dbe3e8")),
        ]))
        self.tables += 1
        return [table, Spacer(1, 10)]

    def convert(self, markdown):
        # Keep the explanatory prose together instead of stranding one paragraph
        # on an otherwise empty page before every full-page qualitative image.
        # Reorder presentation only; all original text, tables and images remain.
        start = markdown.index("![Part1训练loss]")
        end = markdown.index("### Part 2：", start)
        part1 = markdown[start:end]
        plots = re.findall(r"^!\[[^\]]*\]\([^)]+\)$", part1, flags=re.M)
        prose = re.sub(r"^!\[[^\]]*\]\([^)]+\)\s*", "", part1, flags=re.M)
        markdown = markdown[:start] + prose.strip().replace("上图绘制原始记录点", "图1绘制原始记录点") + "\n\n" + "\n\n".join(plots) + "\n\n" + markdown[end:]
        start = markdown.index("## 3.")
        end = markdown.index("## 4.", start)
        part3 = markdown[start:end]
        qualitative = re.findall(r"^!\[[^\]]*\]\([^)]+\)$", part3, flags=re.M)
        prose = re.sub(r"^!\[[^\]]*\]\([^)]+\)\s*", "", part3, flags=re.M)
        markdown = markdown[:start] + prose.strip() + "\n\n" + "\n\n".join(qualitative) + "\n\n" + markdown[end:]
        lines = markdown.splitlines()
        flow, i, figure = [], 0, 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            if line.startswith("```"):
                block, i = [], i + 1
                while i < len(lines) and not lines[i].startswith("```"):
                    block.append(html.escape(lines[i])); i += 1
                flow.append(Paragraph("<br/>".join(block), self.styles["code"]))
                i += 1
                continue
            if line.startswith("|"):
                block = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    block.append(lines[i]); i += 1
                flow.extend(self.table(block))
                continue
            image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if image_match:
                label, target = image_match.groups()
                path = SOURCE.parent / target
                self.image_paths.append(path)
                w, h = PILImage.open(path).size
                scale = min(WIDTH / w, (HEIGHT - 28) / h)
                image = Image(str(path), width=w * scale, height=h * scale)
                figure += 1
                caption = Paragraph(f"图 {figure}　{html.escape(label)}", self.styles["figurecaption"])
                flow.extend([CondPageBreak(h * scale + 22), KeepTogether([image, caption])])
                i += 1
                continue
            heading = re.match(r"^(#{1,3})\s+(.*)", line)
            if heading:
                level, title = len(heading[1]), heading[2]
                if level == 2 or title == "完整原始训练输入：参考相机诊断":
                    flow.append(PageBreak())
                p = Paragraph(self.inline(title), self.styles[{1: "title", 2: "h2", 3: "h3"}[level]])
                if level <= 2:
                    p.bookmark_key = f"section-{i}"
                    p.outline_level = 0 if level == 1 else 1
                flow.append(p)
                if level == 1:
                    flow.append(Paragraph("AIAA 3201 · 中文复现报告 · PDF 阅读版", self.styles["caption"]))
                i += 1
                continue
            paragraph = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|```)", lines[i].strip()):
                paragraph.append(lines[i].strip()); i += 1
            flow.append(Paragraph(self.inline(" ".join(paragraph)), self.styles["body"]))
        flow.append(PageBreak())
        p = Paragraph("附录：证据路径与引用索引", self.styles["h2"])
        p.bookmark_key, p.outline_level = "references", 1
        flow.append(p)
        flow.append(Paragraph("正文蓝色编号跳转到本索引。项目文件路径相对于 Project_4 根目录；完整数据、权重和模型保留在 HPC。PDF 可独立阅读图表，查看底层 JSON/日志仍需访问项目文件。此附录仅展开 Markdown 中已有链接，未增加实验结论。", self.styles["body"]))
        for ref in self.references:
            target = html.escape(ref["visible_path"])
            if ref["kind"] == "web":
                target = f'<link href="{target}" color="#174e75">{target}</link>'
            title = f'<a name="ref{ref["id"]}"/>[{ref["id"]:02d}] <b>{html.escape(ref["label"])}</b>'
            flow.append(Paragraph(title + "<br/>" + target, self.styles["ref"]))
        return flow


def main():
    global OUTPUT, EVIDENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--report-date", default="2026-10-11")
    args = parser.parse_args()
    OUTPUT, EVIDENCE = args.output.resolve(), args.evidence.resolve()
    pdfmetrics.registerFont(TTFont("CJK", str(args.font_dir / "msyh.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CJK-Bold", str(args.font_dir / "msyhbd.ttc"), subfontIndex=0))
    pdfmetrics.registerFontFamily("CJK", normal="CJK", bold="CJK-Bold", italic="CJK", boldItalic="CJK-Bold")
    converter = Converter()
    raw = SOURCE.read_text(encoding="utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    ReportDoc(OUTPUT, args.report_date).build(converter.convert(raw))
    reader = PdfReader(OUTPUT)
    extracted = "\n".join(p.extract_text() or "" for p in reader.pages)
    for model_id in [f"B{i:02d}" for i in range(1, 25)]:
        assert model_id in extracted, model_id
    # Bind every PDF image to the already-approved reporting figure.
    receipt = {"source": SOURCE.relative_to(ROOT).as_posix(), "source_sha256": sha(SOURCE),
               "pdf": OUTPUT.relative_to(ROOT).as_posix(), "pdf_sha256": sha(OUTPUT),
               "pages": len(reader.pages), "bytes": OUTPUT.stat().st_size,
               "tables": converter.tables, "figures": len(converter.image_paths),
               "references": len(converter.references),
               "all_24_model_ids_present": True, "fonts": ["Microsoft YaHei", "Microsoft YaHei Bold"],
               "figure_inputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in converter.image_paths],
               "source_content_changed": False, "new_GPU_seconds": 0,
               "report_date": args.report_date}
    receipt["layout_reflow"] = "Part1 curve commentary grouped before charts; qualitative commentary grouped before full-page images. No source text/table/image removed."
    (EVIDENCE / "export_manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (EVIDENCE / "reference_index.json").write_text(json.dumps(converter.references, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
