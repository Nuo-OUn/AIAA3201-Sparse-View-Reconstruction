"""Stage an explicit, scanned publication allowlist; never add all of runs/."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

if __package__:
    from .check_publication import verified_export
else:
    from check_publication import verified_export

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/metrics_supplement_20261012"
PUB = RUN / "publication_v1"


REPORT_DOCS = (
    "README.md", "docs/REPRODUCTION_RESULTS.zh-CN.md", "docs/BASELINE_FOUNDATION.zh-CN.md",
    "docs/CODE_GUIDE.zh-CN.md", "docs/GITHUB_SYNC.zh-CN.md",
)


def publication_files():
    selected = {*REPORT_DOCS, "scripts/documentation_20261011/export_report_pdf.py",
                "output/pdf/Project_4_Reproduction_Report.zh-CN.pdf"}
    # Read-only Stage 1 hash receipt reused by the supplemental verification
    # scripts. No Stage 2 method code, configuration or result is published here.
    selected.add("runs/stage2_generalization_20261011/planning/stage1_freeze_check.json")
    selected.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob("*.py"))
    # Every file from the verified small export is explicitly named. It contains
    # no PNG renders, datasets, weights, archives, environments, or symlinks.
    export = RUN / "v1"
    selected.update((export / name).relative_to(ROOT).as_posix() for name in verified_export(export))
    selected.update("runs/metrics_supplement_20261012/v1/" + name for name in
                    ("export_manifest.json", "local_delivery_check.json"))
    selected.update(p.relative_to(ROOT).as_posix() for p in PUB.rglob("*.json")
                    if "archive" not in p.relative_to(PUB).parts and p.name != "github_selection.json")
    return selected


def verify_links(allowed):
    for name in (*REPORT_DOCS, "runs/metrics_supplement_20261012/v1/REPORT.zh-CN.md"):
        text = (ROOT / name).read_text(encoding="utf8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith(("https://", "http://", "#")):
                continue
            path = ((ROOT / name).parent / target.split("#")[0]).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError("Link escapes project: " + name)
            relative = path.relative_to(ROOT).as_posix()
            if relative not in allowed:
                raise ValueError("Link target absent from planned Git tree: " + relative)


def scan_files(selected):
    patterns = {
        "HF_access_token": rb"hf_[A-Za-z0-9]{25,}",
        "GitHub_token": rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
        "private_key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        "credential_url": rb"https?://[^\s/@:]+:[^\s/@]+@",
    }
    findings = []
    records = []
    for name in sorted(selected):
        path = ROOT / name
        assert path.is_file() and not path.is_symlink(), name
        assert path.suffix.lower() not in {".pt", ".pth", ".ply", ".ckpt", ".safetensors", ".zip", ".gz"}, name
        data = path.read_bytes()
        assert len(data) < 20_000_000, name
        if path.suffix != ".pdf":
            for kind, pattern in patterns.items():
                if re.search(pattern, data):
                    findings.append({"path": name, "type": kind})
        records.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    if findings:
        # Report locations/types only; never print the suspected secret value.
        raise ValueError(json.dumps(findings))
    return records


def main():
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf8").split("\0"))
    selected = publication_files()
    verify_links(tracked | selected)
    records = scan_files(selected)
    total = sum(row["bytes"] for row in records)
    receipt = {"status": "reviewed_allowlist", "files": records, "total_bytes": total,
               "current_report_links_resolve_in_Git_tree": True, "credential_scan_findings": [],
               "excluded": ["large weights/data/PNG renders/archives", "unrelated pre-existing research directories"]}
    target = PUB / "github_selection.json"
    target.write_text(json.dumps(receipt, indent=2), encoding="utf8")
    selected.add(target.relative_to(ROOT).as_posix())
    pathspec = PUB / "git_pathspec.nul"
    pathspec.write_bytes(b"\0".join(name.encode("utf8") for name in sorted(selected)) + b"\0")
    subprocess.run(["git", "add", "-f", "--pathspec-from-file=" + str(pathspec), "--pathspec-file-nul"], cwd=ROOT, check=True)
    staged = set(subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z"], cwd=ROOT).decode("utf8").strip("\0").split("\0"))
    if not staged <= selected:
        raise RuntimeError("Unexpected pre-existing staged changes; leave them untouched")
    print(json.dumps({"files": len(selected), "total_bytes": total, "credential_findings": 0,
                      "staged_files": len(staged), "link_checks": "passed"}))


if __name__ == "__main__":
    main()
