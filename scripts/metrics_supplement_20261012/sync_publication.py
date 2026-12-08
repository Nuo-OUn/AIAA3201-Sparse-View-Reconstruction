"""Prepare/apply a reviewed documentation mirror update, backing up old bytes.

The archive contains only current reports, the PDF, and additive supplement
scripts/receipts. Every existing HPC target must match its recorded prior SHA.
It cannot change checkpoints, scientific source, configurations, or old metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "runs/metrics_supplement_20261012/publication_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pack", "apply"])
    args = p.parse_args()
    package = PUB / "hpc_publication.tar.gz"
    plan_path = PUB / "hpc_sync_plan.json"
    if args.mode == "pack":
        names = ["README.md", "docs/REPRODUCTION_RESULTS.zh-CN.md", "docs/BASELINE_FOUNDATION.zh-CN.md",
                 "docs/CODE_GUIDE.zh-CN.md", "docs/GITHUB_SYNC.zh-CN.md",
                 "output/pdf/Project_4_Reproduction_Report.zh-CN.pdf", "scripts/documentation_20261011/export_report_pdf.py"]
        records = []
        for name in names:
            previous = ("d5ab29dc960714462ecaa61ab745ff7b4a6a1a3e6a964258472c4a2ae4846054"
                        if name == "docs/REPRODUCTION_RESULTS.zh-CN.md" else
                        sha(subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)))
            records.append({"path": name, "before_sha256": previous, "after_sha256": sha((ROOT / name).read_bytes())})
        # New documentation helpers are additive. Their original evaluation
        # script counterparts already on HPC have not been edited.
        for name in ("prepare_publication.py", "check_publication.py", "stage_publication.py"):
            relative = "scripts/metrics_supplement_20261012/" + name
            records.append({"path": relative, "before_sha256": None, "after_sha256": sha((ROOT / relative).read_bytes())})
        plan_path.write_text(json.dumps({"files": records}, indent=2), encoding="utf8")
        with tarfile.open(package, "x:gz") as tar:
            for r in records:
                tar.add(ROOT / r["path"], arcname=r["path"], recursive=False)
        print(json.dumps({"files": len(records), "bytes": package.stat().st_size, "archive_sha256": sha(package.read_bytes())}))
        return
    plan = json.loads(plan_path.read_text())
    expected = {r["path"]: r for r in plan["files"]}
    pending = []
    with tarfile.open(package) as tar:
        assert len(tar.getmembers()) == len(expected)
        for member in tar.getmembers():
            assert member.isfile() and member.name in expected
            path = (ROOT / member.name).resolve()
            assert path.is_relative_to(ROOT.resolve())
            record = expected[member.name]
            data = tar.extractfile(member).read()
            assert sha(data) == record["after_sha256"]
            old = path.read_bytes() if path.exists() else None
            if old == data:
                continue
            assert (sha(old) if old is not None else None) == record["before_sha256"], member.name
            pending.append((member.name, path, old, data))
    # Only apply after every destination passes. Archive all previous versions.
    for name, path, old, data in pending:
        if old is not None:
            backup = PUB / "archive/hpc_before" / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            with backup.open("xb") as stream:
                stream.write(old)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    receipt = {"status": "synchronized", "files": plan["files"], "old_versions_backed_up": True,
               "training_or_evaluation_modified": False}
    (PUB / "hpc_sync_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(json.dumps({"status": receipt["status"], "files": len(expected)}))


if __name__ == "__main__":
    main()
