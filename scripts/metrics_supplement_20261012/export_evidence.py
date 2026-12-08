"""Export small provenance files only; render PNGs and model weights stay on HPC."""
from pathlib import Path
import json
import os
import tarfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def main():
    forecast = load_json(OUT / "submission_forecast.json")
    ids = [str(j["job_id"]) for j in forecast["jobs"]]
    command = ["/opt/slurm/bin/sacct", "-X", "-n", "-P", "-j", ",".join(ids),
               "--format=JobIDRaw,State,ElapsedRaw,ExitCode"]
    text = subprocess.check_output(command, text=True)
    rows = []
    for line in text.splitlines():
        fields = line.strip().split("|")
        if fields[0] in ids:
            assert fields[1] == "COMPLETED" and fields[3] == "0:0"
            rows.append({"job_id": fields[0], "state": fields[1], "elapsed_seconds": int(fields[2]), "exit_code": fields[3]})
    assert len(rows) == 3
    atomic_json(OUT / "accounting.json", {"command": command, "jobs": rows,
                "total_allocated_gpu_seconds": sum(r["elapsed_seconds"] for r in rows), "cost_cny": 0})
    operational = OUT / "publication_source"
    operational.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob("*.py"):
        if p.name in ("finalize.py", "update_documentation.py", "export_evidence.py"):
            target = operational / p.name
            if target.exists():
                assert target.read_bytes() == p.read_bytes()
            else:
                target.write_bytes(p.read_bytes())
    archive = OUT / "evidence.tar.gz"
    paths = []
    for directory, dirs, files in os.walk(OUT, followlinks=False):
        dirs[:] = [n for n in dirs if n not in {"renders", "__pycache__"} and not (Path(directory) / n).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if not path.is_symlink() and path.suffix in {".json", ".log", ".md", ".py"}:
                paths.append(path)
    manifest = {str(p.relative_to(OUT)).replace("\\", "/"): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(paths)}
    atomic_json(OUT / "export_manifest.json", manifest)
    paths.append(OUT / "export_manifest.json")
    with tarfile.open(archive, "x:gz") as tar:
        for path in sorted(paths):
            tar.add(path, arcname=path.relative_to(OUT), recursive=False)
    print(json.dumps({"files": len(paths), "bytes": archive.stat().st_size, "sha256": sha256(archive), "archive": str(archive)}))


if __name__ == "__main__":
    main()
