"""Verify the small HPC evidence export before updating the local report mirror."""
from pathlib import Path
import json
import re
import tarfile

if __package__:
    from .check_publication import sha, verified_export, verify_frozen_sources
else:
    from check_publication import sha, verified_export, verify_frozen_sources

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def main():
    archive = OUT / "evidence.tar.gz"
    assert sha(archive) == "b7c41dff000fecdf11bc9d7ce19687ddf843df927500fd69978dd0beae5b174c"
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            path = (OUT / member.name).resolve()
            if not path.is_relative_to(OUT.resolve()) or not member.isfile():
                raise ValueError("Unsafe evidence archive member")
            data = tar.extractfile(member).read()
            if path.exists():
                assert path.read_bytes() == data, str(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    manifest = verified_export(OUT)
    report_update = json.loads((OUT / "documentation_update.json").read_text(encoding="utf8"))
    current = ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md"
    incoming = OUT / "REPRODUCTION_RESULTS.zh-CN.md"
    assert sha(current) == report_update["old_report_sha256"], "Preserve concurrent user edits"
    assert sha(incoming) == report_update["new_report_sha256"]
    # Check every current-report file link before replacing the source mirror.
    missing = []
    for target in re.findall(r"\]\(([^)]+)\)", incoming.read_text(encoding="utf8")):
        if "://" not in target and not target.startswith("#"):
            if not (current.parent / target).exists():
                missing.append(target)
    assert not missing, missing
    current.write_bytes(incoming.read_bytes())
    delivery = json.loads((OUT / "delivery_check.json").read_text(encoding="utf8"))
    assert sha(OUT / "result_table.json") == delivery["table_sha256"]
    assert sha(OUT / "REPORT.zh-CN.md") == delivery["report_sha256"]
    frozen_count = verify_frozen_sources(ROOT)
    result = {"status": "verified", "exported_files_verified": len(manifest),
              "report_links_verified": True, "frozen_scientific_files_unchanged": frozen_count,
              "weights_and_full_render_images_retained_on_HPC": True}
    (OUT / "local_delivery_check.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
