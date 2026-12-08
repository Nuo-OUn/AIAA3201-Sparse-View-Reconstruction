"""Fetch the user-approved official metric asset on a CPU allocation only."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs/validation_stage01_20261007/assets"
URL = "https://download.pytorch.org/models/vgg16-397923af.pth"
SIZE = 553433881
NAME = "vgg16-397923af.pth"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def main():
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_GPUS_ON_NODE") not in (None, "0"):
        raise RuntimeError("Use a CPU-only Slurm allocation for this approved download")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache/torch/hub/checkpoints" / NAME
    started = time.monotonic()
    if cache.exists():
        value = digest(cache)
        if cache.stat().st_size != SIZE or not value.startswith("397923af"):
            raise RuntimeError("Existing cache asset differs; it has not been overwritten")
        source = "existing_verified_cache"
    else:
        part = OUTPUT / (NAME + ".partial")
        if part.exists():
            raise RuntimeError("Partial file already exists; inspect before retrying")
        with urllib.request.urlopen(URL, timeout=60) as response, part.open("xb") as stream:
            total = 0
            while data := response.read(8 * 1024 * 1024):
                total += len(data)
                if total > SIZE:
                    raise RuntimeError("Download exceeds official asset size")
                stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        value = digest(part)
        if part.stat().st_size != SIZE or not value.startswith("397923af"):
            raise RuntimeError("Official torchvision hash-prefix/size verification failed")
        final = OUTPUT / NAME
        if final.exists():
            raise RuntimeError("Isolated completed asset exists; inspect before replacing")
        part.rename(final)
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Atomic no-overwrite publication, with no duplicate weight storage.
        os.link(final, cache)
        source = "official_pytorch_download"
    receipt = {"status": "verified", "url": URL, "bytes": SIZE, "sha256": value,
               "publisher_checksum_kind": "official_torchvision_filename_sha256_prefix",
               "publisher_sha256_prefix": "397923af", "source": source,
               "cached_path": str(cache.relative_to(ROOT)), "slurm_job_id": os.environ["SLURM_JOB_ID"],
               "elapsed_seconds": time.monotonic() - started,
               "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "dependencies_upgraded": False, "gpu_used": False}
    (OUTPUT / "vgg16_verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
