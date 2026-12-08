"""Fetch public pinned GeoQuery assets on CPU; verify every local asset before receipt."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, sha256
from p4.part3 import GEOQUERY_COMMIT, GEOQUERY_REVISION, GEOQUERY_FILE, GEOQUERY_SHA256, SD_REVISION

SD_FILES = ["scheduler/scheduler_config.json", "tokenizer/merges.txt", "tokenizer/vocab.json",
            "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
            "text_encoder/config.json", "text_encoder/model.safetensors", "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]


def prepare(fetch_vendor=False, download=False, environment_only=False):
    vendor = ROOT / "vendor/geoquery"
    if fetch_vendor and not (vendor / ".git").exists():
        subprocess.run(["git", "clone", "https://github.com/Xiaoc7/GeoQuery.git", str(vendor)], check=True)
        subprocess.run(["git", "-C", str(vendor), "checkout", "--detach", GEOQUERY_COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if actual != GEOQUERY_COMMIT:
        raise ValueError("GeoQuery vendor commit mismatch")
    if environment_only:
        return {"status": "vendor_ready_assets_not_checked"}
    # The central lock contains official per-file digests and is authoritative.
    # Its check path is offline, suitable for an HPC login without HF access.
    from fetch_later_assets import run
    return run(["part3"], download)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-vendor", action="store_true")
    parser.add_argument("--download", action="store_true", help="Explicit CPU-only public download")
    parser.add_argument("--environment-only", action="store_true", help="Check vendor/imports while CPU downloads run separately")
    options = parser.parse_args()
    prepare(options.fetch_vendor, options.download, options.environment_only)
