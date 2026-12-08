"""CPU preparation, immutable sources and offline runtime dependency routing."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import urllib.parse

from p4.common import ROOT, atomic_json, load_json, sha256
from .pipeline import config


MEGALOC_DTYPE_COMPATIBILITY = {
    "name": "megaloc_fp32_transport_aggregation_v1",
    "scope": "cluster_features_output_fp32_before_official_sinkhorn_weighted_einsum",
    "backbone_and_learned_layers": "official_i3dgs_fp16",
    "sinkhorn": "official_unchanged_fp32",
    "weights_changed": False,
}


def install_megaloc_dtype_compatibility(model):
    """Match half local features to official FP32 transport probabilities.

    i3dgs converts MegaLoc to half. Its pinned Sinkhorn implementation promotes
    probabilities to FP32 through the log-weight constants; einsum then rejects
    the half local features. Promote only that output, preserving the learned
    layers and stable FP32 transport rather than lowering Sinkhorn precision.
    """
    branch = model.aggregator.agg.cluster_features
    if not getattr(branch, "_p4_transport_fp32", False):
        def promote_features(module, inputs, output):
            return output.float()
        branch.register_forward_hook(promote_features)
        branch._p4_transport_fp32 = True
    return model


def prepare_sources():
    cfg = config()
    for spec in cfg["sources"].values():
        path = ROOT / spec["path"]
        if not path.exists():
            subprocess.run(["git", "clone", "--no-checkout", spec["url"], str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", spec["commit"]], check=True)
        elif subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip() != spec["commit"]:
            raise ValueError(f"Existing vendor revision differs: {path}; no automatic reset")
    subprocess.run(["git", "-C", str(ROOT / "vendor/i3dgs"), "submodule", "update", "--init", "--recursive"], check=True)
    return verify_sources()


def verify_sources():
    cfg = config()
    evidence = {}
    entries = list(cfg["sources"].items()) + [(name, {"path": "vendor/i3dgs/" + name, "commit": commit}) for name, commit in cfg["submodules"].items()]
    for name, spec in entries:
        path = ROOT / spec["path"]
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != spec["commit"]:
            raise ValueError(f"Pinned source revision changed: {name}")
        if subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError(f"Tracked source modifications in {name}")
        evidence[name] = actual
    for filename in ("xfeat.pt", "xfeat-lighterglue.pt"):
        path = ROOT / "vendor/i3dgs/submodules/xfeat/weights" / filename
        if not path.is_file() or path.stat().st_size < 1000:
            raise FileNotFoundError(f"Pinned XFeat checkpoint missing: {path}")
        evidence[filename] = sha256(path)
    return evidence


def verify_assets():
    """Validate the shared downloader's receipt against exact Part 2 model pins."""
    source = verify_sources()
    cfg = config()
    receipt = load_json(ROOT / "weights/i3dgs/verified.json")
    if receipt.get("status") != "verified":
        raise ValueError("Public Part 2 weight preparation has not completed")
    files = {entry["path"]: entry for entry in receipt["files"]}
    for directory, spec in cfg["weights"].items():
        for filename in spec["files"]:
            relative = f"weights/i3dgs/{directory}/{filename}"
            entry = files.get(relative, {})
            if entry.get("repo") != spec["repo_id"] or entry.get("revision") != spec["revision"] or entry.get("sha256") != sha256(ROOT / relative):
                raise ValueError(f"Missing or changed pinned weight: {relative}")
    return {"sources": source, "weights_receipt_sha256": sha256(ROOT / "weights/i3dgs/verified.json")}


def install_offline_routes():
    """Bind only official model loaders to immutable local sources and weights.

    This also installs the recorded MegaLoc dtype compatibility adapter. No
    network request is permitted in an allocated GPU job; unexpected loader
    calls fail explicitly.
    """
    import torch
    import urllib.request
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    cfg = config()
    original_hub = torch.hub.load
    xfeat = ROOT / "vendor/i3dgs/submodules/xfeat"
    megaloc = ROOT / "vendor/megaloc"
    sys.path.insert(0, str(megaloc))
    sys.path.insert(0, str(ROOT / "vendor/i3dgs"))

    def local_hub(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "verlab/accelerated_features" and model == "XFeat":
            kwargs.pop("trust_repo", None)
            return original_hub(str(xfeat), model, *args, source="local", **kwargs)
        if repo_or_dir == "gmberton/MegaLoc" and model == "get_trained_model":
            from megaloc_model import MegaLoc
            from safetensors.torch import load_file
            instance = MegaLoc()
            instance.load_state_dict(load_file(str(ROOT / "weights/i3dgs/megaloc/model.safetensors")), strict=True)
            return install_megaloc_dtype_compatibility(instance).eval()
        raise RuntimeError(f"Unprepared torch.hub model requested: {repo_or_dir}/{model}")

    def local_state(url, *args, **kwargs):
        basename = Path(urllib.parse.urlparse(url).path).name
        if basename not in {"xfeat.pt", "xfeat-lighterglue.pt"}:
            raise RuntimeError(f"Unprepared model weight requested: {basename}")
        return torch.load(xfeat / "weights" / basename, map_location=kwargs.get("map_location", "cpu"), weights_only=True)

    def block_download(*args, **kwargs):
        raise RuntimeError("Network download attempted during GPU work; run CPU asset preparation first")

    torch.hub.load = local_hub
    torch.hub.load_state_dict_from_url = local_state
    urllib.request.urlretrieve = block_download
    # Native LightGlue first checks a hardcoded global home cache. Always supply
    # the pinned checkpoint so an unrelated cached file cannot change results.
    from poses.lighterglue_matcher import LightGlue
    original_init = LightGlue.__init__
    def local_lightglue(self, weights_path=None, use_half=True, n_layers=None):
        return original_init(self, str(xfeat / "weights/xfeat-lighterglue.pt"), use_half, n_layers)
    LightGlue.__init__ = local_lightglue


def environment_receipt():
    import torch
    import torchvision
    import lpips
    import meshio
    import cupy
    import diff_gaussian_rasterization
    import simple_knn
    import fused_ssim
    import graphdecoviewer
    from depth_anything_3.api import DepthAnything3
    import xformers
    from xformers import _cpp_lib
    sources = verify_sources()
    cfg = config()["environment"]
    if sys.version_info[:2] != (3, 12) or torch.__version__.split("+")[0] != cfg["torch"] or torchvision.__version__.split("+")[0] != cfg["torchvision"]:
        raise ValueError("Part 2 environment differs from the official pinned Python/Torch versions")
    if torch.version.cuda != cfg["cuda"]:
        raise ValueError("Torch CUDA runtime differs from Part 2 configuration")
    if xformers.__version__ != "0.0.31" or getattr(_cpp_lib, "_cpp_library_load_exception", None) is not None:
        raise RuntimeError("Pinned CUDA 11.8 xformers extension failed to load")
    # CPU only: ensure pretrained LPIPS AlexNet is cached before requesting GPUs.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    lpips.LPIPS(net="alex", version="0.1", eval_mode=True, verbose=False).cpu().eval()
    receipt = {"status": "cpu_prepared_gpu_validation_pending", "python": sys.version,
               "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
               "sources": sources, "config_sha256": sha256(ROOT / "configs/part2.json"),
               "gpu_execution_validated": False, "no_gpu_job_submitted": True}
    atomic_json(ROOT / "logs/part2_environment_ready.json", receipt)
    return receipt


def verify_environment():
    """GPU startup requires a CPU preparation receipt and the pinned runtime."""
    receipt = load_json(ROOT / "logs/part2_environment_ready.json")
    if receipt.get("status") != "cpu_prepared_gpu_validation_pending" or receipt.get("gpu_execution_validated") is not False:
        raise ValueError("Part 2 CPU environment preparation receipt is missing or invalid")
    import torch
    import torchvision
    cfg = config()["environment"]
    if (sys.version_info[:2] != tuple(map(int, cfg["python"].split(".")))
            or torch.__version__.split("+")[0] != cfg["torch"]
            or torchvision.__version__.split("+")[0] != cfg["torchvision"]
            or torch.version.cuda != cfg["cuda"]):
        raise ValueError("Part 2 runtime is not the CPU-prepared pinned environment")
    if receipt.get("torch") != torch.__version__ or receipt.get("cuda") != torch.version.cuda:
        raise ValueError("Part 2 environment changed after CPU validation")
    return receipt
