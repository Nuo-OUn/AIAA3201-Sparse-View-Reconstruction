"""Execute the pinned official training entry point, with offline asset routing."""
import argparse
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, sha256
from p4.part2.pipeline import config, verify_input, metadata_cameras
from p4.part2.assets import (verify_assets, verify_environment, install_offline_routes,
                            MEGALOC_DTYPE_COMPATIBILITY)
from p4.part2.compatibility import (install_bootstrap_shape_compatibility,
                                    BOOTSTRAP_SHAPE_COMPATIBILITY)


def prepare_runtime(work, root=ROOT):
    """Expose pinned read-only sources while keeping native caches out of vendor."""
    work, root = Path(work), Path(root)
    (work / "models/cache").mkdir(parents=True, exist_ok=True)
    routes = ((work / "submodules", root / "vendor/i3dgs/submodules"),
              # Six CuPy kernels open poses/*.cu and compile with -Iposes;
              # cuda_utils.cuh must therefore be available through this route too.
              (work / "poses", root / "vendor/i3dgs/poses"),
              (work / "models/depth_anything_v2_vits.pth", root / "weights/i3dgs/dav2-small/depth_anything_v2_vits.pth"))
    for dest, source in routes:
        if not source.exists():
            raise FileNotFoundError(f"Missing pinned i3dgs runtime asset: {source}")
        if dest.exists() or dest.is_symlink():
            if not dest.is_symlink() or dest.resolve() != source.resolve():
                raise ValueError("Unexpected asset routing in i3dgs runtime directory")
        else:
            dest.symlink_to(source, target_is_directory=source.is_dir())
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    protocol = verify_input(output)
    assets = verify_assets()
    verify_environment()
    import torch
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Official reconstruction requires an allocated HPC CUDA job")
    if "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Project policy requires an allocated A40 GPU")
    cfg = config()
    work = ROOT / ".cache/part2" / protocol["protocol_hash"]
    prepare_runtime(work)
    os.chdir(work)
    install_offline_routes()
    install_bootstrap_shape_compatibility()
    # Official save() asks for VGG LPIPS even when test_hold=-1. There are no
    # test keyframes here; suppress only that unused model load (not any loss).
    from scene.scene_model_evaluation import EvaluationMixin
    def no_internal_test_metric(self):
        if any(kf.info["is_test"] for kf in self.keyframes):
            raise RuntimeError("Strict input pipeline unexpectedly produced a test keyframe")
    EvaluationMixin._ensure_lpips = no_internal_test_metric
    iterations = cfg["smoke"]["num_iterations_per_keyframe"] if protocol["diagnostic"] else cfg["num_iterations_per_keyframe"]
    sys.argv = [str(ROOT / "vendor/i3dgs/train.py"), "-s", str(output / "input"), "-m", str(output / "model"),
                "--downsampling", "1", "--test_hold", "-1", "--viewer_mode", "none", "--save_every", "-1",
                "--num_iterations", str(iterations), "--da3_model_dir", str(ROOT / "weights/i3dgs/da3-base")]
    if cfg["finetune_epochs"]:
        raise ValueError("Finetuning requires explicit output selection and a revised protocol; current native model is the initial final model")
    compatibility = {**MEGALOC_DTYPE_COMPATIBILITY,
        "bootstrap_shape": BOOTSTRAP_SHAPE_COMPATIBILITY, "implementation_sha256": {
        "p4/part2/assets.py": sha256(ROOT / "p4/part2/assets.py"),
        "p4/part2/compatibility.py": sha256(ROOT / "p4/part2/compatibility.py"),
        "scripts/part2_native.py": sha256(ROOT / "scripts/part2_native.py")}}
    atomic_json(output / "native_command.json", {"argv": sys.argv, "assets": assets, "protocol_hash": protocol["protocol_hash"],
                                               "asset_routing_only": False, "numerical_compatibility": compatibility,
                                               "unused_test_lpips_load_disabled": True,
                                               "reference_poses_used": False, "seed": 0})
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()
    from p4.common import load_json
    metadata_cameras(load_json(output / "model/metadata.json"), protocol)
    required = ["hierarchy.ply", "metadata.json", "sparse/0/cameras.bin", "sparse/0/images.bin"]
    receipt = {"status": "complete", "protocol_hash": protocol["protocol_hash"], "elapsed_seconds": time.perf_counter() - start,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
               "model_sha256": {name: sha256(output / "model" / name) for name in required},
               "numerical_compatibility": compatibility,
               "resume_supported": False, "reference_poses_used": False, "diagnostic": protocol["diagnostic"]}
    atomic_json(output / "native_complete.json", receipt)


if __name__ == "__main__":
    main()
