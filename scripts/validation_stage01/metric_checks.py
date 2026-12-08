"""Read-only metric comparison; writes exclusively to a new validation namespace.

prepare freezes criteria before inference. cpu checks PSNR/SSIM; gpu checks
independent LPIPS-Alex implementations; vgg is a separate optional supplement.
No stage downloads weights, trains, renders a model, or changes an old result.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor/gaussian-splatting"
COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"
DEFAULT = ROOT / "runs/validation_stage01_20261007/stage1_metrics"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def source_identity():
    actual = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise RuntimeError("Independent reference must use the locked official 3DGS commit")
    if subprocess.run(["git", "-C", str(VENDOR), "diff", "--quiet", "HEAD", "--",
                       "utils/loss_utils.py", "utils/image_utils.py", "metrics.py", "lpipsPyTorch"], check=False).returncode:
        raise RuntimeError("Official reference metric files have local modifications")
    files = [Path(__file__), ROOT / "p4/evaluate.py", ROOT / "p4/part2/evaluation.py",
             VENDOR / "utils/loss_utils.py", VENDOR / "utils/image_utils.py",
             VENDOR / "metrics.py", *sorted((VENDOR / "lpipsPyTorch").rglob("*.py"))]
    return {"official_commit": actual, "files": {relative(p): sha(p) for p in files}}


def cases():
    result = []
    for scene in SCENES:
        for method in ("colmap", "vggt", "vggt_omega"):
            result.append(("part1", scene, f"runs/part1/{scene}/{method}/gs/evaluation/test/iteration_30000"))
        for setting in ("full", "sparse"):
            result.append(("part2", scene, f"runs/part2/{scene}/{setting}/evaluation/test"))
        prefix = f"runs/part3/{scene}/seed2026"
        result.append(("part3", scene, prefix + "/R0/evaluation/test/iteration_7000"))
        for branch in ("C0", "C1", "C2"):
            for rnd, iteration in ((1, 10000), (2, 13000)):
                result.append(("part3", scene, f"{prefix}/{branch}/R{rnd}/evaluation/test/iteration_{iteration}"))
    return result


def prepare(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Validation output must be empty; never overwrite previous criteria or evidence")
    epsilon = float(np.finfo(np.float32).eps)
    criteria = {
        "schema_version": 1, "declared_before_metric_inference": True,
        "sources": source_identity(), "selection": "36 fixed groups; sorted test first/middle/last, 108 pairs",
        "pair_order": ["saved_prediction_PNG", "prepared_heldout_target_PNG"],
        "rgb_policy": "RGB uint8 PNG -> float32 /255; no resize, crop, mask, exposure, alignment or channel swap",
        "independent_reference": "locked official image_utils.psnr, loss_utils.ssim, lpipsPyTorch.modules.lpips.LPIPS",
        "project_path": "p4.evaluate.psnr_from_mse; P2 ssim_3dgs / P1&P3 official loss_utils.ssim; installed lpips.LPIPS Alex v0.1",
        "reference_must_not_call_project_metrics": True,
        "precision": "FP32 both torch implementations, TF32 disabled, eval and no_grad; NumPy MSE uses float64",
        "thresholds": {
            "mse_float32_relative": 32 * epsilon,
            "psnr_db_absolute": float(-10 / math.log(10) * math.log1p(-32 * epsilon)),
            "ssim_absolute": 64 * epsilon,
            "lpips_absolute_floor": 64 * epsilon,
            "lpips_relative": 64 * epsilon,
            "repeat_multiplier": 8,
            "lpips_rule": "abs(project-reference) <= floor + relative*abs(reference) + 8*max(within_implementation_repeat_delta)",
            "repeat_stability_limit": 64 * epsilon,
            "rationale": "FP32 epsilon-scaled reduction/normalization roundoff (32/64 eps); repeated identical inference separately tests stability. No score-level dB margin or dataset-dependent tuning.",
        },
        "historical_float_comparison": "DESCRIPTIVE_ONLY; original float render tensors were not stored. PNG changes plus backend/implementation differences cannot be assigned solely to quantization.",
        "controlled_quantization": "deterministic saved-PNG-derived float perturbation, then in-memory PNG roundtrip; paired metrics before/after isolate quantization for this constructed tensor only",
        "vgg": {"status": "CONDITIONAL_CACHE_ONLY", "backbone_file": "vgg16-397923af.pth", "required_backbone_bytes": 553433881,
                "official_default_protocol": "explicit VGG v0.1 on RGB [0,1], matching locked metrics.py call",
                "additional_normalized_protocol": "explicit VGG v0.1 on RGB [-1,1], named separately",
                "alex_vgg_numerical_pass_fail": False, "within_vgg_implementation_comparison": True, "download_allowed": False},
        "p2_exposure_protocol": {
            "native_training": "official learned per-keyframe colour correction, default lr_colour_corr=0.001",
            "official_test": "harmonize_test_exposure averages neighbouring train colour matrices; render_from_id applies correction",
            "project_test": "SceneModel.from_scene hierarchy; direct render, no heldout exposure fit or colour correction",
            "metadata_serialization": "official Keyframe.to_json stores info/Rt/f only; trained colour matrices are not persisted",
            "interpretation": "protocol difference, not corrected or retrained by this check",
            "source_files": {relative(p): sha(p) for p in (
                ROOT / "vendor/i3dgs/scene/scene_model_evaluation.py", ROOT / "vendor/i3dgs/scene/keyframe.py",
                ROOT / "vendor/i3dgs/args.py", ROOT / "scripts/part2_native.py")},
        },
    }
    # This is written before even opening any saved render pixels.
    publish(output / "criteria.json", criteria)
    pairs = []
    for part, scene, folder in cases():
        base = ROOT / folder
        summary, rows = read(base / "summary.json"), read(base / "per_frame.json")
        if summary["status"] != "complete" or summary.get("diagnostic") or summary["split"] != "test":
            raise ValueError("Expected complete formal test outputs")
        if sha(base / "per_frame.json") != summary["per_frame_sha256"]:
            raise ValueError("Old metric evidence hash mismatch")
        manifest = read(ROOT / "data/prepared" / scene / "manifest.json")
        test = sorted((f for f in manifest["frames"] if f["split"] == "test"), key=lambda f: f["image_name"])
        rows = sorted(rows, key=lambda row: row["image_name"])
        if [f["image_name"] for f in test] != [row["image_name"] for row in rows]:
            raise ValueError("Saved result does not cover the exact frozen test set")
        for index in (0, len(rows) // 2, len(rows) - 1):
            row, target = rows[index], test[index]
            pred = base / row["render_path"]
            truth = ROOT / "data/prepared" / scene / target["processed_path"]
            if sha(pred) != row["render_sha256"] or sha(truth) != row["target_sha256"] or sha(truth) != target["processed_sha256"]:
                raise ValueError("Saved pair provenance mismatch")
            pairs.append({"part": part, "scene": scene, "case": folder, "image_name": row["image_name"], "test_index": index,
                          "prediction": relative(pred), "target": relative(truth), "prediction_sha256": sha(pred), "target_sha256": sha(truth),
                          "historical_float_metrics": {k: row[k] for k in ("mse", "psnr_db", "ssim", "lpips_alex")},
                          "old_summary_sha256": sha(base / "summary.json")})
    if len(pairs) != 108:
        raise ValueError("Expected exactly 108 fixed image pairs")
    publish(output / "input_pairs.json", {"pairs": pairs, "criteria_sha256": sha(output / "criteria.json")})
    return {"status": "PREPARED", "pairs": len(pairs), "criteria_sha256": sha(output / "criteria.json")}


def frozen_inputs(output):
    criteria, inputs = read(output / "criteria.json"), read(output / "input_pairs.json")
    if sha(output / "criteria.json") != inputs["criteria_sha256"] or criteria["sources"] != source_identity():
        raise ValueError("Predeclared criteria or source code changed")
    return criteria, inputs["pairs"]


def pixels(pair):
    arrays = []
    for key in ("prediction", "target"):
        path = ROOT / pair[key]
        if sha(path) != pair[key + "_sha256"]:
            raise ValueError("Frozen input changed")
        with Image.open(path) as im:
            if im.mode != "RGB" or im.format != "PNG":
                raise ValueError("Expected original RGB PNG; conversions are prohibited")
            arrays.append(np.array(im))
    if arrays[0].shape != arrays[1].shape:
        raise ValueError("Pair shapes differ; crop/resize is forbidden")
    return arrays


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor(rgb, torch, device):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 255


def controlled_float_and_png(prediction):
    import torch
    # A constructed test input, explicitly NOT a recovered original render.
    phase = torch.arange(prediction.numel(), device=prediction.device, dtype=torch.float32).reshape(prediction.shape)
    before = (prediction + (0.4 / 255) * torch.sin(phase * .37)).clamp(0, 1)
    uint8 = np.rint(before[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    memory = io.BytesIO()
    Image.fromarray(uint8).save(memory, format="PNG")
    memory.seek(0)
    with Image.open(memory) as im:
        after = tensor(np.array(im), torch, prediction.device)
    return before, after


def configure_torch():
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def cpu(output):
    criteria, pairs = frozen_inputs(output)
    destination = output / "cpu_v1"
    if destination.exists():
        raise FileExistsError("CPU evidence already exists")
    torch = configure_torch()
    sys.path.insert(0, str(ROOT))
    from p4.evaluate import psnr_from_mse
    from p4.part2.evaluation import ssim_3dgs
    official_image = load_module("validation_reference_image", VENDOR / "utils/image_utils.py")
    official_loss = load_module("validation_reference_loss", VENDOR / "utils/loss_utils.py")
    project_loss = load_module("validation_project_loss", VENDOR / "utils/loss_utils.py")
    thresholds = criteria["thresholds"]
    results, began = [], time.perf_counter()
    with torch.no_grad():
        for pair in pairs:
            a, b = pixels(pair)
            x, y = tensor(a, torch, "cpu"), tensor(b, torch, "cpu")
            mse64 = float(np.mean(((a.astype(np.float64) - b.astype(np.float64)) / 255) ** 2))
            mse32 = float(((x - y) ** 2).mean())
            independent = {"mse_numpy_float64": mse64, "psnr_official": float(official_image.psnr(x, y).mean()),
                           "ssim_official": float(official_loss.ssim(x, y))}
            project_ssim = (lambda q, t: ssim_3dgs(q[0], t[0])) if pair["part"] == "part2" else project_loss.ssim
            project = {"mse": mse32, "psnr_db": psnr_from_mse(mse32), "ssim": float(project_ssim(x, y))}
            delta = {"mse": abs(mse32 - mse64), "psnr_db": abs(project["psnr_db"] - independent["psnr_official"]),
                     "ssim": abs(project["ssim"] - independent["ssim_official"])}
            before, after = controlled_float_and_png(x)
            q = []
            for value in (before, after):
                q.append({"psnr_db": float(official_image.psnr(value, y).mean()), "ssim": float(official_loss.ssim(value, y))})
            passed = (delta["mse"] <= thresholds["mse_float32_relative"] * max(mse64, np.finfo(np.float64).tiny)
                      and delta["psnr_db"] <= thresholds["psnr_db_absolute"] and delta["ssim"] <= thresholds["ssim_absolute"])
            results.append({"case": pair["case"], "image_name": pair["image_name"], "shape": list(a.shape), "status": "PASS" if passed else "FAIL",
                            "project_saved_png": project, "independent_same_png": independent, "implementation_abs_delta": delta,
                            "historical_float_metrics": pair["historical_float_metrics"],
                            "png_minus_historical_descriptive": {k: project[k] - pair["historical_float_metrics"][k] for k in ("mse", "psnr_db", "ssim")},
                            "controlled_quantization": {"constructed_float": q[0], "png_roundtrip": q[1],
                                "delta_png_minus_float": {k: q[1][k] - q[0][k] for k in q[0]}, "not_original_render": True}})
    publish(destination / "per_frame.json", results)
    summary = {"status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL", "pairs": len(results),
               "seconds": time.perf_counter() - began, "criteria_sha256": sha(output / "criteria.json"),
               "inputs_sha256": sha(output / "input_pairs.json"), "per_frame_sha256": sha(destination / "per_frame.json"),
               "max_implementation_abs_delta": {k: max(r["implementation_abs_delta"][k] for r in results) for k in ("mse", "psnr_db", "ssim")},
               "ssim_independence_note": "P1/P3 already use official SSIM; P2 is separately implemented. Reference never imports project metrics.",
               "torch": torch.__version__, "lpips": "PENDING_GPU"}
    publish(destination / "summary.json", summary)
    return summary


@contextmanager
def cache_only_loaders(torch, lpips_package):
    """Route only official linear weights to the installed v0.1 files; ban HTTP."""
    import urllib.request
    original_hub, original_download, original_urlopen = torch.hub.load_state_dict_from_url, torch.hub.download_url_to_file, urllib.request.urlopen
    weights = Path(lpips_package.__file__).parent / "weights/v0.1"
    def local_state(url, *args, **kwargs):
        for net in ("alex", "vgg"):
            expected = f"https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/{net}.pth"
            if url == expected:
                return torch.load(weights / (net + ".pth"), map_location="cpu", weights_only=True)
        raise RuntimeError("Unapproved reference URL (network disabled): " + str(url))
    def blocked(*args, **kwargs):
        raise RuntimeError("Network downloads are prohibited; CPU cache preparation is a separate authorized action")
    torch.hub.load_state_dict_from_url = local_state
    torch.hub.download_url_to_file = blocked
    urllib.request.urlopen = blocked
    try:
        yield weights
    finally:
        torch.hub.load_state_dict_from_url, torch.hub.download_url_to_file, urllib.request.urlopen = original_hub, original_download, original_urlopen


def gpu(output, net="alex"):
    criteria, pairs = frozen_inputs(output)
    destination = output / ("gpu_v1" if net == "alex" else "vgg_v1")
    if destination.exists():
        raise FileExistsError("Metric evidence already exists; do not overwrite")
    torch = configure_torch()
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    backbone = cache / ("alexnet-owt-7be5be79.pth" if net == "alex" else "vgg16-397923af.pth")
    if not backbone.is_file():
        result = {"status": "UNVERIFIED", "reason": "backbone_not_cached_download_prohibited", "backbone": str(backbone),
                  "required_bytes": 244408911 if net == "alex" else 553433881, "criteria_sha256": sha(output / "criteria.json")}
        publish(destination / "summary.json", result)
        return result
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("LPIPS validation requires an allocated HPC A40 job")
    import lpips
    sys.path.insert(0, str(VENDOR))
    from lpipsPyTorch.modules.lpips import LPIPS as OfficialLPIPS
    started, results = time.perf_counter(), []
    thresholds = criteria["thresholds"]
    with cache_only_loaders(torch, lpips) as weights:
        reference = OfficialLPIPS(net_type=net, version="0.1").to("cuda").eval()
        project = lpips.LPIPS(net=net, version="0.1", eval_mode=True, verbose=False).to("cuda").eval()
        with torch.no_grad():
            for pair in pairs:
                a, b = pixels(pair)
                x, y = tensor(a, torch, "cuda"), tensor(b, torch, "cuda")
                xn, yn = x * 2 - 1, y * 2 - 1
                reference_repeats = [float(reference(xn, yn).item()) for _ in range(2)]
                row = {"case": pair["case"], "image_name": pair["image_name"], "net": net,
                       "reference_normalized_minus1_to1_repeats": reference_repeats}
                before, after = controlled_float_and_png(x)
                quant = [float(reference(value * 2 - 1, yn).item()) for value in (before, after)]
                row["controlled_quantization"] = {"constructed_float": quant[0], "png_roundtrip": quant[1],
                    "delta_png_minus_float": quant[1] - quant[0], "not_original_render": True}
                if project is not None:
                    project_repeats = [float(project(xn, yn).item()) for _ in range(2)]
                    repeat_delta = max(abs(reference_repeats[1] - reference_repeats[0]), abs(project_repeats[1] - project_repeats[0]))
                    tolerance = thresholds["lpips_absolute_floor"] + thresholds["lpips_relative"] * abs(reference_repeats[0]) + thresholds["repeat_multiplier"] * repeat_delta
                    delta = abs(project_repeats[0] - reference_repeats[0])
                    row.update({f"project_{net}_repeats": project_repeats, "within_implementation_repeat_delta": repeat_delta,
                                "implementation_abs_delta": delta, "predeclared_tolerance": tolerance,
                                "status": "PASS" if delta <= tolerance and repeat_delta <= thresholds["repeat_stability_limit"] else "FAIL"})
                    if net == "alex":
                        row.update({"historical_float_lpips_alex": pair["historical_float_metrics"]["lpips_alex"],
                                    "png_minus_historical_descriptive": project_repeats[0] - pair["historical_float_metrics"]["lpips_alex"]})
                    else:
                        raw_reference = float(reference(x, y).item())
                        raw_project = float(project(x, y).item())
                        raw_delta = abs(raw_project - raw_reference)
                        raw_tolerance = thresholds["lpips_absolute_floor"] + thresholds["lpips_relative"] * abs(raw_reference)
                        row.update({"official_default_vgg_rgb01": raw_reference, "project_explicit_vgg_rgb01": raw_project,
                                    "vgg_rgb01_implementation_abs_delta": raw_delta, "vgg_rgb01_tolerance": raw_tolerance,
                                    "alex_vgg_score_comparison": "NOT_PERFORMED_DIFFERENT_METRICS"})
                        if raw_delta > raw_tolerance:
                            row["status"] = "FAIL"
                if not all(math.isfinite(v) for v in reference_repeats + quant):
                    raise ValueError("Nonfinite independent LPIPS result")
                results.append(row)
        publish(destination / "per_frame.json", results)
        summary = {"status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL", "net": net,
                   "pairs": len(results), "seconds": time.perf_counter() - started,
                   "criteria_sha256": sha(output / "criteria.json"), "inputs_sha256": sha(output / "input_pairs.json"),
                   "per_frame_sha256": sha(destination / "per_frame.json"),
                   "backbone": {"path": str(backbone), "bytes": backbone.stat().st_size, "sha256": sha(backbone)},
                   "linear_weights": {"path": str(weights / (net + ".pth")), "sha256": sha(weights / (net + ".pth"))},
                   "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                   "reference_normalization": "RGB_minus1_to1", "vgg_default_normalization": "RGB_zero_to_one" if net == "vgg" else None,
                   "reference_code": "locked_official_lpipsPyTorch", "source_identity": criteria["sources"]}
        summary.update({"max_implementation_abs_delta": max(r["implementation_abs_delta"] for r in results),
                            "max_repeat_delta": max(r["within_implementation_repeat_delta"] for r in results),
                            "vgg_cache_status": "CACHED_BUT_SEPARATE_VGG_MODE_REQUIRED" if (cache / "vgg16-397923af.pth").is_file() else "UNVERIFIED_NOT_CACHED",
                            "vgg_required_bytes": 553433881})
        if net == "vgg":
            summary["max_vgg_rgb01_implementation_abs_delta"] = max(r["vgg_rgb01_implementation_abs_delta"] for r in results)
        publish(destination / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "cpu", "gpu", "vgg"), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not output.resolve().is_relative_to((ROOT / "runs/validation_stage01_20261007").resolve()):
        raise ValueError("Output must stay inside the new validation namespace")
    result = prepare(output) if args.mode == "prepare" else cpu(output) if args.mode == "cpu" else gpu(output, "alex" if args.mode == "gpu" else "vgg")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
