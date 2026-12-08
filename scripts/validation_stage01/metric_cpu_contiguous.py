"""CPU-only layout compatibility wrapper for frozen Stage 1 metric checks.

The original script, inputs, official metric implementations and acceptance
criteria remain unchanged. Only its RGB tensor loader's return value is made
contiguous, matching torchvision ToTensor's channel-first memory layout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().with_name("metric_checks.py")


def load_checks():
    spec = importlib.util.spec_from_file_location("frozen_stage1_metric_checks", SCRIPT)
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    return checks


def install_contiguous_loader(checks):
    original_tensor = checks.tensor

    def contiguous_tensor(rgb, torch, device):
        return original_tensor(rgb, torch, device).contiguous()

    checks.tensor = contiguous_tensor
    return original_tensor


def record_revision(checks, output):
    # Verify all original frozen sources before publishing or running metrics.
    checks.frozen_inputs(output)
    evidence = {
        "schema_version": 1,
        "revision": "cpu_tensor_contiguous_only",
        "recorded_before_wrapper_metric_inference": True,
        "wrapper": {"path": checks.relative(Path(__file__)), "sha256": checks.sha(__file__)},
        "frozen_script": {"path": checks.relative(SCRIPT), "sha256": checks.sha(SCRIPT)},
        "criteria_sha256": checks.sha(output / "criteria.json"),
        "input_pairs_sha256": checks.sha(output / "input_pairs.json"),
        "failure_job": "12939111",
        "reason": "Official image_utils.psnr uses view(batch,-1), which rejects the previous noncontiguous permute result.",
        "change": "Wrap only metric_checks.tensor return in .contiguous(); pixels, dtype, dimensions and device are unchanged.",
        "official_protocol_match": "torchvision.transforms.functional.to_tensor converts HWC to CHW with permute(...).contiguous().",
        "unchanged": ["frozen metric_checks.py", "official functions", "criteria and thresholds", "image pairs", "RGB range", "crop/mask/exposure", "historical results"],
        "output": checks.relative(output / "cpu_v1"),
    }
    path = output / "cpu_contiguous_revision.json"
    if path.exists():
        if checks.read(path) != evidence:
            raise ValueError("Existing CPU compatibility evidence differs; do not overwrite it")
    else:
        checks.publish(path, evidence)
    return path


def self_test(checks, original_tensor, output):
    torch = checks.configure_torch()
    _, pairs = checks.frozen_inputs(output)
    a, b = checks.pixels(pairs[0])
    raw = original_tensor(a, torch, "cpu")
    x, y = checks.tensor(a, torch, "cpu"), checks.tensor(b, torch, "cpu")
    if not x.is_contiguous() or not y.is_contiguous() or not torch.equal(raw, x):
        raise AssertionError("Contiguous loader must preserve every input value")
    official = checks.load_module("contiguous_probe_official_image", checks.VENDOR / "utils/image_utils.py")
    with torch.no_grad():
        value = float(official.psnr(x, y).mean())
        _, roundtrip = checks.controlled_float_and_png(x)
    if not checks.math.isfinite(value) or not roundtrip.is_contiguous():
        raise AssertionError("Official PSNR or controlled PNG roundtrip remains invalid")
    return {"status": "SELF_TEST_PASS", "shape": list(a.shape),
            "original_contiguous": raw.is_contiguous(), "corrected_contiguous": x.is_contiguous(),
            "pixel_values_exactly_equal": True, "official_psnr_call_finite": True,
            "controlled_roundtrip_contiguous": True}


def main():
    checks = load_checks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=checks.DEFAULT)
    parser.add_argument("--self-test", action="store_true", help="one-pair CPU layout check; no cpu_v1 result files")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else checks.ROOT / args.output
    if not output.resolve().is_relative_to((checks.ROOT / "runs/validation_stage01_20261007").resolve()):
        raise ValueError("Output must stay inside the new validation namespace")
    evidence = record_revision(checks, output)
    original_tensor = install_contiguous_loader(checks)
    result = self_test(checks, original_tensor, output) if args.self_test else checks.cpu(output)
    print(json.dumps({"compatibility_evidence": checks.relative(evidence), "result": result}, indent=2, allow_nan=False))
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
