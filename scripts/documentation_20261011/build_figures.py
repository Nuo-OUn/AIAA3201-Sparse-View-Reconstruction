"""Draw reproducible reporting figures from frozen metrics and saved images.

This script does not import the training stack, select a checkpoint, or compute
new image metrics. Qualitative selection was frozen by collect_qualitative.py.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "runs/project_documentation_20261011"
FIGURES = ROOT / "docs/figures/reproduction_20261011"
REGISTRY = ROOT / "runs/baseline_practical_closure_20261011/release_v1/result_registry.json"
SCENES = ["Waymo-405841", "DL3DV-2", "Re10k-1"]
COLORS = ["#2166ac", "#d97722", "#258b6e"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name, vector=True):
    fig.savefig(FIGURES / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    if vector:
        fig.savefig(FIGURES / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.grid": True,
                         "grid.alpha": .2, "axes.axisbelow": True})
    cases = load(REGISTRY)["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    methods = ["colmap+3DGS", "vggt+3DGS", "vggt_omega+3DGS"]
    for ax, metric, title in zip(axes, ["psnr_db", "ssim", "lpips_alex"],
                                ["PSNR (dB), higher is better", "SSIM, higher is better", "LPIPS-Alex, lower is better"]):
        for j, method in enumerate(methods):
            values = [next(c for c in cases if c["scene"] == scene and c["display_name"] == method)["metrics"][metric] for scene in SCENES]
            ax.bar(np.arange(3) + (j - 1) * .23, values, width=.23, color=COLORS[j], label=method.replace("vggt_omega", "VGGT-Omega").replace("vggt", "VGGT").replace("colmap", "COLMAP"))
        ax.set_xticks(np.arange(3), ["Waymo (25)", "DL3DV (39)", "Re10k (9)"])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Part 1 | fixed 30k endpoints, seed 2026 | approved test RGB only")
    save(fig, "part1_test_metrics")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, scene in zip(axes, SCENES):
        anchor = next(c for c in cases if c["scene"] == scene and c["display_name"] == "R0@7000")["metrics"]["psnr_db"]
        for j, branch in enumerate(["C0", "C1", "C2"]):
            values = [anchor] + [next(c for c in cases if c["scene"] == scene and c["display_name"] == f"{branch}@{step}")["metrics"]["psnr_db"] for step in [10000, 13000]]
            ax.plot([7000, 10000, 13000], values, "o-", color=COLORS[j], label=branch)
        ax.set_title(scene)
        ax.set_xticks([7000, 10000, 13000], ["R0: 7k", "R1: 10k", "R2: 13k"])
        ax.set_ylabel("Test PSNR (dB)")
    axes[0].legend()
    fig.suptitle("Part 3 | stored test checkpoints; endpoints were fixed, not selected by test score")
    save(fig, "part3_test_trajectory")

    evidence = load(EVIDENCE / "training_evidence.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    val_fig, val_axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, val_ax, scene in zip(axes, val_axes, SCENES):
        for j, method in enumerate(methods):
            case = next(c for c in evidence["cases"] if c["scene"] == scene and c["display_name"] == method)
            trace = case["training_curve"]
            ax.plot([x["iteration"] for x in trace], [x["training_loss"] for x in trace],
                    color=COLORS[j], linewidth=.8, alpha=.85, label=method)
            curve = sorted(case["validation_curve"], key=lambda x: x["iteration"])
            val_ax.plot([x["iteration"] for x in curve], [x["metrics"]["psnr_db"] for x in curve],
                        "o-", color=COLORS[j], label=method)
        ax.set_yscale("log")
        for a in (ax, val_ax):
            a.set_title(scene)
            a.set_xlabel("Logged iteration")
            a.set_xticks([0, 5000, 10000, 15000, 20000, 25000, 30000],
                         ["0", "5k", "10k", "15k", "20k", "25k", "30k"])
        ax.set_ylabel("Raw sampled-view loss (log scale)")
        val_ax.set_ylabel("Validation PSNR (dB)")
    axes[0].legend(fontsize=8)
    val_axes[0].legend(fontsize=8)
    fig.suptitle("Part 1 | raw logged losses, no smoothing; not full-training-set metrics")
    val_fig.suptitle("Part 1 | approved validation membership | 5 saved checkpoints; fixed final model retained")
    save(fig, "part1_training_loss")
    save(val_fig, "part1_validation_trajectory")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True)
    for col, scene in enumerate(SCENES):
        for j, branch in enumerate(["C0", "C1", "C2"]):
            branch_cases = sorted([c for c in evidence["cases"] if c["part"] == "part3" and
                                   c["scene"] == scene and c["display_name"].startswith(branch + "@")],
                                  key=lambda c: c["iteration"])
            trace = [r for c in branch_cases for r in c["training_curve"]]
            axes[0, col].plot([r["iteration"] for r in trace], [r["real_loss"] for r in trace],
                              color=COLORS[j], linewidth=.9, label=branch)
            pseudo = [r for r in trace if r["pseudo_loss"] is not None]
            if pseudo:
                axes[1, col].plot([r["iteration"] for r in pseudo], [.3 * r["pseudo_loss"] for r in pseudo],
                                  color=COLORS[j], linewidth=.9, label=branch)
        for row in range(2):
            axes[row, col].axvline(10000, ls="--", c="gray", lw=.8)
            axes[row, col].set_xlabel("Logged iteration (R1 / R2)")
        axes[0, col].set_title(scene)
        axes[0, col].set_ylabel("Raw real-view loss")
        axes[1, col].set_ylabel("0.3 x logged pseudo loss")
    axes[0, 0].legend()
    axes[1, 0].legend()
    fig.suptitle("Part 3 | sampled losses at saved log steps; C0 has no pseudo supervision")
    save(fig, "part3_training_loss")

    manifest = load(EVIDENCE / "qualitative/manifest.json")
    for item in manifest["images"]:
        assert sha(EVIDENCE / "qualitative" / item["display_path"]) == item["sha256"]
    comparisons = {
        "part1_qualitative": ["reference", *methods],
        "part2_qualitative": ["reference", "i3dgs-online-full", "i3dgs-online-sparse"],
        "part3_qualitative": ["reference", "C0@13000", "C1@13000", "C2@13000"],
    }
    for name, columns in comparisons.items():
        fig, axes = plt.subplots(3, len(columns), figsize=(3.6 * len(columns), 7.7))
        for i, scene in enumerate(SCENES):
            for j, method in enumerate(columns):
                item = next(x for x in manifest["images"] if x["scene"] == scene and x["method"] == method)
                ax = axes[i, j]
                ax.imshow(Image.open(EVIDENCE / "qualitative" / item["display_path"]))
                ax.axis("off")
                title = "Reference RGB" if method == "reference" else method.replace("vggt_omega", "VGGT-Omega").replace("vggt", "VGGT").replace("colmap", "COLMAP")
                ax.set_title(title, fontsize=10)
                if method == "reference":
                    caption = f"{scene} | {item['image_name']}"
                else:
                    f = item["per_frame"]
                    caption = f"{f['psnr_db']:.2f} dB | SSIM {f['ssim']:.3f} | Alex {f['lpips_alex']:.3f}"
                ax.text(.5, -.055, caption, ha="center", va="top", transform=ax.transAxes, fontsize=9)
        fig.suptitle("Fixed middle filename of approved test membership | stored renders, no image enhancement", fontsize=12)
        fig.subplots_adjust(top=.92, bottom=.05, hspace=.32, wspace=.04)
        save(fig, name, vector=False)
    receipt = {"source_registry": REGISTRY.relative_to(ROOT).as_posix(),
               "source_registry_sha256": sha(REGISTRY),
               "training_evidence_sha256": sha(EVIDENCE / "training_evidence.json"),
               "qualitative_manifest_sha256": sha(EVIDENCE / "qualitative/manifest.json"),
               "no_new_model_evaluation": True,
               "figures": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in sorted(FIGURES.iterdir())]}
    (EVIDENCE / "figure_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(receipt['figures'])} figure files; 27 source images verified")


if __name__ == "__main__":
    main()
