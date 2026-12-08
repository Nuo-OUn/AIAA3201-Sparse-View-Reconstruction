# Reproduction

## Tables and figures (CPU only)

From this folder, install `requirements-analysis.txt` and a CPU PyTorch build if you want to test the scorer:

```bash
python -m pip install -r requirements-analysis.txt
python tools/summarize.py
python tools/validate.py
python visualization/code/plot_statistics.py
python visualization/code/plot_qualitative.py
python visualization/code/build_atlas.py
```

The supplied PDF figures/atlas are ready to use; regenerating the figures also produces SVG and 400 dpi PNG. Content-addressed real PNG inputs and the full per-target diagnostic CSV are included. Raw tensor video caches are unnecessary for plotting and are omitted. Plots are based on actual experimental pixels, with identical documented crops and no generative editing.

## Original scorer (CPU or CUDA)

```bash
python tools/scorer.py inspect
python tools/scorer.py score --features your_features.pt --output scores.pt
```

The input is a weights-only-safe tensor dictionary with `vectors[...,3848]` and matching `available[...]`. Use the frozen `build_features` implementation and camera/GT contract when constructing features. Scores are set to negative infinity for unavailable candidates; selection is per-camera argmax. The tool does not read target GT or modify image pixels. It reconstructs model metadata from `models/frame_scorer.json` and loads `models/frame_scorer.pt` with `weights_only=True`.

For training from admitted cached features, use `scale399_qss.train_frame` with exact packet pointers, original fit/validation scene lists and adapter SHA. The source's guard prevents overwriting completed output. The full original packets are large and must be regenerated from licensed data or retrieved through a separately authorized artifact exchange. Do not train on the 28 test scenes.

## Trained repair adapters

Download and verify the supplied G1/W0 adapters following `models/README.md`; no repair-model retraining is needed to use these exact endpoints. Bind their paths to the new workspace spec. Their original training/checkpoint evidence is in the adjacent endpoint JSONs.

## Full reconstruction environment

Reference runtime is Linux/Python 3.11, PyTorch 2.6.0 + CUDA 12.4. `configs/environment.lock.json` records observed package versions without private install URLs; `requirements-runtime.txt` lists core packages. Restore the native sources under a new project root, and add `code/campaign`, `code/native_project`, `code/trajectories`, `code/runtime_adapters` and `code` to `PYTHONPATH`. The release manifest in `provenance/release_manifest.json` records the current source files. The source maps and `scientific_export_validation.json` document the original export, including its source hashes and AST comparisons. To replay a historical job, use the source revision and hashes in its original spec.

Fetch DINOv2 at the pinned revision with `python tools/fetch_dependencies.py --dinov2`; no weights are downloaded automatically. GSFixer diffusion weights are identified in `configs/official_weight_provenance.json`. The source's official VGG evaluator needs `vgg16-397923af.pth` and `vgg.pth` in a supplied Torch cache; it fails if they are absent instead of replacing them silently. PR-IQA and CrossScore source revisions, submodule metadata and upstream instructions are retained in `dependencies/`. Their large network weights are external.

Rebuild `simple-knn` and `diff-gaussian-rasterization` from the included native source for the chosen architecture. Bind current data, Python interpreters, DINO code/weights, native source pointers and model endpoints into a new exact-spec manifest. Preserve the scientific values from `configs/scale399_protocol.json` and `docs/PROTOCOL.md`; source-path aliases must be resolved before hashing a runnable spec. Historical owner/account ACL publication helpers are not portable scheduling tools and need site-specific bindings.

The scientific stage order is: admitted cameras/images → shared sparse 7k parents and training conditions → G1/W0 fitting → immutable W0 candidate/reference pool → original scorer/features and per-frame selection → independent 30k branches → official metrics and paired scene summaries. Independent ready scenes can run concurrently. `scale399_training.py`, `scale399_features.py`, `scale399_native_entry.py` and their H100 adapters define the stage interfaces. No script in this package is run or submitted remotely by the analysis commands above.
