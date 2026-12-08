# Deployed model assets

`frame_scorer.pt` is the original deployed scoring head. Its tensors and
normalization are preserved exactly; private source pointers were removed.
Use `torch.load(..., weights_only=True)` or `python tools/scorer.py inspect`.

The two learned 1000-update adapters are in the [same repository's model release](https://github.com/Nuo-OUn/AIAA3201-Sparse-View-Reconstruction/releases/tag/weaver-gs-paper-20261114).
Download `G1_adapter_1000.pt` and `W0_adapter_1000.pt`, place them in a local
`external/models/` directory, and verify their SHA-256 against `adapters.json`.
They are separate release assets because each exceeds GitHub's single-file Git
limit.

With an authenticated GitHub CLI, for example:

```bash
gh release download weaver-gs-paper-20261114 --repo Nuo-OUn/AIAA3201-Sparse-View-Reconstruction --pattern '*_adapter_1000.pt' --dir external/models
python tools/verify_adapters.py external/models
```

The endpoint JSONs record the exact original training completion and checkpoint
hashes. The adapters need the separately obtained, hash-bound official GSFixer
base model; they are not standalone diffusion models. Optimizer checkpoints,
large third-party weights and full datasets are not included.
