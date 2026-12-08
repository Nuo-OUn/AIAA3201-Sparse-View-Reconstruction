# AIAA 3201 Project 4: Sparse-View 3D Reconstruction

Haowen Yan and Qixian Deng

We compare camera initialization and online Gaussian reconstruction, then test when restored video frames improve held-out views. Weaver-GS compares learned and random frame selection from the same candidate pool.

| Directory | Contents |
| --- | --- |
| [p4](p4), [scripts](scripts), [configs](configs), [tests](tests) | Course pipeline, experiment configurations and tests |
| [Reproduction guide](docs/CODE_GUIDE.zh-CN.md) | Environment, data preparation, training and evaluation |
| [Course results](docs/REPRODUCTION_RESULTS.zh-CN.md), [runs](runs) | Measurements and per-run records |
| [Weaver-GS](Weaver-GS) | Frame-selection code, frozen scorer, experiment results and visualizations |
| [Consistency-GS](Consistency-GS) | Additional restoration experiments |

The original runs used Linux and CUDA. Replace site-specific paths before starting a new run. See the component directories for third-party dependencies, model weights and data access.
