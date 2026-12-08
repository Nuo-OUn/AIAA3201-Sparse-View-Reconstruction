"""Small, recorded compatibility adapters around the pinned official pipeline."""
from __future__ import annotations

from functools import wraps


BOOTSTRAP_SHAPE_COMPATIBILITY = {
    "name": "i3dgs_variable_bootstrap_capacity_v1",
    "official_commit": "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42",
    "trigger": "EOF bootstrap can contain fewer than the configured 8 cameras",
    "scope": "grow indexing buffer and select same official MiniBA at actual camera count",
    "point_budget_changed": False,
    "matches_or_observations_dropped": False,
    "extra_constructor_rng_preserved": True,
}


def _ensure_bootstrap_shape(initializer, n_cams, miniba_type):
    """The official EOF path changes camera count, but its buffers/graph do not."""
    import torch
    if n_cams < 2:
        raise ValueError("Official i3dgs bootstrap requires at least two cameras")
    npts = initializer.num_pts_miniba_bootstrap
    per_camera = npts // n_cams
    if initializer._bp_aligned.numel() < per_camera:
        initializer._bp_aligned = torch.arange(
            per_camera, dtype=initializer._bp_aligned.dtype,
            device=initializer._bp_aligned.device)
    current = initializer.miniba_bootstrap
    if current.n_cams == n_cams:
        return
    cache = getattr(initializer, "_p4_bootstrap_optimizers", None)
    if cache is None:
        cache = {current.n_cams: current}
        initializer._p4_bootstrap_optimizers = cache
    if n_cams not in cache:
        # Read every option from the existing official optimizer; no BA tuning.
        optimizer = current.optimizer
        options = {name: getattr(optimizer, name) for name in (
            "optimize_focal", "optimize_3Dpts", "huber_delta", "outlier_mad_scale",
            "outlier_threshold", "lm", "ep", "k", "iters")}
        device = initializer._bp_aligned.device
        devices = [device.index] if device.type == "cuda" else []
        # Native MiniBA's graph warmup samples dummy tensors. Do not let this
        # capacity repair perturb official subsequent correspondence sampling.
        with torch.random.fork_rng(devices=devices):
            cache[n_cams] = miniba_type(n_cams, npts, n_cams,
                                       make_cuda_graph=True, **options)
        print(f"[p4 compatibility] official bootstrap MiniBA capacity: "
              f"{current.n_cams} -> {n_cams} cameras; {npts} points retained", flush=True)
    initializer.miniba_bootstrap = cache[n_cams]


def install_bootstrap_shape_compatibility(initializer_type=None, miniba_type=None):
    """Keep official selection/build_problem/DA3/MiniBA math entirely intact."""
    if initializer_type is None:
        from poses.pose_initializer import PoseInitializer
        initializer_type = PoseInitializer
    if miniba_type is None:
        from poses.mini_ba import MiniBA
        miniba_type = MiniBA
    if getattr(initializer_type.initialize_bootstrap, "_p4_shape_capacity", False):
        return
    original = initializer_type.initialize_bootstrap

    @wraps(original)
    def initialize_bootstrap(self, desc_kpts_list, keyframe_dicts, ordered_bootstrap):
        _ensure_bootstrap_shape(self, len(desc_kpts_list), miniba_type)
        return original(self, desc_kpts_list, keyframe_dicts, ordered_bootstrap)

    initialize_bootstrap._p4_shape_capacity = True
    initializer_type.initialize_bootstrap = initialize_bootstrap
