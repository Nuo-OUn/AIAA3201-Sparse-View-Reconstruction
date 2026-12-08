"""Execute the pinned official correspondence builder at variable camera counts."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from p4.part2.compatibility import install_bootstrap_shape_compatibility


class CpuTorch:
    """Redirect only device allocation so the exact official body runs on CPU."""
    def __getattr__(self, name):
        value = getattr(torch, name)
        if name not in {"zeros", "ones"}:
            return value
        def allocate(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return value(*args, **kwargs)
        return allocate


def official_builder():
    path = Path(__file__).resolve().parents[1] / "vendor/i3dgs/poses/pose_initializer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PoseInitializer")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "build_problem")
    unit = ast.parse("from __future__ import annotations")
    unit.body.append(method)
    namespace = {"torch": CpuTorch()}
    exec(compile(unit, str(path), "exec"), namespace)
    return namespace["build_problem"]


OPTIONS = dict(optimize_focal=True, optimize_3Dpts=True, huber_delta=0.,
               outlier_mad_scale=5., outlier_threshold=20., lm=1e-5,
               ep=1e-7, k=2., iters=75)


class FakeMiniBA:
    def __init__(self, n_cams=8, npts=2000, n_cams_per_pt=8, **options):
        torch.rand(37)  # Native CUDA graph warmup also consumes random values.
        self.n_cams = n_cams
        self.npts = npts
        self.n_cams_per_pt = n_cams_per_pt
        self.optimizer = SimpleNamespace(**{**OPTIONS, **options})


def fixture(camera_count):
    class Initializer:
        build_problem = official_builder()
        def initialize_bootstrap(self, points, frames, ordered):
            self.last_call = (points, frames, ordered)
            problem = self.build_problem(points, self.num_pts_miniba_bootstrap,
                                         len(points), 2, list(range(len(points))))
            # CUDA graph captures all three dimensions at construction time.
            self.graph_dimensions = (self.miniba_bootstrap.n_cams,
                self.miniba_bootstrap.npts, self.miniba_bootstrap.n_cams_per_pt)
            if self.graph_dimensions != (len(points), 2000, len(points)):
                raise RuntimeError("fixed CUDA graph dimensions disagree with bootstrap inputs")
            return problem
    model = Initializer()
    model.num_pts_miniba_bootstrap = 2000
    model._bp_idx_occ = torch.zeros(4096, dtype=torch.int32)
    model._bp_sel_mask = torch.zeros(4096, dtype=torch.bool)
    model._bp_aligned = torch.arange(250)
    model._bp_all_aligned = torch.zeros(4096, dtype=torch.int64)
    model.miniba_bootstrap = FakeMiniBA()
    points = []
    for camera in range(camera_count):
        # Matcher.__call__ explicitly converts both matched index arrays to int32.
        ids = torch.arange(4096, dtype=torch.int32)
        xy = torch.stack((ids.float(), ids.float() + camera), dim=-1)
        points.append(SimpleNamespace(num_kpts=4096, kpts_flat=lambda xy=xy: xy,
            matches={other: SimpleNamespace(idx=ids, idx_other=ids)
                     for other in range(camera_count) if other != camera}))
    return model, points


class BootstrapShapeTests(unittest.TestCase):
    def test_reproduces_official_three_camera_failure(self):
        model, points = fixture(3)
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            model.initialize_bootstrap(points, [], True)
        # Fixing only the reported assignment leaves a second graph-shape bug.
        model._bp_aligned = torch.arange(2000 // 3)
        with self.assertRaisesRegex(RuntimeError, "fixed CUDA graph"):
            model.initialize_bootstrap(points, [], True)

    def test_actual_official_builder_preserves_all_observations_for_2_to_8_cameras(self):
        for count in range(2, 9):
            with self.subTest(cameras=count):
                model, points = fixture(count)
                reference, reference_points = fixture(count)
                # Reference is the unchanged official builder with sufficient
                # capacity, not a reimplementation of correspondence logic.
                reference._bp_aligned = torch.arange(2000)
                reference.miniba_bootstrap = FakeMiniBA(count, 2000, count)
                install_bootstrap_shape_compatibility(type(model), FakeMiniBA)
                torch.manual_seed(725)
                expected = reference.initialize_bootstrap(reference_points, [], True)
                expected_rng = torch.random.get_rng_state()
                torch.manual_seed(725)
                actual = model.initialize_bootstrap(points, [], True)
                self.assertEqual(model.graph_dimensions, (count, 2000, count))
                for obtained, target in zip(actual, expected):
                    torch.testing.assert_close(obtained, target, rtol=0, atol=0)
                torch.testing.assert_close(torch.random.get_rng_state(), expected_rng, rtol=0, atol=0)
                for name, value in OPTIONS.items():
                    self.assertEqual(getattr(model.miniba_bootstrap.optimizer, name), value)
                self.assertGreater((actual[2] >= 0).sum().item(), 0)
                self.assertIs(model.last_call[0], points)

    def test_default_graph_unchanged_and_dynamic_graph_cached(self):
        model, points = fixture(8)
        original = model.miniba_bootstrap
        install_bootstrap_shape_compatibility(type(model), FakeMiniBA)
        installed = type(model).initialize_bootstrap
        install_bootstrap_shape_compatibility(type(model), FakeMiniBA)
        self.assertIs(type(model).initialize_bootstrap, installed)
        model.initialize_bootstrap(points, [], True)
        self.assertIs(model.miniba_bootstrap, original)
        # Use the correct 3-camera match graph, then return to the original 8.
        _, three = fixture(3)
        model.initialize_bootstrap(three, [], False)
        dynamic = model.miniba_bootstrap
        model.initialize_bootstrap(points, [], True)
        self.assertIs(model.miniba_bootstrap, original)
        model.initialize_bootstrap(three, [], False)
        self.assertIs(model.miniba_bootstrap, dynamic)


if __name__ == "__main__":
    unittest.main()
