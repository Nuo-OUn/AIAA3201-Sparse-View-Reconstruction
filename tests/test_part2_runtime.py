"""The isolated native working directory must resolve official CuPy inputs."""
import os
from pathlib import Path
import tempfile
import unittest

from scripts.part2_native import prepare_runtime


class Part2RuntimeTests(unittest.TestCase):
    kernels = ("ransac.cu", "p3p.cu", "triangulate.cu", "guided_mvs.cu",
               "ba_obs_kernel.cu", "mini_ba_utils.cu")

    def fixture(self, root):
        poses = root / "vendor/i3dgs/poses"
        poses.mkdir(parents=True)
        for name in self.kernels:
            (poses / name).write_text('#include "cuda_utils.cuh"\n', encoding="utf-8")
        (poses / "cuda_utils.cuh").write_text("// pinned header\n", encoding="utf-8")
        (root / "vendor/i3dgs/submodules").mkdir()
        weight = root / "weights/i3dgs/dav2-small/depth_anything_v2_vits.pth"
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b"pinned fixture")

    def route(self, work, root):
        try:
            return prepare_runtime(work, root)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable; run on HPC Linux")
            raise

    def test_all_native_kernel_paths_and_include_resolve_in_isolated_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            work = self.route(root / ".cache/part2/fixture", root)
            previous = Path.cwd()
            try:
                os.chdir(work)
                for name in self.kernels:
                    self.assertIn('"cuda_utils.cuh"', Path("poses", name).read_text())
                self.assertEqual(Path("poses/cuda_utils.cuh").read_text(), "// pinned header\n")
                Path("models/cache/compiled.pt").write_bytes(b"runtime cache")
            finally:
                os.chdir(previous)
            self.assertFalse((root / "vendor/i3dgs/models").exists())
            self.route(work, root)  # A later invocation must retain the same routes.
            self.assertEqual((work / "models/cache/compiled.pt").read_bytes(), b"runtime cache")

    def test_conflicting_route_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            work = self.route(root / ".cache/part2/fixture", root)
            (work / "poses").unlink()
            (work / "poses").mkdir()
            marker = work / "poses/evidence.txt"
            marker.write_text("retain me")
            with self.assertRaisesRegex(ValueError, "Unexpected asset routing"):
                prepare_runtime(work, root)
            self.assertEqual(marker.read_text(), "retain me")


if __name__ == "__main__":
    unittest.main()
