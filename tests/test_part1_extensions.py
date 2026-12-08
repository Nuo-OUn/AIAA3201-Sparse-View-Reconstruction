"""Extension graph isolation, seed provenance and independent held-out stages."""
import copy
from pathlib import Path
import tempfile
import unittest

from p4.common import ROOT, load_json
from p4.part1_extensions import build_stages


class Part1ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_json(ROOT / "configs/part1_extensions.json")
        self.stages = build_stages(self.config)

    def test_extra_and_repeat_grid_is_isolated_and_formal(self):
        self.assertEqual(len(self.stages), 16 * 8)
        names = {stage["name"] for stage in self.stages}
        self.assertEqual(len(names), len(self.stages))
        self.assertTrue(all(len(name) <= 48 for name in names))
        self.assertTrue(all(set(stage["depends"]) <= names for stage in self.stages))
        self.assertTrue(all(stage["formal"] and not stage["prefer_debug"] for stage in self.stages))
        initialized = [stage for stage in self.stages if stage["name"].startswith("p1x_init_")]
        self.assertEqual(len(initialized), 16)
        self.assertTrue(all(stage["outputs"][0]["path"].startswith("runs/part1_extensions/") for stage in initialized))
        for stage in initialized:
            command = stage["command"]
            config_path = command[command.index("--config") + 1]
            seed = load_json(ROOT / config_path)["seed"]
            output = command[command.index("--output") + 1]
            self.assertTrue(output.endswith(f"/seed_{seed}"))
            scene = command[command.index("--scene") + 1]
            self.assertEqual(seed == 2026, scene in ("room", "garden"))
            smoke = [item["path"] for item in stage["requires"] if "runs/diagnostic" in item["path"]]
            self.assertEqual(len(smoke), 2)
            self.assertTrue(any("smoke_resume_verified.json" in path for path in smoke))
            self.assertTrue(any("summary.json" in path for path in smoke))

    def test_each_run_has_five_validation_points_and_separate_final_test(self):
        validations = [stage for stage in self.stages if stage["name"].startswith("eval_")]
        tests = [stage for stage in self.stages if stage["name"].startswith("test_")]
        self.assertEqual(len(validations), 16 * 5)
        self.assertEqual(len(tests), 16)
        self.assertTrue(all(stage["command"][-1] == "validation" for stage in validations))
        self.assertTrue(all(stage["command"][-1] == "test" for stage in tests))
        for stage in tests:
            self.assertIn("30000", stage["command"])
            requirements = [item["path"] for item in stage["requires"]]
            self.assertTrue(any("iteration_30000/metadata.json" in path for path in requirements))
            if "re10k1" in stage["name"]:
                self.assertIn("data/prepared/Re10k-1/reference_verification.json", requirements)

    def test_modified_or_mismatched_seed_config_is_rejected(self):
        changed = copy.deepcopy(self.config)
        changed["seed_configs"]["2027"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Immutable"):
            build_stages(changed)
        changed = copy.deepcopy(self.config)
        changed["experiments"][0]["seeds"] = [2027]
        with self.assertRaisesRegex(ValueError, "outside its immutable"):
            build_stages(changed)

    def test_duplicate_cases_and_unsafe_config_paths_are_rejected(self):
        changed = copy.deepcopy(self.config)
        changed["experiments"].append(copy.deepcopy(changed["experiments"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_stages(changed)
        changed = copy.deepcopy(self.config)
        changed["seed_configs"]["2026"]["path"] = "../unrelated.json"
        with self.assertRaisesRegex(ValueError, "project-relative"):
            build_stages(changed)


if __name__ == "__main__":
    unittest.main()
