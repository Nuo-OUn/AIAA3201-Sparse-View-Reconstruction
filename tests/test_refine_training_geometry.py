"""Train-only BA boundary checks and a native CPU triangulation/BA fixture."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, project_points, write_colmap_text
from scripts.refine_training_geometry import configured_path, inspect_database, make_seed_model, run_refinement


class RefinementBoundaryTests(unittest.TestCase):
    def test_candidate_paths_reject_parent_traversal(self):
        with self.assertRaises(ValueError):
            configured_path(Path("project"), "../source")

    def test_seed_matches_names_not_image_id_and_uses_neural_median(self):
        model = ColmapModel()
        for index, name, focal in [(1, "a.png", 100), (2, "b.png", 102), (3, "c.png", 900)]:
            k = np.array([[focal, 0., 64.], [0., focal, 64.], [0., 0., 1.]])
            pose = np.eye(4)
            pose[0, 3] = index
            model.cameras[index] = ColmapCamera(index, 128, 128, k)
            model.images[index] = ColmapImage(index, index, name, pose)
        database = {"width": 128, "height": 128, "camera_id": 7,
                    "images": [(3, "a.png", 7), (1, "c.png", 7), (2, "b.png", 7)],
                    "keypoints": {i: np.zeros((6, 2)) for i in (1, 2, 3)}}
        seed, focal = make_seed_model(model, database)
        self.assertEqual(focal, 102)
        self.assertEqual(seed.images[3].w2c[0, 3], 1)
        self.assertEqual(seed.images[1].w2c[0, 3], 3)
        self.assertEqual(len(seed.points3D), 0)
        self.assertTrue(all((im.point3D_ids == -1).all() for im in seed.images.values()))


@unittest.skipUnless(importlib.util.find_spec("pycolmap"), "Native integration requires HPC pycolmap")
class NativeRefinementTests(unittest.TestCase):
    @staticmethod
    def make_fixture(root):
        import pycolmap
        names = [f"{i:05d}.png" for i in range(1, 6)]
        prepared = root / "data/prepared/Re10k-1"
        (prepared / "train/images").mkdir(parents=True)
        prepared_frames = []
        frames = []
        for i, name in enumerate(names):
            path = prepared / "train/images" / name
            Image.new("RGB", (128, 128), (20 + i * 10, 60, 90)).save(path)
            frames.append({"name": name, "sha256": sha256(path)})
            prepared_frames.append({"image_name": name, "split": "train",
                                    "processed_path": f"train/images/{name}", "processed_sha256": sha256(path)})
        atomic_json(prepared / "manifest.json", {"scene": "Re10k-1", "protocol_hash": "synthetic_train_fixture",
                                                "frames": prepared_frames, "smoke8_images": names})
        (prepared / "eval_reference.json").write_text("INVALID REFERENCE: MUST NEVER BE OPENED")
        rng = np.random.default_rng(21)
        xyz = np.column_stack((rng.uniform(-.6, .6, 80), rng.uniform(-.5, .5, 80), rng.uniform(3, 4, 80)))
        true_k = np.array([[120., 0., 64.], [0., 120., 64.], [0., 0., 1.]])
        neural_k = true_k.copy()
        neural_k[0, 0] = neural_k[1, 1] = 128.
        model = ColmapModel(cameras={1: ColmapCamera(1, 128, 128, neural_k)})
        poses, observations = {}, {}
        for i, name in enumerate(names, 1):
            angle = (i - 3) * .03
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
            center = np.array([(i - 3) * .22, .03 * np.sin(i), .02 * i])
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = -rotation @ center
            observations[i], _ = project_points(xyz, pose, true_k)
            poses[i] = pose
            model.images[i] = ColmapImage(i, 1, name, pose.copy())
        model.points3D[1] = ColmapPoint(1, xyz[0], np.array([20, 60, 90]))
        for method in ["vggt", "colmap"]:
            out = root / "runs/part1/Re10k-1" / method
            dataset = out / "dataset"
            (dataset / "images").mkdir(parents=True)
            for name in names:
                (dataset / "images" / name).write_bytes((prepared / "train/images" / name).read_bytes())
            manifest = {"schema_version": 1, "scene": "Re10k-1", "method": method,
                        "split": "train", "diagnostic": False, "reference_pose_or_K_used": False,
                        "test_rgb_used_for_initialization": False, "frames": frames,
                        "source_manifest_sha256": sha256(prepared / "manifest.json"),
                        "protocol_hash": "synthetic_train_fixture", "seed": 2026}
            atomic_json(dataset / "manifest.json", manifest)
            write_colmap_text(dataset / "sparse/0", model)
            atomic_json(out / "init_complete.json", {"status": "complete", "diagnostic": False,
                        "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
                        "model_files": [{"path": f"dataset/sparse/0/{part}.txt",
                                         "sha256": sha256(dataset / "sparse/0" / f"{part}.txt")}
                                        for part in ("cameras", "images", "points3D")]})
        dbpath = root / "runs/part1/Re10k-1/colmap/colmap_work/database.db"
        dbpath.parent.mkdir()
        db = pycolmap.Database.open(str(dbpath))
        try:
            camera = pycolmap.Camera(camera_id=1, model="PINHOLE", width=128, height=128,
                                    params=[120., 120., 64., 64.])
            db.write_camera(camera, use_camera_id=True)
            rig = pycolmap.Rig(rig_id=1)
            rig.add_ref_sensor(camera.sensor_id)
            db.write_rig(rig, use_rig_id=True)
            for i, name in enumerate(names, 1):
                im = pycolmap.Image(image_id=i, name=name, camera_id=1)
                db.write_image(im, use_image_id=True)
                frame = pycolmap.Frame(frame_id=i, rig_id=1)
                frame.add_data_id(im.data_id)
                db.write_frame(frame, use_frame_id=True)
                db.write_keypoints(i, observations[i].astype(np.float32))
            pairs = np.column_stack((np.arange(len(xyz)), np.arange(len(xyz)))).astype(np.uint32)
            for i in range(1, 6):
                for j in range(i + 1, 6):
                    db.write_matches(i, j, pairs)
                    geometry = pycolmap.TwoViewGeometry(config=pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED,
                                                       inlier_matches=pairs)
                    db.write_two_view_geometry(i, j, geometry)
        finally:
            db.close()
        config = load_json(ROOT / "configs/refine_vggt_ba.json")
        config.update(threads=1, ba_max_iterations=50, ba_max_seconds=20)
        config_path = root / "configs/refine_vggt_ba.json"
        atomic_json(config_path, config)
        return config_path, dbpath, names

    def test_native_triangulation_and_ba_preserve_train_boundary_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, source_db, _ = self.make_fixture(root)
            digest = sha256(source_db)
            complete = run_refinement(config, root)
            self.assertEqual(complete["registered_frames"], 5)
            self.assertGreaterEqual(complete["point_count"], 20)
            self.assertEqual(sha256(source_db), digest)
            output = root / load_json(config)["output"]
            details = load_json(output / "initialization_details.json")
            self.assertLessEqual(details["after_ba"]["reprojection_rmse_px"],
                                 details["before_ba"]["reprojection_rmse_px"] + 1e-6)
            self.assertFalse(details["reference_pose_or_K_used"])
            self.assertFalse(details["initial_neural_point_cloud_used"])
            self.assertEqual(details["before_ba"]["observation_count"], details["after_ba"]["observation_count"])
            with self.assertRaises(FileExistsError):
                run_refinement(config, root)

    def test_matching_database_rejects_heldout_name(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            _, path, names = self.make_fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, "exact training set"):
                inspect_database(path, names[:-1])
            with sqlite3.connect(path) as db:
                db.execute("UPDATE images SET name='heldout.png' WHERE image_id=1")
            db.close()
            with self.assertRaisesRegex(ValueError, "exact training set"):
                inspect_database(path, names)


if __name__ == "__main__":
    unittest.main()
