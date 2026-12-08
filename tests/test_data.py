"""Meaningful ingestion checks: traversal, held-out isolation and camera geometry."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from p4.data import (extract_archive, prepare_scene, quaternion_xyzw_matrix,
                     require_verified_reference, resize_affine, split_for_index,
                     undistort_rgb, validate_archive)


class DataTests(unittest.TestCase):
    def test_archive_traversal_fails_before_any_extraction(self):
        for name in ("../escape.txt", "/absolute.txt", "C:/escape.txt", "folder\\..\\escape.txt"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                archive = tmp / "bad.zip"
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("valid.txt", "first")
                    z.writestr(name, "bad")
                with self.assertRaises(ValueError):
                    extract_archive(archive, tmp / "raw", part1_only=False)
                self.assertFalse((tmp / "raw").exists())
                self.assertFalse((tmp / "escape.txt").exists())
                self.assertFalse(list(tmp.glob("*.staging-*")))

    def test_archive_integrity_and_existing_data_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "good.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("DL3DV-2/cameras.json", "[]")
                z.writestr("DL3DV-2/rgb/.ipynb_checkpoints/a.png", "duplicate")
            receipt = validate_archive(archive, archive.stat().st_size)
            self.assertEqual(receipt["entries"], 2)
            with self.assertRaises(ValueError):
                validate_archive(archive, archive.stat().st_size, "0"*64)
            extracted = extract_archive(archive, tmp / "raw")
            self.assertEqual(len(extracted["files"]), 1)
            self.assertEqual(extract_archive(archive, tmp / "raw"), extracted)
            (tmp / "raw/DL3DV-2/cameras.json").write_text("modified")
            with self.assertRaises(ValueError):
                extract_archive(archive, tmp / "raw")

    def test_quaternion_and_pixel_center_geometry(self):
        rotation = quaternion_xyzw_matrix([0, 0, np.sqrt(0.5), np.sqrt(0.5)])
        np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        affine = resize_affine((640, 480), (320, 240))
        k = np.array([[500, 0, 319.5], [0, 500, 239.5], [0, 0, 1]])
        np.testing.assert_allclose(affine @ k, [[250, 0, 159.5], [0, 250, 119.5], [0, 0, 1]])
        with self.assertRaises(ValueError):
            quaternion_xyzw_matrix([0, 0, 0, 0])

    def test_distortion_zero_preserves_rgb_and_radial_maps_correctly(self):
        y, x = np.mgrid[:11, :11]
        rgb = np.stack([x*20, y*20, x*0], axis=-1).astype(np.uint8)
        im = Image.fromarray(rgb)
        k = np.array([[5, 0, 5], [0, 5, 5], [0, 0, 1.]])
        np.testing.assert_array_equal(np.asarray(undistort_rgb(im, k, [0]*5)), rgb)
        actual = np.asarray(undistort_rgb(im, k, [0.2, 0, 0, 0, 0]))
        # At undistorted (7,5), x=.4, radial=1+.2*.16, source u=7.064.
        self.assertEqual(actual[5, 7, 0], round(7.064*20))
        np.testing.assert_array_equal(actual[5, 5], rgb[5, 5])

    @staticmethod
    def make_scene(raw: Path, scene="DL3DV-2", count=18):
        folder = raw / scene
        rgb = folder / ("images" if scene == "Re10k-1" else "rgb")
        rgb.mkdir(parents=True)
        cameras = []
        for i in range(count):
            name = f"frame_{i:05d}.png"
            Image.new("RGB", (20, 10), (i, i, i)).save(rgb / name)
            cameras.append({"image_name": name, "cam_quat": [0, 0, 0, 1],
                            "cam_trans": [i, 0, 0], "fx": 0.8, "fy": 0.8, "cx": 0.5, "cy": 0.5})
        (folder / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
        return folder

    def test_prepare_isolates_held_out_images_and_reference_poses(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.make_scene(tmp / "raw")
            manifest = prepare_scene(tmp / "raw", tmp / "prepared", "DL3DV-2", 10, strict_count=False)
            base = tmp / "prepared/DL3DV-2"
            for split in ("train", "validation", "test"):
                names = {p.name for p in (base / split / "images").glob("*.png")}
                expected = {f"frame_{i:05d}.png" for i in range(18) if split_for_index(i) == split}
                self.assertEqual(names, expected)
            self.assertFalse(any("c2w" in f or "cam_trans" in f for f in manifest["frames"]))
            smoke_names = {p.name for p in (base / "smoke8/images").glob("*.png")}
            self.assertEqual(len(smoke_names), 8)
            self.assertTrue(smoke_names <= {f["image_name"] for f in manifest["frames"] if f["split"] == "train"})
            refs = require_verified_reference(json.loads((base / "eval_reference.json").read_text()))
            self.assertEqual(refs["frames"][3]["c2w"][0][3], 3)
            self.assertEqual(manifest["frames"][0]["processed_size"], [10, 5])
            self.assertEqual(prepare_scene(tmp / "raw", tmp / "prepared", "DL3DV-2", 10, False), manifest)
            with self.assertRaises(ValueError):
                prepare_scene(tmp / "raw", tmp / "prepared", "DL3DV-2", 11, False)
            cameras = tmp / "raw/DL3DV-2/cameras.json"
            cameras.write_text(cameras.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "metadata changed"):
                prepare_scene(tmp / "raw", tmp / "prepared", "DL3DV-2", 10, False)

    def test_unverified_re10k_reference_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.make_scene(tmp / "raw", "Re10k-1")
            prepare_scene(tmp / "raw", tmp / "prepared", "Re10k-1", strict_count=False)
            reference = json.loads((tmp / "prepared/Re10k-1/eval_reference.json").read_text())
            self.assertTrue(reference["pose_convention_unverified"])
            self.assertNotIn("c2w", reference["frames"][0])
            with self.assertRaises(ValueError):
                require_verified_reference(reference)


if __name__ == "__main__":
    unittest.main()
