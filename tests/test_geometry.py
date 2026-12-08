"""Numerical contracts that prevent silent Part 1 camera/metric errors."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from p4.geometry import (
    ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, Sim3, align_poses,
    camera_centers, fit_sim3, image_affine, intrinsics_after_affine,
    intrinsics_before_affine, invert_pose, pose_metrics, project_points,
    projection_matrix_from_k, qvec_to_rotmat, read_colmap_text,
    rotmat_to_qvec, transform_w2c, unproject_depth, write_colmap_text,
)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(231)

    def rotation(self):
        return qvec_to_rotmat(self.rng.normal(size=4))

    def test_projection_retains_off_center_principal_point(self):
        k = np.array([[620., 0, 277.3], [0, 598., 186.8], [0, 0, 1]])
        points = np.array([[0.2, -0.3, 2.], [-0.5, 0.4, 4.], [0., 0., 1.]])
        xy, depth = project_points(points, np.eye(4), k)
        np.testing.assert_allclose(xy[0], [339.3, 97.1])
        p = projection_matrix_from_k(k, 640, 480)
        clip = np.c_[points, np.ones(len(points))] @ p.T
        ndc = clip[:, :2] / clip[:, 3:4]
        array_xy = ((ndc + 1) * [640, 480] - 1) / 2
        np.testing.assert_allclose(array_xy, xy - .5, atol=1e-12)
        np.testing.assert_allclose(depth, points[:, 2])

    def test_resize_crop_pad_intrinsics_and_inverse(self):
        k = np.array([[813., 0, 465.7], [0, 822., 233.1], [0, 0, 1.]])
        affine = image_affine(scale_xy=(.6, .7), crop_xy=(17., 23.), pad_xy=(8., 19.))
        transformed = intrinsics_after_affine(k, affine)
        points = self.rng.normal(size=(20, 3))
        points[:, 2] += 5
        xy, _ = project_points(points, np.eye(4), k)
        xy_new, _ = project_points(points, np.eye(4), transformed)
        np.testing.assert_allclose(xy_new, (xy - [17, 23]) * [.6, .7] + [8, 19])
        np.testing.assert_allclose(intrinsics_before_affine(transformed, affine), k)

    def test_depth_pixels_round_trip(self):
        k = np.array([[5., 0, 2.2], [0, 6., 1.4], [0, 0, 1.]])
        depth = np.arange(1, 13, dtype=float).reshape(3, 4)
        pose = np.eye(4)
        pose[:3, :3] = self.rotation()
        pose[:3, 3] = [.5, -.7, 2.]
        points = unproject_depth(depth, pose, k)
        xy, z = project_points(points.reshape(-1, 3), pose, k)
        y, x = np.indices(depth.shape)
        np.testing.assert_allclose(xy, np.c_[x.ravel() + .5, y.ravel() + .5], atol=1e-12)
        np.testing.assert_allclose(z, depth.ravel())

    def test_quaternion_conversion_including_pi(self):
        for rotation in [self.rotation() for _ in range(10)] + [np.diag([1., -1., -1.])]:
            np.testing.assert_allclose(qvec_to_rotmat(rotmat_to_qvec(rotation)), rotation, atol=1e-12)

    def test_random_sim3_recovery(self):
        source = self.rng.normal(size=(31, 3))
        expected = Sim3(2.731, self.rotation(), np.array([3., -5., .2]))
        target = expected.apply_points(source)
        actual = fit_sim3(source, target)
        self.assertAlmostEqual(actual.scale, expected.scale, places=12)
        np.testing.assert_allclose(actual.rotation, expected.rotation, atol=1e-12)
        np.testing.assert_allclose(actual.translation, expected.translation, atol=1e-12)
        np.testing.assert_allclose(actual.inverse().apply_points(target), source, atol=1e-12)

    def test_sim3_preserves_projection_and_transforms_centers(self):
        pose = np.eye(4)
        pose[:3, :3] = self.rotation()
        pose[:3, 3] = self.rng.normal(size=3)
        transform = Sim3(3.7, self.rotation(), self.rng.normal(size=3))
        points = self.rng.normal(size=(20, 3))
        k = np.array([[801., 0, 503.], [0, 751., 301.], [0, 0, 1.]])
        transformed_pose = transform_w2c(pose, transform)
        before, depth_before = project_points(points, pose, k)
        after, depth_after = project_points(transform.apply_points(points), transformed_pose, k)
        np.testing.assert_allclose(before, after, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(depth_after, transform.scale * depth_before)
        np.testing.assert_allclose(camera_centers(transformed_pose), transform.apply_points(camera_centers(pose)))
        np.testing.assert_allclose(transform_w2c(transformed_pose, transform.inverse()), pose, atol=1e-12)
        np.testing.assert_allclose(invert_pose(pose) @ pose, np.eye(4), atol=1e-12)

    def test_name_matching_alignment_and_missing_frames(self):
        estimated = {}
        transform = Sim3(1.9, self.rotation(), np.array([1., 2., 3.]))
        for i in range(8):
            pose = np.eye(4)
            pose[:3, :3] = self.rotation()
            pose[:3, 3] = self.rng.normal(size=3)
            estimated[f"frame_{i:03d}.png"] = pose
        reference = {name: transform_w2c(pose, transform) for name, pose in reversed(list(estimated.items()))}
        reference["missing.png"] = np.eye(4)
        fitted, names, metrics = align_poses(estimated, reference)
        self.assertEqual(names, sorted(estimated))
        self.assertLess(metrics["ate_rmse"], 1e-12)
        self.assertLess(metrics["rotation_mean_deg"], 1e-5)
        self.assertEqual(metrics["registration_rate"], 8 / 9)
        # A different fixed alignment must not be silently refitted by metrics.
        shifted = Sim3(fitted.scale, fitted.rotation, fitted.translation + [1, 0, 0])
        self.assertAlmostEqual(pose_metrics(estimated, reference, shifted)["ate_rmse"], 1.)

    def test_degenerate_alignment_is_rejected(self):
        line = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        with self.assertRaisesRegex(ValueError, "degenerate"):
            fit_sim3(line, line * 2)

    def test_colmap_round_trip_full_intrinsics_and_observations(self):
        k = np.array([[602.1, 0, 291.7], [0, 611.5, 227.3], [0, 0, 1.]])
        pose = np.eye(4)
        pose[:3, :3] = self.rotation()
        pose[:3, 3] = [.2, -.4, .7]
        model = ColmapModel(
            cameras={5: ColmapCamera(5, 640, 480, k)},
            images={
                7: ColmapImage(7, 5, "frame with space.png", pose, np.array([[1.5, 2.5]]), np.array([89])),
                22: ColmapImage(22, 5, "second.png", np.eye(4)),
            },
            points3D={89: ColmapPoint(89, np.array([1.2, -2.3, 3.4]), np.array([10, 20, 30]), .07, np.array([[7, 0]]))},
        )
        with tempfile.TemporaryDirectory() as tmp:
            write_colmap_text(tmp, model)
            loaded = read_colmap_text(tmp)
            np.testing.assert_array_equal(loaded.cameras[5].K, k)
            np.testing.assert_allclose(loaded.images[7].w2c, pose, atol=1e-12)
            self.assertEqual(loaded.images[7].name, "frame with space.png")
            np.testing.assert_array_equal(loaded.images[7].xys, [[1.5, 2.5]])
            np.testing.assert_array_equal(loaded.images[7].point3D_ids, [89])
            self.assertEqual(loaded.images[22].xys.shape, (0, 2))
            np.testing.assert_array_equal(loaded.points3D[89].track, [[7, 0]])
            np.testing.assert_array_equal(loaded.points3D[89].rgb, [10, 20, 30])
            self.assertEqual(loaded.points3D[89].error, .07)
            (Path(tmp) / "cameras.bin").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "binary"):
                write_colmap_text(tmp, model)


if __name__ == "__main__":
    unittest.main()
