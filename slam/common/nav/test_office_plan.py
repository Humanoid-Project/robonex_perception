"""office_plan unit tests on a synthetic map: a floor tilted by 5 % along x, a desk 0.75 m above it and a wall."""

import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import office_plan  # noqa: E402

SLOPE = -0.05
CAM = 1.17


def floor_z(x):
    return -CAM + SLOPE * x


def synthetic_map():
    rng = np.random.default_rng(0)
    xs = np.arange(0.0, 16.0, 0.5)
    poses = np.stack([xs, np.full_like(xs, 2.0), floor_z(xs) + CAM], 1)
    fx, fy = rng.uniform(0, 16, 60000), rng.uniform(0, 4, 60000)
    fx, fy = fx[~((fx > 4) & (fx < 8) & (fy > 3))], fy[~((fx > 4) & (fx < 8) & (fy > 3))]
    floor = (fx, fy, floor_z(fx), np.ones_like(fx), "floor")
    dx, dy = rng.uniform(4, 8, 40000), rng.uniform(3, 4, 40000)
    desk = (dx, dy, floor_z(dx) + 0.75, np.ones_like(dx), "desk")
    wy, wh = rng.uniform(0, 4, 20000), rng.uniform(0, 2.5, 20000)
    wall = (np.full_like(wy, 12.01), wy, floor_z(12.01) + wh, np.zeros_like(wy), "wall")
    parts = [floor, desk, wall]
    cloud = np.zeros(sum(len(p[0]) for p in parts), np.dtype(office_plan.PLY_FIELDS))
    labels = np.concatenate([np.full(len(p[0]), p[4]) for p in parts])
    for key, i in (("x", 0), ("y", 1), ("z", 2), ("nz", 3)):
        cloud[key] = np.concatenate([p[i] for p in parts])
    cloud["nx"] = np.where(labels == "wall", 1.0, 0.0)
    return cloud, poses, labels


def write_map(path, cloud, poses):
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(cloud)}\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float nx\n"
              "property float ny\nproperty float nz\nproperty float curvature\nend_header\n")
    (path / "map_cloud.ply").write_bytes(header.encode() + cloud.tobytes())
    tum = np.zeros((len(poses), 8))
    tum[:, 0] = np.arange(len(poses))
    tum[:, 1:4] = poses
    tum[:, 7] = 1.0
    np.savetxt(path / "slam_poses.txt", tum, header="timestamp x y z qx qy qz qw")


class OfficePlan(unittest.TestCase):
    def setUp(self):
        self.cloud, self.poses, self.labels = synthetic_map()

    def test_desk_is_the_largest_height_bin(self):
        hist, edges = np.histogram(self.cloud["z"], bins=200)
        top = edges[np.argmax(hist)]
        self.assertGreater(top, floor_z(8.0) + 0.5)

    def test_local_floor_follows_the_tilt(self):
        x = np.array([0.0, 8.0, 15.0], np.float32)
        h = office_plan.local_floor(x, np.full(3, 2.0, np.float32), self.poses, CAM)
        np.testing.assert_allclose(h, floor_z(x), atol=0.02)

    def test_desk_is_not_the_floor(self):
        wall, free = office_plan.classify(self.cloud, self.poses, CAM)
        self.assertGreater(free[self.labels == "floor"].mean(), 0.99)
        self.assertEqual(free[self.labels == "desk"].sum(), 0)
        self.assertEqual(wall[self.labels == "desk"].sum(), 0)

    def test_wall_band(self):
        wall, free = office_plan.classify(self.cloud, self.poses, CAM)
        h = self.cloud["z"] - floor_z(12.01)
        sel = self.labels == "wall"
        inside = sel & (h > 0.17) & (h < 1.58)
        outside = sel & ((h < 0.13) | (h > 1.62))
        self.assertTrue(wall[inside].all())
        self.assertFalse(wall[outside].any())
        self.assertFalse(free[sel].any())

    def test_wrong_pose_height_drops_the_floor(self):
        _, free = office_plan.classify(self.cloud, self.poses, office_plan.ROBOT_POSE_HEIGHT)
        self.assertEqual(free[self.labels == "floor"].sum(), 0)

    def test_plan_points(self):
        with tempfile.TemporaryDirectory() as d:
            write_map(pathlib.Path(d), self.cloud, self.poses)
            xy, rgb, free = office_plan.plan_points(pathlib.Path(d))
        self.assertEqual(len(xy), len(rgb))
        np.testing.assert_allclose(xy[:, 0], 12.025, atol=1e-4)
        desk = (free[:, 0] > 4.1) & (free[:, 0] < 7.9) & (free[:, 1] > 3.1)
        self.assertEqual(desk.sum(), 0)
        self.assertGreater(len(free), 0.5 * 16 * 4 / office_plan.CELL ** 2)
        wall_cells = set(map(tuple, np.round(xy / office_plan.CELL - 0.5).astype(int)))
        free_cells = set(map(tuple, np.round(free / office_plan.CELL - 0.5).astype(int)))
        self.assertFalse(wall_cells & free_cells)


if __name__ == "__main__":
    unittest.main()
