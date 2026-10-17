"""eval_traj unit tests: SE(3) and planar alignment, return_to_start on a synthetic loop with known drift."""

import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_traj  # noqa: E402


def yaw_quat(yaw, pitch=0.0):
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([-sy * sp, cy * sp, sy * cp, cy * cp])


def save(path, t, pos, quat):
    np.savetxt(path, np.column_stack([t, pos, quat]), header="timestamp x y z qx qy qz qw")


def circle(n=200):
    t = np.arange(n) * 0.1
    a = 2 * math.pi * np.arange(n) / n
    pos = np.column_stack([3 * np.cos(a), 2 * np.sin(a), np.zeros(n)])
    quat = np.array([yaw_quat(x + math.pi / 2) for x in a])
    return t, pos, quat


class Align(unittest.TestCase):
    def test_umeyama_3d_and_2d(self):
        rng = np.random.default_rng(1)
        src = rng.normal(size=(50, 3))
        c, s = math.cos(0.7), math.sin(0.7)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        r3, t3 = eval_traj.umeyama(src, src @ rot.T + [1, 2, 3])
        np.testing.assert_allclose(r3, rot, atol=1e-9)
        np.testing.assert_allclose(t3, [1, 2, 3], atol=1e-9)
        r2, t2 = eval_traj.umeyama(src[:, :2], src[:, :2] @ rot[:2, :2].T + [1, 2])
        np.testing.assert_allclose(r2, rot[:2, :2], atol=1e-9)
        np.testing.assert_allclose(t2, [1, 2], atol=1e-9)

    def test_planar_ignores_z_drift(self):
        t, pos, quat = circle()
        c, s = math.cos(0.5), math.sin(0.5)
        est = pos @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [4.0, -1.0, 0.0]
        est[:, 2] = 0.8 * np.arange(len(t)) / len(t)
        est_q = np.array([yaw_quat(eval_traj.yaw_of(q[None])[0] + 0.5, pitch=0.05) for q in quat])
        with tempfile.TemporaryDirectory() as d:
            gt_path, est_path = pathlib.Path(d) / "gt.txt", pathlib.Path(d) / "est.txt"
            save(gt_path, t, pos, quat)
            save(est_path, t, est, est_q)
            se3 = eval_traj.main([str(gt_path), str(est_path)])
            se2 = eval_traj.main([str(gt_path), str(est_path), "--planar", "--out", str(pathlib.Path(d) / "o")])
            self.assertTrue((pathlib.Path(d) / "o" / "eval.json").exists())
        self.assertEqual(se3["align"], "SE3")
        self.assertEqual(se2["align"], "SE2 (x, y, yaw)")
        self.assertGreater(se3["ate_rmse_m"], 0.05)
        self.assertLess(se2["ate_rmse_m"], 1e-6)
        self.assertLess(se2["rpe_1s_rot_rmse_deg"], 1e-4)


class ReturnToStart(unittest.TestCase):
    def test_known_drift(self):
        t, pos, quat = circle()
        drift = np.linspace(0, 1, len(t))[:, None] * [0.3, 0.4, 0.2]
        yaw_drift = np.radians(10.0) * np.linspace(0, 1, len(t))
        est = pos + drift
        est_q = np.array([yaw_quat(eval_traj.yaw_of(q[None])[0] + d) for q, d in zip(quat, yaw_drift)])
        est = np.vstack([est, pos[:1] + [0.3, 0.4, 0.2]])
        est_q = np.vstack([est_q, yaw_quat(math.pi / 2 + math.radians(10.0))])
        t = np.append(t, t[-1] + 0.1)
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "odom.txt"
            save(path, t, est, est_q)
            r3 = eval_traj.main(["return_to_start", str(path)])
            r2 = eval_traj.return_to_start(path, use_planar=True)
        self.assertAlmostEqual(r3["return_error_m"], math.sqrt(0.29), places=6)
        self.assertAlmostEqual(r3["return_dz_m"], 0.2, places=6)
        self.assertAlmostEqual(r2["return_error_m"], 0.5, places=6)
        self.assertNotIn("return_dz_m", r2)
        self.assertAlmostEqual(r2["return_yaw_deg"], 10.0, places=4)
        self.assertGreater(r2["path_length_m"], 15.0)
        self.assertAlmostEqual(r2["return_error_pct_of_path"], 100 * 0.5 / r2["path_length_m"], places=6)


if __name__ == "__main__":
    unittest.main()
