"""to_tum unit tests: TF-row round trip, log_localization and nav_log conversion."""

import csv
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import to_tum  # noqa: E402
from eval_traj import load_tum, yaw_of  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class ToTum(unittest.TestCase):
    def convert(self, rows, *extra):
        with tempfile.TemporaryDirectory() as d:
            src, out = pathlib.Path(d) / "in.csv", pathlib.Path(d) / "out.txt"
            write(src, rows)
            to_tum.main([str(src), str(out), *extra])
            return load_tum(out)

    def test_tf_rows_round_trip(self):
        rng = np.random.default_rng(2)
        q = rng.normal(size=(20, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        tum = np.column_stack([100 + np.arange(20) * 0.1, rng.normal(size=(20, 3)), q])
        rows = [dict(zip(to_tum.TF_COLUMNS, map(repr, r)), child_frame_id="base_link") for r in tum[::-1]]
        rows.append(dict(zip(to_tum.TF_COLUMNS, map(repr, tum[0])), child_frame_id="odom"))
        t, pos, quat = self.convert(rows, "--child", "base_link")
        np.testing.assert_allclose(t, tum[:, 0], atol=1e-6)
        np.testing.assert_allclose(pos, tum[:, 1:4], atol=1e-6)
        np.testing.assert_allclose(quat, tum[:, 4:8], atol=1e-6)

    def test_log_localization(self):
        rows = [{"kind": "pose", "t": "10.0", "x": "1", "y": "2", "yaw_deg": "90", "cov_xx": "9999"},
                {"kind": "info", "t": "10.0", "x": "", "y": "", "yaw_deg": "", "cov_xx": ""},
                {"kind": "pose", "t": "11.0", "x": "1.5", "y": "2", "yaw_deg": "-120", "cov_xx": "0.0005"}]
        t, pos, quat = self.convert(rows)
        np.testing.assert_allclose(t, [11.0])
        np.testing.assert_allclose(pos, [[1.5, 2.0, 0.0]])
        self.assertAlmostEqual(math.degrees(yaw_of(quat)[0]), -120.0, places=4)
        t, _, _ = self.convert(rows, "--all")
        np.testing.assert_allclose(t, [10.0, 11.0])

    def test_nav_log_dedups_stamps(self):
        base = {"t_ros": "", "pose_stamp": "", "x": "", "y": "", "yaw_deg": "", "localized": "0"}
        rows = [dict(base, t_ros="1.0"),
                dict(base, t_ros="1.05", pose_stamp="1.00", x="0.1", y="0", yaw_deg="10", localized="0"),
                dict(base, t_ros="1.10", pose_stamp="1.08", x="0.2", y="0", yaw_deg="10", localized="1"),
                dict(base, t_ros="1.15", pose_stamp="1.08", x="0.2", y="0", yaw_deg="10", localized="1"),
                dict(base, t_ros="1.20", pose_stamp="1.16", x="0.3", y="0", yaw_deg="10", localized="1")]
        t, pos, _ = self.convert(rows)
        np.testing.assert_allclose(t, [1.08, 1.16])
        np.testing.assert_allclose(pos[:, 0], [0.2, 0.3])
        t, _, _ = self.convert(rows, "--all")
        self.assertEqual(len(t), 3)

    def test_unknown_csv(self):
        with self.assertRaises(ValueError):
            to_tum.convert([{"a": "1"}])


if __name__ == "__main__":
    unittest.main()
