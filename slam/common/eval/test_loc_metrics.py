"""loc_metrics unit tests on synthetic nav_log and log_localization CSVs."""

import csv
import math
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import loc_metrics  # noqa: E402

NAV_COLUMNS = ["t_wall", "t_ros", "pose_stamp", "pose_age", "x", "y", "yaw_deg", "goal_index", "goal_dist",
               "ctrl_state", "vx", "vy", "wz", "mode", "gate", "odom_lost", "localized", "jumps"]


def nav_rows(extra=False):
    rows, t0 = [], 1000.0
    for i in range(600):
        t = t0 + i * 0.05
        rel = t - t0
        x, y, yaw = 0.0, 0.0, 0.0
        if rel >= 6.0:
            x = 0.5
        if rel >= 8.0:
            x += 0.2 * (rel - 8.0)
        if rel >= 20.0:
            y, yaw = 0.4, 25.0
        row = {c: "" for c in NAV_COLUMNS}
        row.update({"t_wall": f"{t:.3f}", "t_ros": f"{t:.3f}", "pose_stamp": f"{t - 0.05:.3f}", "pose_age": "0.050",
                    "x": f"{x:.3f}", "y": f"{y:.3f}", "yaw_deg": f"{yaw:.1f}", "gate": "run",
                    "odom_lost": "1" if 15.0 <= rel < 17.0 else "0", "localized": "1" if rel >= 5.0 else "0",
                    "jumps": "2" if rel >= 20.0 else "1" if rel >= 6.0 else "0"})
        if rel >= 29.5:
            row["gate"] = "shutdown"
        if extra:
            row["loc_cov"] = "0.001"
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run(rows, *extra):
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "nav" / "log.csv"
        path.parent.mkdir()
        write(path, rows)
        return loc_metrics.main([str(path), *extra])[0]


class NavLog(unittest.TestCase):
    def test_metrics(self):
        r = run(nav_rows())
        self.assertEqual(r["format"], "nav_log")
        self.assertAlmostEqual(r["duration_s"], 29.5, places=2)
        self.assertAlmostEqual(r["time_to_first_loc_s"], 5.0, places=2)
        self.assertAlmostEqual(r["reloc_score"], math.exp(-5.0 / 60.0), places=3)
        self.assertAlmostEqual(r["lost_frac_after_fix"], 2.0 / 24.5, places=2)
        self.assertEqual(r["lost_episodes"], 1)
        self.assertAlmostEqual(r["longest_lost_s"], 2.0, places=2)
        self.assertAlmostEqual(r["localized_frac"], 22.5 / 29.5, places=2)
        self.assertAlmostEqual(r["first_fix_step_m"], 0.5, places=2)
        self.assertEqual(r["jumps"], 1)
        self.assertEqual(r["jump_list"][0]["deg"], 25.0)
        self.assertEqual(r["gate_jumps"], 2)

    def test_new_columns_and_stale_poses(self):
        rows = nav_rows(extra=True)
        for row in rows[100:140]:
            row["pose_age"] = "0.500"
        r = run(rows)
        self.assertAlmostEqual(r["lost_frac_after_fix"], 4.0 / 24.5, places=2)
        self.assertEqual(r["lost_episodes"], 2)
        r = run(rows, "--max_pose_age", "1.0")
        self.assertEqual(r["lost_episodes"], 1)

    def test_never_localized(self):
        rows = nav_rows()
        for row in rows:
            row["localized"] = "0"
        r = run(rows)
        self.assertIsNone(r["time_to_first_loc_s"])
        self.assertEqual(r["localized_frac"], 0.0)
        self.assertEqual(r["reloc_score"], 0.0)


class LocCsv(unittest.TestCase):
    def rows(self):
        rows = []
        for i in range(60):
            t = 2000.0 + i * 1.0
            cov = "9999" if i < 3 or 30 <= i < 40 else "0.0005"
            x = 0.0 if i < 3 else 1.0 + 0.3 * (i - 3)
            rows.append({"kind": "pose", "t": f"{t:.3f}", "x": f"{x:.3f}", "y": "0.000", "yaw_deg": "0.0",
                         "cov_xx": cov, "ref_id": "", "match_id": ""})
            rows.append({"kind": "info", "t": f"{t:.3f}", "x": "", "y": "", "yaw_deg": "", "cov_xx": "",
                         "ref_id": str(i), "match_id": "0"})
        return rows

    def test_metrics(self):
        r = run(self.rows())
        self.assertEqual(r["format"], "log_localization")
        self.assertAlmostEqual(r["time_to_first_loc_s"], 3.0)
        self.assertEqual(r["lost_episodes"], 1)
        self.assertAlmostEqual(r["longest_lost_s"], 40.0 - 30.5, places=3)
        self.assertAlmostEqual(r["first_fix_step_m"], 1.0, places=3)
        self.assertEqual(r["jumps"], 0)

    def test_jump_beyond_motion_allowance(self):
        rows = self.rows()
        for row in rows:
            if row["kind"] == "pose" and float(row["t"]) >= 2050.0:
                row["x"] = f"{float(row['x']) + 1.0:.3f}"
        r = run(rows)
        self.assertEqual(r["jumps"], 1)
        self.assertAlmostEqual(r["jump_list"][0]["t_s"], 50.0)


class Helpers(unittest.TestCase):
    def test_covered_merges_overlaps(self):
        self.assertAlmostEqual(loc_metrics.covered([(0, 2), (1, 3), (5, 6)], 0, 10), 4.0)
        self.assertEqual(loc_metrics.lost_episodes([(0, 2), (1, 3), (5, 6)], 0, 10), [2, 4])

    def test_wrap(self):
        self.assertAlmostEqual(loc_metrics.wrap_deg(350.0 - (-5.0)), -5.0)
        self.assertAlmostEqual(loc_metrics.wrap_deg(-170.0 - 170.0), 20.0)


if __name__ == "__main__":
    unittest.main()
