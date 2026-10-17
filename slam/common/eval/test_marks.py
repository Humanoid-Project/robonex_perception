"""marks unit tests: synthetic visits to taped marks in a rotated, shifted, 2 %-scaled estimate frame."""

import csv
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import marks  # noqa: E402

TAPED = {"A": (0.0, 0.0), "B": (3.0, 0.0), "C": (3.0, 2.0), "D": (0.0, 2.0)}
ANGLE, SHIFT, SCALE = math.radians(40.0), np.array([5.0, -2.0]), 1.02


def to_estimate(p):
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    return SCALE * np.array([[c, -s], [s, c]]) @ np.asarray(p) + SHIFT


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class Marks(unittest.TestCase):
    def visits(self, noise=0.0):
        rng = np.random.default_rng(3)
        out = []
        for _ in range(5):
            for name, p in TAPED.items():
                out.append((name, *(to_estimate(p) + rng.normal(scale=noise, size=2))))
        return out

    def test_scale_and_errors(self):
        result = marks.evaluate([{"mark": n, "x": str(x), "y": str(y)} for n, (x, y) in TAPED.items()], self.visits())
        self.assertEqual(len(result["visits"]), 20)
        for p in result["pairs"]:
            self.assertAlmostEqual(p["scale_error_pct"], 2.0, places=6)
        self.assertLess(max(r["error_m"] for r in result["visits"]), 0.05)
        for m in result["marks"]:
            self.assertEqual(m["visits"], 5)
            self.assertAlmostEqual(m["repeatability_m"], 0.0, places=9)

    def test_repeatability_with_noise(self):
        visits = self.visits(noise=0.01)
        result = marks.evaluate([{"mark": n, "x": str(x), "y": str(y)} for n, (x, y) in TAPED.items()], visits)
        pts = np.array([v[1:] for v in visits if v[0] == "A"])
        dist = np.linalg.norm(pts - pts.mean(0), axis=1)
        a = next(m for m in result["marks"] if m["mark"] == "A")
        self.assertAlmostEqual(a["repeatability_m"], dist.mean() + 3 * dist.std(ddof=1), places=9)
        self.assertTrue(0.0 < a["repeatability_m"] < 0.1)

    def test_visit_windows_from_trajectory(self):
        rows_t, tum = [], []
        t = 0.0
        for name, p in TAPED.items():
            e = to_estimate(p)
            for k in range(50):
                tum.append([t + 0.1 * k, e[0], e[1], 0, 0, 0, 0, 1])
            rows_t.append({"mark": name, "t_start": f"{t:.2f}", "t_end": f"{t + 4.9:.2f}"})
            t += 10.0
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write(d / "marks.csv", [{"mark": n, "x": x, "y": y} for n, (x, y) in TAPED.items()])
            write(d / "visits.csv", rows_t)
            np.savetxt(d / "traj.txt", np.array(tum))
            result = marks.main([str(d / "marks.csv"), str(d / "visits.csv"), "--traj", str(d / "traj.txt"),
                                 "--out", str(d / "out")])
            self.assertTrue((d / "out" / "marks.json").exists())
        self.assertEqual(len(result["visits"]), 4)
        self.assertIsNone(result["marks"][0]["repeatability_m"])

    def test_needs_two_marks(self):
        with self.assertRaises(ValueError):
            marks.evaluate([{"mark": "A", "x": "0", "y": "0"}], [("A", 1.0, 1.0)])
        with self.assertRaises(ValueError):
            marks.visit_positions([{"mark": "A", "t_start": "0", "t_end": "1"}])


if __name__ == "__main__":
    unittest.main()
