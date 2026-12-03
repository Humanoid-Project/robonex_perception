"""Convert pose CSVs to a TUM trajectory (t x y z qx qy qz qw, sorted, one row per stamp), the format eval_traj.py,
loc_metrics.py and marks.py read for any SLAM algorithm. Inputs (detected from the header):
  rtabmap/log_localization.py CSV: the pose rows (x, y, yaw; z = 0), cov_xx < 9999 only unless --all;
  real_nav nav_log.csv: the map pose at each new pose_stamp (x, y, yaw; z = 0), localized ticks only unless --all;
  TF rows: any CSV with columns t, x, y, z, qx, qy, qz, qw (optionally child_frame_id, filtered with --child).

    python3 common/eval/to_tum.py <in.csv> <out_tum.txt> [--all] [--child <frame>]
"""

import argparse
import csv
import math
import pathlib

import numpy as np

TF_COLUMNS = ["t", "x", "y", "z", "qx", "qy", "qz", "qw"]


def yaw_row(t, x, y, yaw_deg):
    half = math.radians(yaw_deg) / 2
    return [t, x, y, 0.0, 0.0, 0.0, math.sin(half), math.cos(half)]


def convert(rows, keep_all=False, child=None):
    fields = rows[0].keys() if rows else []
    if "kind" in fields:
        out = [yaw_row(float(r["t"]), float(r["x"]), float(r["y"]), float(r["yaw_deg"])) for r in rows
               if r["kind"] == "pose" and (keep_all or float(r["cov_xx"]) < 9999.0)]
    elif "localized" in fields:
        out = [yaw_row(float(r["pose_stamp"]), float(r["x"]), float(r["y"]), float(r["yaw_deg"])) for r in rows
               if r["x"] != "" and (keep_all or r["localized"] == "1")]
    elif all(c in fields for c in TF_COLUMNS):
        out = [[float(r[c]) for c in TF_COLUMNS] for r in rows
               if child is None or r.get("child_frame_id") == child]
    else:
        raise ValueError("not a log_localization, nav_log or t,x,y,z,qx,qy,qz,qw CSV")
    tum = np.array(out, dtype=float).reshape(-1, 8)
    tum = tum[np.argsort(tum[:, 0], kind="stable")]
    _, first = np.unique(tum[:, 0], return_index=True)
    return tum[first]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--all", action="store_true", help="keep unlocalized poses too")
    ap.add_argument("--child", default=None, help="TF rows: keep this child_frame_id only")
    args = ap.parse_args(argv)
    with open(args.csv, newline="") as f:
        tum = convert(list(csv.DictReader(f)), args.all, args.child)
    np.savetxt(args.out, tum, fmt=["%.6f"] + ["%.6f"] * 7, header="timestamp x y z qx qy qz qw")
    print(f"{args.out}: {len(tum)} poses")
    return tum


if __name__ == "__main__":
    main()
