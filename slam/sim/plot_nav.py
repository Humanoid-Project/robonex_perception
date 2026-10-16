"""Top view of a navigation run in the start frame: true path, SLAM path, goals.

    python3 sim/plot_nav.py data/runs/sim/nav/<run>
"""

import json
import math
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    run = pathlib.Path(sys.argv[1])
    gt = np.loadtxt(run / "groundtruth_cam_tum.txt")
    slam = np.loadtxt(run / "slam_cam_tum.txt")
    meta = json.loads((run / "nav_meta.json").read_text())
    if meta.get("slam_origin"):
        sx, sy, syaw = meta["slam_origin"]
        r = np.array([[math.cos(-syaw), -math.sin(-syaw)], [math.sin(-syaw), math.cos(-syaw)]])
        slam[:, 1:3] = (r @ (slam[:, 1:3] - (sx, sy)).T).T
    y0 = yaw(gt[0, 4:])
    rot = np.array([[math.cos(-y0), -math.sin(-y0)], [math.sin(-y0), math.cos(-y0)]])
    gt_xy = (rot @ (gt[:, 1:3] - gt[0, 1:3]).T).T
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k-", label="true path")
    ax.plot(slam[:, 1], slam[:, 2], "r-", label="SLAM estimate (what the controller saw)")
    for i, (gx, gy) in enumerate(meta["goals"]):
        ax.plot(gx, gy, "b*", markersize=14)
        err = next((e["gt_error_m"] for e in meta["goal_events"] if e["goal"] == i), None)
        ax.annotate(f"goal {i}" + (f"\nmiss {err:.2f} m" if err is not None else ""), (gx, gy),
                    textcoords="offset points", xytext=(8, 8))
    ax.set_aspect("equal")
    ax.set_xlabel("forward from start [m]")
    ax.set_ylabel("left of start [m]")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(run / "nav_plot.png", dpi=120)
    print(run / "nav_plot.png")


if __name__ == "__main__":
    main()
