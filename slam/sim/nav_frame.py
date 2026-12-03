import json
import math

import numpy as np


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def into(xy, origin):
    x0, y0, yaw0 = origin
    c, s = math.cos(yaw0), math.sin(yaw0)
    d = np.asarray(xy, dtype=float) - (x0, y0)
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def gt_origin(meta, gt, slam):
    if meta.get("gt_origin"):
        return tuple(meta["gt_origin"])
    controller = meta.get("controller", {})
    start = gt[0, 0] + controller.get("imu_preroll_s", 0.0) + controller.get("settle_s", 0.0) - 0.05
    after = slam[slam[:, 0] >= start, 0] if meta.get("slam_origin") and len(slam) else []
    t = after[0] if len(after) else gt[0, 0]
    row = gt[np.argmin(np.abs(gt[:, 0] - t))]
    return float(row[1]), float(row[2]), yaw(row[4:8])


def load(run):
    gt = np.loadtxt(run / "groundtruth_cam_tum.txt", ndmin=2)
    slam = np.loadtxt(run / "slam_cam_tum.txt", ndmin=2)
    meta = json.loads((run / "nav_meta.json").read_text())
    gt_xy = into(gt[:, 1:3], gt_origin(meta, gt, slam))
    if meta.get("slam_origin"):
        slam_xy = into(slam[:, 1:3], meta["slam_origin"])
    elif len(slam):
        slam_xy = into(slam[:, 1:3], (slam[0, 1], slam[0, 2], yaw(slam[0, 4:8])))
    else:
        slam_xy = np.zeros((0, 2))
    goals = np.array(meta["goals"], dtype=float).reshape(-1, 2)
    return meta, gt, gt_xy, slam, slam_xy, goals
