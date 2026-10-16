"""Compose a navigation run video: third-person view | head camera over a live top view (true path, SLAM path, goals).

    python3 sim/make_nav_video.py data/runs/sim/nav/<run> [--fps 25]
Needs a run made with nav_walk.py --video.
"""

import argparse
import json
import math
import pathlib

import cv2
import numpy as np


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()
    run = args.run.resolve()
    meta = json.loads((run / "nav_meta.json").read_text())
    isaac = json.loads((run / "isaac_meta.json").read_text())
    label = f"{isaac.get('policy_label') or pathlib.Path(isaac['checkpoint']).parent.name}, {pathlib.Path(isaac['model']).stem}"
    gt = np.loadtxt(run / "groundtruth_cam_tum.txt")
    slam = np.loadtxt(run / "slam_cam_tum.txt")
    if meta.get("slam_origin"):
        sx, sy, syaw = meta["slam_origin"]
        r = np.array([[math.cos(-syaw), -math.sin(-syaw)], [math.sin(-syaw), math.cos(-syaw)]])
        slam[:, 1:3] = (r @ (slam[:, 1:3] - (sx, sy)).T).T
    y0 = yaw(gt[0, 4:])
    rot = np.array([[math.cos(-y0), -math.sin(-y0)], [math.sin(-y0), math.cos(-y0)]])
    gt_xy = (rot @ (gt[:, 1:3] - gt[0, 1:3]).T).T
    goals = np.array(meta["goals"])

    pts = np.vstack([gt_xy, slam[:, 1:3], goals])
    lo, hi = pts.min(0) - 0.6, pts.max(0) + 0.6
    map_w, map_h = 480, 268
    scale = min(map_w / (hi[0] - lo[0]), map_h / (hi[1] - lo[1]))

    def px(xy):
        # x forward drawn up, y left drawn left
        return (int(map_w / 2 - (xy[1] - (lo[1] + hi[1]) / 2) * scale), int(map_h / 2 - (xy[0] - (lo[0] + hi[0]) / 2) * scale))

    frames = sorted((run / "video_frames" / "chase").glob("*.jpg"), key=lambda p: int(p.stem))
    out = run / "nav_video.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (960 + 480, 540))
    for frame in frames:
        t_ns = int(frame.stem)
        chase = cv2.imread(str(frame))
        head = cv2.resize(cv2.imread(str(run / "video_frames" / "head" / frame.name)), (480, 272))
        canvas = np.full((map_h, map_w, 3), 30, np.uint8)
        t = t_ns / 1e9
        g = gt_xy[gt[:, 0] <= t]
        s = slam[slam[:, 0] <= t, 1:3]
        for i, (gx, gy) in enumerate(goals):
            reached = any(e["goal"] == i and e["t_s"] <= t for e in meta["goal_events"])
            cv2.drawMarker(canvas, px((gx, gy)), (80, 220, 80) if reached else (255, 160, 60), cv2.MARKER_STAR, 18, 2)
        if len(g) > 1:
            cv2.polylines(canvas, [np.array([px(p) for p in g], np.int32)], False, (230, 230, 230), 2)
        if len(s) > 1:
            cv2.polylines(canvas, [np.array([px(p) for p in s], np.int32)], False, (60, 60, 240), 2)
        cv2.putText(canvas, "true", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        cv2.putText(canvas, "SLAM", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 240), 1)
        cv2.putText(canvas, "goal", (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 60), 1)
        right = np.vstack([head, canvas])
        cv2.putText(chase, f"t = {t - 1.0:5.1f} s   policy {label}, SLAM-only navigation", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(np.hstack([chase, right]))
    writer.release()
    print(f"wrote {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
