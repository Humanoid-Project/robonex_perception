"""Top view of a map's walls, furniture and free floor (common/nav/office_goal_gui.py), one point per 5 cm cell, from
<map_dir>/map_cloud.ply and <map_dir>/slam_poses.txt. Heights are measured from the local floor under the nearest
trajectory pose (floor = pose z - pose_height, the height of the exported pose frame above the floor: handheld camera
1.17 m; a robot map tracks base_link, 0.942 m above the floor), because a map is not level (the office map's floor falls by about 0.8 m over 16 m).
Walls: points 0.15-1.6 m above the local floor on vertical surfaces (|normal z| < 0.5). Free: points within 0.10 m of
the local floor on horizontal surfaces (|normal z| > 0.9) whose cell holds no wall point.

    python3 common/nav/office_plan.py <map_dir> <out.png> [--pose_height 1.17]
"""

import argparse
import pathlib

import numpy as np

PLY_FIELDS = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"),
              ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("c", "<f4")]
HANDHELD_POSE_HEIGHT = 1.17
ROBOT_POSE_HEIGHT = 0.942
CELL = 0.05
FLOOR_CELL = 0.25


def load_ply(path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode()
    count = int(next(l for l in header.splitlines() if l.startswith("element vertex")).split()[-1])
    dtype = np.dtype(PLY_FIELDS)
    return np.frombuffer(data[end:end + count * dtype.itemsize], dtype)


def local_floor(x, y, poses, pose_height):
    x0, y0 = x.min(), y.min()
    ix = np.floor((x - x0) / FLOOR_CELL).astype(np.int64)
    iy = np.floor((y - y0) / FLOOR_CELL).astype(np.int64)
    gx, gy = np.meshgrid(np.arange(ix.max() + 1), np.arange(iy.max() + 1), indexing="ij")
    cx, cy = x0 + (gx.ravel() + 0.5) * FLOOR_CELL, y0 + (gy.ravel() + 0.5) * FLOOR_CELL
    nearest = np.empty(len(cx), dtype=np.int64)
    for s in range(0, len(cx), 20000):
        d = (cx[s:s + 20000, None] - poses[:, 0]) ** 2 + (cy[s:s + 20000, None] - poses[:, 1]) ** 2
        nearest[s:s + 20000] = np.argmin(d, axis=1)
    return (poses[nearest, 2] - pose_height).reshape(gx.shape)[ix, iy]


def classify(cloud, poses, pose_height):
    x, y, z, nz = cloud["x"], cloud["y"], cloud["z"], np.abs(cloud["nz"])
    h = z - local_floor(x, y, poses, pose_height)
    return (h > 0.15) & (h < 1.6) & (nz < 0.5), (np.abs(h) < 0.10) & (nz > 0.9)


def plan_points(map_dir, pose_height=HANDHELD_POSE_HEIGHT):
    cloud = load_ply(map_dir / "map_cloud.ply")
    poses = np.loadtxt(map_dir / "slam_poses.txt", ndmin=2)[:, 1:4]
    wall, free = classify(cloud, poses, pose_height)
    xy = np.stack([cloud["x"][wall], cloud["y"][wall]], 1)
    rgb = np.stack([cloud["r"][wall], cloud["g"][wall], cloud["b"][wall]], 1).astype(np.uint32)
    cells, first = np.unique(np.floor(xy / CELL).astype(np.int64), axis=0, return_index=True)
    free_xy = np.stack([cloud["x"][free], cloud["y"][free]], 1)
    free_cells = np.unique(np.floor(free_xy / CELL).astype(np.int64), axis=0)
    wall_keys = set(map(tuple, cells))
    free_cells = free_cells[np.array([tuple(c) not in wall_keys for c in free_cells], dtype=bool)]
    xy = (cells + 0.5) * CELL
    rgb = rgb[first]
    return (xy.astype(np.float32), (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2],
            ((free_cells + 0.5) * CELL).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map_dir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--pose_height", type=float, default=HANDHELD_POSE_HEIGHT,
                    help=f"height of the exported pose frame above the floor (handheld {HANDHELD_POSE_HEIGHT} m, "
                         f"robot map, base_link {ROBOT_POSE_HEIGHT} m)")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xy, rgb, free = plan_points(args.map_dir, args.pose_height)
    colors = np.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], 1) / 255.0
    path = np.loadtxt(args.map_dir / "slam_poses.txt", ndmin=2)[:, 1:3]
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.scatter(free[:, 0], free[:, 1], s=1, c="0.85", marker="s", linewidths=0, label="free floor")
    ax.scatter(xy[:, 0], xy[:, 1], s=1, c=colors, marker="s", linewidths=0, alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], color="k", lw=1.5, label="mapping path")
    ax.set_title(f"{args.map_dir}: walls {len(xy) * CELL ** 2:.1f} m2, free {len(free) * CELL ** 2:.1f} m2 "
                 f"(pose height {args.pose_height} m)", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"{args.out}: {len(xy)} wall cells, {len(free)} free cells")


if __name__ == "__main__":
    main()
