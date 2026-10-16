"""Top view of a map's walls and furniture (common/nav/office_goal_gui.py): the points of <map_dir>/map_cloud.ply between
0.15 m above the floor and 1.6 m on vertical surfaces (|normal z| < 0.5; floor = the lowest histogram peak under the
camera path), one per 5 cm cell."""

import numpy as np

PLY_FIELDS = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"),
              ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("c", "<f4")]


def load_ply(path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode()
    count = int(next(l for l in header.splitlines() if l.startswith("element vertex")).split()[-1])
    dtype = np.dtype(PLY_FIELDS)
    return np.frombuffer(data[end:end + count * dtype.itemsize], dtype)


def plan_points(map_dir):
    cloud = load_ply(map_dir / "map_cloud.ply")
    poses = np.loadtxt(map_dir / "slam_poses.txt")
    z, cam_z = cloud["z"], np.median(poses[:, 3])
    hist, edges = np.histogram(z, bins=200)
    floor = edges[np.argmax(np.where(edges[:-1] < cam_z, hist, 0))]
    keep = (z > floor + 0.15) & (z < floor + 1.6) & (np.abs(cloud["nz"]) < 0.5)
    xy = np.stack([cloud["x"][keep], cloud["y"][keep]], 1)
    rgb = np.stack([cloud["r"][keep], cloud["g"][keep], cloud["b"][keep]], 1).astype(np.uint32)
    cells, first = np.unique(np.floor(xy / 0.05).astype(np.int64), axis=0, return_index=True)
    xy = (cells + 0.5) * 0.05
    rgb = rgb[first]
    return xy.astype(np.float32), (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2], floor
