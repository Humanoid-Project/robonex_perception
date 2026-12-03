"""Feed a recorded sim dataset to sim/sim_bridge.py as if it were nav_walk.py (tests the bridge without Isaac).

    python3 sim/replay_client.py data/datasets/sim/<name> [--port 47800] [--every 2]
The bridge's commands are printed but cannot move a recording.
"""

import argparse
import json
import pathlib
import socket
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "sim"))
import wire  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=pathlib.Path)
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    root = args.dataset.resolve()
    meta = json.loads((root / "meta.json").read_text())
    left = np.loadtxt(root / "groundtruth_cam_tum.txt", ndmin=2)
    right = np.loadtxt(root / "groundtruth_cam_right_tum.txt", ndmin=2)
    frames = np.loadtxt(root / "frames.csv", dtype=np.int64, skiprows=1, ndmin=1)
    imu = np.loadtxt(root / "imu.csv", delimiter=",", skiprows=1, ndmin=2)
    gt_by_t = {round(row[0] * 1e9): row[1:] for row in left}
    sock = socket.create_connection(("127.0.0.1", args.port), timeout=60.0)
    wire.send(sock, {"type": "hello", "camera": meta["camera"], "imu_in_camera_link": meta["imu_in_camera_link"],
                     "t_ns": int(frames[0]) - 20_000_000, "start_cam": left[0, 1:].tolist(), "start_base": None},
              {"left_poses": left[:20], "right_poses": right[:20]})
    print(wire.recv(sock)[0])
    last = int(frames[0]) - 20_000_000
    for i, t_ns in enumerate(frames[:: args.every]):
        t_ns = int(t_ns)
        chunk = imu[(imu[:, 0] > last) & (imu[:, 0] <= t_ns)]
        last = t_ns
        arrays = {
            "left": cv2.imread(str(root / "infra1" / f"{t_ns}.png"), cv2.IMREAD_GRAYSCALE),
            "right": cv2.imread(str(root / "infra2" / f"{t_ns}.png"), cv2.IMREAD_GRAYSCALE),
            "imu": chunk, "gt_cam": np.array(gt_by_t[t_ns]),
        }
        wire.send(sock, {"type": "frame", "t_ns": t_ns}, arrays)
        reply, _ = wire.recv(sock)
        if i % 25 == 0:
            print(f"t {t_ns / 1e9:6.2f} {reply}", flush=True)
    wire.send(sock, {"type": "bye", "status": "replay_end"})
    sock.close()


if __name__ == "__main__":
    main()
