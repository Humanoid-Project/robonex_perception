"""Write a camera-view video (color | depth) from a record_walk.py dataset.

    python3 scripts/make_video.py <dataset_dir> [--every 2] [--out <file.mp4>]
"""

import argparse
import pathlib

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=pathlib.Path)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--max_depth_m", type=float, default=10.0)
    args = ap.parse_args()
    root = args.dataset.resolve()
    frames = np.loadtxt(root / "frames.csv", dtype=np.int64, skiprows=1, ndmin=1)[:: args.every]
    fps = 50.0 / args.every
    out = args.out or root / "camera_view.mp4"
    writer = None
    for t_ns in frames:
        color = cv2.imread(str(root / "color" / f"{t_ns}.png"))
        depth = cv2.imread(str(root / "depth" / f"{t_ns}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        scaled = np.clip(depth / (args.max_depth_m * 1000.0) * 255.0, 0, 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(255 - scaled, cv2.COLORMAP_TURBO)
        depth_vis[depth == 0] = 0
        frame = np.hstack([color, depth_vis])
        cv2.putText(frame, f"t={(t_ns - frames[0]) / 1e9:5.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    print(f"wrote {out} ({len(frames)} frames, {fps:g} fps)")


if __name__ == "__main__":
    main()
