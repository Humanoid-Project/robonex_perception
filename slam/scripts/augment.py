"""Make a sim dataset look more like a real D435i: rotational motion blur from the recorded gyro, sensor noise.

    python3 scripts/augment.py <dataset_dir> <out_dir> [--exposure_ms 8] [--noise 3.0] [--seed 0]

Only infra1/infra2 (and color) are changed; depth, IMU and ground truth are linked unchanged. Blur length per frame is
fx * |omega| * exposure for the rotation about the camera's up (horizontal smear) and side (vertical smear) axes;
translation blur is ignored (≈ 0.25 m/s * 8 ms = 2 mm, sub-pixel beyond 1 m).
"""

import argparse
import json
import os
import pathlib

import cv2
import numpy as np


def blur_kernel(dx, dy):
    length = max(1, int(round(np.hypot(dx, dy))))
    size = 2 * length + 1
    kernel = np.zeros((size, size), np.float32)
    ux, uy = (dx / np.hypot(dx, dy), dy / np.hypot(dx, dy)) if length > 1 else (1.0, 0.0)
    for s in np.linspace(-length / 2.0, length / 2.0, 4 * length + 1):
        kernel[int(round(length + s * uy)), int(round(length + s * ux))] = 1.0
    return kernel / kernel.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--exposure_ms", type=float, default=8.0)
    ap.add_argument("--noise", type=float, default=3.0, help="Gaussian noise std in grey levels")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src, out = args.dataset.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    meta = json.loads((src / "meta.json").read_text())
    fx = meta["camera"]["fx"]
    for item in src.iterdir():
        if item.name not in ("infra1", "infra2", "color", "bag", "slam", "meta.json", "camera_view.mp4"):
            os.symlink(item, out / item.name)
    imu = np.loadtxt(src / "imu.csv", delimiter=",", skiprows=1, ndmin=2)
    frames = np.loadtxt(src / "frames.csv", dtype=np.int64, skiprows=1, ndmin=1)
    rng = np.random.default_rng(args.seed)
    exposure = args.exposure_ms / 1000.0
    lengths = []
    for folder in ("infra1", "infra2", "color"):
        (out / folder).mkdir()
    for t_ns in frames:
        window = (imu[:, 0] > t_ns - exposure * 1e9) & (imu[:, 0] <= t_ns)
        gyro = imu[window, 1:4].mean(axis=0) if window.any() else np.zeros(3)
        # camera_link: x forward, y left, z up. Yaw (z) moves the image horizontally, pitch (y) vertically.
        dx = fx * gyro[2] * exposure
        dy = -fx * gyro[1] * exposure
        lengths.append(float(np.hypot(dx, dy)))
        kernel = blur_kernel(dx, dy)
        for folder, flag in (("infra1", cv2.IMREAD_GRAYSCALE), ("infra2", cv2.IMREAD_GRAYSCALE), ("color", cv2.IMREAD_COLOR)):
            image = cv2.imread(str(src / folder / f"{t_ns}.png"), flag).astype(np.float32)
            image = cv2.filter2D(image, -1, kernel)
            image += rng.normal(0.0, args.noise, image.shape)
            cv2.imwrite(str(out / folder / f"{t_ns}.png"), np.clip(image, 0, 255).astype(np.uint8))
    meta["augmentation"] = {
        "source": str(src), "exposure_ms": args.exposure_ms, "noise_std": args.noise, "seed": args.seed,
        "blur_px": {"median": float(np.median(lengths)), "p90": float(np.percentile(lengths, 90)),
                    "max": float(np.max(lengths))},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: blur px median {np.median(lengths):.2f}, p90 {np.percentile(lengths, 90):.2f}, "
          f"max {np.max(lengths):.2f}")


if __name__ == "__main__":
    main()
