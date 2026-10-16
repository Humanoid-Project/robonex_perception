"""Compare an estimated TUM trajectory with ground truth: ATE after SE(3) alignment, RPE, and a top-view plot.

    python3 common/eval/eval_traj.py <groundtruth_tum.txt> <estimate_tum.txt> [--out <dir>] [--max_dt 0.02]
"""

import argparse
import json
import pathlib

import numpy as np


def load_tum(path):
    data = np.loadtxt(path, ndmin=2)
    return data[:, 0], data[:, 1:4], data[:, 4:8]


def quat_to_rot(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def associate(t_ref, t_est, max_dt):
    idx = np.searchsorted(t_ref, t_est)
    pairs = []
    for j, (i, t) in enumerate(zip(idx, t_est)):
        best = min((k for k in (i - 1, i) if 0 <= k < len(t_ref)), key=lambda k: abs(t_ref[k] - t), default=None)
        if best is not None and abs(t_ref[best] - t) <= max_dt:
            pairs.append((best, j))
    return np.array(pairs, dtype=int)


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cov = (dst - mu_d).T @ (src - mu_s) / len(src)
    u, _, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    rot = u @ s @ vt
    return rot, mu_d - rot @ mu_s


def poses(pos, quat):
    out = np.repeat(np.eye(4)[None], len(pos), axis=0)
    for i, (p, q) in enumerate(zip(pos, quat)):
        out[i, :3, :3] = quat_to_rot(q)
        out[i, :3, 3] = p
    return out


def rpe(gt, est, t, delta_s):
    trans, rot = [], []
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + delta_s)
        if j >= len(t):
            break
        d_gt = np.linalg.inv(gt[i]) @ gt[j]
        d_est = np.linalg.inv(est[i]) @ est[j]
        err = np.linalg.inv(d_gt) @ d_est
        trans.append(np.linalg.norm(err[:3, 3]))
        rot.append(np.degrees(np.arccos(np.clip((np.trace(err[:3, :3]) - 1) / 2, -1, 1))))
    return np.array(trans), np.array(rot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groundtruth", type=pathlib.Path)
    ap.add_argument("estimate", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--max_dt", type=float, default=0.02)
    ap.add_argument("--rpe_delta_s", type=float, default=1.0)
    args = ap.parse_args()

    t_gt, p_gt, q_gt = load_tum(args.groundtruth)
    t_est, p_est, q_est = load_tum(args.estimate)
    pairs = associate(t_gt, t_est, args.max_dt)
    if len(pairs) < 3:
        raise SystemExit(f"only {len(pairs)} matched poses (max_dt {args.max_dt} s)")
    gi, ei = pairs[:, 0], pairs[:, 1]
    rot, trans = umeyama(p_est[ei], p_gt[gi])
    aligned = (rot @ p_est[ei].T).T + trans
    err = np.linalg.norm(aligned - p_gt[gi], axis=1)

    align = np.eye(4)
    align[:3, :3], align[:3, 3] = rot, trans
    gt_poses = poses(p_gt[gi], q_gt[gi])
    est_poses = align @ poses(p_est[ei], q_est[ei])
    rpe_t, rpe_r = rpe(gt_poses, est_poses, t_gt[gi], args.rpe_delta_s)

    path_len = float(np.sum(np.linalg.norm(np.diff(p_gt[gi], axis=0), axis=1)))
    result = {
        "matched": int(len(pairs)),
        "estimate_poses": int(len(t_est)),
        "groundtruth_poses": int(len(t_gt)),
        "duration_s": float(t_gt[gi][-1] - t_gt[gi][0]),
        "path_length_m": path_len,
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_mean_m": float(err.mean()),
        "ate_max_m": float(err.max()),
        "ate_rmse_pct_of_path": float(100 * np.sqrt(np.mean(err ** 2)) / path_len) if path_len > 0 else None,
        "final_error_m": float(err[-1]),
        f"rpe_{args.rpe_delta_s:g}s_trans_rmse_m": float(np.sqrt(np.mean(rpe_t ** 2))) if len(rpe_t) else None,
        f"rpe_{args.rpe_delta_s:g}s_rot_rmse_deg": float(np.sqrt(np.mean(rpe_r ** 2))) if len(rpe_r) else None,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "eval.json").write_text(json.dumps(result, indent=2))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(p_gt[:, 0], p_gt[:, 1], "k-", label="ground truth")
        ax1.plot(aligned[:, 0], aligned[:, 1], "r-", label="estimate (aligned)")
        ax1.set_aspect("equal")
        ax1.set_xlabel("x [m]")
        ax1.set_ylabel("y [m]")
        ax1.legend()
        ax2.plot(t_gt[gi] - t_gt[gi][0], err)
        ax2.set_xlabel("t [s]")
        ax2.set_ylabel("position error [m]")
        fig.tight_layout()
        fig.savefig(args.out / "trajectory.png", dpi=120)


if __name__ == "__main__":
    main()
