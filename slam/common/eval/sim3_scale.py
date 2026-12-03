"""Sim3 scale of estimated TUM trajectories against ground truth (> 1: the estimate is too short).

    python3 common/eval/sim3_scale.py <groundtruth_tum> <estimate_tum> [<estimate_tum> ...]
"""

import sys

import numpy as np


def sim3_scale(gt, est):
    est = est[est[:, 0] >= gt[0, 0]]
    gi = np.array([np.interp(est[:, 0], gt[:, 0], gt[:, k]) for k in (1, 2, 3)]).T
    x = est[:, 1:4] - est[:, 1:4].mean(0)
    y = gi - gi.mean(0)
    u, s, vt = np.linalg.svd(y.T @ x / len(x))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    return np.trace(np.diag(s) @ d) / x.var(0).sum(), len(est)


if __name__ == "__main__":
    gt = np.loadtxt(sys.argv[1])
    for path in sys.argv[2:]:
        scale, n = sim3_scale(gt, np.loadtxt(path))
        print(f"{scale:.3f}  n={n:5d}  {path}")
