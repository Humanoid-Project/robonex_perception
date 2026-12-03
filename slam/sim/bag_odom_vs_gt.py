"""Compare live odometry (/odom), the IMU filter output (/imu/data) and ground truth (/groundtruth/pose) in a nav live_bag.

    python3 sim/bag_odom_vs_gt.py data/runs/sim/nav/<run>/live_bag
"""

import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation


def read(bag, topics):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    out = {t: [] for t in topics}
    while reader.has_next():
        name, data, _ = reader.read_next()
        if name in out:
            out[name].append(deserialize_message(data, get_message(types[name])))
    return out


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_rows(msgs, getter):
    rows = []
    for m in msgs:
        p = getter(m)
        rows.append((stamp(m), p.position.x, p.position.y, p.position.z,
                     p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))
    return np.array(rows)


def main():
    data = read(sys.argv[1], ["/odom", "/imu/data", "/groundtruth/pose"])
    odom = pose_rows(data["/odom"], lambda m: m.pose.pose)
    gt = pose_rows(data["/groundtruth/pose"], lambda m: m.pose)
    t0 = odom[0, 0]
    gi = np.array([np.interp(odom[:, 0], gt[:, 0], gt[:, k]) for k in range(1, 4)]).T
    r_gt0 = Rotation.from_quat(gt[np.searchsorted(gt[:, 0], t0), 4:8])
    r_od0 = Rotation.from_quat(odom[0, 4:8])
    gt_local = r_gt0.inv().apply(gi - gi[0])
    od_local = r_od0.inv().apply(odom[:, 1:4] - odom[0, 1:4])
    step_gt = np.linalg.norm(np.diff(gt_local, axis=0), axis=1)
    step_od = np.linalg.norm(np.diff(od_local, axis=0), axis=1)
    print("t_s   gt_path  odom_path  ratio   gt_z   odom_z  odom_tilt_deg gt_tilt_deg")
    for t_mark in range(2, int(odom[-1, 0] - t0), 4):
        i = np.searchsorted(odom[:, 0] - t0, t_mark)
        g, o = step_gt[:i].sum(), step_od[:i].sum()
        tilt_od = np.degrees(np.arccos(np.clip(Rotation.from_quat(odom[i, 4:8]).apply([0, 0, 1])[2], -1, 1)))
        j = np.searchsorted(gt[:, 0], odom[i, 0])
        tilt_gt = np.degrees(np.arccos(np.clip(Rotation.from_quat(gt[j, 4:8]).apply([0, 0, 1])[2], -1, 1)))
        print(f"{t_mark:4d} {g:7.2f} {o:9.2f} {o / g if g > 0.05 else float('nan'):7.3f} {gt_local[i, 2]:6.2f} "
              f"{od_local[i, 2]:7.2f} {tilt_od:10.2f} {tilt_gt:10.2f}")
    imu = data["/imu/data"]
    for k in (0, 50, 400, 2000):
        if k < len(imu):
            q = imu[k].orientation
            r = Rotation.from_quat([q.x, q.y, q.z, q.w])
            print(f"/imu/data #{k} t {stamp(imu[k]) - t0:6.2f} s: tilt of z axis {np.degrees(np.arccos(np.clip(r.apply([0, 0, 1])[2], -1, 1))):.2f} deg")


if __name__ == "__main__":
    main()
