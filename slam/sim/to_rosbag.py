"""Convert a record_walk.py dataset into a ROS 2 bag with realsense2_camera topic names.

Run with the system Python after `source /opt/ros/humble/setup.bash`:
    python3 sim/to_rosbag.py data/datasets/sim/<name> [--bag data/datasets/sim/<name>/bag]
"""

import argparse
import json
import math
import pathlib

import cv2
import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Imu
from tf2_msgs.msg import TFMessage

OPTICAL_IN_BODY = (-0.5, 0.5, -0.5, 0.5)
IDENTITY = (0.0, 0.0, 0.0, 1.0)
TOPICS = {
    "/camera/infra1/image_rect_raw": "sensor_msgs/msg/Image",
    "/camera/infra1/camera_info": "sensor_msgs/msg/CameraInfo",
    "/camera/infra2/image_rect_raw": "sensor_msgs/msg/Image",
    "/camera/infra2/camera_info": "sensor_msgs/msg/CameraInfo",
    "/camera/depth/image_rect_raw": "sensor_msgs/msg/Image",
    "/camera/depth/camera_info": "sensor_msgs/msg/CameraInfo",
    "/camera/color/image_raw": "sensor_msgs/msg/Image",
    "/camera/color/camera_info": "sensor_msgs/msg/CameraInfo",
    "/camera/imu": "sensor_msgs/msg/Imu",
    "/groundtruth/pose": "geometry_msgs/msg/PoseStamped",
    "/tf_static": "tf2_msgs/msg/TFMessage",
}
RECT_TOPICS = {
    "/camera/rect/left/image_rect": "sensor_msgs/msg/Image",
    "/camera/rect/left/camera_info": "sensor_msgs/msg/CameraInfo",
    "/camera/rect/right/image_rect": "sensor_msgs/msg/Image",
    "/camera/rect/right/camera_info": "sensor_msgs/msg/CameraInfo",
}
OPTICAL_TO_BODY = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def stamp(t_ns):
    return Time(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000)


def transform(t_ns, parent, child, xyz, quat):
    msg = TransformStamped()
    msg.header.stamp = stamp(t_ns)
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (float(v) for v in xyz)
    q = msg.transform.rotation
    q.x, q.y, q.z, q.w = quat
    return msg


def camera_info(t_ns, frame, cam, tx=0.0):
    msg = CameraInfo()
    msg.header.stamp = stamp(t_ns)
    msg.header.frame_id = frame
    msg.width, msg.height = cam["width"], cam["height"]
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0] * 5
    msg.k = [cam["fx"], 0.0, cam["cx"], 0.0, cam["fy"], cam["cy"], 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [cam["fx"], 0.0, cam["cx"], float(tx), 0.0, cam["fy"], cam["cy"], 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def quat_to_rot(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(r):
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2.0, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2.0, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2.0, r[1, 0] - r[0, 1])
    return (x, y, z, w)


def stereo_rectification(root, cam):
    """Rectify the simulated pair from the recorded left/right camera poses.

    Isaac places the second camera off its configured offset (2026-10-10: 42 mm baseline, 1.05 deg rotation instead of
    50 mm / 0 deg), so the measured relative pose is used. Returns None for datasets without the right camera pose.
    """
    path = root / "groundtruth_cam_right_tum.txt"
    if not path.is_file():
        return None
    return rectification_from_poses(np.loadtxt(root / "groundtruth_cam_tum.txt", ndmin=2), np.loadtxt(path, ndmin=2), cam)


def rectification_from_poses(left, right, cam):
    """Rows are TUM poses (t x y z qx qy qz qw) of the left and right camera_link at the same instants."""
    rel_r, rel_t = [], []
    for a, b in zip(left, right):
        ra, rb = quat_to_rot(*a[4:8]), quat_to_rot(*b[4:8])
        rel_r.append(ra.T @ rb)
        rel_t.append(ra.T @ (b[1:4] - a[1:4]))
    u, _, vt = np.linalg.svd(np.mean(rel_r, axis=0))
    r_body = u @ vt
    t_body = np.median(np.array(rel_t), axis=0)
    r_opt = OPTICAL_TO_BODY.T @ r_body @ OPTICAL_TO_BODY
    t_opt = OPTICAL_TO_BODY.T @ t_body
    r_cv = r_opt.T
    t_cv = -r_opt.T @ t_opt
    k = np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]])
    size = (cam["width"], cam["height"])
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(k, np.zeros(5), k, np.zeros(5), size, r_cv, t_cv,
                                                 flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
    maps = [cv2.initUndistortRectifyMap(k, np.zeros(5), rr, pp, size, cv2.CV_32FC1) for rr, pp in ((r1, p1), (r2, p2))]
    return {"r1": r1, "p1": p1, "p2": p2, "maps": maps, "baseline_m": float(np.linalg.norm(t_body)),
            "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(r_body) - 1) / 2, -1, 1)))),
            "t_body": t_body.tolist()}


def rect_info(t_ns, frame, cam, p):
    msg = camera_info(t_ns, frame, cam)
    msg.k = [float(p[0, 0]), 0.0, float(p[0, 2]), 0.0, float(p[1, 1]), float(p[1, 2]), 0.0, 0.0, 1.0]
    msg.p = [float(v) for v in p.reshape(-1)]
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=pathlib.Path)
    ap.add_argument("--bag", type=pathlib.Path, default=None)
    args = ap.parse_args()
    root = args.dataset.resolve()
    bag = (args.bag or root / "bag").resolve()
    meta = json.loads((root / "meta.json").read_text())
    cam = meta["camera"]
    baseline = cam["baseline_m"]

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    rect = stereo_rectification(root, cam)
    topics = dict(TOPICS, **(RECT_TOPICS if rect else {}))
    if rect:
        print(f"rectifying the stereo pair: measured baseline {rect['baseline_m'] * 1000:.1f} mm, "
              f"rotation {rect['rotation_deg']:.3f} deg, right in left camera_link {np.round(rect['t_body'], 4).tolist()}")
    for name, kind in topics.items():
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=kind, serialization_format="cdr"))

    def write(topic, msg, t_ns):
        writer.write(topic, serialize_message(msg), t_ns)

    frames = np.loadtxt(root / "frames.csv", dtype=np.int64, skiprows=1, ndmin=1)
    imu = np.loadtxt(root / "imu.csv", delimiter=",", skiprows=1, ndmin=2)
    first = int(min(frames[0], imu[0, 0]))

    static = TFMessage(transforms=[
        transform(first, "camera_link", "camera_infra1_frame", (0.0, 0.0, 0.0), IDENTITY),
        transform(first, "camera_infra1_frame", "camera_infra1_optical_frame", (0.0, 0.0, 0.0), OPTICAL_IN_BODY),
        transform(first, "camera_link", "camera_infra2_frame", (0.0, -baseline, 0.0), IDENTITY),
        transform(first, "camera_infra2_frame", "camera_infra2_optical_frame", (0.0, 0.0, 0.0), OPTICAL_IN_BODY),
        transform(first, "camera_link", "camera_depth_frame", (0.0, 0.0, 0.0), IDENTITY),
        transform(first, "camera_depth_frame", "camera_depth_optical_frame", (0.0, 0.0, 0.0), OPTICAL_IN_BODY),
        transform(first, "camera_link", "camera_color_frame", (0.0, 0.0, 0.0), IDENTITY),
        transform(first, "camera_color_frame", "camera_color_optical_frame", (0.0, 0.0, 0.0), OPTICAL_IN_BODY),
        transform(first, "camera_link", "camera_imu_frame", tuple(meta["imu_in_camera_link"]), IDENTITY),
    ])
    if rect:
        static.transforms.append(transform(first, "camera_infra1_optical_frame", "camera_rect_optical_frame",
                                           (0.0, 0.0, 0.0), rot_to_quat(rect["r1"].T)))
    write("/tf_static", static, first)

    bridge = CvBridge()
    events = [(int(t), "frame", None) for t in frames]
    events += [(int(row[0]), "imu", row) for row in imu]
    with open(root / "groundtruth_cam_tum.txt") as handle:
        for line in handle:
            t, x, y, z, qx, qy, qz, qw = (float(v) for v in line.split())
            events.append((round(t * 1e9), "gt", (x, y, z, qx, qy, qz, qw)))
    events.sort(key=lambda e: (e[0], e[1]))

    counts = {"frame": 0, "imu": 0, "gt": 0}
    for t_ns, kind, payload in events:
        if kind == "imu":
            msg = Imu()
            msg.header.stamp = stamp(t_ns)
            msg.header.frame_id = "camera_imu_frame"
            msg.orientation_covariance[0] = -1.0
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = (float(v) for v in payload[1:4])
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = (float(v) for v in payload[4:7])
            write("/camera/imu", msg, t_ns)
        elif kind == "gt":
            msg = PoseStamped()
            msg.header.stamp = stamp(t_ns)
            msg.header.frame_id = "world"
            p, o = msg.pose.position, msg.pose.orientation
            p.x, p.y, p.z, o.x, o.y, o.z, o.w = payload
            write("/groundtruth/pose", msg, t_ns)
        else:
            name = f"{t_ns}.png"
            for topic, folder, frame, encoding, flag, tx in (
                ("infra1", "infra1", "camera_infra1_optical_frame", "mono8", cv2.IMREAD_GRAYSCALE, 0.0),
                ("infra2", "infra2", "camera_infra2_optical_frame", "mono8", cv2.IMREAD_GRAYSCALE, -cam["fx"] * baseline),
                ("depth", "depth", "camera_depth_optical_frame", "16UC1", cv2.IMREAD_UNCHANGED, 0.0),
                ("color", "color", "camera_color_optical_frame", "bgr8", cv2.IMREAD_COLOR, 0.0),
            ):
                image = cv2.imread(str(root / folder / name), flag)
                if image is None:
                    raise FileNotFoundError(root / folder / name)
                img_msg = bridge.cv2_to_imgmsg(image, encoding=encoding)
                img_msg.header.stamp = stamp(t_ns)
                img_msg.header.frame_id = frame
                image_topic = "/camera/color/image_raw" if topic == "color" else f"/camera/{topic}/image_rect_raw"
                write(image_topic, img_msg, t_ns)
                write(f"/camera/{topic}/camera_info", camera_info(t_ns, frame, cam, tx), t_ns)
            if rect:
                left = cv2.imread(str(root / "infra1" / name), cv2.IMREAD_GRAYSCALE)
                right = cv2.imread(str(root / "infra2" / name), cv2.IMREAD_GRAYSCALE)
                for side, image, (mx, my), p in (("left", left, rect["maps"][0], rect["p1"]),
                                                 ("right", right, rect["maps"][1], rect["p2"])):
                    img_msg = bridge.cv2_to_imgmsg(cv2.remap(image, mx, my, cv2.INTER_LINEAR), encoding="mono8")
                    img_msg.header.stamp = stamp(t_ns)
                    img_msg.header.frame_id = "camera_rect_optical_frame"
                    write(f"/camera/rect/{side}/image_rect", img_msg, t_ns)
                    write(f"/camera/rect/{side}/camera_info", rect_info(t_ns, "camera_rect_optical_frame", cam, p), t_ns)
        counts[kind] += 1
    del writer
    print(f"wrote {bag}: {counts}")


if __name__ == "__main__":
    main()
