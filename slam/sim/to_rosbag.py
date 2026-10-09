"""Convert a record_walk.py dataset into a ROS 2 bag with realsense2_camera topic names.

Run with the system Python after `source /opt/ros/humble/setup.bash`:
    python3 sim/to_rosbag.py data/sim/<name> [--bag data/sim/<name>/bag]
"""

import argparse
import json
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
    for name, kind in TOPICS.items():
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
        counts[kind] += 1
    del writer
    print(f"wrote {bag}: {counts}")


if __name__ == "__main__":
    main()
