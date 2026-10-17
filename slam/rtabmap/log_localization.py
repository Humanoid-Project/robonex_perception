"""Write /localization_pose, /info matches and the map -> base frame TF of a replay to a CSV (ROS time of each message).
Rows are flushed as they are written; failed TF lookups are counted and printed on exit.

    python3 rtabmap/log_localization.py <out.csv> [base_frame]
"""

import csv
import math
import sys

import rclpy
import rclpy.time
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rtabmap_msgs.msg import Info
from tf2_ros import Buffer, TransformListener


class Logger(Node):
    def __init__(self, writer, base_frame):
        super().__init__("log_localization", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.writer = writer
        self.base_frame = base_frame
        self.tf_failures = 0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PoseWithCovarianceStamped, "/localization_pose", self._on_pose, 10)
        self.create_subscription(Info, "/info", self._on_info, 10)

    def _row(self, kind, stamp, x="", y="", yaw="", cov="", ref="", match=""):
        self.writer.writerow({"kind": kind, "t": f"{stamp:.3f}", "x": x, "y": y, "yaw_deg": yaw, "cov_xx": cov,
                              "ref_id": ref, "match_id": match})

    def _on_pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self._row("pose", msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, f"{p.x:.3f}", f"{p.y:.3f}",
                  f"{yaw:.1f}", f"{msg.pose.covariance[0]:.4g}")
        try:
            tf = self.tf_buffer.lookup_transform("map", self.base_frame, rclpy.time.Time())
            t, q = tf.transform.translation, tf.transform.rotation
            tf_yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
            self._row("tf", tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9, f"{t.x:.3f}", f"{t.y:.3f}",
                      f"{tf_yaw:.1f}")
        except Exception:
            self.tf_failures += 1

    def _on_info(self, msg):
        matched = max(msg.loop_closure_id, msg.proximity_detection_id, msg.landmark_id)
        self._row("info", msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, ref=msg.ref_id, match=matched)


def main():
    out = open(sys.argv[1], "w", newline="", buffering=1)
    writer = csv.DictWriter(out, fieldnames=["kind", "t", "x", "y", "yaw_deg", "cov_xx", "ref_id", "match_id"])
    writer.writeheader()
    rclpy.init()
    node = Logger(writer, sys.argv[2] if len(sys.argv) > 2 else "base_link")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print(f"map -> {node.base_frame} lookups failed {node.tf_failures} times", flush=True)
        out.close()


if __name__ == "__main__":
    main()
