"""Top view of the office map for a running run_office_nav.sh session: walls and furniture, free floor (faint grey),
the path walked while mapping (black), the robot's localized pose (blue dot and heading line), the active goal (red
star; cleared when real_nav publishes an active goal with an empty frame_id) and real_nav's status line.
A left click on the map sets the goal (/goal_pose, map frame); clicks are ignored while zoom or pan is selected, and
in go mode, where real_nav takes its goals from the command line only.

    python3 common/nav/office_goal_gui.py <map_dir> [--pose_height 1.17]
"""

import argparse
import math
import os
import pathlib
import time
import signal
import sys

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import rclpy.time  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_ros import Buffer, TransformListener  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from office_plan import HANDHELD_POSE_HEIGHT, ROBOT_POSE_HEIGHT, plan_points  # noqa: E402


class Gui(Node):
    def __init__(self):
        super().__init__("office_goal_gui")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 1)
        self.create_subscription(PoseStamped, "/office_nav/active_goal", self._on_goal, 1)
        self.create_subscription(String, "/office_nav/status", self._on_status, 1)
        self.goal = None
        self.status = None
        self.status_at = None

    def _on_goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y) if msg.header.frame_id else None

    def _on_status(self, msg):
        self.status = msg.data
        self.status_at = time.monotonic()

    def pose(self):
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def send_goal(self, x, y):
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map_dir", type=pathlib.Path)
    ap.add_argument("--pose_height", type=float, default=HANDHELD_POSE_HEIGHT,
                    help=f"height of the map's pose frame above the floor (handheld {HANDHELD_POSE_HEIGHT} m, "
                         f"robot map, base_link {ROBOT_POSE_HEIGHT} m)")
    args = ap.parse_args()
    map_dir = args.map_dir
    xy, rgb, free = plan_points(map_dir, args.pose_height)
    colors = np.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], 1) / 255.0
    path = np.loadtxt(map_dir / "slam_poses.txt")[:, 1:3]

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, lambda *_: plt.close("all"))
    signal.signal(signal.SIGTERM, lambda *_: plt.close("all"))
    node = Gui()
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.canvas.manager.set_window_title("Office nav: click to set the goal (clicks are ignored in go mode)")
    ax.scatter(free[:, 0], free[:, 1], s=1, c="0.88", marker="s", linewidths=0)
    ax.scatter(xy[:, 0], xy[:, 1], s=1, c=colors, marker="s", linewidths=0, alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], color="k", lw=1.5, label="mapping path (walked)")
    (robot_dot,) = ax.plot([], [], "o", color="tab:blue", mec="white", mew=2, ms=16, zorder=7,
                           label="robot (localized pose, heading)")
    (robot_heading,) = ax.plot([], [], "-", color="tab:blue", lw=4, zorder=7)
    robot_text = ax.text(0, 0, "", color="tab:blue", fontsize=10, fontweight="bold", zorder=8)
    trail_x, trail_y = [], []
    (trail,) = ax.plot([], [], color="tab:blue", lw=1, alpha=0.6)
    (goal_mark,) = ax.plot([], [], "r*", ms=22, mec="white", label="active goal", zorder=6)
    title = ax.set_title("", fontsize=9, family="monospace")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.4)
    ax.set_xlabel("x [m] (map frame)")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left")
    fig.tight_layout()

    def on_click(event):
        if event.inaxes is not ax or event.button != 1 or fig.canvas.manager.toolbar.mode:
            return
        node.send_goal(event.xdata, event.ydata)
        print(f"[gui] goal ({event.xdata:.2f}, {event.ydata:.2f})", flush=True)

    def tick():
        if not rclpy.ok():
            return
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.0)
        pose = node.pose()
        if pose is not None:
            x, y, yaw = pose
            robot_dot.set_data([x], [y])
            robot_heading.set_data([x, x + 1.0 * math.cos(yaw)], [y, y + 1.0 * math.sin(yaw)])
            robot_text.set_position((x + 0.3, y + 0.3))
            robot_text.set_text(f"robot ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°)")
            if not trail_x or math.hypot(x - trail_x[-1], y - trail_y[-1]) > 0.05:
                trail_x.append(x)
                trail_y.append(y)
                trail.set_data(trail_x, trail_y)
        goal_mark.set_data([node.goal[0]] if node.goal else [], [node.goal[1]] if node.goal else [])
        if node.status_at is None or time.monotonic() - node.status_at > 3.0:
            title.set_text(f"no status from run_office_nav.sh on ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')}"
                           " (start it with rtabmap/run_office_nav.sh; same domain?)")
        else:
            title.set_text(node.status[6:] if node.status.startswith("[nav] ") else node.status)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    timer = fig.canvas.new_timer(interval=200)
    timer.add_callback(tick)
    timer.start()
    try:
        plt.show()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
