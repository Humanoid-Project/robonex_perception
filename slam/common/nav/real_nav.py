"""Goal navigation on the real robot (laptop, system Python with ROS Humble sourced).

Reads the robot pose map->base_link from TF (RTAB-Map in localization mode), runs GoToGoal through NavGate's stop
gates, limits and slew limit, and sends the velocity command to real/policy_nav.py over UDP (real/nav_udp.py) at 20 Hz.
Any gate other than "run" sends mode "stop" (zero). Logs every tick to <out>/nav_log.csv.

    python3 common/nav/real_nav.py --out data/runs/real/<name> --goals "4,0;4,-2;0,0" [--host <orin ip>]
Goals are x, y in metres in the map frame of the RTAB-Map database being localized in.
"""

import argparse
import csv
import json
import math
import os
import pathlib
import signal
import sys
import time

import rclpy
import rclpy.time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rtabmap_msgs.msg import Info, OdomInfo
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "real"))
sys.path.insert(0, str(REPO / "common/nav"))
from goto_goal import NAV_ACCEL, NAV_MAX, GoToGoal, NavGate  # noqa: E402
from loc_state import LocalizationState  # noqa: E402
from nav_udp import NavSender  # noqa: E402

DIST_SINCE_LOC = "Loop/Distance_since_last_loc/m"
COLUMNS = ["t_wall", "t_ros", "pose_stamp", "pose_age", "x", "y", "yaw_deg", "goal_index", "goal_dist", "ctrl_state",
           "vx", "vy", "wz", "mode", "gate", "odom_lost", "localized", "jumps", "turning", "loc_cov", "loc_age",
           "match_age", "odom_cov", "dist_since_loc_m", "mo_x", "mo_y", "mo_yaw_deg"]


def triple(text):
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected vx,vy,wz")
    return values


def fence_arg(text):
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 4 or values[0] >= values[1] or values[2] >= values[3]:
        raise argparse.ArgumentTypeError("expected xmin,xmax,ymin,ymax")
    return values


def yaw_of_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RealNav(Node):
    def __init__(self, args, gate, sender, writer):
        super().__init__("real_nav")
        self.args = args
        self.gate = gate
        self.sender = sender
        self.writer = writer
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.loc = LocalizationState(args.require_localization, args.odom_timeout)
        self.seen = {"odom_info": 0, "odom": 0, "info": 0, "info_matches": 0, "localization_pose": 0,
                     "localization_pose_good": 0}
        self.logged_events = 0
        self.cleared_goal = False
        self.create_subscription(OdomInfo, args.odom_info_topic, self._on_odom_info, 10)
        self.create_subscription(Odometry, args.odom_topic, self._on_odom, 10)
        self.create_subscription(Info, args.info_topic, self._on_info, 10)
        self.create_subscription(PoseWithCovarianceStamped, args.localization_topic, self._on_localization, 10)
        if args.goal_topic:
            self.create_subscription(PoseStamped, args.goal_topic, self._on_goal, 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/office_nav/active_goal", 1)
        self.status_pub = self.create_publisher(String, "/office_nav/status", 1)
        self.ticks = 0
        self.send_errors = 0
        self.gate_counts = {}
        self.reached = 0
        self.max_cmd = [0.0, 0.0, 0.0]
        self.row = None
        self.create_timer(1.0 / args.rate, self._tick)

    def _on_odom_info(self, msg):
        self.seen["odom_info"] += 1
        self.loc.on_odom_info(time.monotonic(), msg.lost)

    def _on_odom(self, msg):
        self.seen["odom"] += 1
        self.loc.on_odom(time.monotonic(), msg.pose.covariance[0])

    def _on_info(self, msg):
        self.seen["info"] += 1
        matched = max(msg.loop_closure_id, msg.proximity_detection_id, msg.landmark_id) > 0
        self.seen["info_matches"] += int(matched)
        dist = None
        if DIST_SINCE_LOC in msg.stats_keys:
            dist = float(msg.stats_values[list(msg.stats_keys).index(DIST_SINCE_LOC)])
        self.loc.on_info(time.monotonic(), matched, dist)

    def _on_localization(self, msg):
        self.seen["localization_pose"] += 1
        cov = msg.pose.covariance[0]
        self.seen["localization_pose_good"] += int(cov < 9999.0)
        self.loc.on_localization(time.monotonic(), cov)

    def log_events(self):
        for _, value, why in self.loc.events[self.logged_events:]:
            if value:
                self.get_logger().info(f"localized in the map ({why})")
            else:
                self.get_logger().warn(f"localization revoked ({why}); stopping until relocalized")
        self.logged_events = len(self.loc.events)

    def _on_goal(self, msg):
        if msg.header.frame_id != self.args.map_frame:
            self.get_logger().warn(f"goal in frame '{msg.header.frame_id}' ignored; use {self.args.map_frame}")
            return
        controller = self.gate.controller
        if self.args.goal_replace:
            controller.replace_goal(msg.pose.position.x, msg.pose.position.y)
        else:
            controller.add_goal(msg.pose.position.x, msg.pose.position.y)
        self.get_logger().info(f"goal {len(controller.goals) - 1} {'set' if self.args.goal_replace else 'added'}: "
                               f"({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})")

    def pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.args.map_frame, self.args.base_frame, rclpy.time.Time())
        except Exception:
            return None, None
        stamp = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        t = tf.transform.translation
        return (stamp, t.x, t.y, yaw_of_quat(tf.transform.rotation)), age

    def map_to_odom(self):
        """The backend's correction (REP-105: map->odom jumps, odom is continuous); logged for the jump-gate design."""
        try:
            tf = self.tf_buffer.lookup_transform(self.args.map_frame, self.args.odom_frame, rclpy.time.Time())
        except Exception:
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_of_quat(tf.transform.rotation)

    def _tick(self):
        now = time.monotonic()
        pose, age = self.pose()
        odom_lost = self.loc.update(now)
        self.log_events()
        vx, vy, wz, mode, gate = self.gate.update(now, pose, age, odom_lost, self.loc.localized)
        self.send(vx, vy, wz, mode)
        self.record(pose, age, vx, vy, wz, mode, gate, odom_lost)

    def send(self, vx, vy, wz, mode):
        try:
            self.sender.send(vx, vy, wz, mode=mode)
        except OSError as exc:
            self.send_errors += 1
            if self.send_errors == 1 or self.send_errors % 100 == 0:
                self.get_logger().error(f"udp send to {self.args.host}:{self.args.port} failed "
                                        f"({self.send_errors} times): {exc}")

    def record(self, pose, age, vx, vy, wz, mode, gate, odom_lost):
        controller = self.gate.controller
        _, _, state, dist, index = controller.last
        while self.reached < controller.index:
            where = "" if pose is None else f" at ({pose[1]:.2f}, {pose[2]:.2f})"
            self.get_logger().info(f"goal {self.reached} reached{where}")
            self.reached += 1
        self.ticks += 1
        self.gate_counts[gate] = self.gate_counts.get(gate, 0) + 1
        self.max_cmd = [max(m, abs(v)) for m, v in zip(self.max_cmd, (vx, vy, wz))]
        self.row = {
            "t_wall": f"{time.time():.3f}", "t_ros": f"{self.get_clock().now().nanoseconds * 1e-9:.3f}",
            "pose_stamp": "" if pose is None else f"{pose[0]:.3f}", "pose_age": "" if age is None else f"{age:.3f}",
            "x": "" if pose is None else f"{pose[1]:.3f}", "y": "" if pose is None else f"{pose[2]:.3f}",
            "yaw_deg": "" if pose is None else f"{math.degrees(pose[3]):.1f}", "goal_index": controller.index,
            "goal_dist": "" if dist is None else f"{dist:.3f}", "ctrl_state": state,
            "vx": f"{vx:.3f}", "vy": f"{vy:.3f}", "wz": f"{wz:.3f}", "mode": mode, "gate": gate,
            "odom_lost": int(odom_lost), "localized": int(self.loc.localized), "jumps": self.gate.jumps,
        }
        loc, mono = self.loc, time.monotonic()
        mo = self.map_to_odom()
        self.row.update({
            "turning": int(controller.turning), "loc_cov": "" if loc.loc_cov is None else f"{loc.loc_cov:.6g}",
            "loc_age": "" if loc.loc_at is None else f"{mono - loc.loc_at:.2f}",
            "match_age": "" if loc.match_at is None else f"{mono - loc.match_at:.2f}",
            "odom_cov": "" if loc.odom_cov is None else f"{loc.odom_cov:.6g}",
            "dist_since_loc_m": "" if loc.dist_since_loc is None else f"{loc.dist_since_loc:.3f}",
            "mo_x": "" if mo is None else f"{mo[0]:.3f}", "mo_y": "" if mo is None else f"{mo[1]:.3f}",
            "mo_yaw_deg": "" if mo is None else f"{math.degrees(mo[2]):.2f}",
        })
        self.writer.writerow(self.row)
        if self.ticks % max(1, round(self.args.rate / self.args.status_hz)) == 0:
            self.status()
            self.publish_goal()

    def publish_goal(self):
        controller = self.gate.controller
        if controller.done:
            if not self.cleared_goal:
                msg = PoseStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                self.goal_pub.publish(msg)
                self.cleared_goal = True
            return
        self.cleared_goal = False
        gx, gy = controller.goals[controller.index]
        msg = PoseStamped()
        msg.header.frame_id = self.args.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = float(gx), float(gy)
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)

    def status(self):
        r = self.row
        goals = self.gate.controller.goals
        pose = "none" if not r["x"] else f"({r['x']}, {r['y']}, {r['yaw_deg']} deg) age {r['pose_age']} s"
        line = (f"[nav] {r['gate']:<11} goal {min(r['goal_index'] + 1, len(goals))}/{len(goals)} "
                f"d {r['goal_dist'] or '-'} m  pose {pose}  cmd ({r['vx']}, {r['vy']}, {r['wz']})  "
                f"jumps {r['jumps']}")
        print(line, flush=True)
        self.status_pub.publish(String(data=line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--goals", type=str, default="",
                    help='"x,y;x,y;..." in metres in the map frame; write --goals="-1,0;..." when it starts with -')
    ap.add_argument("--goal_replace", action="store_true",
                    help="A goal from --goal_topic replaces the goals not reached yet instead of queueing after them")
    ap.add_argument("--goal_topic", type=str, default="",
                    help="PoseStamped topic whose messages append a goal, e.g. /goal_pose (RViz); empty = off")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Address of real/policy_nav.py")
    ap.add_argument("--port", type=int, default=15800)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--status_hz", type=float, default=2.0)
    ap.add_argument("--map_frame", type=str, default="map")
    ap.add_argument("--base_frame", type=str, default="base_link")
    ap.add_argument("--odom_frame", type=str, default="odom")
    ap.add_argument("--odom_info_topic", type=str, default="/odom_info")
    ap.add_argument("--odom_topic", type=str, default="/odom")
    ap.add_argument("--info_topic", type=str, default="/info")
    ap.add_argument("--localization_topic", type=str, default="/localization_pose")
    ap.add_argument("--require_localization", action=argparse.BooleanOptionalAction, default=True,
                    help="Stop until RTAB-Map has relocalized in the map: a localization_pose with covariance < 9999 "
                         "or an info loop closure / proximity / landmark match (localization_pose also comes at about "
                         "1 Hz with covariance 9999 before that). Revoked again by a 9999 covariance after a good one "
                         "(odometry reset) or by lost odometry (common/nav/loc_state.py)")
    ap.add_argument("--odom_timeout", type=float, default=0.5,
                    help="Odometry counts as lost when /odom (or /odom_info) is older than this, s")
    ap.add_argument("--relative", action="store_true",
                    help="Goals are x forward, y left of the robot's pose at the first localized tick, not map "
                         "coordinates (the map's yaw is arbitrary with respect to the mapping start heading)")
    ap.add_argument("--max_pose_age", type=float, default=0.3)
    ap.add_argument("--max_jump", type=float, default=0.3, help="Pose jump between consecutive updates, m")
    ap.add_argument("--max_jump_deg", type=float, default=20.0)
    ap.add_argument("--jump_hold", type=float, default=2.0, help="Stop this long after a jump, s")
    ap.add_argument("--fence", type=fence_arg, default=None, help='--fence="xmin,xmax,ymin,ymax" in the map frame (with =, values may be negative); latches')
    ap.add_argument("--max_cmd", type=triple, default=NAV_MAX, help="vx,vy,wz magnitude limits")
    ap.add_argument("--accel", type=triple, default=NAV_ACCEL, help="vx,vy,wz slew limits per second")
    ap.add_argument("--stop_burst", type=int, default=10, help="Stop packets sent on exit")
    ap.add_argument("--v_max", type=float, default=0.25)
    ap.add_argument("--v_min", type=float, default=0.1)
    ap.add_argument("--w_max", type=float, default=0.2)
    ap.add_argument("--k_v", type=float, default=0.5)
    ap.add_argument("--k_w", type=float, default=1.0)
    ap.add_argument("--turn_in_place_deg", type=float, default=35.0)
    ap.add_argument("--turn_exit_deg", type=float, default=25.0,
                    help="Turning in place ends below this heading error (hysteresis with --turn_in_place_deg)")
    ap.add_argument("--tolerance_m", type=float, default=0.25)
    args = ap.parse_args()
    goals = [tuple(float(v) for v in part.split(",")) for part in args.goals.split(";") if part.strip()]
    if not goals and not args.goal_topic:
        ap.error("give --goals or --goal_topic")
    if any(len(g) != 2 for g in goals):
        ap.error("goals are x,y pairs")
    if args.relative and args.goal_topic:
        ap.error("--relative and --goal_topic do not mix: topic goals are in the map frame and would be rotated as "
                 "robot-relative goals")
    controller = GoToGoal(goals, args.v_max, args.v_min, args.w_max, args.k_v, args.k_w,
                          math.radians(args.turn_in_place_deg), args.tolerance_m, math.radians(args.turn_exit_deg))
    try:
        gate = NavGate(controller, args.max_cmd, args.accel, args.max_pose_age, args.max_jump,
                       math.radians(args.max_jump_deg), args.jump_hold, args.fence, args.require_localization,
                       args.relative)
    except ValueError as exc:
        ap.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    sender = NavSender(args.host, args.port)
    csv_file = open(args.out / "nav_log.csv", "w", newline="", buffering=1)
    writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
    writer.writeheader()

    stop = []
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGHUP, lambda *_: stop.append(1))
    parent = os.getppid()
    node = RealNav(args, gate, sender, writer)
    print(f"[nav] {len(goals)} goals {goals} -> udp {args.host}:{args.port}; limits {gate.bounds}; "
          f"log {args.out / 'nav_log.csv'}", flush=True)
    wall_start = time.time()
    try:
        while not stop:
            rclpy.spin_once(node, timeout_sec=0.05)
            if os.getppid() != parent:
                print("[nav] parent process gone; stopping", flush=True)
                stop.append(1)
    finally:
        gate.shutdown = True
        for _ in range(args.stop_burst):
            node.send(0.0, 0.0, 0.0, "stop")
            node.record(*node.pose(), 0.0, 0.0, 0.0, "stop", "shutdown", False)
            time.sleep(1.0 / args.rate)
        csv_file.close()
        summary = {"goals": [list(g) for g in controller.goals], "reached": controller.index,
                   "ticks": node.ticks, "gate_ticks": node.gate_counts, "jumps": gate.jumps, "stalls": gate.stalls,
                   "localization_revocations": node.loc.revocations,
                   "send_errors": node.send_errors, "fence_tripped": gate.fence_tripped, "max_cmd": node.max_cmd, "messages_seen": node.seen,
                   "wall_time_s": time.time() - wall_start, "host": args.host, "port": args.port,
                   "args": {k: v for k, v in vars(args).items() if k not in ("out",)}}
        (args.out / "nav_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[nav] stopped: sent {args.stop_burst} stop packets; reached {controller.index}/"
              f"{len(controller.goals)} goals; gates {node.gate_counts}", flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
