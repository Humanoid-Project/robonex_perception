"""ROS 2 side of the closed-loop SLAM navigation sim (system Python with ROS Humble sourced).

Serves one sim/nav_walk.py client over TCP. Per frame: publish /clock, the camera IMU, the rectified stereo pair and
the ground-truth pose; wait until RTAB-Map's odometry has processed that frame; compose map->odom (TF) with the
odometry pose; run a go-to-goal controller on that SLAM pose; reply with (vx, wz).

    python3 sim/sim_bridge.py --out data/runs/sim/nav/<name> --goals "4,0;4,-2;0,0" [--port 47800]
Goals are x forward, y left in metres from the start pose, in the SLAM map frame.
"""

import argparse
import json
import math
import pathlib
import socket
import sys
import time

import cv2
import numpy as np
import rclpy
import rclpy.time
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "sim"))
sys.path.insert(0, str(REPO / "common/nav"))
import wire  # noqa: E402
from goto_goal import NAV_ACCEL, NAV_MAX, GoToGoal, NavGate  # noqa: E402
from to_rosbag import (  # noqa: E402
    IDENTITY,
    OPTICAL_IN_BODY,
    quat_to_rot,
    rect_info,
    rectification_from_poses,
    rot_to_quat,
    stamp,
    transform,
)


def yaw_of(rot):
    return math.atan2(rot[1, 0], rot[0, 0])


class Bridge(Node):
    def __init__(self, args):
        super().__init__("sim_bridge")
        self.args = args
        self.cv = CvBridge()
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_imu = self.create_publisher(Imu, "/camera/imu", 500)
        self.pub_img = {s: self.create_publisher(Image, f"/camera/rect/{s}/image_rect", 10) for s in ("left", "right")}
        self.pub_info = {s: self.create_publisher(CameraInfo, f"/camera/rect/{s}/camera_info", 10) for s in ("left", "right")}
        self.pub_gt = self.create_publisher(PoseStamped, "/groundtruth/pose", 10)
        self.static = StaticTransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.odom = {}
        self.create_subscription(Odometry, "/odom", self._on_odom, 50)

    def _on_odom(self, msg):
        t_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self.odom[t_ns] = msg
        for old in [k for k in self.odom if k < t_ns - 5_000_000_000]:
            del self.odom[old]

    def setup(self, hello, arrays):
        cam = hello["camera"]
        self.cam = cam
        self.rect = rectification_from_poses(arrays["left_poses"], arrays["right_poses"], cam)
        self.get_logger().info(f"stereo: baseline {self.rect['baseline_m'] * 1000:.1f} mm, "
                               f"rotation {self.rect['rotation_deg']:.3f} deg")
        t0 = hello["t_ns"]
        self.static.sendTransform([
            transform(t0, "camera_link", "camera_infra1_frame", (0.0, 0.0, 0.0), IDENTITY),
            transform(t0, "camera_infra1_frame", "camera_infra1_optical_frame", (0.0, 0.0, 0.0), OPTICAL_IN_BODY),
            transform(t0, "camera_infra1_optical_frame", "camera_rect_optical_frame", (0.0, 0.0, 0.0),
                      rot_to_quat(self.rect["r1"].T)),
            transform(t0, "camera_link", "camera_imu_frame", tuple(hello["imu_in_camera_link"]), IDENTITY),
        ])
        self.publish_clock(t0)

    def publish_clock(self, t_ns):
        msg = Clock()
        msg.clock = stamp(t_ns)
        self.pub_clock.publish(msg)

    def publish_imu(self, rows):
        for row in rows:
            msg = Imu()
            msg.header.stamp = stamp(int(row[0]))
            msg.header.frame_id = "camera_imu_frame"
            msg.orientation_covariance[0] = -1.0
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = (float(v) for v in row[1:4])
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = (float(v) for v in row[4:7])
            self.pub_imu.publish(msg)
            # imu_filter_madgwick's subscription queue is small; a burst of a frame's 8-16 samples overflowed it
            # (2026-10-10: 18205 sent, 15688 filtered), so pace them
            time.sleep(self.args.imu_pace_s)

    def publish_frame(self, t_ns, arrays):
        self.publish_imu(arrays["imu"])
        self.publish_clock(t_ns)
        for side, image, (mx, my), p in (("left", arrays["left"], self.rect["maps"][0], self.rect["p1"]),
                                         ("right", arrays["right"], self.rect["maps"][1], self.rect["p2"])):
            msg = self.cv.cv2_to_imgmsg(cv2.remap(image, mx, my, cv2.INTER_LINEAR), encoding="mono8")
            msg.header.stamp = stamp(t_ns)
            msg.header.frame_id = "camera_rect_optical_frame"
            self.pub_img[side].publish(msg)
            self.pub_info[side].publish(rect_info(t_ns, "camera_rect_optical_frame", self.cam, p))
        gt = arrays["gt_cam"]
        msg = PoseStamped()
        msg.header.stamp = stamp(t_ns)
        msg.header.frame_id = "world"
        p, o = msg.pose.position, msg.pose.orientation
        p.x, p.y, p.z, o.x, o.y, o.z, o.w = (float(v) for v in gt)
        self.pub_gt.publish(msg)

    def wait_odom(self, t_ns, timeout_s):
        deadline = time.time() + timeout_s
        while t_ns not in self.odom and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.005)
        return self.odom.get(t_ns)

    def map_pose(self, odom):
        """camera_link pose in map: map->odom from TF (identity until RTAB-Map publishes it) times the odometry."""
        p, o = odom.pose.pose.position, odom.pose.pose.orientation
        t_odom = np.eye(4)
        t_odom[:3, :3] = quat_to_rot(o.x, o.y, o.z, o.w)
        t_odom[:3, 3] = (p.x, p.y, p.z)
        t_map = np.eye(4)
        try:
            tf = self.tf_buffer.lookup_transform("map", "odom", rclpy.time.Time())
            q, tr = tf.transform.rotation, tf.transform.translation
            t_map[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
            t_map[:3, 3] = (tr.x, tr.y, tr.z)
        except Exception:
            pass
        return t_map @ t_odom


def tum_from_matrix(m):
    return (*m[:3, 3].tolist(), *rot_to_quat(m[:3, :3]))


class BridgeNav:
    def __init__(self, args, goals):
        self.controller = GoToGoal(list(goals), args.v_max, args.v_min, args.w_max, args.k_v, args.k_w,
                                   math.radians(args.turn_in_place_deg), args.tolerance_m)
        self.gate = NavGate(self.controller, nav_max=args.nav_max, accel=args.nav_accel,
                            max_pose_age=args.max_pose_age, max_jump_m=args.max_jump_m,
                            max_jump_rad=math.radians(args.max_jump_deg), jump_hold_s=args.jump_hold_s,
                            require_localization=False, relative=True)
        self.estimate = None
        self.gate_ticks = {}
        self.max_cmd = [0.0, 0.0, 0.0]

    def step(self, t_s, pose, odom_lost):
        if pose is not None:
            self.estimate = (t_s, *pose)
        age = None if self.estimate is None else t_s - self.estimate[0]
        vx, vy, wz, mode, gate = self.gate.update(t_s, self.estimate, age, odom_lost, True)
        self.gate_ticks[gate] = self.gate_ticks.get(gate, 0) + 1
        self.max_cmd = [max(m, abs(v)) for m, v in zip(self.max_cmd, (vx, vy, wz))]
        state = self.controller.last[2] if mode == "run" else gate
        return vx, wz, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--goals", type=str, required=True, help='"x,y;x,y;..." in metres, x forward, y left of the start')
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--v_max", type=float, default=0.25)
    ap.add_argument("--v_min", type=float, default=0.1)
    ap.add_argument("--w_max", type=float, default=0.2)
    ap.add_argument("--k_v", type=float, default=0.5)
    ap.add_argument("--k_w", type=float, default=1.0)
    ap.add_argument("--turn_in_place_deg", type=float, default=35.0)
    ap.add_argument("--tolerance_m", type=float, default=0.25)
    ap.add_argument("--nav_max", type=float, nargs=3, default=NAV_MAX, metavar=("VX", "VY", "WZ"),
                    help="NavGate command magnitude limits (real_nav.py --max_cmd)")
    ap.add_argument("--nav_accel", type=float, nargs=3, default=NAV_ACCEL, metavar=("VX", "VY", "WZ"),
                    help="NavGate slew limits per second (real_nav.py --accel)")
    ap.add_argument("--max_pose_age", type=float, default=0.3)
    ap.add_argument("--max_jump_m", type=float, default=0.3, help="Pose jump between consecutive updates, m")
    ap.add_argument("--max_jump_deg", type=float, default=20.0)
    ap.add_argument("--jump_hold_s", type=float, default=2.0, help="Stop this long after a jump, s")
    ap.add_argument("--odom_timeout_s", type=float, default=10.0)
    ap.add_argument("--max_lost_frames", type=int, default=25)
    ap.add_argument("--imu_pace_s", type=float, default=0.001, help="Pause after each published IMU sample")
    ap.add_argument("--imu_preroll_s", type=float, default=4.0,
                    help="Publish only IMU (no images) this long first, so the IMU filter converges before odometry starts")
    ap.add_argument("--settle_s", type=float, default=3.0,
                    help="Stand still this long after the pre-roll so odometry settles")
    args = ap.parse_args()
    args.nav_max, args.nav_accel = list(args.nav_max), list(args.nav_accel)
    goals = [tuple(float(v) for v in part.split(",")) for part in args.goals.split(";")]
    try:
        nav = BridgeNav(args, goals)
    except ValueError as exc:
        ap.error(str(exc))
    controller = nav.controller
    args.out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Bridge(args)
    server = socket.create_server(("127.0.0.1", args.port))
    server.settimeout(900.0)
    print(f"[bridge] waiting for nav_walk on port {args.port}", flush=True)
    conn, _ = server.accept()
    conn.settimeout(600.0)
    hello, arrays = wire.recv(conn)
    node.setup(hello, arrays)
    wire.send(conn, {"type": "ready", "goals": goals})

    start_cam = np.array(hello["start_cam"])
    gt_origin = None
    goals_world = None

    log = {"frames": 0, "odom_timeouts": 0, "lost_frames": 0, "goal_events": []}
    lost_run = 0
    last_goal_index = 0
    wall_start = time.time()
    while True:
        header, arrays = wire.recv(conn)
        if header["type"] == "bye":
            log["isaac_status"] = header.get("status")
            break
        t_ns = header["t_ns"]
        if t_ns < hello["t_ns"] + args.imu_preroll_s * 1e9:
            node.publish_imu(arrays["imu"])
            node.publish_clock(t_ns)
            wire.send(conn, {"vx": 0.0, "wz": 0.0, "state": "preroll", "pose": None})
            continue
        node.publish_frame(t_ns, arrays)
        odom = node.wait_odom(t_ns, args.odom_timeout_s)
        log["frames"] += 1
        gt = arrays["gt_cam"]
        reply = {"vx": 0.0, "wz": 0.0, "state": "wait", "pose": None}
        settling = t_ns < hello["t_ns"] + (args.imu_preroll_s + args.settle_s) * 1e9
        xy_yaw = None
        if odom is None:
            log["odom_timeouts"] += 1
            lost_run += 1
        elif odom.pose.covariance[0] >= 9999.0:
            log["lost_frames"] += 1
            lost_run += 1
            reply["state"] = "odom_lost"
        else:
            lost_run = 0
            pose = node.map_pose(odom)
            xy_yaw = (pose[0, 3], pose[1, 3], yaw_of(pose[:3, :3]))
            reply["pose"] = tum_from_matrix(pose)
            if settling:
                reply["state"] = "settle"
        if not settling:
            vx, wz, state = nav.step(t_ns / 1e9, xy_yaw, odom is not None and xy_yaw is None)
            _, _, _, dist, index = controller.last
            reply.update({"vx": vx, "wz": wz, "state": state, "goal_index": index,
                          "goal_dist": None if dist is None else round(dist, 3)})
            if controller.origin is not None and gt_origin is None:
                gt_origin = (float(gt[0]), float(gt[1]), yaw_of(quat_to_rot(*gt[3:7])))
                c, s = math.cos(gt_origin[2]), math.sin(gt_origin[2])
                goals_world = [(gt_origin[0] + c * gx - s * gy, gt_origin[1] + s * gx + c * gy) for gx, gy in goals]
            x, y = nav.estimate[1:3] if nav.estimate is not None else (None, None)
            while goals_world is not None and last_goal_index < controller.index:
                gw = goals_world[last_goal_index]
                event = {"goal": last_goal_index, "t_s": t_ns / 1e9, "slam_xy": [x, y],
                         "gt_error_m": float(math.hypot(gt[0] - gw[0], gt[1] - gw[1]))}
                log["goal_events"].append(event)
                print(f"[bridge] goal {last_goal_index} reached by SLAM at t {event['t_s']:.1f} s; "
                      f"true distance to the goal {event['gt_error_m']:.3f} m", flush=True)
                last_goal_index += 1
        if lost_run >= args.max_lost_frames:
            reply["state"] = "lost"
        wire.send(conn, reply)

    log.update({"goals": goals, "goals_world_xy": None if goals_world is None else [list(g) for g in goals_world],
                "start_cam": start_cam.tolist(), "gt_origin": gt_origin,
                "reached": last_goal_index, "slam_origin": controller.origin,
                "goals_slam_xy": [list(g) for g in controller.goals], "wall_time_s": time.time() - wall_start,
                "gate_ticks": nav.gate_ticks, "jumps": nav.gate.jumps, "max_cmd": nav.max_cmd,
                "controller": {k: getattr(args, k) for k in ("v_max", "v_min", "w_max", "k_v", "k_w",
                                                               "turn_in_place_deg", "tolerance_m", "imu_preroll_s",
                                                               "settle_s", "nav_max", "nav_accel", "max_pose_age",
                                                               "max_jump_m", "max_jump_deg", "jump_hold_s")},
                "stereo": {"baseline_m": node.rect["baseline_m"], "rotation_deg": node.rect["rotation_deg"]}})
    (args.out / "nav_meta.json").write_text(json.dumps(log, indent=2))
    print(f"[bridge] done: {json.dumps({k: log[k] for k in ('reached', 'frames', 'odom_timeouts', 'lost_frames')})}",
          flush=True)
    conn.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
