"""Closed-loop SLAM navigation in Isaac Sim: the robot walks to goals using only the pose RTAB-Map estimates.

Each camera frame goes to sim/sim_bridge.py over TCP (lockstep); the bridge publishes it to RTAB-Map, waits for the
odometry of that frame and answers with the velocity command. Ground truth is only logged for scoring.

    ~/miniconda3/envs/isaacsim/bin/python sim/nav_walk.py --headless --out data/runs/sim/nav/<name> --port 47800
(sim/run_nav.sh starts RTAB-Map, the bridge and this script together.)
"""

import argparse
import json
import os
import pathlib
import socket
import sys
import time

from isaaclab.app import AppLauncher

import robot_sim
import wire

parser = argparse.ArgumentParser(description="Walk to goals with the RTAB-Map pose in the loop.")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--port", type=int, default=47800)
parser.add_argument("--image_every", type=int, default=2, help="Send a frame every N policy steps (50 Hz policy)")
parser.add_argument("--max_time_s", type=float, default=240.0)
parser.add_argument("--extrinsic_frames", type=int, default=20,
                    help="Standing frames used to measure the left/right camera extrinsic before walking")
parser.add_argument("--video", action="store_true",
                    help="Save a third-person follow camera and the head camera as JPEGs under <out>/video_frames")
robot_sim.add_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import numpy as np


def main():
    out = pathlib.Path(args_cli.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sim = robot_sim.WalkSim(args_cli, depth=False, chase=args_cli.video)
    video_dir = out / "video_frames"
    if args_cli.video:
        (video_dir / "chase").mkdir(parents=True, exist_ok=True)
        (video_dir / "head").mkdir(parents=True, exist_ok=True)
        sim.update_chase()
    sim.warm_up()

    left_rows, right_rows = [], []
    for _ in range(args_cli.extrinsic_frames):
        if sim.step():
            raise RuntimeError("the robot fell while standing")
        left_pose, right_pose, _ = sim.poses()
        left_rows.append((0.0, *left_pose))
        right_rows.append((0.0, *right_pose))

    sock = socket.create_connection(("127.0.0.1", args_cli.port), timeout=120.0)
    sock.settimeout(120.0)
    sim.start_clock()
    left_pose, _, base_pose = sim.poses()
    wire.send(sock, {"type": "hello", "camera": sim.camera_meta(), "imu_in_camera_link": sim.run_meta()["imu_in_camera_link"],
                     "t_ns": sim.now_ns(), "start_cam": list(left_pose), "start_base": list(base_pose)},
              {"left_poses": np.array(left_rows), "right_poses": np.array(right_rows)})
    header, _ = wire.recv(sock)
    print(f"[nav] bridge ready: {header}")

    gt_cam, gt_base, slam_rows, cmd_rows = [], [], [], []
    command = (0.0, 0.0, 0.0)
    status, fell_at, step = "timeout", None, 0
    wall_start = time.time()
    n_steps = round(args_cli.max_time_s / sim.step_dt)
    while step < n_steps:
        sim.set_command(*command)
        if sim.step():
            fell_at = sim.now_ns() / 1e9
            status = "fell"
            print(f"[nav] fall at t {fell_at:.2f} s")
            break
        step += 1
        t_ns = sim.now_ns()
        left_pose, _, base_pose = sim.poses()
        gt_cam.append((t_ns, *left_pose))
        gt_base.append((t_ns, *base_pose))
        if step % args_cli.image_every:
            continue
        rgb_l, rgb_r, _ = sim.images()
        if args_cli.video:
            cv2.imwrite(str(video_dir / "chase" / f"{t_ns}.jpg"), cv2.cvtColor(sim.chase_image(), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(video_dir / "head" / f"{t_ns}.jpg"), cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            sim.update_chase()
        imu = np.array(sim.take_imu(), dtype=np.float64).reshape(-1, 7)
        wire.send(sock, {"type": "frame", "t_ns": t_ns},
                  {"left": cv2.cvtColor(rgb_l, cv2.COLOR_RGB2GRAY), "right": cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY),
                   "imu": imu, "gt_cam": np.array(left_pose)})
        reply, _ = wire.recv(sock)
        command = (reply["vx"], 0.0, reply["wz"])
        cmd_rows.append((t_ns, *command))
        if reply.get("pose") is not None:
            slam_rows.append((t_ns, *reply["pose"]))
        if step % 50 == 0:
            print(f"[nav] t {t_ns / 1e9:6.2f} s cmd vx {command[0]:+.2f} wz {command[2]:+.2f} "
                  f"goal {reply.get('goal_index')} dist {reply.get('goal_dist')} state {reply.get('state')} "
                  f"base {base_pose[0]:+.2f} {base_pose[1]:+.2f}")
        if reply.get("state") in ("done", "lost"):
            status = reply["state"]
            break

    # stand still for 2 s so the final pose settles, still logged
    sim.set_command(0.0, 0.0, 0.0)
    for _ in range(round(2.0 / sim.step_dt)):
        if sim.step():
            break
        left_pose, _, base_pose = sim.poses()
        gt_cam.append((sim.now_ns(), *left_pose))
        gt_base.append((sim.now_ns(), *base_pose))
    try:
        wire.send(sock, {"type": "bye", "status": status})
    except OSError:
        pass
    sock.close()

    robot_sim.write_tum(out / "groundtruth_cam_tum.txt", gt_cam)
    robot_sim.write_tum(out / "groundtruth_base_tum.txt", gt_base)
    robot_sim.write_tum(out / "slam_cam_tum.txt", slam_rows)
    np.savetxt(out / "commands.csv", np.array(cmd_rows).reshape(-1, 4), delimiter=",", fmt=["%d"] + ["%.4f"] * 3,
               header="t_ns,vx,vy,wz", comments="")
    meta = sim.run_meta()
    meta.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "status": status,
        "fell_at_s": fell_at,
        "sim_time_s": gt_cam[-1][0] / 1e9 - 1.0 if gt_cam else 0.0,
        "image_hz": 1.0 / (sim.step_dt * args_cli.image_every),
        "wall_time_s": time.time() - wall_start,
    })
    (out / "isaac_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[nav] finished: {status}, {len(slam_rows)} SLAM poses, wall {meta['wall_time_s']:.0f} s")
    sim.env.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
