"""Walk the RoboNex max model with a trained policy in Isaac Sim and record a stereo-inertial SLAM dataset.

Run from anywhere with the isaacsim conda env:
    ~/miniconda3/envs/isaacsim/bin/python sim/record_walk.py --headless --out data/datasets/sim/<name>
"""

import argparse
import json
import os
import pathlib
import sys
import time

from isaaclab.app import AppLauncher

import robot_sim

DEFAULT_SCENARIO = "0:0,0,0;3:0.2,0,0;13:0.15,0,0.2;23:0.2,0,0;33:0.1,0,-0.2;43:0,0,0"

parser = argparse.ArgumentParser(description="Record a simulated walking stereo-inertial dataset for visual SLAM.")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--scenario", type=str, default=DEFAULT_SCENARIO, metavar="T:VX,VY,WZ;...",
                    help="Velocity command schedule in seconds; the recording ends at the last segment start + --tail_s. "
                         "Commands outside the task's trained command range are clamped to it")
parser.add_argument("--tail_s", type=float, default=3.0)
parser.add_argument("--image_every", type=int, default=1, help="Save images every N policy steps (policy rate 50 Hz)")
robot_sim.add_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import numpy as np


def parse_scenario(text):
    schedule = []
    for part in text.split(";"):
        start, values = part.split(":")
        schedule.append((float(start), tuple(float(v) for v in values.split(","))))
    schedule.sort()
    if schedule[0][0] != 0.0 or any(len(v) != 3 for _, v in schedule):
        raise ValueError("--scenario must start at 0 and give vx,vy,wz for every segment")
    return schedule


def main():
    out = pathlib.Path(args_cli.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    for sub in ("infra1", "infra2", "depth", "color"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    schedule = parse_scenario(args_cli.scenario)
    sim = robot_sim.WalkSim(args_cli, depth=True)
    limits = sim.command_limits()
    schedule, clamped = robot_sim.clamp_schedule(schedule, limits)
    for start, old, new in clamped:
        print(f"[slam] scenario segment at {start:g} s: {old} is outside the trained range {limits}; using {new}")
    sim.warm_up()

    end_s = schedule[-1][0] + args_cli.tail_s
    n_steps = round(end_s / sim.step_dt)
    sim.start_clock()
    frame_rows, gt_cam, gt_cam_right, gt_base, cmd_rows, imu_rows = [], [], [], [], [], []
    fell_at = None
    wall_start = time.time()
    for step in range(n_steps):
        t_rel = step * sim.step_dt
        command = [v for start, v in schedule if start <= t_rel][-1]
        sim.set_command(*command)
        if sim.step():
            fell_at = (step + 1) * sim.step_dt
            print(f"[slam] episode terminated (fall) at {fell_at:.2f} s; recording stops")
            break
        t_ns = sim.now_ns()
        imu_rows += sim.take_imu()
        left_pose, right_pose, base_pose = sim.poses()
        gt_cam.append((t_ns, *left_pose))
        gt_cam_right.append((t_ns, *right_pose))
        gt_base.append((t_ns, *base_pose))
        cmd_rows.append((t_ns, *command))
        if step % args_cli.image_every == 0:
            rgb_l, rgb_r, depth = sim.images()
            depth_mm = np.nan_to_num(depth * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
            depth_mm = np.clip(depth_mm, 0, 65535).astype(np.uint16)
            name = f"{t_ns}.png"
            cv2.imwrite(str(out / "infra1" / name), cv2.cvtColor(rgb_l, cv2.COLOR_RGB2GRAY))
            cv2.imwrite(str(out / "infra2" / name), cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY))
            cv2.imwrite(str(out / "color" / name), cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / "depth" / name), depth_mm)
            frame_rows.append(t_ns)
        if step % 50 == 0:
            print(f"[slam] t {t_rel:5.1f}/{end_s:.1f} s cmd {command} base {base_pose[0]:+.2f} {base_pose[1]:+.2f} "
                  f"{base_pose[2]:.3f} frames {len(frame_rows)}")

    robot_sim.write_tum(out / "groundtruth_cam_tum.txt", gt_cam)
    robot_sim.write_tum(out / "groundtruth_cam_right_tum.txt", gt_cam_right)
    robot_sim.write_tum(out / "groundtruth_base_tum.txt", gt_base)
    np.savetxt(out / "imu.csv", np.array(imu_rows), delimiter=",", fmt=["%d"] + ["%.9f"] * 6,
               header="t_ns,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z", comments="")
    np.savetxt(out / "commands.csv", np.array(cmd_rows), delimiter=",", fmt=["%d"] + ["%.4f"] * 3,
               header="t_ns,vx,vy,wz", comments="")
    np.savetxt(out / "frames.csv", np.array(frame_rows, dtype=np.int64), fmt="%d", header="t_ns", comments="")
    meta = sim.run_meta()
    meta.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "scenario": args_cli.scenario,
        "command_limits": [list(v) for v in limits],
        "scenario_clamped": [{"t_s": start, "requested": list(old), "used": list(new)} for start, old, new in clamped],
        "fell_at_s": fell_at,
        "recorded_s": len(gt_cam) * sim.step_dt,
        "frames": len(frame_rows),
        "imu_samples": len(imu_rows),
        "image_hz": 1.0 / (sim.step_dt * args_cli.image_every),
        "groundtruth": "groundtruth_cam_tum.txt = camera_link (cam_left) pose in world, TUM order; "
                       "groundtruth_cam_right_tum.txt = cam_right; groundtruth_base_tum.txt = base_link",
        "wall_time_s": time.time() - wall_start,
    })
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[slam] wrote {out}: {len(frame_rows)} frames, {len(imu_rows)} IMU samples, fell_at {fell_at}")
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
