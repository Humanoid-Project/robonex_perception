"""Walk the RoboNex max model with a trained policy in Isaac Sim and record a stereo-inertial SLAM dataset.

Run from anywhere with the isaacsim conda env:
    ~/miniconda3/envs/isaacsim/bin/python sim/record_walk.py --out data/sim/<name>
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

PROJECT = pathlib.Path(__file__).resolve().parents[2]
WALKING = PROJECT / "robonex-walking"
W96E_CHECKPOINT = WALKING / "logs/rsl_rl/robonex_walking_v2_edu/2026-09-30_22-49-43_W96_v2_edu_friction/model_999.pt"
ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac"
SCENES = {
    "grid": None,
    "warehouse": f"{ASSET_ROOT}/Environments/Simple_Warehouse/full_warehouse.usd",
    "warehouse_simple": f"{ASSET_ROOT}/Environments/Simple_Warehouse/warehouse.usd",
    "office": f"{ASSET_ROOT}/Environments/Office/office.usd",
}
DEFAULT_SCENARIO = "0:0,0,0;3:0.2,0,0;13:0.15,0,0.25;23:0.2,0,0;33:0.1,0,-0.25;43:0,0,0"

# D435i on the ver2 max head (neck_pitch_joint at 0). The camera box in head_link.stl spans
# x 0.0239..0.0489, y -0.0658..0.0242, z 0.1248..0.1498 (head_link frame), so its front-face centre is
# (0.0489, -0.0208, 0.1373). The imagers are placed symmetrically about that centre with the D435 50 mm
# baseline; the real module's left imager is not exactly at the centre + 25 mm.
CAMERA_CENTER_HEAD = (0.0489, -0.0208, 0.1373)
# neck_pitch_joint origin in base_link (ver2 robonex_max.urdf); the neck is a fixed joint at 0 in the max USD.
NECK_IN_BASE = (0.009861, 0.020159, 0.285242)
CAMERA_CENTER_BASE = tuple(round(c + n, 6) for c, n in zip(CAMERA_CENTER_HEAD, NECK_IN_BASE))
BASELINE_M = 0.050
WIDTH, HEIGHT = 848, 480
FX = FY = 426.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0

parser = argparse.ArgumentParser(description="Record a simulated walking stereo-inertial dataset for visual SLAM.")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--task", type=str, default="RoboNex-Walking-V2-Max-v0")
parser.add_argument("--checkpoint", type=str, default=str(W96E_CHECKPOINT))
parser.add_argument("--scene", choices=sorted(SCENES), default="warehouse")
parser.add_argument("--spawn", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW_DEG"))
parser.add_argument("--scenario", type=str, default=DEFAULT_SCENARIO, metavar="T:VX,VY,WZ;...",
                    help="Velocity command schedule in seconds; the recording ends at the last segment start + --tail_s")
parser.add_argument("--tail_s", type=float, default=3.0)
parser.add_argument("--warmup_steps", type=int, default=50, help="Policy steps at the first command before recording")
parser.add_argument("--image_every", type=int, default=1, help="Save images every N policy steps (policy rate 50 Hz)")
parser.add_argument("--no_slew_limit", action="store_true", help="Do not apply the deploy slew limiter")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--camera_parent", choices=("base_link", "head_link"), default="base_link",
                    help="Prim the cameras and the camera IMU hang from; head_link distorts the stereo pair (2026-10-10)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
import robonex_walking.tasks  # noqa: F401
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

sys.path.insert(0, str(WALKING / "scripts/rsl_rl"))
from deploy_effects import (  # noqa: E402
    apply_training_env_cfg,
    disable_randomization,
    effective_action_config,
    install_slew_limiter,
)
from robonex_walking.tasks.manager_based.robonex_walking.robot_contract_v2 import robot_usd  # noqa: E402


def parse_scenario(text):
    schedule = []
    for part in text.split(";"):
        start, values = part.split(":")
        schedule.append((float(start), tuple(float(v) for v in values.split(","))))
    schedule.sort()
    if schedule[0][0] != 0.0 or any(len(v) != 3 for _, v in schedule):
        raise ValueError("--scenario must start at 0 and give vx,vy,wz for every segment")
    return schedule


def yaw_quat(deg):
    half = math.radians(deg) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def camera_center():
    return CAMERA_CENTER_BASE if args_cli.camera_parent == "base_link" else CAMERA_CENTER_HEAD


def camera_cfg(name, y_offset, data_types):
    intrinsics = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
    center = camera_center()
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{args_cli.camera_parent}/{name}",
        update_period=0.0,
        height=HEIGHT,
        width=WIDTH,
        data_types=data_types,
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=intrinsics, width=WIDTH, height=HEIGHT, clipping_range=(0.05, 30.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(center[0], center[1] + y_offset, center[2]),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
    )


def git_head(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_env_cfg():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    print(f"[slam] training config: {apply_training_env_cfg(env_cfg, args_cli.checkpoint)}")
    env_cfg.scene.num_envs = 1
    print(f"[slam] randomization off; kept events: {disable_randomization(env_cfg)}")

    robot = env_cfg.scene.robot
    robot.spawn.usd_path = str(robot_usd("max"))
    robot.init_state.pos = (args_cli.spawn[0], args_cli.spawn[1], robot.init_state.pos[2])
    robot.init_state.rot = yaw_quat(args_cli.spawn[2])

    scene_usd = SCENES[args_cli.scene]
    if scene_usd is not None:
        env_cfg.scene.ground.spawn.visible = False
        env_cfg.scene.environment = AssetBaseCfg(
            prim_path="/World/environment",
            spawn=sim_utils.UsdFileCfg(
                usd_path=scene_usd,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            ),
        )

    env_cfg.scene.cam_left = camera_cfg("cam_left", BASELINE_M / 2.0, ["rgb", "distance_to_image_plane"])
    env_cfg.scene.cam_right = camera_cfg("cam_right", -BASELINE_M / 2.0, ["rgb"])
    env_cfg.scene.cam_imu = ImuCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{args_cli.camera_parent}",
        offset=ImuCfg.OffsetCfg(pos=camera_center(), rot=(1.0, 0.0, 0.0, 0.0)),
        update_period=0.0,
    )

    env_cfg.seed = args_cli.seed
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.episode_length_s = 1.0e6
    return env_cfg


def main():
    out = pathlib.Path(args_cli.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    for sub in ("infra1", "infra2", "depth", "color"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    schedule = parse_scenario(args_cli.scenario)
    env_cfg = build_env_cfg()
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.abspath(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    unwrapped = env.unwrapped

    action_term = unwrapped.action_manager.get_term("joint_pos")
    if not args_cli.no_slew_limit and not effective_action_config(action_term)["slew_enabled"]:
        install_slew_limiter(unwrapped)
    action_effective = effective_action_config(action_term, not args_cli.no_slew_limit)
    print(f"[slam] action: {action_effective}")

    term = unwrapped.command_manager.get_term("base_velocity")
    forced = torch.zeros(1, 3, device=unwrapped.device)
    forced[:] = torch.tensor(schedule[0][1], device=unwrapped.device)
    term._resample_command = lambda env_ids: None
    term._update_command = lambda: term.vel_command_b.copy_(forced)

    scene = unwrapped.scene
    robot = scene["robot"]
    cam_left, cam_right, cam_imu = scene["cam_left"], scene["cam_right"], scene["cam_imu"]
    physics_dt = float(unwrapped.physics_dt)
    step_dt = float(unwrapped.step_dt)
    clock = {"physics_steps": 0, "recording": False}
    imu_rows = []

    original_update = scene.update

    def update_and_sample(dt):
        original_update(dt)
        clock["physics_steps"] += 1
        if clock["recording"]:
            data = cam_imu.data
            t_ns = round(clock["physics_steps"] * physics_dt * 1e9)
            imu_rows.append((t_ns, *data.ang_vel_b[0].tolist(), *data.lin_acc_b[0].tolist()))

    scene.update = update_and_sample

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.warmup_steps):
            obs, _, dones, _ = env.step(policy(obs))
            if dones.any():
                raise RuntimeError("the robot fell during warm-up")

    end_s = schedule[-1][0] + args_cli.tail_s
    n_steps = round(end_s / step_dt)
    start_steps = clock["physics_steps"]
    clock["recording"] = True
    frame_rows, gt_cam, gt_cam_right, gt_base, cmd_rows = [], [], [], [], []
    fell_at = None
    wall_start = time.time()
    with torch.inference_mode():
        for step in range(n_steps):
            t_rel = step * step_dt
            command = [v for start, v in schedule if start <= t_rel][-1]
            forced[:] = torch.tensor(command, device=unwrapped.device)
            obs, _, dones, _ = env.step(policy(obs))
            if dones.any():
                fell_at = (step + 1) * step_dt
                print(f"[slam] episode terminated (fall) at {fell_at:.2f} s; recording stops")
                break
            t_ns = round((clock["physics_steps"] - start_steps) * physics_dt * 1e9) + round(1e9)
            pos = cam_left.data.pos_w[0].tolist()
            quat = cam_left.data.quat_w_world[0].tolist()
            gt_cam.append((t_ns, *pos, quat[1], quat[2], quat[3], quat[0]))
            rpos = cam_right.data.pos_w[0].tolist()
            rquat = cam_right.data.quat_w_world[0].tolist()
            gt_cam_right.append((t_ns, *rpos, rquat[1], rquat[2], rquat[3], rquat[0]))
            bpos = robot.data.root_pos_w[0].tolist()
            bquat = robot.data.root_quat_w[0].tolist()
            gt_base.append((t_ns, *bpos, bquat[1], bquat[2], bquat[3], bquat[0]))
            cmd_rows.append((t_ns, *command))
            if step % args_cli.image_every == 0:
                rgb_l = cam_left.data.output["rgb"][0, ..., :3].cpu().numpy()
                rgb_r = cam_right.data.output["rgb"][0, ..., :3].cpu().numpy()
                depth = cam_left.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
                depth_mm = np.nan_to_num(depth * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
                depth_mm = np.clip(depth_mm, 0, 65535).astype(np.uint16)
                name = f"{t_ns}.png"
                cv2.imwrite(str(out / "infra1" / name), cv2.cvtColor(rgb_l, cv2.COLOR_RGB2GRAY))
                cv2.imwrite(str(out / "infra2" / name), cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY))
                cv2.imwrite(str(out / "color" / name), cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(out / "depth" / name), depth_mm)
                frame_rows.append(t_ns)
            if step % 50 == 0:
                print(f"[slam] t {t_rel:5.1f}/{end_s:.1f} s cmd {command} base {bpos[0]:+.2f} {bpos[1]:+.2f} "
                      f"{bpos[2]:.3f} frames {len(frame_rows)}")
    # IMU rows were stamped from the physics clock; shift them to the same 1 s origin as the frames.
    imu_rows = [(t - round(start_steps * physics_dt * 1e9) + round(1e9), *rest) for t, *rest in imu_rows]

    def write_tum(path, rows):
        with open(path, "w") as handle:
            for t_ns, *vals in rows:
                handle.write(f"{t_ns / 1e9:.9f} " + " ".join(f"{v:.9f}" for v in vals) + "\n")

    write_tum(out / "groundtruth_cam_tum.txt", gt_cam)
    write_tum(out / "groundtruth_cam_right_tum.txt", gt_cam_right)
    write_tum(out / "groundtruth_base_tum.txt", gt_base)
    np.savetxt(out / "imu.csv", np.array(imu_rows), delimiter=",", fmt=["%d"] + ["%.9f"] * 6,
               header="t_ns,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z", comments="")
    np.savetxt(out / "commands.csv", np.array(cmd_rows), delimiter=",", fmt=["%d"] + ["%.4f"] * 3,
               header="t_ns,vx,vy,wz", comments="")
    np.savetxt(out / "frames.csv", np.array(frame_rows, dtype=np.int64), fmt="%d", header="t_ns", comments="")
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "task": args_cli.task,
        "model": str(robot_usd("max")),
        "checkpoint": str(pathlib.Path(args_cli.checkpoint).resolve()),
        "policy_label": "W96E" if pathlib.Path(args_cli.checkpoint).resolve() == W96E_CHECKPOINT else None,
        "upper_joints": "arms and neck are fixed joints at 0 in the ver2 max closed-loop USD (not articulation DOFs)",
        "scene": args_cli.scene,
        "scene_usd": SCENES[args_cli.scene],
        "spawn": list(args_cli.spawn),
        "scenario": args_cli.scenario,
        "seed": args_cli.seed,
        "fell_at_s": fell_at,
        "recorded_s": len(gt_cam) * step_dt,
        "frames": len(frame_rows),
        "imu_samples": len(imu_rows),
        "policy_hz": 1.0 / step_dt,
        "image_hz": 1.0 / (step_dt * args_cli.image_every),
        "imu_hz": 1.0 / physics_dt,
        "camera": {
            "width": WIDTH, "height": HEIGHT, "fx": FX, "fy": FY, "cx": CX, "cy": CY,
            "baseline_m": BASELINE_M,
            "parent": args_cli.camera_parent,
            "center_in_parent": list(camera_center()),
            "left_in_center": [0.0, BASELINE_M / 2.0, 0.0],
            "right_in_center": [0.0, -BASELINE_M / 2.0, 0.0],
            "frame_convention": "camera_link = cam_left (infra1) body frame: x forward, y left, z up; optical frames follow the ROS convention",
            "infra_source": "grayscale of the rendered RGB (no emitter pattern, no rolling shutter, no blur)",
        },
        "imu_in_camera_link": [0.0, -BASELINE_M / 2.0, 0.0],
        "imu_note": "ideal IMU at the camera centre (gravity included, no noise or bias); body axes = camera_link",
        "groundtruth": "groundtruth_cam_tum.txt = camera_link (cam_left) pose in world, TUM order; groundtruth_base_tum.txt = base_link",
        "time_origin": "t = 1.0 s at the start of recording",
        "action": action_effective,
        "commits": {"robonex-walking": git_head(WALKING), "robonex-description": git_head(PROJECT / "robonex-description")},
        "wall_time_s": time.time() - wall_start,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[slam] wrote {out}: {len(frame_rows)} frames, {len(imu_rows)} IMU samples, fell_at {fell_at}")
    env.close()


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
