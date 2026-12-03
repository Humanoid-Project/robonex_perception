"""Shared Isaac setup for the SLAM sims: W137E walking on the ver2-3 edu model with a D435i-like stereo pair and IMU.

Import the module before the app starts only for its constants and `add_args`; `WalkSim` needs a running app.
"""

import math
import os
import pathlib
import subprocess
import sys

PROJECT = pathlib.Path(__file__).resolve().parents[3]
WALKING = PROJECT / "robonex-walking"
W137_CHECKPOINT = WALKING / "logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_03-23-06_W137s43_v2_3_edu_strafe_s43/model_999.pt"
ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac"
SCENES = {
    "grid": None,
    "warehouse": f"{ASSET_ROOT}/Environments/Simple_Warehouse/full_warehouse.usd",
    "warehouse_simple": f"{ASSET_ROOT}/Environments/Simple_Warehouse/warehouse.usd",
    "office": f"{ASSET_ROOT}/Environments/Office/office.usd",
}

BASELINE_M = 0.050
# D435i on the ver2-3 edu head (user, Fusion 360, 2026-10-16): front-glass centre at base_link (57.425, 0, 367.30) mm
# (Fusion y -> robot x, Fusion z -> robot z). realsense2_description _d435.urdf.xacro: the depth origin (left imager,
# infra1) is 4.3 mm behind the glass and 17.5 mm left of the module centre; infra2 is 50 mm right of it.
D435I_INFRA1_BASE = (0.057425 - 0.0043, 0.0175, 0.36730)
CAMERA_CENTER_BASE = (D435I_INFRA1_BASE[0], D435I_INFRA1_BASE[1] - BASELINE_M / 2.0, D435I_INFRA1_BASE[2])
# _d435i_imu_modules.urdf.xacro: accel/gyro frame in camera_link (= infra1)
IMU_IN_CAMERA_LINK = (-0.01174, -0.00552, 0.0051)
CHASE_WIDTH, CHASE_HEIGHT = 960, 540
WIDTH, HEIGHT = 848, 480
FX = FY = 426.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
# D435i IR stream modes; the focal length scales with the width so the field of view stays the same
RESOLUTIONS = {"848x480": (848, 480), "1280x720": (1280, 720)}
COMMAND_LIMITS = ((-0.2, 0.5), (-0.2, 0.2), (-0.2, 0.2))


def set_resolution(name):
    global WIDTH, HEIGHT, FX, FY, CX, CY
    WIDTH, HEIGHT = RESOLUTIONS[name]
    FX = FY = round(426.0 * WIDTH / 848, 3)
    CX, CY = WIDTH / 2.0, HEIGHT / 2.0


def add_args(parser):
    parser.add_argument("--task", type=str, default="RoboNex-Walking-V2-Edu-v0")
    parser.add_argument("--checkpoint", type=str, default=str(W137_CHECKPOINT))
    parser.add_argument("--scene", choices=sorted(SCENES), default="warehouse")
    parser.add_argument("--spawn", type=float, nargs=3, default=(0.0, 0.0, 180.0), metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--warmup_steps", type=int, default=50, help="Policy steps at zero command before the run")
    parser.add_argument("--no_slew_limit", action="store_true", help="Do not apply the deploy slew limiter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", choices=sorted(RESOLUTIONS), default="848x480", help="Stereo camera resolution")


def git_head(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def clamp_schedule(schedule, limits=COMMAND_LIMITS):
    clamped, changed = [], []
    for start, values in schedule:
        new = tuple(max(lo, min(hi, v)) for v, (lo, hi) in zip(values, limits))
        if new != tuple(values):
            changed.append((start, tuple(values), new))
        clamped.append((start, new))
    return clamped, changed


def yaw_quat(deg):
    half = math.radians(deg) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def tum_row(t_ns, pos, quat_wxyz):
    return (t_ns, *pos, quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0])


def write_tum(path, rows):
    with open(path, "w") as handle:
        for t_ns, *vals in rows:
            handle.write(f"{t_ns / 1e9:.9f} " + " ".join(f"{v:.9f}" for v in vals) + "\n")


class WalkSim:
    """One-env walking sim with forced velocity commands, cameras and a physics-rate camera IMU log."""

    def __init__(self, args, depth=True, chase=False):
        import gymnasium as gym
        import torch
        from rsl_rl.runners import OnPolicyRunner

        import robonex_walking.tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry

        sys.path.insert(0, str(WALKING / "scripts/rsl_rl"))
        from deploy_effects import effective_action_config, install_slew_limiter

        self.args = args
        self.torch = torch
        set_resolution(args.resolution)
        env_cfg = self._env_cfg(depth, chase)
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env = gym.make(args.task, cfg=env_cfg)
        self.env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(self.env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(os.path.abspath(args.checkpoint))
        self.policy = runner.get_inference_policy(device=self.env.unwrapped.device)
        unwrapped = self.env.unwrapped
        self.unwrapped = unwrapped

        action_term = unwrapped.action_manager.get_term("joint_pos")
        if not args.no_slew_limit and not effective_action_config(action_term)["slew_enabled"]:
            install_slew_limiter(unwrapped)
        self.action_effective = effective_action_config(action_term, not args.no_slew_limit)
        print(f"[sim] action: {self.action_effective}")

        term = unwrapped.command_manager.get_term("base_velocity")
        self.command = torch.zeros(1, 3, device=unwrapped.device)
        term._resample_command = lambda env_ids: None
        term._update_command = lambda: term.vel_command_b.copy_(self.command)

        scene = unwrapped.scene
        self.robot = scene["robot"]
        self.cam_left, self.cam_right, self.cam_imu = scene["cam_left"], scene["cam_right"], scene["cam_imu"]
        self.cam_chase = scene["cam_chase"] if chase else None
        self.chase_heading = None
        self.physics_dt = float(unwrapped.physics_dt)
        self.step_dt = float(unwrapped.step_dt)
        self.physics_steps = 0
        self.origin_steps = None
        self.imu_rows = []
        original_update = scene.update

        def update_and_sample(dt):
            original_update(dt)
            self.physics_steps += 1
            # read every step: the IMU's acceleration is a velocity difference since its last read, so the first read
            # after a gap is a spike (2026-10-11 nav03: 45.8 deg tilt seeded the IMU filter and the odometry)
            data = self.cam_imu.data
            if self.origin_steps is not None:
                self.imu_rows.append((self.now_ns(), *data.ang_vel_b[0].tolist(), *data.lin_acc_b[0].tolist()))

        scene.update = update_and_sample
        self.obs = self.env.get_observations()

    def _env_cfg(self, depth, chase):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sensors import CameraCfg, ImuCfg
        from isaaclab_tasks.utils import parse_env_cfg

        from deploy_effects import apply_training_env_cfg, disable_randomization
        from robonex_walking.tasks.manager_based.robonex_walking.robot_contract_v2 import robot_usd

        args = self.args
        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
        print(f"[sim] training config: {apply_training_env_cfg(env_cfg, args.checkpoint)}")
        env_cfg.scene.num_envs = 1
        print(f"[sim] randomization off; kept events: {disable_randomization(env_cfg)}")

        robot = env_cfg.scene.robot
        robot.spawn.usd_path = str(robot_usd("edu"))
        robot.init_state.pos = (args.spawn[0], args.spawn[1], robot.init_state.pos[2])
        robot.init_state.rot = yaw_quat(args.spawn[2])

        scene_usd = SCENES[args.scene]
        if scene_usd is not None:
            env_cfg.scene.ground.spawn.visible = False
            env_cfg.scene.environment = AssetBaseCfg(
                prim_path="/World/environment",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=scene_usd,
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                ),
            )

        center = CAMERA_CENTER_BASE

        def camera_cfg(name, y_offset, data_types):
            return CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/base_link/{name}",
                update_period=0.0,
                height=HEIGHT,
                width=WIDTH,
                data_types=data_types,
                update_latest_camera_pose=True,
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=[FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0],
                    width=WIDTH, height=HEIGHT, clipping_range=(0.05, 30.0),
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=(center[0], center[1] + y_offset, center[2]), rot=(1.0, 0.0, 0.0, 0.0), convention="world",
                ),
            )

        left_types = ["rgb", "distance_to_image_plane"] if depth else ["rgb"]
        env_cfg.scene.cam_left = camera_cfg("cam_left", BASELINE_M / 2.0, left_types)
        env_cfg.scene.cam_right = camera_cfg("cam_right", -BASELINE_M / 2.0, ["rgb"])
        env_cfg.scene.cam_imu = ImuCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/base_link",
            offset=ImuCfg.OffsetCfg(pos=self.imu_position(), rot=(1.0, 0.0, 0.0, 0.0)),
            update_period=0.0,
        )

        if chase:
            env_cfg.scene.cam_chase = CameraCfg(
                prim_path="{ENV_REGEX_NS}/chase_cam",
                update_period=0.0,
                height=CHASE_HEIGHT,
                width=CHASE_WIDTH,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 60.0)),
            )

        env_cfg.seed = args.seed
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.episode_length_s = 1.0e6
        return env_cfg

    def imu_position(self):
        return tuple(i + o for i, o in zip(D435I_INFRA1_BASE, IMU_IN_CAMERA_LINK))

    def command_limits(self):
        cfg = self.unwrapped.command_manager.get_term("base_velocity").cfg
        ranges = getattr(cfg, "limit_ranges", None) or cfg.ranges
        return tuple(tuple(float(v) for v in getattr(ranges, axis)) for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))

    def set_command(self, vx, vy, wz):
        self.command[:] = self.torch.tensor((vx, vy, wz), device=self.unwrapped.device)

    def step(self):
        """One policy step; returns True when the episode terminated (fall)."""
        with self.torch.inference_mode():
            self.obs, _, dones, _ = self.env.step(self.policy(self.obs))
        return bool(dones.any())

    def warm_up(self):
        self.set_command(0.0, 0.0, 0.0)
        for _ in range(self.args.warmup_steps):
            if self.step():
                raise RuntimeError("the robot fell during warm-up")

    def start_clock(self):
        """t = 1.0 s from here on; IMU samples are logged from now."""
        self.origin_steps = self.physics_steps

    def now_ns(self):
        return round((self.physics_steps - self.origin_steps) * self.physics_dt * 1e9) + round(1e9)

    def poses(self):
        """TUM rows (without time) of the left camera, right camera and base."""
        def pose(pos, quat):
            return tum_row(0, pos[0].tolist(), quat[0].tolist())[1:]

        return (pose(self.cam_left.data.pos_w, self.cam_left.data.quat_w_world),
                pose(self.cam_right.data.pos_w, self.cam_right.data.quat_w_world),
                pose(self.robot.data.root_pos_w, self.robot.data.root_quat_w))

    def images(self):
        """Left RGB, right RGB (H, W, 3 uint8) and left depth in m (H, W float32) or None."""
        out = self.cam_left.data.output
        left = out["rgb"][0, ..., :3].cpu().numpy()
        right = self.cam_right.data.output["rgb"][0, ..., :3].cpu().numpy()
        depth = out["distance_to_image_plane"][0, ..., 0].cpu().numpy() if "distance_to_image_plane" in out else None
        return left, right, depth

    def update_chase(self, distance=2.6, height=1.4, smoothing=0.05):
        """Move the third-person camera behind the robot; the heading is low-passed so gait sway does not shake it."""
        torch = self.torch
        pos = self.robot.data.root_pos_w[0]
        q = self.robot.data.root_quat_w[0].tolist()
        heading = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        if self.chase_heading is None:
            self.chase_heading = heading
        self.chase_heading += smoothing * math.atan2(math.sin(heading - self.chase_heading),
                                                     math.cos(heading - self.chase_heading))
        forward = torch.tensor((math.cos(self.chase_heading), math.sin(self.chase_heading), 0.0), device=pos.device)
        eye = pos - distance * forward
        eye[2] = height
        target = pos + 0.8 * forward
        target[2] = 0.6
        self.cam_chase.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))

    def chase_image(self):
        return self.cam_chase.data.output["rgb"][0, ..., :3].cpu().numpy()

    def take_imu(self):
        rows, self.imu_rows = self.imu_rows, []
        return rows

    def camera_meta(self):
        return {
            "width": WIDTH, "height": HEIGHT, "fx": FX, "fy": FY, "cx": CX, "cy": CY,
            "baseline_m": BASELINE_M,
            "parent": "base_link",
            "center_in_parent": list(CAMERA_CENTER_BASE),
            "left_in_center": [0.0, BASELINE_M / 2.0, 0.0],
            "right_in_center": [0.0, -BASELINE_M / 2.0, 0.0],
            "frame_convention": "camera_link = cam_left (infra1) body frame: x forward, y left, z up; "
                                "optical frames follow the ROS convention",
            "infra_source": "grayscale of the rendered RGB (no emitter pattern, no rolling shutter, no blur)",
            "note": "Isaac places cam_right off its configured offset; use groundtruth_cam_right_tum.txt",
        }

    def run_meta(self):
        from robonex_walking.tasks.manager_based.robonex_walking.robot_contract_v2 import robot_usd

        args = self.args
        return {
            "task": args.task,
            "robot": args.robot,
            "model": str(robot_usd("edu")),
            "checkpoint": str(pathlib.Path(args.checkpoint).resolve()),
            "policy_label": "W137E" if pathlib.Path(args.checkpoint).resolve() == W137_CHECKPOINT else None,
            "scene": args.scene,
            "scene_usd": SCENES[args.scene],
            "spawn": list(args.spawn),
            "seed": args.seed,
            "policy_hz": 1.0 / self.step_dt,
            "imu_hz": 1.0 / self.physics_dt,
            "camera": self.camera_meta(),
            "imu_in_camera_link": list(IMU_IN_CAMERA_LINK),
            "imu_note": "ideal IMU (gravity included, no noise or bias); body axes = camera_link",
            "time_origin": "t = 1.0 s at the start of recording",
            "action": self.action_effective,
            "commits": {"robonex-walking": git_head(WALKING), "robonex-description": git_head(PROJECT / "robonex-description"),
                        "robonex_perception": git_head(PROJECT / "robonex_perception")},
        }
