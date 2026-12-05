"""Closed-loop MuJoCo check of goal navigation with a deploy policy export, CPU only.

The policy runs on robonex_rl_lab/deploy's sim2sim/isaac2mujoco.py building blocks (manifest reader, ONNX adapter, action
pipeline, PD bridge, deploy slew limiter) with any schema-5 export given by --policy; the leg joints get the measured friction
(RS02 0.14 / RS03 0.47 N*m; arm motors keep the model's own), ankle stick-slip 1.0 / 0.5 N*m, slew limiter on and a
joint-observation delay --obs_delay; --com_x_mm shifts the base COM (Ver.2 Edu measured -7 mm). Its velocity command comes from
common/nav/goto_goal.py (GoToGoal inside NavGate, at 20 Hz) on the MuJoCo base pose, optionally degraded like SLAM, sent with
real/nav_udp.py NavSender over localhost into real/policy_nav.py NavKeyboardCommand (built on isaac2real's own
KeyboardCommand; its clock is the sim time, its keyboard a pipe), which arms on an 'n' key and clamps, slews and
watchdogs the command exactly as on the robot.

    <robonex_rl_lab>/deploy/.venv/bin/python sim/mujoco_nav.py --policy <export>/policy.onnx \
        --out data/runs/sim/mujoco_nav/<run> --goals "4,0;4,-2;0,0"
    python3 sim/mujoco_nav.py --plot data/runs/sim/mujoco_nav/<run>      (system python with matplotlib)
Goals are x forward, y left in metres, in the MuJoCo world frame (the robot starts at the origin facing +x).
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
ROOT = REPO.parent.parent
DEPLOY = ROOT / "robonex_rl_lab" / "deploy"
STICK_K = 300.0
STICK_C = 0.5
FALL_Z = 0.6
FIELDS = ["t", "x", "y", "z", "yaw_deg", "roll_deg", "pitch_deg", "vx_b", "vy_b", "wz", "est_x", "est_y",
          "est_yaw_deg", "est_age", "goal_index", "ctrl_state", "gate", "mode", "sent", "nav_vx", "nav_vy", "nav_wz",
          "rx", "armed", "cmd_vx", "cmd_vy", "cmd_wz"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def parse_goals(text):
    return [tuple(float(v) for v in part.split(",")) for part in text.split(";") if part.strip()]


def parse_floats(text, count, name):
    if text is None:
        return None
    values = [float(v) for v in text.split(",")]
    if len(values) != count:
        raise SystemExit(f"{name} needs {count} comma-separated numbers")
    return values


def load_policy(policy):
    from mujoco_bridge import description_relative
    from robot_defs.contract import load_contract, mujoco_bundle_sha256
    from robot_defs.paths import DESCRIPTION_REPO_NAMES, git_commit, resolve_repo

    manifest = policy.with_name("policy_manifest.json")
    try:
        contract = load_contract(manifest)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"{manifest}: {error}")
    if contract.verify_policy(manifest).resolve() != policy:
        raise SystemExit(f"{manifest} selects another policy file")
    description_root = resolve_repo(DESCRIPTION_REPO_NAMES, "ROBONEX_DESCRIPTION_ROOT", None)
    description_path = description_relative(description_root, contract.description_model)
    if mujoco_bundle_sha256(description_root, description_path) != contract.description_sha256:
        raise SystemExit("robonex-description model bundle differs from the manifest")
    sdk_notes = list(contract.sdk_notes())
    for line in sdk_notes:
        print(line, flush=True)
    info = {"policy": str(policy), "policy_sha256": sha256(policy), "manifest_sha256": sha256(manifest),
            "robot_model": contract.robot_model, "action_size": contract.action_size,
            "observation_size": contract.observation_size, "sdk_notes": sdk_notes,
            "description_model": contract.description_model, "description_commit_manifest": contract.description_commit,
            "description_commit": git_commit(description_root)}
    return contract, description_root / description_path, info


class SlamPose:
    def __init__(self, rate_hz, delay_s, noise_m, noise_deg, seed, jump):
        self.period = None if rate_hz <= 0.0 else 1.0 / rate_hz
        self.delay_s = delay_s
        self.noise_m = noise_m
        self.noise_rad = math.radians(noise_deg)
        self.random = random.Random(seed)
        self.jump = jump
        self.history = []
        self.next_t = 0.0
        self.current = None

    def update(self, t, x, y, yaw):
        self.history.append((t, x, y, yaw))
        while len(self.history) > 2 and self.history[1][0] <= t - self.delay_s - 1.0e-9:
            self.history.pop(0)
        if self.period is not None and t + 1.0e-9 < self.next_t:
            return self.current
        if self.period is not None:
            self.next_t += self.period * max(1, math.floor((t + 1.0e-9 - self.next_t) / self.period) + 1)
        stamp, sx, sy, syaw = self.history[0]
        if self.noise_m > 0.0 or self.noise_rad > 0.0:
            sx += self.random.gauss(0.0, self.noise_m)
            sy += self.random.gauss(0.0, self.noise_m)
            syaw += self.random.gauss(0.0, self.noise_rad)
        if self.jump is not None and t >= self.jump[0]:
            sx, sy, syaw = sx + self.jump[1], sy + self.jump[2], syaw + math.radians(self.jump[3])
        self.current = (stamp, sx, sy, wrap(syaw))
        return self.current


def robot_side(args, clock):
    policy_nav = load_module("policy_nav", REPO / "real/policy_nav.py")
    module = policy_nav.load_isaac2real(args.deploy)
    _, nav, _ = policy_nav.parse_nav(["--nav-bind", "127.0.0.1", "--nav-port", str(args.port), "--nav-peer",
                                      "127.0.0.1", "--nav-timeout", str(args.nav_timeout), "--nav-max",
                                      ",".join(str(v) for v in args.robot_max), "--nav-accel",
                                      ",".join(str(v) for v in args.robot_accel)])
    cls = policy_nav.command_source(module, nav)
    keyboard = cls(module.COMMAND_LIMITS)
    read_fd, write_fd = os.pipe()
    keyboard.fd = read_fd
    keyboard.active = True
    keyboard.clock = clock
    info = {"class": f"{cls.__module__}.{cls.__qualname__}", "base": f"{cls.__mro__[1].__module__}.{cls.__mro__[1].__qualname__}",
            "policy_nav_sha256": sha256(policy_nav.__file__), "isaac2real_sha256": sha256(module.__file__),
            "command_limits": [list(v) for v in module.COMMAND_LIMITS], "nav_max": list(keyboard.nav_max),
            "nav_accel": list(keyboard.nav_accel), "timeout_s": keyboard.receiver.timeout_s,
            "hold_seconds": keyboard.hold_seconds}
    return keyboard, write_fd, info


def make_plant(itm, model, adapter, args):
    args.friction_applied = itm.apply_joint_friction(model, adapter, dict(zip(itm.JOINT_FRICTION_MODELS, args.friction)))
    if args.com_x_mm:
        total = float(model.body_subtreemass[1])
        base = float(model.body_mass[adapter.base_body_id])
        model.body_ipos[adapter.base_body_id, 0] += args.com_x_mm / 1000.0 * total / base
    stick = {}
    if args.stick is not None:
        for index, name in enumerate(adapter.joint_names):
            if args.stick_joints in name:
                stick[index] = [args.stick[0], args.stick[1], True, 0.0]
                model.dof_frictionloss[adapter.dof_addresses[index]] = 0.0
    original = itm.PolicyAdapter.observation
    buffer = []

    def observation(data):
        q = data.qpos[adapter.qpos_addresses].copy()
        v = data.qvel[adapter.dof_addresses].copy()
        buffer.append((q, v))
        while len(buffer) > args.obs_delay + 1:
            buffer.pop(0)
        data.qpos[adapter.qpos_addresses], data.qvel[adapter.dof_addresses] = buffer[0]
        try:
            return original(adapter, data)
        finally:
            data.qpos[adapter.qpos_addresses] = q
            data.qvel[adapter.dof_addresses] = v

    adapter.observation = observation
    return stick


def stick_forces(data, adapter, stick):
    for index, state in stick.items():
        q = data.qpos[adapter.qpos_addresses[index]]
        v = data.qvel[adapter.dof_addresses[index]]
        fs, fd, stuck, anchor = state
        if stuck:
            tau = -STICK_K * (q - anchor) - STICK_C * v
            if abs(tau) > fs:
                state[2] = False
                tau = -fd * math.tanh(v / 0.02) if abs(v) > 1.0e-6 else math.copysign(fd, tau)
        else:
            tau = -fd * math.tanh(v / 0.02)
            if abs(v) < 0.005:
                state[2] = True
                state[3] = q
        data.qfrc_applied[adapter.dof_addresses[index]] = tau


def run(args):
    import mujoco
    import numpy as np

    import onnxruntime as ort

    itm = load_module("isaac2mujoco", args.deploy / "sim2sim/isaac2mujoco.py")
    from safety import AxisLimiter

    session = ort.InferenceSession

    def single_thread(path, providers=None, **kwargs):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return session(path, sess_options=options, providers=providers)

    ort.InferenceSession = single_thread
    sys.path.insert(0, str(REPO / "common/nav"))
    sys.path.insert(0, str(REPO / "real"))
    import goto_goal

    clock_now = [0.0]
    keyboard, key_fd, robot_info = robot_side(args, lambda: clock_now[0])
    import nav_udp

    contract, model_path, policy_info = load_policy(args.policy)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    adapter = itm.PolicyAdapter(model, args.policy, contract)
    stick = make_plant(itm, model, adapter, args)
    itm.reset_simulation(model, data, adapter)
    for index, state in stick.items():
        state[3] = float(data.qpos[adapter.qpos_addresses[index]])
    limiters = None if args.no_slew else [AxisLimiter(float(p)) for p in adapter.default_positions]
    period = 1.0 / contract.policy_hz
    schedule = itm.parse_scenario(args.scenario) if args.scenario else None

    goals = parse_goals(args.goals)
    controller = goto_goal.GoToGoal(list(goals), args.v_max, args.v_min, args.w_max, args.k_v, args.k_w,
                                    math.radians(args.turn_in_place_deg), args.tolerance_m)
    gate = goto_goal.NavGate(controller, nav_max=args.nav_max, accel=args.nav_accel, max_pose_age=args.max_pose_age,
                             max_jump_m=args.max_jump_m, max_jump_rad=math.radians(args.max_jump_deg),
                             jump_hold_s=args.jump_hold_s)
    sender = nav_udp.NavSender("127.0.0.1", args.port)
    slam = SlamPose(args.pose_rate, args.pose_delay, args.pose_noise, args.pose_noise_deg, args.seed, args.jump)
    drop = args.drop

    rows = []
    goal_events = []
    gates = {}
    max_cmd = [0.0, 0.0, 0.0]
    max_sent = [0.0, 0.0, 0.0]
    watchdog = []
    last_link = None
    notes = []
    armed_key_sent = False
    rearm_key_sent = False
    nav_period = 1.0 / args.nav_hz
    next_nav = 0.0
    next_policy = 0.0
    last_nav = (None, None, None, None, None)
    done_t = None
    fall_t = None
    status = "duration"
    roll_max = pitch_max = 0.0
    path_length = 0.0
    previous_xy = None
    base = adapter.base_body_id
    root = adapter.root_qpos_address
    velocity = np.zeros(6)
    wall_start = time.perf_counter()
    while data.time < args.duration:
        if data.time + 1.0e-12 >= next_policy:
            mujoco.mj_forward(model, data)
            t = float(data.time)
            x, y, z = (float(v) for v in data.qpos[root:root + 3])
            roll, pitch, yaw = itm.quaternion_to_rpy(data.xquat[base])
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, base, velocity, 0)
            c, s = math.cos(yaw), math.sin(yaw)
            vx_b, vy_b = c * velocity[3] + s * velocity[4], -s * velocity[3] + c * velocity[4]
            if previous_xy is not None:
                path_length += math.hypot(x - previous_xy[0], y - previous_xy[1])
            previous_xy = (x, y)
            if t >= args.settle_s:
                roll_max, pitch_max = max(roll_max, abs(roll)), max(pitch_max, abs(pitch))
            estimate = slam.update(t, x, y, yaw)
            if t + 1.0e-9 >= next_nav:
                next_nav += nav_period
                pose_age = None if estimate is None else t - estimate[0]
                index_before = controller.index
                vx, vy, wz, mode, state = gate.update(t, estimate, pose_age, False, True)
                gates[state] = gates.get(state, 0) + 1
                for reached in range(index_before, controller.index):
                    gx, gy = goals[reached]
                    goal_events.append({"goal": reached, "xy": [gx, gy], "t_s": t,
                                        "true_miss_m": math.hypot(gx - x, gy - y),
                                        "est_miss_m": math.hypot(gx - estimate[1], gy - estimate[2])})
                if controller.done and done_t is None:
                    done_t = t
                sent = drop is None or not drop[0] <= t < drop[1]
                if sent:
                    sender.send(vx, vy, wz, mode=mode)
                    for axis, value in enumerate((vx, vy, wz)):
                        max_sent[axis] = max(max_sent[axis], abs(value))
                last_nav = (state, mode, vx, vy, wz)
            else:
                sent = False
            if t >= args.settle_s and not armed_key_sent:
                os.write(key_fd, b"n")
                armed_key_sent = True
            if drop is not None and t >= drop[1] + args.rearm_s and not rearm_key_sent:
                os.write(key_fd, b"n")
                rearm_key_sent = True
            clock_now[0] = t
            if schedule is not None:
                adapter.velocity_command[:] = itm.command_at(schedule, t)
            else:
                note = keyboard.poll(adapter.velocity_command)
                if note:
                    notes.append({"t_s": t, "note": note})
                link = keyboard.receiver.state
                if keyboard.armed and link != last_link:
                    watchdog.append({"t_s": t, "link": link})
                    last_link = link
            rx = int(keyboard.armed and keyboard.receiver.state == "run")
            for axis in range(3):
                max_cmd[axis] = max(max_cmd[axis], abs(float(adapter.velocity_command[axis])))
            row = [t, x, y, z, math.degrees(yaw), math.degrees(roll), math.degrees(pitch), vx_b, vy_b,
                   float(velocity[2])]
            row += [None, None, None, None] if estimate is None else [estimate[1], estimate[2],
                                                                      math.degrees(estimate[3]), t - estimate[0]]
            row += [controller.index, controller.last[2], last_nav[0], last_nav[1], int(sent), *last_nav[2:]]
            row += [rx, int(keyboard.armed), *(float(v) for v in adapter.velocity_command)]
            rows.append(row)
            requested = adapter.velocity_command.copy()
            try:
                _, _, targets = adapter.apply(data, 20.0)
            finally:
                adapter.velocity_command[:] = requested
            if limiters is not None:
                itm.slew_targets(limiters, targets, adapter.pipeline, period)
                adapter.bridge.targets[adapter.policy_slice] = targets
            next_policy += period
            if done_t is not None and t >= done_t + args.tail_s:
                status = "done"
                break
        adapter.bridge.apply(data)
        stick_forces(data, adapter, stick)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            status, fall_t = "nonfinite", float(data.time)
            break
        if data.qpos[root + 2] < FALL_Z:
            status, fall_t = "fall", float(data.time)
            break
    wall = time.perf_counter() - wall_start
    x, y = float(data.qpos[root]), float(data.qpos[root + 1])
    track = np.array([[r[0], r[1], r[2]] for r in rows])
    per_goal = []
    since = args.settle_s
    for index, (gx, gy) in enumerate(goals):
        event = next((e for e in goal_events if e["goal"] == index), None)
        window = track[track[:, 0] >= since]
        closest = np.hypot(window[:, 1] - gx, window[:, 2] - gy)
        per_goal.append({"goal": index, "xy": [gx, gy], "reached": event is not None,
                         "t_s": None if event is None else event["t_s"],
                         "true_miss_at_arrival_m": None if event is None else event["true_miss_m"],
                         "est_miss_at_arrival_m": None if event is None else event["est_miss_m"],
                         "closest_true_m": float(closest.min()),
                         "closest_t_s": float(window[int(closest.argmin()), 0])})
        if event is not None:
            since = event["t_s"]
    if goals:
        per_goal[-1]["final_true_miss_m"] = math.hypot(goals[-1][0] - x, goals[-1][1] - y)
    tail = [r for r in rows if done_t is not None and r[0] >= done_t + 2.0]
    drop_stats = None
    if drop is not None:
        zero_t = next((r[0] for r in rows if r[0] >= drop[0] and not any(r[-3:])), None)
        still = [r for r in rows if zero_t is not None and zero_t + 2.0 <= r[0] < drop[1]]
        drop_stats = {"last_packet_t_s": max((r[0] for r in rows if r[0] < drop[0] and r[18]), default=None),
                      "command_zero_t_s": zero_t, "command_at_drop": next((r[-3:] for r in rows if r[0] >= drop[0]), None),
                      "speed_max_from_zero_plus_2s_m_s": max((math.hypot(r[7], r[8]) for r in still), default=None),
                      "wz_abs_max_from_zero_plus_2s": max((abs(r[9]) for r in still), default=None),
                      "z_min_in_window_m": min((r[3] for r in rows if drop[0] <= r[0] < drop[1]), default=None)}
    summary = {
        "status": status, "fall": fall_t is not None, "fall_t_s": fall_t, "sim_time_s": float(data.time),
        "wall_time_s": round(wall, 1), "goals_reached": sum(g["reached"] for g in per_goal), "goals": per_goal,
        "done_t_s": done_t, "path_length_m": path_length,
        "max_abs_command_applied": max_cmd, "max_abs_command_sent": max_sent,
        "roll_abs_max_deg_after_settle": math.degrees(roll_max), "pitch_abs_max_deg_after_settle": math.degrees(pitch_max),
        "root_z_min_m": float(min(r[3] for r in rows)),
        "tail_speed_max_m_s": max((math.hypot(r[7], r[8]) for r in tail), default=None),
        "gate_counts": gates, "link_events": watchdog, "robot_notes": notes, "drop_window_s": drop,
        "drop_stats": drop_stats,
        "final_pose": [x, y, math.degrees(itm.quaternion_to_rpy(data.xquat[base])[2])],
        "plant": {"model": str(model_path), "joint_friction_rs02_rs03_nm": list(args.friction),
                  "joint_friction_applied_nm": args.friction_applied,
                  "com_x_mm": args.com_x_mm, "ankle_stick_fs_fd_nm": args.stick, "stick_joints": args.stick_joints,
                  "obs_delay_steps": args.obs_delay, "imu_age": "none (MuJoCo base angular velocity and gravity)",
                  "slew_limiter": not args.no_slew, "support": "walking, free base, flat floor", "seed": args.seed,
                  "timestep_s": float(model.opt.timestep), "policy_hz": contract.policy_hz,
                  "mass_kg": float(mujoco.mj_getTotalmass(model))},
        "pose_source": {"rate_hz": args.pose_rate, "delay_s": args.pose_delay, "noise_m": args.pose_noise,
                        "noise_deg": args.pose_noise_deg, "jump": args.jump},
        "controller": {k: getattr(args, k) for k in ("v_max", "v_min", "w_max", "k_v", "k_w", "turn_in_place_deg",
                                                     "tolerance_m", "nav_hz", "nav_max", "nav_accel", "max_pose_age",
                                                     "max_jump_m", "max_jump_deg", "jump_hold_s")},
        "robot_side": {**robot_info, "arm_key_t_s": args.settle_s, "port": args.port,
                       "receiver_counts": {k: getattr(keyboard.receiver, k) for k in ("accepted", "stale", "malformed",
                                                                                        "rejected")}},
        "policy_info": policy_info,
        "code": {"robonex_slam_head": git_head(REPO), "goto_goal_sha256": sha256(goto_goal.__file__),
                 "nav_udp_sha256": sha256(nav_udp.__file__), "nav_udp": nav_udp.__file__,
                 "mujoco_nav_sha256": sha256(__file__), "robonex_rl_lab_head": git_head(args.deploy),
                 "mujoco": mujoco.__version__, "onnxruntime": ort.__version__},
        "args": sys.argv[1:],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "trajectory.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows([[round(v, 6) if isinstance(v, float) else v for v in r] for r in rows])
    (args.out / "goals.json").write_text(json.dumps({"goals": goals, "events": goal_events}, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("status", "fall", "goals_reached", "done_t_s", "wall_time_s")}),
          flush=True)
    for g in per_goal:
        print(f"goal {g['goal']} {g['xy']}: reached {g['reached']} t {g['t_s']} true miss "
              f"{g['true_miss_at_arrival_m']} closest {g['closest_true_m']:.3f}", flush=True)
    return 0 if status == "done" else 1


def plot(run_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(run_dir / "trajectory.csv") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((run_dir / "summary.json").read_text())
    col = lambda name: [float(r[name]) if r[name] not in ("", "None") else math.nan for r in rows]
    t = col("t")
    fig, (top, cmd) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    top.plot(col("y"), col("x"), "-", color="tab:blue", label="true base path")
    if summary["pose_source"]["noise_m"] or summary["pose_source"]["delay_s"] or summary["pose_source"]["jump"]:
        top.plot(col("est_y"), col("est_x"), ".", color="tab:orange", markersize=1.5, label="pose fed to the controller")
    tolerance = summary["controller"]["tolerance_m"]
    for g in summary["goals"]:
        gx, gy = g["xy"]
        top.add_patch(plt.Circle((gy, gx), tolerance, fill=False, color="tab:green", linestyle="--"))
        miss = g["true_miss_at_arrival_m"]
        top.plot(gy, gx, "x", color="tab:green", markersize=10)
        top.annotate(f"G{g['goal']}  " + ("not reached" if miss is None else f"miss {miss:.2f} m, t {g['t_s']:.1f} s"),
                     (gy, gx), textcoords="offset points", xytext=(8, 8), fontsize=8)
    top.plot(0.0, 0.0, "o", color="black", label="start")
    if summary["fall"]:
        top.plot(col("y")[-1], col("x")[-1], "*", color="red", markersize=14, label="fall")
    top.set_xlabel("y (m, left)")
    top.set_ylabel("x (m, forward)")
    top.invert_xaxis()
    top.set_aspect("equal", adjustable="datalim")
    top.grid(True, alpha=0.3)
    top.legend(fontsize=8, loc="best")
    top.set_title(run_dir.name, fontsize=9)
    cmd.plot(t, col("cmd_vx"), label="cmd vx (robot side)")
    cmd.plot(t, col("cmd_wz"), label="cmd wz (robot side)")
    cmd.plot(t, col("vx_b"), alpha=0.5, label="true vx (base, yaw frame)")
    cmd.plot(t, col("wz"), alpha=0.25, linewidth=0.5, label="true wz")
    rx = col("rx")
    cmd.fill_between(t, -0.3, 0.6, where=[v == 0 and a == 1 for v, a in zip(rx, col("armed"))], color="red",
                     alpha=0.12, label="armed, link gives zero (timeout or stop packet)")
    if summary["drop_window_s"]:
        cmd.axvspan(*summary["drop_window_s"], color="gray", alpha=0.15, label="sender stopped")
    cmd.set_xlabel("t (s)")
    cmd.set_ylim(-0.3, 0.6)
    cmd.grid(True, alpha=0.3)
    cmd.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(run_dir / "top_view.png", dpi=130)
    print(run_dir / "top_view.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", type=pathlib.Path, help="Only draw <run>/top_view.png from an existing run (needs matplotlib)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--policy", type=pathlib.Path, help="<export>/policy.onnx (schema 5; its policy_manifest.json beside it)")
    ap.add_argument("--deploy", type=pathlib.Path, default=DEPLOY, help="robonex_rl_lab/deploy checkout")
    ap.add_argument("--goals", type=str, default="4,0;4,-2;0,0", help='"x,y;x,y;..." in metres, world frame')
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--settle_s", type=float, default=3.0, help="Stand still this long, then arm nav on the robot side")
    ap.add_argument("--rearm_s", type=float, default=1.0, help="With --drop: press n this long after packets resume (nav disarms after a long silence)")
    ap.add_argument("--tail_s", type=float, default=6.0, help="Keep simulating this long after the last goal")
    ap.add_argument("--scenario", type=str, help="Fixed command schedule T:VX,VY,WZ;... instead of nav (loop check)")
    ap.add_argument("--obs_delay", type=int, default=0, help="Joint-observation delay in policy steps (judge: 0 and 1)")
    ap.add_argument("--friction", type=float, nargs=2, default=(0.14, 0.47), metavar=("RS02", "RS03"))
    ap.add_argument("--com_x_mm", type=float, default=0.0, help="Base COM shift in x (Ver.2 Edu measured -7)")
    ap.add_argument("--stick", type=float, nargs=2, default=(1.0, 0.5), metavar=("FS", "FD"))
    ap.add_argument("--stick_joints", type=str, default="ankle")
    ap.add_argument("--no_stick", action="store_true")
    ap.add_argument("--no_slew", action="store_true")
    ap.add_argument("--pose_rate", type=float, default=10.0, help="Pose updates per second (0: every policy step)")
    ap.add_argument("--pose_delay", type=float, default=0.0)
    ap.add_argument("--pose_noise", type=float, default=0.0, help="Gaussian sigma per axis in m")
    ap.add_argument("--pose_noise_deg", type=float, default=0.0)
    ap.add_argument("--jump", type=str, help="T,DX,DY,DYAW_DEG: from T the reported pose is shifted (relocalization)")
    ap.add_argument("--drop", type=str, help="T0,T1: the laptop sends no packets in [T0, T1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=15899)
    ap.add_argument("--nav_hz", type=float, default=20.0)
    ap.add_argument("--nav_timeout", type=float, default=0.3)
    ap.add_argument("--nav_max", type=float, nargs=3, default=(0.30, 0.10, 0.20))
    ap.add_argument("--nav_accel", type=float, nargs=3, default=(0.25, 0.25, 0.5))
    ap.add_argument("--robot_max", type=float, nargs=3, default=(0.30, 0.10, 0.20), help="policy_nav --nav-max")
    ap.add_argument("--robot_accel", type=float, nargs=2, default=(0.25, 0.5), help="policy_nav --nav-accel LIN YAW")
    ap.add_argument("--max_pose_age", type=float, default=0.3)
    ap.add_argument("--max_jump_m", type=float, default=0.3)
    ap.add_argument("--max_jump_deg", type=float, default=20.0)
    ap.add_argument("--jump_hold_s", type=float, default=2.0)
    ap.add_argument("--v_max", type=float, default=0.25)
    ap.add_argument("--v_min", type=float, default=0.1)
    ap.add_argument("--w_max", type=float, default=0.2)
    ap.add_argument("--k_v", type=float, default=0.5)
    ap.add_argument("--k_w", type=float, default=1.0)
    ap.add_argument("--turn_in_place_deg", type=float, default=35.0)
    ap.add_argument("--tolerance_m", type=float, default=0.25)
    args = ap.parse_args()
    if args.plot is not None:
        plot(args.plot.resolve())
        return 0
    if args.out is None:
        ap.error("--out is required")
    if args.policy is None:
        ap.error("--policy is required")
    args.out = args.out.resolve()
    args.policy = args.policy.expanduser().resolve()
    if not args.policy.is_file():
        ap.error(f"policy not found: {args.policy}")
    args.deploy = args.deploy.expanduser().resolve()
    if args.no_stick:
        args.stick = None
    else:
        args.stick = list(args.stick)
    args.friction = list(args.friction)
    args.nav_max, args.nav_accel = list(args.nav_max), list(args.nav_accel)
    args.robot_max, args.robot_accel = list(args.robot_max), list(args.robot_accel)
    args.jump = parse_floats(args.jump, 4, "--jump")
    args.drop = parse_floats(args.drop, 2, "--drop")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
