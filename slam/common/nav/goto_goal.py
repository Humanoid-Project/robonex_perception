"""Go-to-goal controller and the navigation safety gate (pure Python, no ROS).

GoToGoal turns a planar pose (x, y, yaw) into a velocity command towards a list of goals; sim/sim_bridge.py (sim) and
common/nav/real_nav.py (real robot) use it. NavGate wraps it with the stop gates, the command limits and a slew limit.
"""

import math

POLICY_COMMAND_LIMITS = ((-0.2, 0.5), (-0.2, 0.2), (-0.2, 0.2))
NAV_MAX = (0.30, 0.10, 0.20)
NAV_ACCEL = (0.25, 0.25, 0.5)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class GoToGoal:
    def __init__(self, goals, v_max, v_min, w_max, k_v, k_w, turn_in_place_rad, tolerance_m):
        self.goals = goals
        self.index = 0
        self.v_max, self.v_min, self.w_max = v_max, v_min, w_max
        self.k_v, self.k_w = k_v, k_w
        self.turn_in_place_rad = turn_in_place_rad
        self.tolerance_m = tolerance_m
        self.origin = None
        self.last = (0.0, 0.0, "done" if not goals else "idle", None, None)

    def set_origin(self, x, y, yaw):
        """Goals are given relative to the robot's SLAM pose when it starts to move: the odometry frame's yaw comes
        from the IMU filter's arbitrary initial heading (2026-10-13 nav04: 161 deg), not from the start heading."""
        c, s = math.cos(yaw), math.sin(yaw)
        self.goals = [(x + c * gx - s * gy, y + s * gx + c * gy) for gx, gy in self.goals]
        self.origin = (x, y, yaw)

    def __call__(self, x, y, yaw):
        if self.index >= len(self.goals):
            return 0.0, 0.0, "done", None, None
        gx, gy = self.goals[self.index]
        dist = math.hypot(gx - x, gy - y)
        if dist < self.tolerance_m:
            self.index += 1
            return self(x, y, yaw) if self.index < len(self.goals) else (0.0, 0.0, "done", dist, self.index - 1)
        err = wrap(math.atan2(gy - y, gx - x) - yaw)
        wz = max(-self.w_max, min(self.w_max, self.k_w * err))
        if abs(err) > self.turn_in_place_rad:
            return 0.0, wz, "turn", dist, self.index
        vx = max(self.v_min, min(self.v_max, self.k_v * dist)) * max(0.0, math.cos(err))
        return vx, wz, "drive", dist, self.index

    @property
    def done(self):
        return self.index >= len(self.goals)

    def add_goal(self, x, y):
        self.goals = list(self.goals) + [(float(x), float(y))]

    def replace_goal(self, x, y):
        self.goals = list(self.goals[:self.index]) + [(float(x), float(y))]

    def command(self, x, y, yaw):
        self.last = self(x, y, yaw)
        vx, wz = self.last[0], self.last[1]
        return vx, 0.0, wz


def nav_bounds(nav_max):
    bounds = []
    for axis, (m, (lo, hi)) in enumerate(zip(nav_max, POLICY_COMMAND_LIMITS)):
        if not 0.0 <= m <= max(-lo, hi):
            raise ValueError(f"axis {axis}: limit {m} is outside the policy envelope {lo}..{hi}")
        bounds.append((max(-m, lo), min(m, hi)))
    return tuple(bounds)


class NavGate:
    def __init__(self, controller, nav_max=NAV_MAX, accel=NAV_ACCEL, max_pose_age=0.3, max_jump_m=0.3,
                 max_jump_rad=math.radians(20.0), jump_hold_s=2.0, fence=None, require_localization=True,
                 relative=False):
        self.controller = controller
        self.bounds = nav_bounds(nav_max)
        self.accel = tuple(accel)
        self.max_pose_age = max_pose_age
        self.max_jump_m, self.max_jump_rad = max_jump_m, max_jump_rad
        self.jump_hold_s = jump_hold_s
        self.fence = fence
        self.require_localization = require_localization
        self.relative = relative
        self.last_pose = None
        self.hold_until = None
        self.fence_tripped = False
        self.jumps = 0
        self.shutdown = False
        self.output = (0.0, 0.0, 0.0)
        self.last_now = None
        self.pose_seen_at = None
        self.was_localized = False

    def _new_pose(self, now, pose, localized):
        stamp, x, y, yaw = pose
        if self.last_pose is not None and stamp != self.last_pose[0]:
            _, x0, y0, yaw0 = self.last_pose
            if math.hypot(x - x0, y - y0) > self.max_jump_m or abs(wrap(yaw - yaw0)) > self.max_jump_rad:
                self.hold_until = now + self.jump_hold_s
                self.jumps += 1
        self.last_pose = pose
        if self.fence is not None and not self.fence_tripped and (localized or not self.require_localization):
            xmin, xmax, ymin, ymax = self.fence
            self.fence_tripped = not (xmin <= x <= xmax and ymin <= y <= ymax)

    def gate(self, now, pose, pose_age, odom_lost, localized):
        if self.shutdown:
            return "shutdown"
        if pose is not None and (self.last_pose is None or pose[0] != self.last_pose[0]):
            self._new_pose(now, pose, localized)
            self.pose_seen_at = now
        if self.require_localization and not localized:
            return "unlocalized"
        if self.require_localization and not self.was_localized:
            self.was_localized = True
            self.hold_until = max(self.hold_until or now, now + self.jump_hold_s)
        if pose is None:
            return "no_pose"
        if (pose_age is None or not -0.1 <= pose_age <= self.max_pose_age
                or self.pose_seen_at is None or now - self.pose_seen_at > self.max_pose_age):
            return "stale"
        if odom_lost:
            return "odom_lost"
        if self.fence_tripped:
            return "fence"
        if self.hold_until is not None and now < self.hold_until:
            return "jump_hold"
        if self.controller.done:
            return "done"
        return "run"

    def update(self, now, pose, pose_age, odom_lost, localized):
        gate = self.gate(now, pose, pose_age, odom_lost, localized)
        dt = 0.0 if self.last_now is None else max(0.0, min(0.2, now - self.last_now))
        self.last_now = now
        if gate == "run":
            _, x, y, yaw = pose
            if self.relative and self.controller.origin is None:
                self.controller.set_origin(x, y, yaw)
            target = self.controller.command(x, y, yaw)
            if self.controller.done:
                gate = "done"
        if gate != "run":
            self.output = (0.0, 0.0, 0.0)
            return 0.0, 0.0, 0.0, "stop", gate
        out = []
        for value, previous, (lo, hi), a in zip(target, self.output, self.bounds, self.accel):
            value = max(lo, min(hi, value))
            step = a * dt
            out.append(max(previous - step, min(previous + step, value)))
        self.output = tuple(out)
        return (*self.output, "run", gate)
