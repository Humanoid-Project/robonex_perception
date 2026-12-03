"""NavGate / GoToGoal cases from the 2026-10-18 review (etc/delegates/2026-10-18_slam-review/r1_opus_code_nav.md,
r3_fable_final.md A4): fence after the holds, frozen pose, NaN pose, decayed output, turn hysteresis and latch, arc cap."""
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from goto_goal import GoToGoal, NavGate  # noqa: E402

FIRST = dict(v_max=0.15, v_min=0.08, w_max=0.15)


def ctrl(goals, v_max=0.25, v_min=0.1, w_max=0.2):
    return GoToGoal(list(goals), v_max, v_min, w_max, 0.5, 1.0, math.radians(35.0), 0.25)


class Feed:
    def __init__(self, gate, dt=0.05):
        self.gate, self.dt, self.now, self.stamp = gate, dt, 100.0, 1000.0

    def tick(self, x=0.0, y=0.0, yaw=0.0, localized=True, new=True, age=0.08, lost=False):
        self.now += self.dt
        if new:
            self.stamp += self.dt
        return self.gate.update(self.now, (self.stamp, x, y, yaw), age, lost, localized)

    def settle(self, x=0.0, y=0.0, yaw=0.0):
        while self.tick(x, y, yaw)[4] == "jump_hold":
            pass


def test_fence_not_tripped_by_pre_correction_pose():
    # Dry logs 2026-10-16: localized flips 3-4 TF updates before map->odom carries the correction.
    f = Feed(NavGate(ctrl([(6.0, 0.0)]), fence=(3.0, 9.0, -2.0, 2.0)))
    f.tick(0.148, -0.053, math.radians(-72.4), localized=False)
    for _ in range(4):
        f.tick(0.148, -0.053, math.radians(-72.4))
    gates = [f.tick(5.0, 0.0, 0.0)[4] for _ in range(60)]
    assert not f.gate.fence_tripped
    assert gates[-1] == "run"


def test_fence_still_trips_after_the_hold():
    f = Feed(NavGate(ctrl([(6.0, 0.0)]), fence=(3.0, 9.0, -2.0, 2.0)))
    f.tick(5.0, 0.0, 0.0, localized=False)
    f.settle(5.0, 0.0, 0.0)
    assert f.tick(9.05, 0.0, 0.0)[4] in ("fence", "jump_hold")
    for _ in range(60):
        g = f.tick(9.05, 0.0, 0.0)[4]
    assert g == "fence"


def test_walking_with_head_sway_is_not_a_jump():
    f = Feed(NavGate(ctrl([(100.0, 0.0)])), dt=0.066)
    f.tick(localized=False)
    f.settle()
    for i in range(600):
        t = i * 0.066
        s = math.sin(2 * math.pi * 1.2 * t)
        f.tick(0.3 * t, 0.03 * s, math.radians(1.5) * s)
    assert f.gate.jumps == 0


def test_frozen_pose_with_fresh_stamps_stops():
    f = Feed(NavGate(ctrl([(5.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    gates = [f.tick()[4] for _ in range(20 * 20)]
    assert "no_progress" in gates
    assert f.gate.stalls >= 2
    assert gates.count("no_progress") >= 0.25 * len(gates), "the blind duty cycle is cut by the stall stops"


def test_robot_not_armed_yet_then_moves():
    # The operator presses n on the policy side a while after nav shows run: the pose stands still meanwhile.
    f = Feed(NavGate(ctrl([(50.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    for _ in range(20 * 10):
        f.tick()
    x, gates = 0.0, []
    for _ in range(20 * 10):
        x += 0.1 * 0.05
        gates.append(f.tick(x)[4])
    assert gates[-1] == "run"
    assert gates[-40:].count("run") == 40


def test_slow_real_motion_is_progress():
    f = Feed(NavGate(ctrl([(50.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    x = 0.0
    for _ in range(20 * 20):
        x += 0.02 * 0.05
        g = f.tick(x)[4]
    assert g == "run"


def test_non_finite_pose_is_no_pose():
    f = Feed(NavGate(ctrl([(5.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    out = f.tick(yaw=float("nan"))
    assert out[3] == "stop" and out[2] == 0.0


def test_stale_blip_resumes_from_the_decayed_output():
    f = Feed(NavGate(ctrl([(50.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    x = 0.0
    for _ in range(40):
        x += 0.0125
        f.tick(x)
    before = f.gate.output[0]
    for _ in range(3):
        f.tick(x, age=0.35)
    out = f.tick(x + 0.01)
    assert out[4] == "run"
    assert out[0] >= before - 4 * 0.25 * 0.05 - 1e-9


def test_turn_threshold_hysteresis_no_chatter():
    random.seed(0)
    c = ctrl([(10.0, 0.0)])
    states = [c.command(0.0, 0.0, -math.radians(35.0 + random.gauss(0.0, 1.0))) and c.last[2] for _ in range(200)]
    switches = sum(1 for a, b in zip(states, states[1:]) if a != b)
    assert switches <= 1


def test_goal_behind_turn_direction_latched():
    random.seed(0)
    c = ctrl([(-3.0, 0.0)])
    signs = [math.copysign(1, c.command(0.0, 0.0, math.radians(random.gauss(0.0, 1.0)))[2]) for _ in range(40)]
    assert sum(1 for a, b in zip(signs, signs[1:]) if a != b) <= 1


def test_close_goal_at_50_deg_no_orbit():
    # 0.6 m at 50 deg: the arc at w_max must reach the goal (vx <= w_max * d / (2 sin err)).
    c = ctrl([(0.6 * math.cos(0.87), 0.6 * math.sin(0.87))], **FIRST)
    c.turning = False
    vx, _, wz = c.command(0.0, 0.0, math.radians(20.0))
    err = 0.87 - math.radians(20.0)
    assert vx <= 0.15 * 0.6 / (2 * math.sin(err)) + 1e-9


def test_frozen_pose_latches_after_three_stalls_once_moved():
    f = Feed(NavGate(ctrl([(50.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    x = 0.0
    for _ in range(40):
        x += 0.1 * 0.05
        f.tick(x)
    gates = [f.tick(x)[4] for _ in range(20 * 40)]
    assert f.gate.stalls == 3
    assert gates[-200:] == ["no_progress"] * 200


def test_unarmed_start_gets_a_minute_before_the_latch():
    f = Feed(NavGate(ctrl([(50.0, 0.0)])))
    f.tick(localized=False)
    f.settle()
    for _ in range(20 * 40):
        f.tick()
    assert f.gate.stall_streak < 10
    x, gates = 0.0, []
    for _ in range(20 * 5):
        x += 0.1 * 0.05
        gates.append(f.tick(x)[4])
    assert gates[-20:].count("run") == 20


def test_replace_goal_resets_the_turn_state():
    c = ctrl([(10.0, 0.0)])
    c.command(0.0, 0.0, math.radians(-17.0))
    c.replace_goal(-10.0, -1.0)
    assert c.turn_sign == 0.0 and not c.turning
