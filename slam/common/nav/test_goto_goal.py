"""NavGate unit tests with a fake pose/time feed (no ROS)."""

import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from goto_goal import GoToGoal, NavGate, nav_bounds  # noqa: E402


def make(goals=((4.0, 0.0),), **kw):
    controller = GoToGoal(list(goals), 0.25, 0.1, 0.2, 0.5, 1.0, math.radians(35.0), 0.25)
    return NavGate(controller, **kw)


class Feed:
    def __init__(self, gate, dt=0.05, settle=True, start=(0.0, 0.0, 0.0)):
        self.gate, self.dt, self.now, self.stamp = gate, dt, 100.0, 1000.0
        if settle and gate.require_localization:
            while True:
                self.now += dt
                self.stamp += dt
                if gate.gate(self.now, (self.stamp, *start), 0.05, False, True) != "jump_hold":
                    break

    def tick(self, x=0.0, y=0.0, yaw=0.0, age=0.05, lost=False, localized=True, pose=True, new=True):
        self.now += self.dt
        if new:
            self.stamp += self.dt
        return self.gate.update(self.now, (self.stamp, x, y, yaw) if pose else None, age if pose else None,
                                lost, localized)


class Gates(unittest.TestCase):
    def test_run_and_slew(self):
        f = Feed(make())
        outs = [f.tick() for _ in range(40)]
        self.assertEqual(outs[0][3:], ("run", "run"))
        vx = [o[0] for o in outs]
        self.assertAlmostEqual(vx[0], 0.0)
        for a, b in zip(vx, vx[1:]):
            self.assertLessEqual(b - a, 0.25 * 0.05 + 1e-12)
        self.assertAlmostEqual(vx[-1], 0.25)

    def test_stale_and_missing(self):
        f = Feed(make())
        for _ in range(10):
            f.tick()
        before = f.gate.output[0]
        self.assertEqual(f.tick(age=0.31), (0.0, 0.0, 0.0, "stop", "stale"))
        self.assertEqual(f.tick(pose=False), (0.0, 0.0, 0.0, "stop", "no_pose"))
        out = f.tick()
        self.assertEqual(out[3:], ("run", "run"))
        self.assertLessEqual(out[0], before + 1e-12, "resumes from the output decayed at the slew rate, never above it")

    def test_odom_lost(self):
        f = Feed(make())
        f.tick()
        self.assertEqual(f.tick(lost=True)[:5], (0.0, 0.0, 0.0, "stop", "odom_lost"))
        self.assertEqual(f.tick()[4], "run")

    def test_unlocalized(self):
        f = Feed(make())
        self.assertEqual(f.tick(localized=False)[3:], ("stop", "unlocalized"))
        f2 = Feed(make(require_localization=False))
        self.assertEqual(f2.tick(localized=False)[4], "run")

    def test_jump_translation_and_hold(self):
        f = Feed(make())
        for _ in range(5):
            f.tick()
        self.assertEqual(f.tick(x=0.31)[4], "jump_hold")
        held = 1
        while f.tick(x=0.31)[4] == "jump_hold":
            held += 1
        self.assertIn(held, (40, 41))
        self.assertEqual(f.gate.jumps, 1)

    def test_jump_yaw_and_small_motion(self):
        f = Feed(make())
        f.tick()
        self.assertEqual(f.tick(x=0.29)[4], "run")
        self.assertEqual(f.tick(x=0.29, yaw=math.radians(21))[4], "jump_hold")
        f2 = Feed(make(), start=(0.0, 0.0, math.radians(170)))
        f2.tick(yaw=math.radians(170))
        self.assertEqual(f2.tick(yaw=math.radians(-170))[4], "run")

    def test_same_stamp_is_not_a_new_pose(self):
        f = Feed(make())
        f.tick()
        self.assertEqual(f.tick(x=5.0, new=False)[4], "run")
        self.assertEqual(f.gate.jumps, 0)

    def test_jump_across_stale_gap(self):
        f = Feed(make())
        f.tick()
        for _ in range(20):
            f.tick(pose=False)
        self.assertEqual(f.tick(x=1.0)[4], "jump_hold")

    def test_fence_latches(self):
        f = Feed(make(fence=(-1.0, 5.0, -1.0, 1.0)), start=(4.9, 0.0, 0.0))
        self.assertEqual(f.tick(x=4.9)[4], "run")
        self.assertEqual(f.tick(x=5.01)[4], "fence")
        self.assertEqual(f.tick(x=4.9)[4], "fence")
        self.assertTrue(f.gate.fence_tripped)

    def test_fence_ignored_until_localized(self):
        f = Feed(make(fence=(-1.0, 5.0, -1.0, 1.0)))
        self.assertEqual(f.tick(x=9.0, localized=False)[4], "unlocalized")
        self.assertFalse(f.gate.fence_tripped)

    def test_done(self):
        f = Feed(make(goals=((0.1, 0.0), (0.0, 0.1))))
        self.assertEqual(f.tick()[3:], ("stop", "done"))
        self.assertTrue(f.gate.controller.done)
        f.gate.controller.add_goal(2.0, 0.0)
        self.assertEqual(f.tick()[4], "run")
        f3 = Feed(make(goals=()))
        self.assertEqual(f3.tick()[4], "done")

    def test_relative_goals(self):
        f = Feed(make(goals=((2.0, 0.0), (2.0, 1.0)), relative=True), settle=False)
        self.assertEqual(f.tick(x=5.0, y=1.0, yaw=math.pi / 2, localized=False)[4], "unlocalized")
        self.assertIsNone(f.gate.controller.origin)
        self.assertEqual(f.tick(x=5.0, y=1.0, yaw=math.pi / 2)[4], "jump_hold")
        self.assertIsNone(f.gate.controller.origin)
        gates = [f.tick(x=5.0, y=1.0, yaw=math.pi / 2)[4] for _ in range(41)]
        self.assertEqual(gates[-1], "run")
        (g0x, g0y), (g1x, g1y) = f.gate.controller.goals
        self.assertAlmostEqual(g0x, 5.0)
        self.assertAlmostEqual(g0y, 3.0)
        self.assertAlmostEqual(g1x, 4.0)
        self.assertAlmostEqual(g1y, 3.0)
        g = Feed(make(goals=((2.0, 0.0),)), start=(5.0, 1.0, math.pi / 2))
        g.tick(x=5.0, y=1.0, yaw=math.pi / 2)
        self.assertEqual(g.gate.controller.goals, [(2.0, 0.0)])

    def test_shutdown(self):
        f = Feed(make())
        f.tick()
        f.gate.shutdown = True
        self.assertEqual(f.tick()[3:], ("stop", "shutdown"))

    def test_limits(self):
        self.assertEqual(nav_bounds((0.30, 0.10, 0.20)), ((-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)))
        self.assertEqual(nav_bounds((0.5, 0.2, 0.2)), ((-0.2, 0.5), (-0.2, 0.2), (-0.2, 0.2)))
        for bad in ((0.51, 0.1, 0.2), (0.3, 0.21, 0.2), (0.3, 0.1, 0.25), (-0.1, 0.1, 0.2)):
            with self.assertRaises(ValueError):
                nav_bounds(bad)
        controller = GoToGoal([(10.0, 0.0)], 1.0, 0.1, 1.0, 5.0, 5.0, math.radians(35.0), 0.25)
        f = Feed(NavGate(controller, accel=(100.0, 100.0, 100.0)))
        f.tick(yaw=0.3)
        vx, vy, wz, *_ = f.tick(yaw=0.3)
        self.assertAlmostEqual(vx, 0.30)
        self.assertAlmostEqual(wz, -0.20)

class Fixes(unittest.TestCase):
    def test_relocalization_holds_before_motion(self):
        f = Feed(make(), settle=False)
        self.assertEqual(f.tick(localized=False)[4], "unlocalized")
        gates = [f.tick()[4] for _ in range(45)]
        self.assertEqual(gates[0], "jump_hold")
        self.assertIn(gates.count("jump_hold"), (40, 41))
        self.assertEqual(gates[-1], "run")

    def test_relative_origin_after_correction(self):
        f = Feed(make(goals=((1.0, 0.0),), relative=True), settle=False)
        f.tick(x=2.0, y=-1.0, yaw=math.pi / 2, localized=False)
        f.tick(x=2.0, y=-1.0, yaw=math.pi / 2)
        for _ in range(45):
            f.tick()
        self.assertEqual(f.gate.controller.origin[:2], (0.0, 0.0))

    def test_negative_age_is_stale(self):
        f = Feed(make())
        self.assertEqual(f.tick(age=-3600.0)[4], "stale")

    def test_frozen_pose_is_stale_on_the_monotonic_clock(self):
        f = Feed(make())
        f.tick()
        gates = [f.tick(new=False, age=-32400.0 + 0.0)[4] for _ in range(10)]
        self.assertTrue(all(g == "stale" for g in gates))
        f2 = Feed(make())
        f2.tick()
        gates = [f2.tick(new=False, age=0.05)[4] for _ in range(10)]
        self.assertEqual(gates[0], "run")
        self.assertEqual(gates[-1], "stale")


class Goals(unittest.TestCase):
    def test_replace_goal_keeps_reached_and_drops_the_rest(self):
        c = GoToGoal([(1.0, 0.0), (2.0, 0.0)], 0.25, 0.1, 0.2, 0.5, 1.0, math.radians(35), 0.25)
        c.command(1.0, 0.0, 0.0)
        self.assertEqual(c.index, 1)
        c.replace_goal(0.0, 3.0)
        self.assertEqual(c.goals, [(1.0, 0.0), (0.0, 3.0)])
        self.assertEqual(c.index, 1)

    def test_replace_goal_after_done_runs_again(self):
        c = GoToGoal([(1.0, 0.0)], 0.25, 0.1, 0.2, 0.5, 1.0, math.radians(35), 0.25)
        c.command(1.0, 0.0, 0.0)
        self.assertTrue(c.done)
        c.replace_goal(3.0, 0.0)
        self.assertFalse(c.done)
        vx, _, wz = c.command(1.0, 0.0, 0.0)
        self.assertGreater(vx, 0.0)
        self.assertEqual(wz, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
