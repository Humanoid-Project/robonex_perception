import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from goto_goal import GoToGoal, NavGate  # noqa: E402
from loc_state import LocalizationState  # noqa: E402

GOOD = 3e-4
LOST = 9999.0


def healthy(state, now):
    state.on_odom(now, 0.001)
    state.on_odom_info(now, False)


class Revocable(unittest.TestCase):
    def test_starts_unlocalized_and_lost(self):
        s = LocalizationState()
        self.assertFalse(s.localized)
        self.assertTrue(s.update(0.0))

    def test_good_covariance_then_reset_then_match(self):
        s = LocalizationState()
        healthy(s, 0.0)
        s.on_localization(0.0, LOST)
        self.assertFalse(s.localized)
        s.on_localization(1.0, GOOD)
        self.assertTrue(s.localized)
        s.on_localization(2.0, LOST)
        self.assertFalse(s.localized)
        s.on_localization(3.0, GOOD)
        self.assertTrue(s.localized)
        self.assertEqual(s.revocations, 1)

    def test_odometry_lost_revokes_and_needs_the_reset_or_a_match(self):
        s = LocalizationState()
        healthy(s, 0.0)
        s.on_localization(0.0, GOOD)
        self.assertTrue(s.localized)
        s.on_odom(0.1, LOST)
        self.assertFalse(s.localized)
        self.assertTrue(s.update(0.1))
        healthy(s, 0.2)
        s.on_localization(0.3, GOOD)
        self.assertFalse(s.localized, "a good covariance published before the reset must not relocalize")
        s.on_localization(1.3, LOST)
        self.assertFalse(s.localized)
        s.on_localization(2.3, GOOD)
        self.assertTrue(s.localized)

    def test_odom_info_lost_then_match(self):
        s = LocalizationState()
        healthy(s, 0.0)
        s.on_info(0.0, True)
        self.assertTrue(s.localized)
        s.on_odom_info(0.1, True)
        self.assertFalse(s.localized)
        healthy(s, 0.2)
        s.on_info(0.3, False, dist_since_loc=0.4)
        self.assertFalse(s.localized)
        self.assertEqual(s.dist_since_loc, 0.4)
        s.on_info(0.4, True)
        self.assertTrue(s.localized)

    def test_loss_after_a_silence_revocation_still_needs_the_reset(self):
        # Review F1: silence revokes first, then the odometry comes back lost; a good covariance computed before the
        # reset must not relocalize.
        s = LocalizationState(odom_timeout=0.5)
        healthy(s, 0.0)
        s.on_localization(0.0, GOOD)
        self.assertTrue(s.update(0.6))
        self.assertFalse(s.localized)
        s.on_odom(0.7, LOST)
        s.on_localization(0.8, GOOD)
        self.assertFalse(s.localized)
        s.on_localization(1.8, LOST)
        healthy(s, 1.9)
        s.on_localization(2.8, GOOD)
        self.assertTrue(s.localized)

    def test_silence_is_lost_and_revokes_without_the_reset_condition(self):
        s = LocalizationState(odom_timeout=0.5)
        healthy(s, 0.0)
        s.on_localization(0.0, GOOD)
        self.assertFalse(s.update(0.4))
        self.assertTrue(s.update(0.6))
        self.assertFalse(s.localized)
        healthy(s, 0.7)
        self.assertFalse(s.update(0.7))
        s.on_localization(1.0, GOOD)
        self.assertTrue(s.localized)

    def test_odom_info_only_counts_once_seen(self):
        s = LocalizationState(odom_timeout=0.5)
        s.on_odom(0.0, 0.001)
        self.assertFalse(s.update(0.1))
        s.on_odom_info(0.1, False)
        s.on_odom(0.7, 0.001)
        self.assertTrue(s.update(0.7), "odom_info went silent")

    def test_not_required(self):
        s = LocalizationState(require_localization=False)
        self.assertTrue(s.localized)
        s.on_localization(0.0, LOST)
        s.on_odom(0.0, LOST)
        self.assertTrue(s.localized)


class WithGate(unittest.TestCase):
    def test_relocalization_after_revocation_holds_again(self):
        s = LocalizationState()
        gate = NavGate(GoToGoal([(4.0, 0.0)], 0.25, 0.1, 0.2, 0.5, 1.0, 0.6, 0.25))
        t, dt, gates = 0.0, 0.05, []

        def tick():
            healthy(s, t)
            lost = s.update(t)
            gates.append(gate.update(t, (t, 0.0, 0.0, 0.0), 0.05, lost, s.localized)[4])

        s.on_localization(t, GOOD)
        for _ in range(60):
            tick()
            t += dt
        self.assertEqual(gates[0], "jump_hold")
        self.assertEqual(gates[-1], "run")
        s.on_localization(t, LOST)
        tick()
        t += dt
        self.assertEqual(gates[-1], "unlocalized")
        s.on_localization(t, GOOD)
        tick()
        t += dt
        self.assertEqual(gates[-1], "jump_hold")


if __name__ == "__main__":
    unittest.main()
