"""Localization and odometry health for the nav gate (pure Python, no ROS).

real_nav.py feeds it the backend's messages; NavGate reads `localized` and `odom_lost(now)`.

- `localized` is revocable: a /localization_pose with covariance >= 9999 after a good one (RTAB-Map empties its
  localization covariance when odometry resets, CoreWrapper.cpp:2427-2454, Rtabmap.cpp:922-941) and any odometry-lost
  sample clear it. An /info match or a covariance < 9999 sets it, except that after an odometry-lost revocation a good
  covariance counts only once a 9999 message (the reset) or an /info match has been seen: a good message published before
  the reset must not relocalize the robot on the pre-reset pose. Silence alone (no reset involved) revokes without
  that condition, so the next good covariance relocalizes.
- Odometry is lost until the first /odom arrives, when /odom (or /odom_info, once seen) is older than `odom_timeout`,
  and when either says lost.
"""

LOST_COVARIANCE = 9999.0


class LocalizationState:
    def __init__(self, require_localization=True, odom_timeout=0.5):
        self.require_localization = require_localization
        self.odom_timeout = odom_timeout
        self.localized = not require_localization
        self.ever_good = False
        self.need_fresh = False
        self.odom_at = None
        self.odom_cov_lost = False
        self.odom_cov = None
        self.odom_info_at = None
        self.odom_info_lost = False
        self.loc_cov = None
        self.loc_at = None
        self.match_at = None
        self.dist_since_loc = None
        self.revocations = 0
        self.events = []

    def _set(self, value, now, why):
        if not self.require_localization or value == self.localized:
            return
        self.localized = value
        if not value:
            self.revocations += 1
        self.events.append((now, value, why))

    def on_odom(self, now, covariance_xx):
        self.odom_at = now
        self.odom_cov = covariance_xx
        self.odom_cov_lost = covariance_xx >= LOST_COVARIANCE
        if self.odom_cov_lost:
            self._lost(now, "odometry covariance 9999", fresh=True)

    def on_odom_info(self, now, lost):
        self.odom_info_at = now
        self.odom_info_lost = bool(lost)
        if self.odom_info_lost:
            self._lost(now, "odom_info lost", fresh=True)

    def _lost(self, now, why, fresh=False):
        if fresh and self.localized and self.require_localization:
            self.need_fresh = True
        self._set(False, now, why)

    def on_localization(self, now, covariance_xx):
        self.loc_cov = covariance_xx
        self.loc_at = now
        if covariance_xx >= LOST_COVARIANCE:
            self.need_fresh = False
            if self.ever_good:
                self._set(False, now, "localization covariance back to 9999")
            return
        if self.need_fresh:
            return
        self.ever_good = True
        self._set(True, now, f"localization covariance {covariance_xx:.3g}")

    def on_info(self, now, matched, dist_since_loc=None):
        if dist_since_loc is not None:
            self.dist_since_loc = dist_since_loc
        if not matched:
            return
        self.match_at = now
        self.need_fresh = False
        self.ever_good = True
        self._set(True, now, "info match")

    def odom_lost(self, now):
        if self.odom_at is None or now - self.odom_at > self.odom_timeout or self.odom_cov_lost:
            return True
        if self.odom_info_at is not None and (now - self.odom_info_at > self.odom_timeout or self.odom_info_lost):
            return True
        return False

    def update(self, now):
        """Revoke when odometry is lost by age as well (no message arrives to do it); returns odom_lost(now)."""
        lost = self.odom_lost(now)
        if lost:
            self._lost(now, "odometry silent", fresh=False)
        return lost
