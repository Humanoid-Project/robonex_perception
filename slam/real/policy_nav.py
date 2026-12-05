"""Run robonex_rl_lab/deploy's sim2real/isaac2real.py with its velocity command fed by the SLAM nav controller over UDP.

isaac2real.py runs unchanged except that its command_source hook builds NavKeyboardCommand instead of KeyboardCommand,
so the preflight, ramp-in, safety stops, telemetry and brake are its own. The keyboard stays the operator's override: SPACE zeroes the
command and turns nav off, any w/s/q/e/a/d key turns nav off and drives as before, n turns nav on (from the current
command, after the ramp-in hold). Nav starts off. While on, the received command (real/nav_udp.py) is clamped to the
trained envelope and to --nav-max, slew-limited by --nav-accel, and a stop packet or no valid packet for --nav-timeout
means zero. Every other argument goes to isaac2real.py except --keyboard (the nav source already reads the keys).

    <deploy>/.venv/bin/python real/policy_nav.py --policy <export>/policy.onnx [isaac2real options]
        [--nav-bind 0.0.0.0 --nav-peer <laptop ip>] [--nav-port 15800] [--nav-timeout 0.3]
        [--nav-max 0.30,0.10,0.20] [--nav-accel 0.25,0.5] [--deploy <robonex_rl_lab>/deploy]
"""

import argparse
import importlib.util
import inspect
import math
import os
import select
import signal
import sys
import termios
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nav_udp import DEFAULT_PORT, NavReceiver

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOY = REPO.parent.parent / "robonex_rl_lab" / "deploy"
ISAAC2REAL = Path("sim2real") / "isaac2real.py"
MAX_DT = 0.1
LOOPBACK = ("127.0.0.1", "localhost")


def floats(text, count):
    values = tuple(float(part) for part in text.split(","))
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError(f"expected {count} comma-separated finite numbers, got {text!r}")
    return values


def nav_parser():
    parser = argparse.ArgumentParser(
        description="Nav options of policy_nav.py; everything else goes to isaac2real.py.",
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument("--deploy", type=Path, default=DEFAULT_DEPLOY, help="robonex_rl_lab/deploy checkout")
    parser.add_argument("--nav-bind", default="127.0.0.1",
                        help="Address to receive nav packets on; 0.0.0.0 on the Orin")
    parser.add_argument("--nav-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--nav-peer", default=None,
                        help="Only accept packets from this host (the laptop); set it whenever --nav-bind is not loopback")
    parser.add_argument("--nav-timeout", type=float, default=0.3,
                        help="Seconds without a valid packet before the nav command is zero")
    parser.add_argument("--nav-disarm-after", type=float, default=4.0,
                        help="Seconds of stop or no packets (command already zero) after which nav disarms; n re-arms. "
                             "Longer than the nav side's 2 s relocalization hold (two back to back = 2.25 s), so a hold "
                             "does not disarm an armed robot")
    parser.add_argument("--nav-max", type=lambda text: floats(text, 3), default=(0.30, 0.10, 0.20),
                        metavar="VX,VY,WZ", help="Nav command bound per axis (m/s, m/s, rad/s), inside the trained envelope")
    parser.add_argument("--nav-accel", type=lambda text: floats(text, 2), default=(0.25, 0.5),
                        metavar="LIN,YAW", help="Nav command slew limit (m/s^2 on vx and vy, rad/s^2 on wz)")
    return parser


def parse_nav(argv):
    parser = nav_parser()
    nav, rest = parser.parse_known_args(argv)
    if not 0 <= nav.nav_port <= 65535:
        parser.error("--nav-port must be in 0..65535")
    if not math.isfinite(nav.nav_timeout) or not 0.0 < nav.nav_timeout <= 2.0:
        parser.error("--nav-timeout must be in (0, 2] s")
    if not math.isfinite(nav.nav_disarm_after) or not nav.nav_timeout <= nav.nav_disarm_after <= 10.0:
        parser.error("--nav-disarm-after must be in [--nav-timeout, 10] s")
    if nav.nav_bind not in LOOPBACK and nav.nav_peer is None:
        parser.error(f"--nav-bind {nav.nav_bind} needs --nav-peer <laptop ip> (or --nav-peer any to accept every host)")
    if nav.nav_peer == "any":
        nav.nav_peer = None
    if any(value < 0.0 for value in nav.nav_max):
        parser.error("--nav-max values must be >= 0")
    if any(value <= 0.0 for value in nav.nav_accel):
        parser.error("--nav-accel values must be > 0")
    nav.deploy = nav.deploy.expanduser().resolve()
    return parser, nav, rest


def nav_keyboard_class(base, nav, hold_seconds):
    class NavKeyboardCommand(base):
        clock = staticmethod(time.monotonic)

        def __init__(self, limits):
            super().__init__(limits)
            self.receiver = NavReceiver(nav.nav_bind, nav.nav_port, nav.nav_peer, nav.nav_timeout)
            self.nav_max = tuple(nav.nav_max)
            self.nav_accel = (nav.nav_accel[0], nav.nav_accel[0], nav.nav_accel[1])
            self.hold_seconds = hold_seconds
            self.armed = False
            self.link = None
            self.first_poll = None
            self.last_poll = None
            self.idle_since = None
            self.rejected_sources = set()

        def start(self):
            started = super().start()
            print(
                f"Nav UDP     : {self.receiver.bind}:{self.receiver.port}  peer {self.receiver.peer or 'any'}  "
                f"timeout {self.receiver.timeout_s:g} s  max vx {self.nav_max[0]:g} vy {self.nav_max[1]:g} "
                f"wz {self.nav_max[2]:g}  accel {self.nav_accel[0]:g} m/s^2 {self.nav_accel[2]:g} rad/s^2  "
                "(nav off until n)"
            )
            return started

        def stop(self):
            self.receiver.close()
            try:
                super().stop()
            except (termios.error, OSError):
                self.active = False

        def disarm(self, reason):
            self.armed = False
            self.link = None
            self.idle_since = None
            return f"nav off ({reason})"

        def arm(self, now):
            if self.armed:
                return None
            if now - self.first_poll < self.hold_seconds:
                return f"nav not armed: wait {self.hold_seconds:.1f} s for the ramp-in hold"
            self.armed = True
            self.link = None
            return "nav armed"

        def read_keys(self, command, now, notes):
            while select.select([self.fd], [], [], 0.0)[0]:
                try:
                    data = os.read(self.fd, 64)
                except OSError:
                    data = b""
                if not data:
                    self.lost = True
                    self.armed = False
                    command[:] = (0.0, 0.0, 0.0)
                    notes.append("stdin closed; command zeroed, keyboard and nav disabled")
                    return
                for byte in data:
                    if self.escape_state == 2:
                        if 0x40 <= byte <= 0x7E:
                            self.escape_state = 0
                        continue
                    if self.escape_state == 1:
                        self.escape_state = 0
                        if byte in (0x5B, 0x4F):
                            self.escape_state = 2
                            continue
                    if byte == 0x1B:
                        self.escape_state = 1
                        continue
                    key = chr(byte).lower()
                    if key == " ":
                        command[:] = (0.0, 0.0, 0.0)
                        if self.armed:
                            notes.append(self.disarm("SPACE"))
                        notes.append("command zeroed")
                    elif key in self.KEYS:
                        if self.armed:
                            notes.append(self.disarm(f"manual key {key}"))
                        axis, delta = self.KEYS[key]
                        low, high = self.limits[axis]
                        value = max(low, min(high, float(command[axis]) + delta))
                        command[axis] = 0.0 if abs(value) < 1e-6 else value
                    elif key == "n":
                        note = self.arm(now)
                        if note:
                            notes.append(note)

        def link_note(self):
            state = self.receiver.state
            if state == self.link:
                return None
            self.link = state
            if state == "run":
                return "nav receiving"
            if state == "stop":
                return "nav sender says stop; command -> 0"
            if state == "timeout":
                return f"nav watchdog: no valid packet for {self.receiver.timeout_s:g} s; command -> 0"
            return "nav waiting for packets; command -> 0"

        def steer(self, command, target, dt):
            goal = (0.0, 0.0, 0.0) if target is None else target
            for axis in range(3):
                low, high = self.limits[axis]
                bound = self.nav_max[axis]
                wanted = max(max(low, -bound), min(min(high, bound), goal[axis]))
                current = float(command[axis])
                step = self.nav_accel[axis] * dt
                value = current + max(-step, min(step, wanted - current))
                command[axis] = 0.0 if abs(value) < 1e-6 else value

        def poll(self, command):
            now = self.clock()
            if self.first_poll is None:
                self.first_poll = now
            dt = 0.0 if self.last_poll is None else max(0.0, min(MAX_DT, now - self.last_poll))
            self.last_poll = now
            target = self.receiver.poll(now)
            if not self.active or self.lost:
                return None
            notes = []
            if self.receiver.rejected_from is not None and self.receiver.rejected_from not in self.rejected_sources:
                self.rejected_sources.add(self.receiver.rejected_from)
                notes.append(f"nav packets from {self.receiver.rejected_from} rejected (peer {self.receiver.peer})")
            self.read_keys(command, now, notes)
            if self.armed:
                note = self.link_note()
                if note:
                    notes.append(note)
                self.steer(command, target, dt)
                if self.receiver.state == "run":
                    self.idle_since = None
                elif self.idle_since is None:
                    self.idle_since = now
                elif now - self.idle_since >= nav.nav_disarm_after and not any(command):
                    notes.append(self.disarm(f"no run packets for {now - self.idle_since:.1f} s; n re-arms"))
            return "; ".join(notes) if notes else None

        def legend(self):
            if not self.active:
                return "keyboard: off  nav: off"
            if self.lost:
                return "keyboard lost  nav: off"
            age = self.receiver.age(self.clock())
            packet = "no packet yet" if age is None else f"last packet {age:.2f} s ago"
            nav_state = f"nav ON ({self.receiver.state})" if self.armed else "nav off"
            return (f"keys: w/s forward  q/e strafe  a/d turn  SPACE zero+nav off  n nav on  Ctrl-C stop   "
                    f"{nav_state}, {packet}")

    return NavKeyboardCommand


def load_isaac2real(deploy):
    path = deploy / ISAAC2REAL
    if not path.is_file():
        raise SystemExit(f"isaac2real.py not found under {deploy}; pass --deploy")
    spec = importlib.util.spec_from_file_location("isaac2real", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["isaac2real"] = module
    spec.loader.exec_module(module)
    return module


def command_source(module, nav):
    hold_seconds = module.SETTINGS.ramp_seconds + module.SETTINGS.command_hold_seconds
    return nav_keyboard_class(module.KeyboardCommand, nav, hold_seconds)


def has_command_source(module):
    return "command_source" in inspect.signature(module.main).parameters


def raise_interrupt(signum, frame):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, nav, rest = parse_nav(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()
        print()
    if nav.nav_bind not in LOOPBACK and nav.nav_peer is None:
        print(f"Warning: --nav-bind {nav.nav_bind} with --nav-peer any accepts nav packets from any host")
    rest = [arg for arg in rest if arg != "--keyboard"]
    module = load_isaac2real(nav.deploy)
    if not has_command_source(module):
        raise SystemExit(f"{nav.deploy / ISAAC2REAL} has no command_source hook in main(); update robonex_rl_lab")
    source = command_source(module, nav)
    signal.signal(signal.SIGHUP, raise_interrupt)
    signal.signal(signal.SIGTERM, raise_interrupt)
    return module.main(rest, command_source=source)


if __name__ == "__main__":
    sys.exit(main())
