import os
import pty
import select
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import policy_nav
from nav_udp import NavSender

pytest.importorskip("onnxruntime")
PTR = policy_nav.load_policy_to_real(policy_nav.DEFAULT_DEPLOY)
BASE = PTR.KeyboardCommand
HOLD = PTR.SETTINGS.ramp_seconds + PTR.SETTINGS.command_hold_seconds
POLICY = policy_nav.DEFAULT_DEPLOY / "policies" / "2026-10-15_W137s43E_v2_3_edu_strafe_c120_iter999" / "policy.onnx"
TICK = 0.02


def nav_config(**overrides):
    _, nav, _ = policy_nav.parse_nav(["--nav-port", "0"])
    for key, value in overrides.items():
        setattr(nav, key, value)
    return nav


class Clock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class Rig:
    def __init__(self, master, slave, **overrides):
        self.master = master
        self.slave = slave
        self.clock = Clock()
        self.keyboard = policy_nav.nav_keyboard_class(BASE, nav_config(**overrides), HOLD)(PTR.COMMAND_LIMITS)
        self.keyboard.clock = self.clock
        self.sender = NavSender("127.0.0.1", self.keyboard.receiver.port)
        self.command = np.zeros(3, dtype=np.float32)
        self.notes = []

    def key(self, text):
        os.write(self.master, text.encode())
        assert select.select([self.slave], [], [], 1.0)[0]

    def packet(self, vx, vy, wz, mode="run"):
        before = self.keyboard.receiver.accepted
        self.sender.send(vx, vy, wz, mode)
        assert select.select([self.keyboard.receiver.sock], [], [], 1.0)[0]
        return before

    def tick(self, dt=TICK):
        self.clock.now += dt
        note = self.keyboard.poll(self.command)
        if note:
            self.notes.append(note)
        return note

    def drive(self, seconds, packet=None, dt=TICK):
        for _ in range(int(round(seconds / dt))):
            if packet is not None:
                self.packet(*packet)
            self.tick(dt)

    def armed_after_hold(self):
        self.tick()
        self.drive(HOLD + 0.1)
        self.key("n")
        assert self.tick().startswith("nav armed")


@pytest.fixture
def rig(monkeypatch):
    master, slave = pty.openpty()
    stdin = os.fdopen(slave, "rb", buffering=0)
    monkeypatch.setattr(sys, "stdin", stdin)
    made = []

    def make(**overrides):
        made.append(Rig(master, slave, **overrides))
        assert made[-1].keyboard.start()
        return made[-1]

    yield make
    for item in made:
        item.keyboard.stop()
        item.sender.close()
    stdin.close()
    try:
        os.close(master)
    except OSError:
        pass


def test_starts_disarmed_and_ignores_packets(rig):
    r = rig()
    for _ in range(20):
        r.packet(0.3, 0.0, 0.0)
        assert r.tick() is None
    assert not r.keyboard.armed
    assert list(r.command) == [0.0, 0.0, 0.0]
    assert "nav off" in r.keyboard.legend() and "last packet" in r.keyboard.legend()


def test_arm_refused_during_ramp_hold(rig):
    r = rig()
    r.tick()
    r.key("n")
    assert r.tick().startswith("nav not armed")
    assert not r.keyboard.armed


def test_clamp_and_slew(rig):
    r = rig()
    r.armed_after_hold()
    previous = r.command.copy()
    for _ in range(100):
        r.packet(0.45, 0.2, -0.5)
        r.tick()
        step = np.abs(r.command - previous)
        assert step[0] <= 0.25 * TICK + 1e-6 and step[1] <= 0.25 * TICK + 1e-6 and step[2] <= 0.5 * TICK + 1e-6
        previous = r.command.copy()
    assert r.command == pytest.approx([0.30, 0.10, -0.20], abs=1e-6)
    assert "nav receiving" in r.notes[-1] or any("nav receiving" in note for note in r.notes)
    assert "nav ON (run)" in r.keyboard.legend()


def test_slew_dt_is_capped_after_a_stall(rig):
    r = rig()
    r.armed_after_hold()
    r.packet(0.3, 0.0, 0.0)
    r.tick(dt=0.0)
    r.packet(0.3, 0.0, 0.0)
    r.tick(dt=0.25)
    assert float(r.command[0]) == pytest.approx(0.25 * policy_nav.MAX_DT, abs=1e-6)


def test_custom_nav_max_inside_envelope(rig):
    r = rig(nav_max=(0.8, 0.8, 0.8), nav_accel=(10.0, 10.0))
    r.armed_after_hold()
    r.drive(0.2, packet=(0.8, -0.8, 0.8))
    assert r.command == pytest.approx([0.5, -0.2, 0.2], abs=1e-6)


def test_watchdog_and_stop_bring_command_to_zero(rig):
    r = rig()
    r.armed_after_hold()
    r.drive(1.5, packet=(0.3, 0.0, 0.1))
    assert r.command == pytest.approx([0.3, 0.0, 0.1], abs=1e-6)
    r.notes.clear()
    r.drive(0.4)
    assert any("watchdog" in note for note in r.notes)
    r.drive(1.5)
    assert list(r.command) == [0.0, 0.0, 0.0]
    r.drive(1.5, packet=(0.3, 0.0, 0.0))
    r.notes.clear()
    r.drive(1.5, packet=(0.3, 0.0, 0.0, "stop"))
    assert any("stop" in note for note in r.notes)
    assert list(r.command) == [0.0, 0.0, 0.0]


def test_space_zeroes_and_latches_off(rig):
    r = rig()
    r.armed_after_hold()
    r.drive(0.6, packet=(0.3, 0.0, 0.0))
    assert float(r.command[0]) > 0.1
    r.key(" ")
    r.packet(0.3, 0.0, 0.0)
    note = r.tick()
    assert "nav off (SPACE)" in note and "command zeroed" in note
    assert not r.keyboard.armed
    r.drive(1.0, packet=(0.3, 0.0, 0.0))
    assert list(r.command) == [0.0, 0.0, 0.0]


def test_manual_key_latches_off_then_drives(rig):
    r = rig()
    r.armed_after_hold()
    r.drive(0.4, packet=(0.3, 0.0, 0.0))
    before = float(r.command[0])
    r.key("w")
    r.packet(0.3, 0.0, 0.0)
    assert "nav off (manual key w)" in r.tick()
    assert float(r.command[0]) == pytest.approx(before + 0.05, abs=1e-6)
    r.drive(1.0, packet=(0.3, 0.0, 0.0))
    assert float(r.command[0]) == pytest.approx(before + 0.05, abs=1e-6)
    r.key("a")
    r.tick()
    assert float(r.command[2]) == pytest.approx(0.05, abs=1e-6)


def test_rearm_starts_from_current_command(rig):
    r = rig()
    r.tick()
    r.drive(HOLD + 0.1)
    r.key("www")
    r.tick()
    assert float(r.command[0]) == pytest.approx(0.15, abs=1e-6)
    r.key("n")
    r.packet(0.0, 0.0, 0.0)
    assert "nav armed" in r.tick()
    r.packet(0.0, 0.0, 0.0)
    r.tick()
    assert float(r.command[0]) == pytest.approx(0.15 - 0.25 * TICK * 2, abs=1e-6)


def test_wrong_peer_note(rig):
    r = rig(nav_peer="127.0.0.2")
    r.tick()
    r.sender.send(0.3, 0.0, 0.0)
    select.select([r.keyboard.receiver.sock], [], [], 1.0)
    note = r.tick()
    assert note and "127.0.0.1 rejected" in note
    r.sender.send(0.3, 0.0, 0.0)
    select.select([r.keyboard.receiver.sock], [], [], 1.0)
    assert r.tick() is None


def test_pty_hangup_zeroes_and_disables(rig):
    r = rig(nav_accel=(10.0, 10.0))
    r.armed_after_hold()
    r.drive(0.2, packet=(0.3, 0.0, 0.0))
    assert float(r.command[0]) == pytest.approx(0.3, abs=1e-6)
    os.close(r.master)
    note = r.tick()
    assert note and "stdin closed" in note
    assert not r.keyboard.armed and r.keyboard.lost
    assert list(r.command) == [0.0, 0.0, 0.0]
    r.packet(0.3, 0.0, 0.0)
    assert r.tick() is None
    assert list(r.command) == [0.0, 0.0, 0.0]
    assert "nav: off" in r.keyboard.legend()


def test_pipe_eof_zeroes_and_disables():
    read_fd, write_fd = os.pipe()
    keyboard = policy_nav.nav_keyboard_class(BASE, nav_config(), HOLD)(PTR.COMMAND_LIMITS)
    clock = Clock()
    keyboard.clock = clock
    keyboard.fd = read_fd
    keyboard.active = True
    command = np.array([0.2, 0.0, 0.1], dtype=np.float32)
    keyboard.poll(command)
    keyboard.armed = True
    os.close(write_fd)
    clock.now += TICK
    assert "stdin closed" in keyboard.poll(command)
    assert list(command) == [0.0, 0.0, 0.0] and not keyboard.armed
    keyboard.active = False
    keyboard.receiver.close()
    os.close(read_fd)


def test_parse_nav_strips_only_nav_arguments():
    argv = ["--policy", "p.onnx", "--nav-bind", "0.0.0.0", "--vx", "-0.1", "--nav-peer", "10.0.0.5",
            "--telemetry", "--nav-max", "0.2,0.05,0.1", "--gain-scale", "0.5"]
    _, nav, rest = policy_nav.parse_nav(argv)
    assert rest == ["--policy", "p.onnx", "--vx", "-0.1", "--telemetry", "--gain-scale", "0.5"]
    assert nav.nav_bind == "0.0.0.0" and nav.nav_peer == "10.0.0.5" and nav.nav_max == (0.2, 0.05, 0.1)
    assert nav.nav_port == 15800 and nav.nav_timeout == 0.3 and nav.nav_accel == (0.25, 0.5)
    with pytest.raises(SystemExit):
        policy_nav.parse_nav(["--nav-max", "0.3,0.1"])
    with pytest.raises(SystemExit):
        policy_nav.parse_nav(["--nav-accel", "0,0.5"])


def test_parent_looks_keyboard_up_at_call_time():
    import inspect
    source = inspect.getsource(PTR.run_deploy)
    assert "keyboard = KeyboardCommand(COMMAND_LIMITS)" in source
    assert "KeyboardCommand" not in PTR.run_deploy.__code__.co_varnames
    assert "KeyboardCommand" in PTR.run_deploy.__code__.co_names


@pytest.mark.skipif(not POLICY.is_file(), reason="W137s43E c120 export not on this machine")
def test_main_constructs_nav_keyboard_without_hardware(monkeypatch, capsys):
    created = []
    calls = []
    real_class = policy_nav.nav_keyboard_class

    def recording_class(base, nav, hold_seconds):
        cls = real_class(base, nav, hold_seconds)
        init = cls.__init__

        def recording_init(self, limits):
            init(self, limits)
            created.append(self)

        cls.__init__ = recording_init
        return cls

    def no_hardware(*args, **kwargs):
        calls.append("open_hardware")
        raise RuntimeError("test: open_hardware reached, no CAN opened")

    class FakeImu:
        def __init__(self, settings, notes):
            pass

        def stop(self):
            calls.append("imu.stop")

    monkeypatch.setattr(PTR, "KeyboardCommand", BASE)
    monkeypatch.setattr(PTR, "verify_common_source", lambda contract: None)
    monkeypatch.setattr(PTR, "require_robot_model", lambda name: None)
    monkeypatch.setattr(PTR, "ImuSource", FakeImu)
    monkeypatch.setattr(PTR, "open_hardware", no_hardware)
    monkeypatch.setattr(PTR, "stop_idle_motors", lambda *a, **k: pytest.fail("stop_idle_motors reached"))
    monkeypatch.setattr(PTR, "brake_and_stop", lambda *a, **k: calls.append("brake_and_stop") or {})
    monkeypatch.setattr(policy_nav, "load_policy_to_real", lambda deploy: PTR)
    monkeypatch.setattr(policy_nav, "nav_keyboard_class", recording_class)

    assert policy_nav.main(["--policy", str(POLICY), "--nav-port", "0"]) == 1
    out = capsys.readouterr().out
    assert "test: open_hardware reached" in out
    assert calls == ["open_hardware", "brake_and_stop", "imu.stop"]
    assert len(created) == 1
    keyboard = created[0]
    assert type(keyboard).__name__ == "NavKeyboardCommand"
    assert isinstance(keyboard, BASE)
    assert type(keyboard) is PTR.KeyboardCommand
    assert keyboard.limits == PTR.COMMAND_LIMITS
    assert keyboard.receiver.sock.fileno() == -1


def test_long_silence_disarms_once_the_command_is_zero(rig):
    r = rig()
    r.armed_after_hold()
    r.drive(1.5, packet=(0.3, 0.0, 0.0))
    r.notes.clear()
    r.drive(3.9)
    assert r.keyboard.armed
    r.drive(0.5)
    assert not r.keyboard.armed
    assert any("no run packets" in note for note in r.notes)
    r.drive(1.0, packet=(0.3, 0.0, 0.0))
    assert list(r.command) == [0.0, 0.0, 0.0]


def test_open_bind_needs_a_peer(capsys):
    with pytest.raises(SystemExit):
        policy_nav.parse_nav(["--nav-bind", "0.0.0.0"])
    _, nav, _ = policy_nav.parse_nav(["--nav-bind", "0.0.0.0", "--nav-peer", "any"])
    assert nav.nav_peer is None


def test_relocalization_hold_does_not_disarm(rig):
    r = rig()
    r.armed_after_hold()
    r.drive(1.0, packet=(0.3, 0.0, 0.0))
    for _ in range(int(round(2.25 / TICK))):
        r.packet(0.0, 0.0, 0.0, mode="stop")
        r.tick()
    assert r.keyboard.armed
    r.drive(1.0, packet=(0.3, 0.0, 0.0))
    assert r.keyboard.armed


def test_second_signal_cannot_cut_the_brake(monkeypatch):
    import signal as sig
    calls = []
    monkeypatch.setattr(sig, "signal", lambda num, handler: calls.append((num, handler)))
    with pytest.raises(KeyboardInterrupt):
        policy_nav.raise_interrupt(sig.SIGTERM, None)
    assert (sig.SIGHUP, sig.SIG_IGN) in calls and (sig.SIGTERM, sig.SIG_IGN) in calls
