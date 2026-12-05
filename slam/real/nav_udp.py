"""Velocity commands over UDP from the laptop nav controller to isaac2real via policy_nav (stdlib only, Python 3.8+).

One UTF-8 JSON object per datagram, sent at 20 Hz:
    {"v":1,"seq":<int>,"stamp":<sender time.time()>,"vx":<float>,"vy":<float>,"wz":<float>,"mode":"run"|"stop"}
m/s and rad/s in the robot base frame (x forward, y left, z up), the same as the policy's velocity command.
The receiver drops packets whose seq is not above the last one or that come from another source than --peer; a stop
packet or no valid packet for timeout_s means zero. The sender starts seq at its wall time in ms, so a restarted sender
is not dropped as stale.
"""

import json
import math
import socket
import time

VERSION = 1
DEFAULT_PORT = 15800
SEND_HZ = 20.0
MODES = ("run", "stop")
MAX_DATAGRAM = 4096


def encode(seq, vx, vy, wz, mode="run", stamp=None):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    packet = {
        "v": VERSION,
        "seq": int(seq),
        "stamp": time.time() if stamp is None else float(stamp),
        "vx": float(vx),
        "vy": float(vy),
        "wz": float(wz),
        "mode": mode,
    }
    return json.dumps(packet, separators=(",", ":")).encode("utf-8")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def decode(data):
    try:
        packet = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(packet, dict) or packet.get("v") != VERSION:
        return None
    seq = packet.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool):
        return None
    if packet.get("mode") not in MODES:
        return None
    if not all(_number(packet.get(key)) for key in ("stamp", "vx", "vy", "wz")):
        return None
    return packet


class NavSender:
    def __init__(self, host, port=DEFAULT_PORT):
        self.address = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = int(time.time() * 1000.0)

    def send(self, vx, vy, wz, mode="run"):
        self.seq += 1
        self.sock.sendto(encode(self.seq, vx, vy, wz, mode), self.address)
        return self.seq

    def close(self):
        self.sock.close()


class NavReceiver:
    def __init__(self, bind="127.0.0.1", port=DEFAULT_PORT, peer=None, timeout_s=0.3):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind, int(port)))
        self.sock.setblocking(False)
        self.bind, self.port = self.sock.getsockname()
        self.peer = None if peer is None else socket.gethostbyname(peer)
        self.timeout_s = float(timeout_s)
        self.last_seq = None
        self.last_time = None
        self.last_packet = None
        self.state = "waiting"
        self.accepted = 0
        self.stale = 0
        self.malformed = 0
        self.rejected = 0
        self.rejected_from = None

    def poll(self, now_monotonic):
        while True:
            try:
                data, address = self.sock.recvfrom(MAX_DATAGRAM)
            except (BlockingIOError, InterruptedError):
                break
            if self.peer is not None and address[0] != self.peer:
                self.rejected += 1
                self.rejected_from = address[0]
                continue
            packet = decode(data)
            if packet is None:
                self.malformed += 1
                continue
            if self.last_seq is not None and packet["seq"] <= self.last_seq:
                self.stale += 1
                continue
            self.last_seq = packet["seq"]
            self.last_time = now_monotonic
            self.last_packet = packet
            self.accepted += 1
        if self.last_time is None:
            self.state = "waiting"
            return None
        if now_monotonic - self.last_time > self.timeout_s:
            self.state = "timeout"
            return None
        if self.last_packet["mode"] != "run":
            self.state = "stop"
            return None
        self.state = "run"
        packet = self.last_packet
        return (float(packet["vx"]), float(packet["vy"]), float(packet["wz"]))

    def age(self, now_monotonic):
        return None if self.last_time is None else now_monotonic - self.last_time

    def close(self):
        self.sock.close()
