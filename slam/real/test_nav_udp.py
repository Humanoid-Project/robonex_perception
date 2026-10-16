import json
import select
import socket
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nav_udp import NavReceiver, NavSender, decode, encode


def wait_accepted(receiver, now, count, timeout=1.0):
    deadline = time.monotonic() + timeout
    result = receiver.poll(now)
    while receiver.accepted < count and time.monotonic() < deadline:
        select.select([receiver.sock], [], [], 0.05)
        result = receiver.poll(now)
    assert receiver.accepted == count
    return result


def raw_sender(source="127.0.0.1"):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((source, 0))
    return sock


@pytest.fixture
def receiver():
    rx = NavReceiver("127.0.0.1", 0, timeout_s=0.3)
    yield rx
    rx.close()


def test_roundtrip_and_watchdog(receiver):
    sender = NavSender("127.0.0.1", receiver.port)
    assert receiver.poll(10.0) is None and receiver.state == "waiting"
    sender.send(0.2, -0.05, 0.1)
    assert wait_accepted(receiver, 10.0, 1) == pytest.approx((0.2, -0.05, 0.1))
    assert receiver.state == "run"
    assert receiver.poll(10.29) == pytest.approx((0.2, -0.05, 0.1))
    assert receiver.poll(10.31) is None and receiver.state == "timeout"
    assert receiver.age(10.31) == pytest.approx(0.31)
    sender.send(0.1, 0.0, 0.0)
    assert wait_accepted(receiver, 10.4, 2) == pytest.approx((0.1, 0.0, 0.0))
    sender.close()


def test_stop_mode_is_zero_until_run(receiver):
    sender = NavSender("127.0.0.1", receiver.port)
    sender.send(0.2, 0.0, 0.0)
    wait_accepted(receiver, 1.0, 1)
    sender.send(0.2, 0.0, 0.0, mode="stop")
    assert wait_accepted(receiver, 1.05, 2) is None and receiver.state == "stop"
    sender.send(0.15, 0.0, 0.0)
    assert wait_accepted(receiver, 1.1, 3) == pytest.approx((0.15, 0.0, 0.0))
    sender.close()


def test_seq_not_increasing_is_dropped(receiver):
    sock = raw_sender()
    target = ("127.0.0.1", receiver.port)
    sock.sendto(encode(10, 0.1, 0.0, 0.0), target)
    wait_accepted(receiver, 1.0, 1)
    sock.sendto(encode(10, 0.4, 0.0, 0.0), target)
    sock.sendto(encode(9, 0.4, 0.0, 0.0), target)
    sock.sendto(encode(11, 0.2, 0.0, 0.0), target)
    assert wait_accepted(receiver, 1.05, 2) == pytest.approx((0.2, 0.0, 0.0))
    assert receiver.stale == 2 and receiver.last_seq == 11
    sock.close()


def test_restarted_sender_is_not_stale(receiver):
    first = NavSender("127.0.0.1", receiver.port)
    first.send(0.1, 0.0, 0.0)
    first.send(0.1, 0.0, 0.0)
    wait_accepted(receiver, 1.0, 2)
    first.close()
    time.sleep(0.002)
    second = NavSender("127.0.0.1", receiver.port)
    second.send(0.25, 0.0, 0.0)
    assert wait_accepted(receiver, 1.1, 3) == pytest.approx((0.25, 0.0, 0.0))
    second.close()


def test_wrong_peer_is_dropped():
    rx = NavReceiver("127.0.0.1", 0, peer="127.0.0.2", timeout_s=0.3)
    stranger = raw_sender("127.0.0.1")
    laptop = raw_sender("127.0.0.2")
    stranger.sendto(encode(100, 0.4, 0.0, 0.0), ("127.0.0.1", rx.port))
    laptop.sendto(encode(1, 0.1, 0.0, 0.0), ("127.0.0.1", rx.port))
    assert wait_accepted(rx, 1.0, 1) == pytest.approx((0.1, 0.0, 0.0))
    assert rx.rejected == 1 and rx.rejected_from == "127.0.0.1"
    assert rx.last_seq == 1
    for sock in (stranger, laptop, rx):
        sock.close()


@pytest.mark.parametrize("payload", [
    b"not json",
    b"\xff\xfe",
    b"[1, 2, 3]",
    json.dumps({"v": 2, "seq": 50, "stamp": 0.0, "vx": 0.4, "vy": 0.0, "wz": 0.0, "mode": "run"}).encode(),
    json.dumps({"v": 1, "seq": "50", "stamp": 0.0, "vx": 0.4, "vy": 0.0, "wz": 0.0, "mode": "run"}).encode(),
    json.dumps({"v": 1, "seq": True, "stamp": 0.0, "vx": 0.4, "vy": 0.0, "wz": 0.0, "mode": "run"}).encode(),
    json.dumps({"v": 1, "seq": 50, "stamp": 0.0, "vx": "0.4", "vy": 0.0, "wz": 0.0, "mode": "run"}).encode(),
    json.dumps({"v": 1, "seq": 50, "stamp": 0.0, "vy": 0.0, "wz": 0.0, "mode": "run"}).encode(),
    json.dumps({"v": 1, "seq": 50, "stamp": 0.0, "vx": 0.4, "vy": 0.0, "wz": 0.0, "mode": "go"}).encode(),
    b'{"v":1,"seq":50,"stamp":0.0,"vx":NaN,"vy":0.0,"wz":0.0,"mode":"run"}',
    b'{"v":1,"seq":50,"stamp":0.0,"vx":Infinity,"vy":0.0,"wz":0.0,"mode":"run"}',
])
def test_malformed_is_dropped(receiver, payload):
    sock = raw_sender()
    target = ("127.0.0.1", receiver.port)
    sock.sendto(payload, target)
    sock.sendto(encode(1, 0.1, 0.0, 0.0), target)
    assert wait_accepted(receiver, 1.0, 1) == pytest.approx((0.1, 0.0, 0.0))
    assert receiver.malformed == 1 and receiver.last_seq == 1
    assert decode(payload) is None
    sock.close()


def test_encode_matches_contract():
    packet = json.loads(encode(7, 0.1, -0.1, 0.2, "stop", stamp=123.5).decode("utf-8"))
    assert packet == {"v": 1, "seq": 7, "stamp": 123.5, "vx": 0.1, "vy": -0.1, "wz": 0.2, "mode": "stop"}
    with pytest.raises(ValueError):
        encode(1, 0.0, 0.0, 0.0, "walk")
